"""
Minimal-change dual replay script based on your original replay_npz.py.

What changed vs replay_npz.py:
  1) Two robots: Robot1 + Robot2 (each driven by its own motion npz)
  2) Optional: show a REAL box (RigidObject) driven by motion1.object_pos_w/object_quat_w
  3) Optional: show contact_target_pos_w as RED marker cubes (no omni.isaac.debug_draw dependency)

Everything else intentionally follows replay_npz.py style:
  - sim_cfg.dt = 0.02 (same default timing)
  - each loop: write root/joint states -> scene.write_data_to_sim() -> sim.render() -> scene.update(sim_dt)
  - no sim.step() call

Usage example:
  python replay_npz_double_minimal_contact_markers.py \
    --motion_file1 /home/yqz/whole_body_tracking/motions/track1_with_obj_with_contact.npz \
    --motion_file2 /home/yqz/whole_body_tracking/motions/track2_with_obj_with_contact.npz \
    --offset2 0 0 0 \
    --show_box --box_size 0.69 0.425 0.34 \
    --show_contact --contact_only_active
"""

import argparse
import numpy as np
import torch
import time

from isaaclab.app import AppLauncher

# -------------------- CLI --------------------
parser = argparse.ArgumentParser(description="Replay TWO converted motions (minimal changes from replay_npz.py).")
parser.add_argument("--motion_file1", type=str, required=True, help="Path to local motion npz for robot1")
parser.add_argument("--motion_file2", type=str, required=True, help="Path to local motion npz for robot2")
parser.add_argument(
    "--offset2",
    type=float,
    nargs=3,
    default=(0.0, 0.6, 0.0),
    metavar=("X", "Y", "Z"),
    help="World offset added to robot2 (and its markers). Use 0 0 0 for true dual-carry replay.",
)

# Box (real rigid object like replay_npz.py)
parser.add_argument("--show_box", action="store_true", help="Spawn + drive a visible box from motion1.object_*")
parser.add_argument("--box_size", type=float, nargs=3, default=(0.69, 0.425, 0.34), metavar=("L", "W", "H"))
parser.add_argument("--box_opacity", type=float, default=1.0)

# Contact markers (red cubes)
parser.add_argument("--show_contact", action="store_true", help="Show contact_target_pos_w as red marker cubes")
parser.add_argument("--contact_only_active", action="store_true", help="Only show markers where ref_object_contact==1")
parser.add_argument("--marker_size", type=float, default=0.03, help="Marker cube size (meters)")
parser.add_argument("--marker_z_bias", type=float, default=0.0, help="Extra Z offset added to markers (meters)")

# Optional: visual-only ground clamp (helps when big tilted box sinks into ground)
parser.add_argument("--box_ground_clamp", action="store_true",
                    help="Visual-only: lift box (and markers) so its lowest corner is at z=0 (prevents sinking).")
parser.add_argument("--box_ground_eps", type=float, default=0.002, help="Extra lift when box_ground_clamp is enabled (meters).")

# Optional: slow down to wall-clock
parser.add_argument("--real_time", action="store_true", help="Sleep(sim_dt) each frame to avoid ultra-fast playback.")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -------------------- IsaacLab imports (same structure as replay_npz.py) --------------------
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg, RigidObject, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from whole_body_tracking.robots.g1 import G1_CYLINDER_CFG
from whole_body_tracking.tasks.tracking.mdp import MotionLoader


def _load_optional_npz_fields(npz_path: str):
    """Load fields that MotionLoader may NOT expose as attributes (e.g., contact arrays)."""
    data = np.load(npz_path)
    out = {}
    for k in ["contact_target_pos_w", "ref_object_contact"]:
        if k in data.files:
            out[k] = data[k]
    return out


def quat_wxyz_to_R(q_wxyz: np.ndarray) -> np.ndarray:
    """q=[w,x,y,z] -> R (3x3)."""
    w, x, y, z = q_wxyz
    ww, xx, yy, zz = w*w, x*x, y*y, z*z
    wx, wy, wz = w*x, w*y, w*z
    xy, xz, yz = x*y, x*z, y*z
    return np.array(
        [
            [ww + xx - yy - zz, 2.0 * (xy - wz),       2.0 * (xz + wy)],
            [2.0 * (xy + wz),   ww - xx + yy - zz,     2.0 * (yz - wx)],
            [2.0 * (xz - wy),   2.0 * (yz + wx),       ww - xx - yy + zz],
        ],
        dtype=np.float32,
    )


def min_corner_z_world(half: np.ndarray, R: np.ndarray, center_z: float) -> float:
    """Compute the minimum world z among 8 box corners."""
    hx, hy, hz = float(half[0]), float(half[1]), float(half[2])
    corners = np.array(
        [
            [-hx, -hy, -hz], [-hx, -hy, +hz], [-hx, +hy, -hz], [-hx, +hy, +hz],
            [+hx, -hy, -hz], [+hx, -hy, +hz], [+hx, +hy, -hz], [+hx, +hy, +hz],
        ],
        dtype=np.float32,
    )
    wz = (corners @ R.T)[:, 2] + center_z
    return float(wz.min())


@configclass
class ReplayDualMotionsSceneCfg(InteractiveSceneCfg):
    """Configuration for a dual replay scene (based on replay_npz.py)."""

    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )

    # Two robots
    robot1: ArticulationCfg = G1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot1")
    robot2: ArticulationCfg = G1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot2")

    # Box asset (same idea as replay_npz.py, but size comes from CLI)
    box: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Box",
        spawn=sim_utils.CuboidCfg(
            size=tuple(float(x) for x in args_cli.box_size),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=False,
                disable_gravity=False,
                max_depenetration_velocity=0.2,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.3,
                dynamic_friction=1.15,
                restitution=0.0,
                friction_combine_mode="multiply",
                restitution_combine_mode="min",
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                contact_offset=0.005,
                rest_offset=0.0,
                collision_enabled=True,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.7, 0.8, 0.9),
                opacity=float(args_cli.box_opacity),
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, 0.0, -100.0),  # hidden by default, shown when --show_box
            rot=(1.0, 0.0, 0.0, 0.0),
            lin_vel=(0.0, 0.0, 0.0),
            ang_vel=(0.0, 0.0, 0.0),
        ),
    )

    # Four marker cubes (robot1 L/R, robot2 L/R) - always spawned, hidden unless enabled
    m1_l: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/ContactMarker_R1_L",
        spawn=sim_utils.CuboidCfg(
            size=(float(args_cli.marker_size),) * 3,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.01),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0), opacity=1.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -100.0)),
    )
    m1_r: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/ContactMarker_R1_R",
        spawn=sim_utils.CuboidCfg(
            size=(float(args_cli.marker_size),) * 3,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.01),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0), opacity=1.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -100.0)),
    )
    m2_l: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/ContactMarker_R2_L",
        spawn=sim_utils.CuboidCfg(
            size=(float(args_cli.marker_size),) * 3,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.01),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0), opacity=1.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -100.0)),
    )
    m2_r: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/ContactMarker_R2_R",
        spawn=sim_utils.CuboidCfg(
            size=(float(args_cli.marker_size),) * 3,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.01),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0), opacity=1.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -100.0)),
    )


def _hide_rigid(obj: RigidObject):
    s = obj.data.default_root_state.clone()
    s[:, :3] = torch.tensor([[0.0, 0.0, -100.0]], device=s.device, dtype=s.dtype)
    s[:, 3:7] = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=s.device, dtype=s.dtype)
    s[:, 7:] = 0.0
    obj.write_root_state_to_sim(s)


def _set_rigid_pose(obj: RigidObject, pos_w: np.ndarray, device: str):
    s = obj.data.default_root_state.clone()
    s[:, :3] = torch.tensor(pos_w[None, :], device=device, dtype=s.dtype)
    s[:, 3:7] = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=s.dtype)
    s[:, 7:] = 0.0
    obj.write_root_state_to_sim(s)


def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    # Extract scene entities (same pattern as replay_npz.py)
    robot1: Articulation = scene["robot1"]
    robot2: Articulation = scene["robot2"]
    box: RigidObject = scene["box"]
    m1_l: RigidObject = scene["m1_l"]
    m1_r: RigidObject = scene["m1_r"]
    m2_l: RigidObject = scene["m2_l"]
    m2_r: RigidObject = scene["m2_r"]

    sim_dt = sim.get_physics_dt()

    motion1 = MotionLoader(args_cli.motion_file1, torch.tensor([0], dtype=torch.long, device=sim.device), sim.device)
    motion2 = MotionLoader(args_cli.motion_file2, torch.tensor([0], dtype=torch.long, device=sim.device), sim.device)

    extra1 = _load_optional_npz_fields(args_cli.motion_file1)
    extra2 = _load_optional_npz_fields(args_cli.motion_file2)

    T = int(min(motion1.time_step_total, motion2.time_step_total))
    time_steps = torch.zeros(scene.num_envs, dtype=torch.long, device=sim.device)

    offset2 = torch.tensor(args_cli.offset2, dtype=torch.float32, device=sim.device)
    offset2_np = offset2.detach().cpu().numpy().astype(np.float32)

    # precompute for ground clamp
    half = 0.5 * np.array(args_cli.box_size, dtype=np.float32)

    # hide optional things at start
    _hide_rigid(m1_l); _hide_rigid(m1_r); _hide_rigid(m2_l); _hide_rigid(m2_r)
    if not args_cli.show_box:
        _hide_rigid(box)

    # Simulation loop (same structure as replay_npz.py)
    while simulation_app.is_running():
        time_steps += 1
        reset_ids = time_steps >= T
        time_steps[reset_ids] = 0

        # --- Robot1 (same logic as replay_npz.py) ---
        root1 = robot1.data.default_root_state.clone()
        root1[:, :3] = motion1.body_pos_w[time_steps][:, 0] + scene.env_origins[:, None, :]
        root1[:, 3:7] = motion1.body_quat_w[time_steps][:, 0]
        root1[:, 7:10] = motion1.body_lin_vel_w[time_steps][:, 0]
        root1[:, 10:] = motion1.body_ang_vel_w[time_steps][:, 0]
        robot1.write_root_state_to_sim(root1)
        robot1.write_joint_state_to_sim(motion1.joint_pos[time_steps], motion1.joint_vel[time_steps])

        # --- Robot2 ---
        root2 = robot2.data.default_root_state.clone()
        root2[:, :3] = motion2.body_pos_w[time_steps][:, 0] + scene.env_origins[:, None, :] + offset2
        root2[:, 3:7] = motion2.body_quat_w[time_steps][:, 0]
        root2[:, 7:10] = motion2.body_lin_vel_w[time_steps][:, 0]
        root2[:, 10:] = motion2.body_ang_vel_w[time_steps][:, 0]
        robot2.write_root_state_to_sim(root2)
        robot2.write_joint_state_to_sim(motion2.joint_pos[time_steps], motion2.joint_vel[time_steps])

        # ====== Box root_state (same idea as replay_npz.py) ======
        vis_lift = 0.0
        if args_cli.show_box and hasattr(motion1, "object_pos_w") and hasattr(motion1, "object_quat_w"):
            box_states = box.data.default_root_state.clone()

            # replay_npz.py assumes motion.object_pos_w is [T,3] and adds scene.env_origins (no extra dim)
            box_pos = (motion1.object_pos_w[time_steps] + scene.env_origins).clone()
            box_quat = motion1.object_quat_w[time_steps].clone()

            # visual-only ground clamp: lift if any corner goes below z=0
            if args_cli.box_ground_clamp:
                t = int(time_steps[0].item())
                p = box_pos[0].detach().cpu().numpy().astype(np.float32)
                q = box_quat[0].detach().cpu().numpy().astype(np.float32)
                R = quat_wxyz_to_R(q)
                minz = min_corner_z_world(half, R, float(p[2]))
                if minz < 0.0:
                    vis_lift = (-minz) + float(args_cli.box_ground_eps)
                    box_pos[:, 2] += vis_lift

            box_states[:, :3] = box_pos
            box_states[:, 3:7] = box_quat

            if hasattr(motion1, "object_lin_vel_w"):
                box_states[:, 7:10] = motion1.object_lin_vel_w[time_steps]
            else:
                box_states[:, 7:10] = 0.0
            if hasattr(motion1, "object_ang_vel_w"):
                box_states[:, 10:] = motion1.object_ang_vel_w[time_steps]
            else:
                box_states[:, 10:] = 0.0

            box.write_root_state_to_sim(box_states)
        elif args_cli.show_box:
            # motion file missing object fields
            _hide_rigid(box)

        # ====== Contact markers ======
        if args_cli.show_contact:
            t = int(time_steps[0].item())
            env_origin = scene.env_origins[0].detach().cpu().numpy().astype(np.float32)
            z_bias = float(args_cli.marker_z_bias)

            def upd(marker: RigidObject, extra: dict, hand: int, add_offset_np: np.ndarray):
                if ("contact_target_pos_w" not in extra) or ("ref_object_contact" not in extra):
                    _hide_rigid(marker)
                    return
                cpos = extra["contact_target_pos_w"][t].astype(np.float32)  # [2,3]
                cmask = extra["ref_object_contact"][t].astype(np.int32)     # [2]
                if args_cli.contact_only_active and int(cmask[hand]) == 0:
                    _hide_rigid(marker)
                    return
                p = cpos[hand] + env_origin + add_offset_np
                p[2] += (vis_lift + z_bias)
                _set_rigid_pose(marker, p, device=sim.device)

            upd(m1_l, extra1, 0, np.zeros(3, dtype=np.float32))
            upd(m1_r, extra1, 1, np.zeros(3, dtype=np.float32))
            upd(m2_l, extra2, 0, offset2_np)
            upd(m2_r, extra2, 1, offset2_np)
        else:
            _hide_rigid(m1_l); _hide_rigid(m1_r); _hide_rigid(m2_l); _hide_rigid(m2_r)

        scene.write_data_to_sim()
        sim.render()  # We don't want physic (sim.step())
        scene.update(sim_dt)

        # camera: keep replay_npz.py style, but look at midpoint so both robots are visible
        pos_lookat = ((root1[0, :3] + root2[0, :3]) * 0.5).detach().cpu().numpy()
        sim.set_camera_view(pos_lookat + np.array([2.0, 2.0, 0.5]), pos_lookat)

        if args_cli.real_time:
            time.sleep(sim_dt)


def main():
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim_cfg.dt = 0.02  # keep the same as replay_npz.py
    sim = SimulationContext(sim_cfg)

    scene_cfg = ReplayDualMotionsSceneCfg(num_envs=1, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
    sim.reset()

    run_simulator(sim, scene)


if __name__ == "__main__":
    main()
    simulation_app.close()
