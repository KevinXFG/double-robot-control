"""Replay two G1 motions side-by-side (2 robots in 1 env).

Usage:
  python replay_npz_init_double_v2.py \
    --motion_file1 track1_noobj.npz \
    --motion_file2 track2_noobj.npz \
    --offset2 0.0 0.8 0.0

Notes:
- Each motion npz should contain run5 keys: fps, joint_pos, joint_vel, body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w.
- robot2 is shifted by --offset2 to avoid overlap.
"""

import argparse
import numpy as np
import torch

from isaaclab.app import AppLauncher

# -------------------- CLI --------------------
parser = argparse.ArgumentParser(description="Replay TWO converted motions with TWO robots.")
parser.add_argument("--motion_file1", type=str, required=True, help="Path to motion npz for robot1")
parser.add_argument("--motion_file2", type=str, required=True, help="Path to motion npz for robot2")
parser.add_argument(
    "--offset2",
    type=float,
    nargs=3,
    default=(0.0, 0.0, 0.0),
    metavar=("X", "Y", "Z"),
    help="World offset added to robot2 root position each frame (meters). Default: 0 0.8 0",
)

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -------------------- IsaacLab imports --------------------
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from whole_body_tracking.robots.g1 import G1_CYLINDER_CFG
from whole_body_tracking.tasks.tracking.mdp import MotionLoader


@configclass
class ReplayMotionsSceneCfg(InteractiveSceneCfg):
    """Scene with TWO G1 robots."""

    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )

    # IMPORTANT: two distinct prim paths
    robot1: ArticulationCfg = G1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot1")
    robot2: ArticulationCfg = G1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot2")


def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    robot1: Articulation = scene["robot1"]
    robot2: Articulation = scene["robot2"]
    sim_dt = sim.get_physics_dt()

    motion1 = MotionLoader(args_cli.motion_file1, torch.tensor([0], dtype=torch.long, device=sim.device), sim.device)
    motion2 = MotionLoader(args_cli.motion_file2, torch.tensor([0], dtype=torch.long, device=sim.device), sim.device)

    time_steps = torch.zeros(scene.num_envs, dtype=torch.long, device=sim.device)
    offset2 = torch.tensor(args_cli.offset2, dtype=torch.float32, device=sim.device)

    # Simulation loop (render-only)
    while simulation_app.is_running():
        time_steps += 1
        reset_ids = time_steps >= min(motion1.time_step_total, motion2.time_step_total)
        time_steps[reset_ids] = 0

        # --- robot1 ---
        root1 = robot1.data.default_root_state.clone()
        root1[:, :3] = motion1.body_pos_w[time_steps][:, 0] + scene.env_origins[:, None, :]
        root1[:, 3:7] = motion1.body_quat_w[time_steps][:, 0]
        root1[:, 7:10] = motion1.body_lin_vel_w[time_steps][:, 0]
        root1[:, 10:] = motion1.body_ang_vel_w[time_steps][:, 0]
        robot1.write_root_state_to_sim(root1)
        robot1.write_joint_state_to_sim(motion1.joint_pos[time_steps], motion1.joint_vel[time_steps])

        # --- robot2 ---
        root2 = robot2.data.default_root_state.clone()
        root2[:, :3] = motion2.body_pos_w[time_steps][:, 0] + scene.env_origins[:, None, :] + offset2
        root2[:, 3:7] = motion2.body_quat_w[time_steps][:, 0]
        root2[:, 7:10] = motion2.body_lin_vel_w[time_steps][:, 0]
        root2[:, 10:] = motion2.body_ang_vel_w[time_steps][:, 0]
        robot2.write_root_state_to_sim(root2)
        robot2.write_joint_state_to_sim(motion2.joint_pos[time_steps], motion2.joint_vel[time_steps])

        scene.write_data_to_sim()
        sim.render()
        scene.update(sim_dt)

        # camera: look at midpoint of two roots (env0)
        p1 = root1[0, :3]
        p2 = root2[0, :3]
        look = ((p1 + p2) * 0.5).cpu().numpy()
        sim.set_camera_view(look + np.array([2.5, 2.5, 0.8]), look)


def main():
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim_cfg.dt = 0.02
    sim = SimulationContext(sim_cfg)

    scene_cfg = ReplayMotionsSceneCfg(num_envs=1, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
    sim.reset()

    run_simulator(sim, scene)


if __name__ == "__main__":
    main()
    simulation_app.close()
