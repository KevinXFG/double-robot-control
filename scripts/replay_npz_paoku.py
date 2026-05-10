import argparse
import numpy as np
import torch

from isaaclab.app import AppLauncher

# ---------------- CLI ----------------
parser = argparse.ArgumentParser(description="Replay converted motions (with climb terrain).")
parser.add_argument("--registry_name", type=str, required=False, help="The name of the wand registry.")
parser.add_argument("--motion_file", type=str, default=None, help="Path to local motion npz (overrides registry)")
parser.add_argument("--terrain_urdf", type=str, default=None,
                    help="(可选) 高台 URDF 路径，不填则用默认 multi_boxes_z_scale_1.0.urdf")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

##
# Pre-defined configs
##
from whole_body_tracking.robots.g1 import G1_CYLINDER_CFG
from whole_body_tracking.tasks.tracking.mdp import MotionLoader

# --------- 高台 URDF 路径设置 ---------
# 如果你是把 multi_boxes_z_scale_1.0.urdf 放在当前目录，就写成 "multi_boxes_z_scale_1.0.urdf"
# 如果放在 models/terrain/climb_00/ 下面，就改成 "models/terrain/climb_00/multi_boxes_z_scale_1.0.urdf"
DEFAULT_TERRAIN_URDF = "/home/yqz/OmniRetarget_Dataset/models/terrain/climb_00/multi_boxes_z_scale_1.0.urdf"
TERRAIN_URDF_PATH = args_cli.terrain_urdf or DEFAULT_TERRAIN_URDF
print(f"[info] terrain urdf = {TERRAIN_URDF_PATH}")


@configclass
class ReplayMotionsSceneCfg(InteractiveSceneCfg):
    """Configuration for a replay motions scene with climb terrain."""

    # 默认地面（你可以先保留，如果发现和高台重叠再关掉）
    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(),
    )

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=750.0),
    )

    robot: ArticulationCfg = G1_CYLINDER_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot"
    )

    # ✅ 用一个长方体当「高台」，完全绕开 URDF 解析
    terrain: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Terrain",
        spawn=sim_utils.CuboidCfg(
            # 高台尺寸：X, Y, Z=高度
            size=(1.25814, 0.43261, 0.704425),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,   # 不参与动力学（静态高台）
                disable_gravity=True,
            ),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.0,
                dynamic_friction=1.0,
                restitution=0.0,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=0.02,
                rest_offset=0.0,
            ),
        ),
        # 注意：Cuboid 是「以中心为原点」的，所以要把中心抬到 z = 高度/2，使底面刚好在 z=0
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.49633, -0.32110, 0.35225),   # 底面在 z≈0，顶面在 z≈0.95
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
    )


def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    # 1) 取出机器人
    robot: Articulation = scene["robot"]

    # 2) 从 rigid_objects 里取出名为 "terrain" 的高台
    #   （名字就是 ReplayMotionsSceneCfg 里字段的名字）
    terrain = scene.rigid_objects.get("terrain", None)
    if terrain is None:
        print("[ERROR] rigid_objects 里找不到 'terrain'，当前 rigid_objects keys =",
              list(scene.rigid_objects.keys()))
        raise RuntimeError("找不到名为 'terrain' 的 RigidObject，请检查 ReplayMotionsSceneCfg 里的字段名是不是叫 terrain")

    # Define simulation stepping
    sim_dt = sim.get_physics_dt()

    # Determine motion file source: prefer local --motion_file, otherwise use WandB registry
    if args_cli.motion_file is not None:
        motion_file = args_cli.motion_file
    else:
        if args_cli.registry_name is None:
            raise ValueError("Please provide either --motion_file or --registry_name")
        registry_name = args_cli.registry_name
        if ":" not in registry_name:  # Check if the registry name includes alias, if not, append ":latest"
            registry_name += ":latest"
        import pathlib
        import wandb

        api = wandb.Api()
        artifact = api.artifact(registry_name)
        motion_file = str(pathlib.Path(artifact.download()) / "motion.npz")

    print(f"[info] using motion file = {motion_file}")

    motion = MotionLoader(
        motion_file,
        torch.tensor([0], dtype=torch.long, device=sim.device),
        sim.device,
    )
    time_steps = torch.zeros(scene.num_envs, dtype=torch.long, device=sim.device)

    # -------- 打印高台 & 第一帧 pelvis 位姿，方便对齐检查 --------
    # 高台：default_root_state 是 Spawn 时的世界位姿
    terrain_root = terrain.data.default_root_state[0].cpu().numpy()
    print("[info] terrain default root state (pos[0:3], quat[3:7], lin_vel, ang_vel):")
    print("       ", terrain_root)

    pelvis_pos0 = motion.body_pos_w[0, 0].cpu().numpy()
    pelvis_quat0 = motion.body_quat_w[0, 0].cpu().numpy()
    print("[info] first frame pelvis pos_w:", pelvis_pos0)
    print("[info] first frame pelvis quat_w (w,x,y,z):", pelvis_quat0)

    # Simulation loop
    while simulation_app.is_running():
        time_steps += 1
        reset_ids = time_steps >= motion.time_step_total
        time_steps[reset_ids] = 0

        # 从 motion 里拿出 root（pelvis）的那一条轨迹
        root_states = robot.data.default_root_state.clone()
        root_states[:, :3] = motion.body_pos_w[time_steps][:, 0] + scene.env_origins[:, None, :]
        root_states[:, 3:7] = motion.body_quat_w[time_steps][:, 0]
        root_states[:, 7:10] = motion.body_lin_vel_w[time_steps][:, 0]
        root_states[:, 10:] = motion.body_ang_vel_w[time_steps][:, 0]

        robot.write_root_state_to_sim(root_states)
        robot.write_joint_state_to_sim(motion.joint_pos[time_steps], motion.joint_vel[time_steps])

        # terrain 是 kinematic，不需要每帧写 root_state，它保持在 URDF 定义的位置
        scene.write_data_to_sim()
        sim.render()  # 我们只想看动画，不 step 物理 (不 sim.step())
        scene.update(sim_dt)

        pos_lookat = root_states[0, :3].cpu().numpy()
        sim.set_camera_view(pos_lookat + np.array([2.0, 2.0, 0.5]), pos_lookat)


def main():
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim_cfg.dt = 0.02
    sim = SimulationContext(sim_cfg)

    scene_cfg = ReplayMotionsSceneCfg(num_envs=1, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    # Run the simulator
    run_simulator(sim, scene)


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
