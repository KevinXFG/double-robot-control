"""This script demonstrates how to use the interactive scene interface to setup a scene with multiple prims.

.. code-block:: bash

    # Usage
    python replay_motion.py --motion_file source/whole_body_tracking/whole_body_tracking/assets/g1/motions/lafan_walk_short.npz
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import numpy as np
import torch

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Replay converted motions.")
parser.add_argument("--registry_name", type=str, required=False, help="The name of the wand registry.")
parser.add_argument("--motion_file", type=str, default=None, help="Path to local motion npz (overrides registry)")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

##
# Pre-defined configs
##
from whole_body_tracking.robots.g1 import G1_CYLINDER_CFG
from whole_body_tracking.tasks.tracking.mdp import MotionLoader


@configclass
class ReplayMotionsSceneCfg(InteractiveSceneCfg):
    """Configuration for a replay motions scene."""

    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )

    # articulation
    robot: ArticulationCfg = G1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    robot1: Articulation = scene["robot1"]
    robot2: Articulation = scene["robot2"]
    sim_dt = sim.get_physics_dt()

    # 你自己把这两个参数加到 argparse：--motion_file1 / --motion_file2
    motion1 = MotionLoader(args_cli.motion_file1, torch.tensor([0], dtype=torch.long, device=sim.device), sim.device)
    motion2 = MotionLoader(args_cli.motion_file2, torch.tensor([0], dtype=torch.long, device=sim.device), sim.device)

    time_steps = torch.zeros(scene.num_envs, dtype=torch.long, device=sim.device)

    offset2 = torch.tensor([0.0, 0.8, 0.0], device=sim.device)  # 防重叠：把2号机器人平移开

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
        root2[:, 7:10] = motion2.body_lin_vel_w[time_steps][:, 0]   # 只是显示用；如果你加了 offset2，严格讲速度应不变也OK
        root2[:, 10:] = motion2.body_ang_vel_w[time_steps][:, 0]
        robot2.write_root_state_to_sim(root2)
        robot2.write_joint_state_to_sim(motion2.joint_pos[time_steps], motion2.joint_vel[time_steps])

        scene.write_data_to_sim()
        sim.render()
        scene.update(sim_dt)

        # 摄像机看 robot1
        pos_lookat = root1[0, :3].cpu().numpy()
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
