from isaaclab.utils import configclass

from whole_body_tracking.tasks.tracking.config.g1.agents.rsl_rl_ppo_cfg import LOW_FREQ_SCALE
from whole_body_tracking.tasks.tracking.flat_env_cfg_dual_common import apply_dual_g1_setup
from whole_body_tracking.tasks.tracking.tracking_env_cfg_dual_table_twostage import (
    TableTrackingDualEnvCfg,
    TableTrackingDualPretrainEnvCfg,
)


@configclass
class G1DualTableFlatEnvCfg(TableTrackingDualEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_dual_g1_setup(self)


@configclass
class G1DualTableFlatPretrainEnvCfg(TableTrackingDualPretrainEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_dual_g1_setup(self)


@configclass
class G1DualTableFlatWoStateEstimationEnvCfg(G1DualTableFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.base1_lin_vel_w = None
        self.observations.policy.base1_ang_vel_w = None
        self.observations.policy.base2_lin_vel_w = None
        self.observations.policy.base2_ang_vel_w = None


@configclass
class G1DualTableFlatLowFreqEnvCfg(G1DualTableFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.decimation = round(self.decimation / LOW_FREQ_SCALE)
        self.rewards.action_rate_l2.weight *= LOW_FREQ_SCALE
