# Copyright (c) 2025, BeyondMimic Project
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from whole_body_tracking.config.g1.flat_env_cfg import G1FlatEnvCfg


@configclass
class G1TeacherEnvCfg(G1FlatEnvCfg):
    """教师环境配置 - 包含所有特权信息"""

    def __post_init__(self):
        super().__post_init__()

        pass
