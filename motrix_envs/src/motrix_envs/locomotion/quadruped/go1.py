# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Go1 flat- and rough-terrain walk configuration and environment registration."""

from motrix_robots.unitree import UnitreeGo1Robot
import numpy as np

from motrix_env_core import registry
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import FlatTerrainCfg, HFieldTerrainCfg
from motrix_envs.config.scene import StandardSceneObjsCfg
from motrix_envs.locomotion.quadruped.cfg import (
    Commands,
    ControlConfig,
    NoiseConfig,
    QuadrupedSceneCfg,
    QuadrupedWalkEnvCfg,
    QuadrupedWalkRandomizationCfg,
    QuadrupedWalkTerrainSceneAssetsCfg,
    RewardConfig,
    RewardScales,
    VelocityCommandCfg,
    dr_noise_preset,
    dr_randomization_preset,
)
from motrix_envs.locomotion.quadruped.walk_np import QuadrupedWalkTask


@registry.envcfg("go1-walk-flat")
@configclass
class Go1WalkDirectEnvCfg(QuadrupedWalkEnvCfg):
    """Track walking commands with Unitree Go1 on flat ground.

    zh_CN: 控制 Unitree Go1 在平地上跟踪行走指令。
    """

    render_spacing: float = 0.0
    spawn_xy_range: float = 4.0
    control_config: ControlConfig = ControlConfig(action_scale=0.1, simulate_action_latency=True)
    # P2 交付：训练默认走 light 档；off / heavy 供 P3 对照实验与消融使用。
    noise_config: NoiseConfig = dr_noise_preset("light")
    randomization: QuadrupedWalkRandomizationCfg = dr_randomization_preset("light")
    reward_config: RewardConfig = RewardConfig(
        scales=RewardScales(
            similar_to_default=-0.03,
            swing_contact=-1.0,
        ),
        # Tighten yaw-rate tracking (default 0.25) so the gait does not yaw/curve
        # while still satisfying the body-frame velocity-tracking reward.
        tracking_ang_vel_sigma=0.05,
        base_height_target=0.275,
    )
    scene: QuadrupedSceneCfg = QuadrupedSceneCfg(
        objs=StandardSceneObjsCfg(
            floor=FlatTerrainCfg(
                material="mat_ground",
                friction=(0.6, 0.005, 0.0001),
            ),
            robot=UnitreeGo1Robot(),
        ),
    )


@registry.envcfg("go1-walk-flat-vel")
@configclass
class Go1WalkVelDirectEnvCfg(Go1WalkDirectEnvCfg):
    """Go1 flat walk trained on a *wide* velocity command distribution.

    zh_CN: 与 ``go1-walk-flat`` 的唯一差异是指令分布——基线任务把指令钉死在
    ``[0.5, 0, 0]``（只能 0.5 m/s 直行），本变体覆盖前后退、横移与转向，
    用于隔离「训练分布」这一个变量，验证泛化边界的来源。

    两个环境共用同一套机器人、随机化档位与奖励，因此同预算训练后的差异
    只归因于指令分布。
    """

    commands: Commands = Commands(
        velocity=VelocityCommandCfg(
            lower=np.array([-0.5, -0.4, -0.8], dtype=np.float32),
            upper=np.array([1.0, 0.4, 0.8], dtype=np.float32),
            standing_probability=0.1,
            resampling_seconds_range=(5.0, 10.0),
        )
    )


@registry.envcfg("go1-walk-rough")
@configclass
class Go1WalkRoughDirectEnvCfg(Go1WalkDirectEnvCfg):
    """Track walking commands with Unitree Go1 on a procedural rough height field.

    zh_CN: 控制 Unitree Go1 在程序化粗糙高度场上跟踪行走指令。
    """

    scene: QuadrupedSceneCfg = QuadrupedSceneCfg(
        assets=QuadrupedWalkTerrainSceneAssetsCfg(),
        objs=StandardSceneObjsCfg(
            floor=HFieldTerrainCfg(
                hfield="terrain",
                material="mat_ground",
                friction=(0.6, 0.005, 0.0001),
            ),
            robot=UnitreeGo1Robot(),
        ),
    )


registry.env("go1-walk-flat")(QuadrupedWalkTask)
registry.env("go1-walk-flat-vel")(QuadrupedWalkTask)
registry.env("go1-walk-rough")(QuadrupedWalkTask)
