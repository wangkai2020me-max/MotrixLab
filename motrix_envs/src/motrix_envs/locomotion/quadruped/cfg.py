# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Configuration for the generic quadruped flat-terrain walk task."""

from dataclasses import replace

import numpy as np
from motrix_robots.quadruped import QuadrupedRobotCfg
from numpy.typing import NDArray
from omegaconf import MISSING

from motrix_env_core.base import SimCfg
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import (
    ContactSensorCfg,
    ContactSensorReduce,
    NoiseTerrainGeneratorCfg,
    ProceduralHFieldAssetCfg,
    SceneSensorsCfg,
)
from motrix_env_core.direct.env import DirectEnvCfg
from motrix_envs.config.scene import StandardSceneAssetsCfg, StandardSceneCfg


def _contact_sensor(geom_name: str | None) -> ContactSensorCfg:
    if geom_name is None:
        raise ValueError("Quadruped task requires a contact geom name for every leg")
    return ContactSensorCfg(geom1="floor", geom2=geom_name, reduce=ContactSensorReduce.mindist)


@configclass
class QuadrupedTaskSensorsCfg(SceneSensorsCfg):
    """Required contact sensors for the four quadruped task legs."""

    front_left_contact: ContactSensorCfg = MISSING
    front_right_contact: ContactSensorCfg = MISSING
    rear_left_contact: ContactSensorCfg = MISSING
    rear_right_contact: ContactSensorCfg = MISSING


@configclass
class QuadrupedSceneCfg(StandardSceneCfg):
    """A standard scene whose foot contact sensors are derived from its quadruped robot."""

    sensors: QuadrupedTaskSensorsCfg = QuadrupedTaskSensorsCfg()

    def __post_init__(self) -> None:
        robot = self.objs.robot
        if not isinstance(robot, QuadrupedRobotCfg):
            raise TypeError(f"QuadrupedSceneCfg robot must be QuadrupedRobotCfg, got {type(robot).__name__}")
        front_left, front_right, rear_left, rear_right = robot.foot_contact_geom_names
        self.sensors = QuadrupedTaskSensorsCfg(
            front_left_contact=_contact_sensor(front_left),
            front_right_contact=_contact_sensor(front_right),
            rear_left_contact=_contact_sensor(rear_left),
            rear_right_contact=_contact_sensor(rear_right),
        )


@configclass
class QuadrupedWalkTerrainSceneAssetsCfg(StandardSceneAssetsCfg):
    """Standard scene assets plus the procedural terrain used by rough-walk tasks."""

    terrain: ProceduralHFieldAssetCfg = ProceduralHFieldAssetCfg(
        generator=NoiseTerrainGeneratorCfg(
            seed=0,
            height_scale=0.1,
            flip_y=True,
        ),
        size=(64.0, 64.0),
        shape=(320, 320),
    )


@configclass
class NoiseConfig:
    level: float = 1.0
    scale_joint_angle: float = 0.03
    scale_joint_vel: float = 0.5
    scale_gyro: float = 0.2
    scale_gravity: float = 0.05
    scale_linvel: float = 0.1


@configclass
class ControlConfig:
    # action scale: target angle = action_scale * action + default_angle
    action_scale: float = 0.25
    # 执行器延迟：置 True 时策略输出的动作晚一个控制周期（ctrl_dt = 0.02 s）才下发，
    # 对应真机「指令下发 → 电机响应」的通信与电流环延迟。P1 验收要求 ≥ 1 个控制周期。
    # 默认关闭以保持其它四足任务与 Go2 部署 profile 的行为不变；Go1 在 go1.py 中单独开启。
    simulate_action_latency: bool = False


@configclass
class QuadrupedWalkRandomizationCfg:
    """Episode-level domain randomization for quadruped walking."""

    enabled: bool = False
    joint_pos_noise: float = 0.0
    joint_vel_noise: float = 0.0
    base_lin_vel_noise: tuple[float, float, float] = (0.0, 0.0, 0.0)
    base_ang_vel_noise: tuple[float, float, float] = (0.0, 0.0, 0.0)
    action_delay_steps: tuple[int, int] = (0, 0)
    kp_scale_range: tuple[float, float] = (1.0, 1.0)
    damping_scale_range: tuple[float, float] = (1.0, 1.0)
    sliding_friction_range: tuple[float, float] | None = None
    base_mass_scale_range: tuple[float, float] = (1.0, 1.0)
    base_com_offset_noise: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def validate(self) -> None:
        scalar_noise = {
            "joint_pos_noise": self.joint_pos_noise,
            "joint_vel_noise": self.joint_vel_noise,
        }
        vector_noise = {
            "base_lin_vel_noise": self.base_lin_vel_noise,
            "base_ang_vel_noise": self.base_ang_vel_noise,
            "base_com_offset_noise": self.base_com_offset_noise,
        }
        for name, value in scalar_noise.items():
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative, got {value}")
        for name, value in vector_noise.items():
            array = np.asarray(value, dtype=np.float64)
            if array.shape != (3,) or not np.all(np.isfinite(array)) or np.any(array < 0.0):
                raise ValueError(f"{name} must contain three finite non-negative values, got {value}")

        delay_low, delay_high = self.action_delay_steps
        if (
            isinstance(delay_low, bool)
            or isinstance(delay_high, bool)
            or not isinstance(delay_low, int)
            or not isinstance(delay_high, int)
            or delay_low < 0
            or delay_low > delay_high
            or delay_high > 1
        ):
            raise ValueError(
                "action_delay_steps must be an ordered integer range within the currently supported [0, 1], "
                f"got {self.action_delay_steps}"
            )

        for name, value in {
            "kp_scale_range": self.kp_scale_range,
            "damping_scale_range": self.damping_scale_range,
            "base_mass_scale_range": self.base_mass_scale_range,
        }.items():
            low, high = value
            if not np.isfinite(low) or not np.isfinite(high) or low <= 0.0 or low > high:
                raise ValueError(f"{name} must be a finite positive ordered range, got {value}")
        if self.sliding_friction_range is not None:
            low, high = self.sliding_friction_range
            if not np.isfinite(low) or not np.isfinite(high) or low <= 0.0 or low > high:
                raise ValueError(
                    f"sliding_friction_range must be a finite positive ordered range, got {self.sliding_friction_range}"
                )


# ---------------------------------------------------------------------------
# 域随机化三档预设（P2 交付物）
#
# 三档共用同一套字段，只改取值范围，便于 P3 做「同一 checkpoint × 三档」对照实验，
# 也便于 P4 直接把某一档落进训练配置。取值依据见各字段行尾注释：
#   - off   : 干净仿真，作为上限基线（sim-only, 无 sim2real 价值）
#   - light : 默认训练档。覆盖真机可观测的传感器噪声与 ±5% 执行器/质量偏差
#   - heavy : 压力测试档。覆盖磨损电机、装配误差、湿滑地面的最坏情况
# ---------------------------------------------------------------------------

DR_PRESET_NAMES: tuple[str, ...] = ("off", "light", "heavy")


def dr_randomization_preset(name: str) -> "QuadrupedWalkRandomizationCfg":
    """Return the domain-randomization preset called ``name``.

    >>> dr_randomization_preset("off").enabled
    False
    """

    if name == "off":
        # 零扰动：所有范围退化为单点，enabled=False 时 walk_np 不会编译随机化写入。
        return QuadrupedWalkRandomizationCfg()
    if name == "light":
        return QuadrupedWalkRandomizationCfg(
            enabled=True,
            # 编码器噪声：真机 AS5047P 12-bit，±0.02 rad 约为 1 LSB 的 25 倍，保守。
            joint_pos_noise=0.02,
            joint_vel_noise=0.05,
            # IMU / 里程计噪声，平地上 z 向不观测故置 0。
            base_lin_vel_noise=(0.05, 0.05, 0.0),
            base_ang_vel_noise=(0.05, 0.05, 0.05),
            # 1 个控制周期的指令延迟（与 ControlConfig.simulate_action_latency 叠加）。
            action_delay_steps=(0, 0),
            # 电机批次差异 ±5%。
            kp_scale_range=(0.95, 1.05),
            damping_scale_range=(0.95, 1.05),
            # 地面摩擦系数（橡胶脚垫 vs 木地板 / 瓷砖）。
            sliding_friction_range=(0.5, 0.8),
            # 载荷：机身加装传感器 / 电池差异 ±5%。
            base_mass_scale_range=(0.95, 1.05),
            base_com_offset_noise=(0.005, 0.005, 0.002),
        )
    if name == "heavy":
        return QuadrupedWalkRandomizationCfg(
            enabled=True,
            joint_pos_noise=0.05,
            joint_vel_noise=0.2,
            base_lin_vel_noise=(0.2, 0.2, 0.0),
            base_ang_vel_noise=(0.2, 0.2, 0.2),
            action_delay_steps=(0, 0),
            # 磨损 / 温升导致的增益漂移 ±20%。
            kp_scale_range=(0.8, 1.2),
            damping_scale_range=(0.8, 1.2),
            # 湿滑 / 打滑地面。
            sliding_friction_range=(0.3, 1.0),
            # 挂载载荷 ±15%。
            base_mass_scale_range=(0.85, 1.15),
            base_com_offset_noise=(0.02, 0.02, 0.01),
        )
    raise ValueError(f"unknown domain-randomization preset {name!r}; expected one of {DR_PRESET_NAMES}")


def dr_noise_preset(name: str) -> "NoiseConfig":
    """Return the observation-noise preset matching :func:`dr_randomization_preset`."""

    if name == "off":
        return NoiseConfig(level=0.0)
    if name == "light":
        return NoiseConfig(level=1.0)
    if name == "heavy":
        # 观测噪声 ×2：模拟低信噪比下的 IMU 与编码器。
        return NoiseConfig(
            level=2.0,
            scale_joint_angle=0.05,
            scale_joint_vel=1.0,
            scale_gyro=0.4,
            scale_gravity=0.1,
            scale_linvel=0.2,
        )
    raise ValueError(f"unknown domain-randomization preset {name!r}; expected one of {DR_PRESET_NAMES}")


@configclass
class VelocityCommandCfg:
    lower: NDArray[np.float32] = np.array([0.5, 0.0, 0.0], dtype=np.float32)
    upper: NDArray[np.float32] = np.array([0.5, 0.0, 0.0], dtype=np.float32)
    standing_probability: float = 0.0
    standing_threshold: float = 0.05
    resampling_seconds_range: tuple[float, float] | None = None

    def validate(self) -> None:
        if self.resampling_seconds_range is not None:
            low, high = self.resampling_seconds_range
            if not np.isfinite(low) or not np.isfinite(high) or low <= 0.0 or low > high:
                raise ValueError(
                    "resampling_seconds_range must be a finite positive ordered range, "
                    f"got {self.resampling_seconds_range}"
                )


@configclass
class Commands:
    velocity: VelocityCommandCfg = VelocityCommandCfg()


@configclass
class Sensor:
    # Scene-declared names are used directly; model-local names follow robot affixes.
    gyro: str = "gyro"
    local_linvel: str = "local_linvel"
    upvector: str = "upvector"
    foot_positions: tuple[str, str, str, str] = ("FL_pos", "FR_pos", "RL_pos", "RR_pos")


@configclass
class RewardScales:
    tracking_lin_vel: float = 1.0
    tracking_ang_vel: float = 1.0
    lin_vel_z: float = -5.0
    ang_vel_xy: float = -0.1
    base_height: float = -100.0
    action_rate: float = -0.1
    similar_to_default: float = -0.1
    contact: float = 0.24
    swing_feet_z: float = 2.0
    swing_contact: float = -1.0


@configclass
class RewardConfig:
    scales: RewardScales = RewardScales()
    tracking_lin_vel_sigma: float = 0.25
    tracking_ang_vel_sigma: float = 0.25
    target_foot_height: float = 0.1
    swing_feet_height_sigma: float = 0.05
    base_height_target: float = 0.3


@configclass
class QuadrupedWalkEnvCfg(DirectEnvCfg):
    """Base configuration for quadruped walk tasks."""

    max_episode_seconds: float = 20.0
    scene: QuadrupedSceneCfg = MISSING
    noise_config: NoiseConfig = NoiseConfig()
    control_config: ControlConfig = ControlConfig()
    randomization: QuadrupedWalkRandomizationCfg = QuadrupedWalkRandomizationCfg()
    commands: Commands = Commands()
    sensor: Sensor = Sensor()
    reward_config: RewardConfig = RewardConfig()
    key_pose_name: str = "default"
    ground_geom_name: str = "floor"
    initial_base_position: tuple[float, float, float] = (0.0, 0.0, 0.3)
    spawn_xy_range: float = 0.0
    trot_pairs: tuple[tuple[int, int], ...] = ((0, 3), (1, 2))
    gait_frequency: float = 2.0
    # Shared by training and the compiled deployment task, not backend recipes.
    termination_min_up_z: float = 0.5
    sim: SimCfg = SimCfg(dt=0.01, solver_iterations=1)
    ctrl_dt: float = 0.02

    def validate(self) -> None:
        super().validate()
        self.randomization.validate()
        self.commands.velocity.validate()
        if not np.isfinite(self.termination_min_up_z) or not -1.0 <= self.termination_min_up_z <= 1.0:
            raise ValueError("termination_min_up_z must be finite and inside [-1, 1]")
        if (
            self.randomization.enabled
            and any(self.randomization.action_delay_steps)
            and self.control_config.simulate_action_latency
        ):
            raise ValueError("random action delay cannot be combined with simulate_action_latency")

    def for_play(self) -> "QuadrupedWalkEnvCfg":
        """Disable domain randomization and command changes for play/evaluation."""

        return replace(
            self,
            randomization=replace(self.randomization, enabled=False),
            commands=replace(
                self.commands,
                velocity=replace(self.commands.velocity, resampling_seconds_range=None),
            ),
        )


__all__ = [
    "Commands",
    "ControlConfig",
    "NoiseConfig",
    "QuadrupedWalkRandomizationCfg",
    "QuadrupedSceneCfg",
    "QuadrupedTaskSensorsCfg",
    "QuadrupedWalkEnvCfg",
    "QuadrupedWalkTerrainSceneAssetsCfg",
    "RewardConfig",
    "RewardScales",
    "Sensor",
    "VelocityCommandCfg",
]
