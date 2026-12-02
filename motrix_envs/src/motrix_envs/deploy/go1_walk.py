# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Compile Go1 walking environments into their deployment artifact contract."""

import numpy as np
from motrix_robots.unitree import UnitreeGo1Robot

from motrix_deploy.artifact import ControlSpec
from motrix_deploy.profile import DeploymentProfile, register_profile_compiler
from motrix_deploy_tasks.tasks.go1_walk import Go1WalkTaskSpec
from motrix_env_core import registry
from motrix_envs.deploy.robot import build_robot_model, build_robot_spec, read_position_servo_gains
from motrix_envs.locomotion.quadruped.cfg import QuadrupedWalkEnvCfg

GO1_COMMAND_SCALES = {
    "go1-walk-flat": np.ones(3, dtype=np.float32),
    "go1-walk-flat-vel": np.ones(3, dtype=np.float32),
    "go1-walk-rough": np.full(3, 0.5, dtype=np.float32),
}


@register_profile_compiler("go1-walk-flat")
@register_profile_compiler("go1-walk-flat-vel")
@register_profile_compiler("go1-walk-rough")
def build_go1_walk_profile(env_name: str) -> DeploymentProfile:
    """Compile one registered Go1 walking environment into a deployment profile."""
    env = registry.make(env_name, num_envs=1, mode="train")
    env_cfg = env.cfg
    if not isinstance(env_cfg, QuadrupedWalkEnvCfg):
        raise TypeError(f"Expected QuadrupedWalkEnvCfg, got {type(env_cfg).__name__}")
    robot_cfg = env_cfg.scene.objs.robot
    if not isinstance(robot_cfg, UnitreeGo1Robot):
        raise TypeError(f"Expected UnitreeGo1Robot, got {type(robot_cfg).__name__}")
    # 与 Go2 不同：Go1 训练默认开启 simulate_action_latency（P1 验收项）。
    # 该延迟是训练期的鲁棒性因子，部署 artifact 的 ControlSpec 没有对应字段，
    # 因此运行时不复现它——策略需要能承受这 1 个控制周期的建模偏差。

    model = build_robot_model(robot_cfg)
    robot = build_robot_spec(
        robot_cfg,
        key_pose_name=env_cfg.key_pose_name,
        model=model,
    )
    kp, kd = read_position_servo_gains(model, robot.joint_names)
    action_shape = env.action_space.shape
    observation_shape = env.policy_observation_space.shape
    if len(action_shape) != 1 or len(observation_shape) != 1:
        raise ValueError("Go1 deployment requires flat policy observation and action spaces")
    action_size = action_shape[0]
    observation_size = observation_shape[0]
    if action_size != robot.joint_count:
        raise ValueError("Go1 deployment requires every model actuator to target one canonical robot joint")
    action_scale = env_cfg.control_config.action_scale
    action_lower = env.action_space.low
    action_upper = env.action_space.high
    command_cfg = env_cfg.commands.velocity
    feet_offsets = _feet_phase_offsets(env_cfg)
    task = Go1WalkTaskSpec(
        action_scale=np.broadcast_to(action_scale, (action_size,)).tolist(),
        command_lower=command_cfg.lower.tolist(),
        command_upper=command_cfg.upper.tolist(),
        command_scale=GO1_COMMAND_SCALES[env_name].tolist(),
        feet_phase_offsets=feet_offsets.tolist(),
        gait_frequency_hz=env_cfg.gait_frequency,
        standing_threshold=env_cfg.commands.velocity.standing_threshold,
        # Match training's orientation-only fall termination.
        termination_min_up_z=env_cfg.termination_min_up_z,
        kp=kp.tolist(),
        kd=kd.tolist(),
        action_lower=action_lower.tolist(),
        action_upper=action_upper.tolist(),
    )
    return DeploymentProfile(
        robot=robot,
        task=task,
        control=ControlSpec(period_s=env_cfg.ctrl_dt, state_timeout_s=0.1),
        observation_size=observation_size,
        action_size=action_size,
    )


def _feet_phase_offsets(env_cfg: QuadrupedWalkEnvCfg) -> np.ndarray:
    offsets = np.zeros(4, dtype=np.float32)
    seen: set[int] = set()
    for pair_index, pair in enumerate(env_cfg.trot_pairs):
        for foot_index in pair:
            if foot_index in seen or not 0 <= foot_index < 4:
                raise ValueError(f"Go1 trot_pairs must cover each foot exactly once, got {env_cfg.trot_pairs}")
            offsets[foot_index] = np.float32(0.5 * pair_index)
            seen.add(foot_index)
    if seen != set(range(4)):
        raise ValueError(f"Go1 trot_pairs must cover feet [0, 1, 2, 3], got {env_cfg.trot_pairs}")
    return offsets


__all__ = ["build_go1_walk_profile"]
