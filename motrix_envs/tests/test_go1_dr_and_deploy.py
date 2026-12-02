# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Go1 域随机化三档预设、部署 profile 与宽指令变体的契约测试。"""

import numpy as np
import pytest

from motrix_deploy_tasks.tasks.go1_walk import Go1WalkTaskSpec
from motrix_env_core import registry
from motrix_envs.deploy import build_deployment_profile, registered_profile_compilers
from motrix_envs.locomotion.quadruped.cfg import (
    DR_PRESET_NAMES,
    QuadrupedWalkRandomizationCfg,
    dr_noise_preset,
    dr_randomization_preset,
)


def test_dr_preset_names_are_stable() -> None:
    assert DR_PRESET_NAMES == ("off", "light", "heavy")


@pytest.mark.parametrize("name", DR_PRESET_NAMES)
def test_every_preset_constructs_and_validates(name: str) -> None:
    randomization = dr_randomization_preset(name)
    assert isinstance(randomization, QuadrupedWalkRandomizationCfg)
    randomization.validate()  # 不应抛出


def test_off_preset_is_the_identity() -> None:
    randomization = dr_randomization_preset("off")
    assert randomization.enabled is False
    assert randomization.kp_scale_range == (1.0, 1.0)
    assert randomization.sliding_friction_range is None
    assert dr_noise_preset("off").level == 0.0


@pytest.mark.parametrize(
    "field",
    [
        "joint_pos_noise",
        "joint_vel_noise",
        "kp_scale_range",
        "damping_scale_range",
        "base_mass_scale_range",
    ],
)
def test_heavy_preset_is_at_least_as_wide_as_light(field: str) -> None:
    """heavy 的扰动强度必须单调不弱于 light，否则三档实验的排序失去意义。"""
    light = getattr(dr_randomization_preset("light"), field)
    heavy = getattr(dr_randomization_preset("heavy"), field)
    if isinstance(light, tuple):
        assert heavy[0] <= light[0] and heavy[1] >= light[1]
    else:
        assert heavy >= light


def test_presets_never_enable_random_action_delay_with_latency_simulation() -> None:
    """随机指令延迟与 simulate_action_latency 互斥，预设里必须保持 (0, 0)。"""
    for name in DR_PRESET_NAMES:
        assert dr_randomization_preset(name).action_delay_steps == (0, 0)


def test_unknown_preset_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown domain-randomization preset"):
        dr_randomization_preset("extreme")
    with pytest.raises(ValueError, match="unknown domain-randomization preset"):
        dr_noise_preset("extreme")


@pytest.mark.parametrize(("env_name", "command_scale"), [("go1-walk-flat", [1.0, 1.0, 1.0])])
def test_go1_deploy_profile_matches_environment(env_name: str, command_scale: list[float]) -> None:
    profile = build_deployment_profile(env_name)
    env_cfg = registry.make_env_config(env_name)

    assert "go1-walk-flat" in registered_profile_compilers()
    assert isinstance(profile.task, Go1WalkTaskSpec)
    assert profile.task.task_name == "go1_walk/v1"
    assert profile.robot.joint_count == 12
    assert profile.action_size == 12
    assert profile.observation_size == 49
    assert profile.task.command_scale == command_scale
    assert profile.task.action_scale == pytest.approx([env_cfg.control_config.action_scale] * 12)
    assert profile.task.command_lower == pytest.approx(env_cfg.commands.velocity.lower.tolist())
    assert profile.task.command_upper == pytest.approx(env_cfg.commands.velocity.upper.tolist())


def test_wide_command_variant_only_differs_in_command_distribution() -> None:
    """go1-walk-flat-vel 用于隔离「训练分布」这一个变量，其余配置必须与基线一致。"""
    base = registry.make_env_config("go1-walk-flat")
    wide = registry.make_env_config("go1-walk-flat-vel")

    # 唯一差异：指令分布
    assert np.all(wide.commands.velocity.lower <= base.commands.velocity.lower)
    assert np.all(wide.commands.velocity.upper >= base.commands.velocity.upper)
    assert wide.commands.velocity.resampling_seconds_range is not None
    assert base.commands.velocity.resampling_seconds_range is None

    # 其余训练配置保持一致
    assert wide.control_config == base.control_config
    assert wide.randomization == base.randomization
    assert wide.noise_config == base.noise_config
    assert wide.reward_config == base.reward_config
    assert wide.max_episode_seconds == base.max_episode_seconds
