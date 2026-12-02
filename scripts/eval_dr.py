# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""P3 交付：同一 checkpoint 在域随机化三档（off / light / heavy）下的对照实验。

用法
----
    python -X utf8 scripts/eval_dr.py \
        --policy runs/go1-walk-flat/skrl/torch/ppo/<run>/checkpoints/latest.pt \
        --presets off,light,heavy --episodes 16

输出
----
    artifacts/dr/<tag>.csv         每回合一行：成功率 / 跟踪误差 / 摔倒 / 力矩饱和率
    artifacts/dr/<tag>_summary.csv 按档位聚合的均值 ± 标准差

指标定义
--------
* **跟踪误差**：``||[vx_cmd - vx, vy_cmd - vy, wz_cmd - wz]||`` 在回合内的时间平均，
  速度取基座体坐标系（``local_linvel`` 传感器 / ``gyro``）。
* **摔倒**：环境在回合结束前判定 terminated（姿态或高度越界）。
* **力矩饱和率**：按 MuJoCo position 执行器解析式 ``tau = kp*(ctrl - q) - kv*qd``
  计算后触到 ``forcerange`` 的关节-步数占比。
* **成功率**：未摔倒且回合内平均跟踪误差低于 ``--success-tol``（默认 0.25 m/s）。
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

import motrix_envs  # noqa: F401  注册内置环境
from motrix_env_core import registry
from motrix_envs.locomotion.quadruped.cfg import (
    DR_PRESET_NAMES,
    dr_noise_preset,
    dr_randomization_preset,
)
from motrix_envs.locomotion.quadruped.walk_np import QuadrupedWalkTask

DEFAULT_ENV = "go1-walk-flat"
DEFAULT_OUTPUT_DIR = Path("artifacts") / "dr"
OBS_NORM_EPS = 1e-8


class PolicyNet(torch.nn.Module):
    """按 checkpoint 里 ``policy.*`` 的层形状重建 actor（确定性，输出 mean action）。"""

    def __init__(self, state: dict[str, torch.Tensor]) -> None:
        super().__init__()
        dims = [state["net.0.weight"].shape[1], *[state[f"net.{i}.weight"].shape[0] for i in (0, 2, 4)]]
        out_dim = state["mean_layer.weight"].shape[0]
        self.net = torch.nn.Sequential(
            torch.nn.Linear(dims[0], dims[1]),
            torch.nn.ELU(),
            torch.nn.Linear(dims[1], dims[2]),
            torch.nn.ELU(),
            torch.nn.Linear(dims[2], dims[3]),
            torch.nn.ELU(),
        )
        self.mean_layer = torch.nn.Linear(dims[3], out_dim)
        # checkpoint 的 key 形如 "net.0.weight" / "mean_layer.weight"，与原参数容器一一对应。
        self.load_state_dict({k: v for k, v in state.items() if k != "log_std_parameter"})
        self.eval()

    @torch.no_grad()
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mean_layer(self.net(obs))


class ObsNormalizer:
    """skrl RunningStandardScaler 的推理侧复现：(x - mean) / sqrt(var + eps)。"""

    def __init__(self, state: dict[str, torch.Tensor]) -> None:
        self.count = float(state["current_count"])
        # checkpoint 里可能以 float64 保存，统一转成 float32 与观测 dtype 对齐。
        self.mean = state["running_mean"].detach().clone().to(torch.float32)
        self.var = state["running_variance"].detach().clone().to(torch.float32)

    @property
    def active(self) -> bool:
        return self.count > 0.0

    @torch.no_grad()
    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        if not self.active:
            return obs
        return (obs - self.mean) / torch.sqrt(self.var + OBS_NORM_EPS)


def build_env(preset: str, num_envs: int, env_name: str = DEFAULT_ENV) -> QuadrupedWalkTask:
    cfg = registry.make_env_config(env_name)
    cfg.randomization = dr_randomization_preset(preset)
    cfg.noise_config = dr_noise_preset(preset)
    # 评估期固定指令，避免指令重采样引入额外的方差。
    cfg.commands.velocity.resampling_seconds_range = None
    return QuadrupedWalkTask(cfg, num_envs=num_envs)


def evaluate(preset: str, policy_path: Path, episodes: int, success_tol: float, env_name: str = DEFAULT_ENV) -> list[dict]:
    ckpt = torch.load(policy_path, map_location="cpu", weights_only=False)
    policy = PolicyNet(ckpt["policy"])
    normalizer = ObsNormalizer(ckpt["observation_preprocessor"])

    env = build_env(preset, env_name=env_name, num_envs=episodes)
    kp = np.asarray(env.model.others["actuator_kp"], dtype=np.float32)
    kd = np.asarray(env.model.others["actuator_kd"], dtype=np.float32)
    force_hi = np.asarray(
        [abs(a.force_range[1]) if a.force_range else np.inf for a in env.model.actuators], dtype=np.float32
    )
    max_steps = int(round(env.cfg.max_episode_seconds / 0.02))

    state = env.init_state()
    track_err = np.zeros(episodes, dtype=np.float64)
    sat_count = np.zeros(episodes, dtype=np.float64)
    fell = np.zeros(episodes, dtype=bool)
    alive = np.ones(episodes, dtype=bool)

    for _ in range(max_steps):
        obs = torch.as_tensor(state.obs.policy, dtype=torch.float32)
        actions = policy(normalizer(obs)).numpy()

        state = env.step(actions)

        q = env.get_dof_pos()
        qd = env.get_dof_vel()
        ctrl = np.asarray(env.sim_data["actuator_ctrls"], dtype=np.float32)
        tau = kp[None, :] * (ctrl - q) - kd[None, :] * qd
        sat = np.abs(tau) >= force_hi[None, :] * 0.999

        cmd = np.asarray(env._commands, dtype=np.float64)  # noqa: SLF001  (命令无公开访问器)
        linvel = np.asarray(env.get_local_linvel(), dtype=np.float64)
        gyro = np.asarray(env.get_gyro(), dtype=np.float64)
        actual = np.stack([linvel[:, 0], linvel[:, 1], gyro[:, 2]], axis=1)
        err = np.linalg.norm(cmd - actual, axis=1)

        track_err += np.where(alive, err, 0.0)
        sat_count += np.where(alive, sat.mean(axis=1), 0.0)
        fell |= np.asarray(state.terminated, dtype=bool) & alive
        alive &= ~np.asarray(state.terminated, dtype=bool)
        if not alive.any():
            break

    rows = []
    for i in range(episodes):
        mean_err = float(track_err[i] / max_steps)
        rows.append(
            {
                "preset": preset,
                "episode": i,
                "mean_tracking_error": round(mean_err, 5),
                "torque_saturation_rate": round(float(sat_count[i] / max_steps), 5),
                "fell": int(bool(fell[i])),
                "success": int((not fell[i]) and mean_err < success_tol),
            }
        )
    return rows


def write_summary(path: Path, rows: list[dict]) -> list[dict]:
    presets = sorted({r["preset"] for r in rows}, key=DR_PRESET_NAMES.index)
    summary = []
    for preset in presets:
        sel = [r for r in rows if r["preset"] == preset]
        err = np.array([r["mean_tracking_error"] for r in sel], dtype=np.float64)
        sat = np.array([r["torque_saturation_rate"] for r in sel], dtype=np.float64)
        summary.append(
            {
                "preset": preset,
                "episodes": len(sel),
                "success_rate": round(float(np.mean([r["success"] for r in sel])), 4),
                "fall_rate": round(float(np.mean([r["fell"] for r in sel])), 4),
                "tracking_error_mean": round(float(err.mean()), 5),
                "tracking_error_std": round(float(err.std()), 5),
                "torque_saturation_mean": round(float(sat.mean()), 5),
                "torque_saturation_std": round(float(sat.std()), 5),
            }
        )
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", type=Path, required=True, help="checkpoint，如 <run>/checkpoints/latest.pt")
    parser.add_argument("--presets", default="off,light,heavy", help="逗号分隔的档位名")
    parser.add_argument("--env", default=DEFAULT_ENV, help="被评估的环境名（默认 go1-walk-flat）")
    parser.add_argument("--episodes", type=int, default=16, help="每档回合数（并行环境数）")
    parser.add_argument("--success-tol", type=float, default=0.25, help="判定成功的平均跟踪误差阈值")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--tag", default=None, help="输出文件前缀，默认取 run 目录名")
    args = parser.parse_args()

    presets = [p.strip() for p in args.presets.split(",") if p.strip()]
    for p in presets:
        if p not in DR_PRESET_NAMES:
            raise SystemExit(f"unknown preset {p!r}; expected one of {DR_PRESET_NAMES}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or args.policy.parent.parent.name

    all_rows: list[dict] = []
    for preset in presets:
        rows = evaluate(preset, args.policy, args.episodes, args.success_tol, env_name=args.env)
        all_rows.extend(rows)
        print(f"[{preset}] {len(rows)} episodes done")

    detail_path = args.output_dir / f"{tag}.csv"
    with detail_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)

    summary = write_summary(args.output_dir / f"{tag}_summary.csv", all_rows)
    print(f"\n{'preset':<8}{'success':>10}{'fall':>8}{'track_err':>12}{'torque_sat':>12}")
    for s in summary:
        print(
            f"{s['preset']:<8}{s['success_rate']:>10.2%}{s['fall_rate']:>8.2%}"
            f"{s['tracking_error_mean']:>12.4f}{s['torque_saturation_mean']:>12.2%}"
        )
    print(f"\nwrote {detail_path}\nwrote {args.output_dir / f'{tag}_summary.csv'}")


if __name__ == "__main__":
    main()
