# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""P1 交付：单关节阶跃响应 / 力矩饱和 / 最小可动指令测量。

用法
----
    python -X utf8 scripts/motor_step_response.py --joint FL_calf
    python -X utf8 scripts/motor_step_response.py --joint FR_thigh --amplitude 0.3

输出
----
    artifacts/motor/<joint>_step.csv     每控制周期的采样
    artifacts/motor/<joint>_step.png     位置 / 力矩双面板曲线
    artifacts/motor/<joint>_summary.csv  上升时间 / 超调 / 稳态误差 / 饱和占比 / 最小可动指令

测量约定
--------
* 关闭域随机化与观测噪声，得到可复现的干净响应。
* 关闭 ``simulate_action_latency``：本脚本测的是执行器本体（PD + 限幅 + 摩擦）的响应，
  指令延迟由 ``ControlConfig.simulate_action_latency`` 单独建模，两者叠加会污染上升时间。
* 力矩按 MuJoCo position 执行器定义解析计算 ``tau = kp * (ctrl - q) - kv * qd``，
  再按 ``forcerange`` 限幅；``saturated`` 标记限幅是否生效。
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import motrix_envs  # noqa: F401  注册内置环境
from motrix_env_core import registry
from motrix_envs.locomotion.quadruped.walk_np import QuadrupedWalkTask

CTRL_DT = 0.02  # 控制周期，与任务书 ctrl_dt 一致
DEFAULT_ENV = "go1-walk-flat"
DEFAULT_OUTPUT_DIR = Path("artifacts") / "motor"


@dataclass(frozen=True)
class StepMetrics:
    joint: str
    amplitude_rad: float
    rise_time_s: float
    overshoot_pct: float
    steady_state_error_rad: float
    settling_time_s: float
    peak_torque_nm: float
    torque_limit_nm: float
    saturation_ratio: float
    min_movable_command_rad: float


def _make_env() -> QuadrupedWalkTask:
    cfg = registry.make_env_config(DEFAULT_ENV)
    # 干净测量：无随机化、无观测噪声、无额外指令延迟。
    cfg.randomization.enabled = False
    cfg.noise_config.level = 0.0
    cfg.control_config.simulate_action_latency = False
    return QuadrupedWalkTask(cfg, num_envs=1)


def _actuator_index(env: QuadrupedWalkTask, joint: str) -> int:
    names = [a.name for a in env.model.actuators]
    if joint not in names:
        raise SystemExit(f"unknown joint {joint!r}; available: {', '.join(names)}")
    return names.index(joint)


def _step_once(env: QuadrupedWalkTask, action: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """推进一个控制周期，返回 (关节位置, 关节速度, ctrl 目标)。"""
    env.step(action[None, :])
    q = env.get_dof_pos()[0].copy()
    qd = env.get_dof_vel()[0].copy()
    ctrl = np.asarray(env.sim_data["actuator_ctrls"][0], dtype=np.float32).copy()
    return q, qd, ctrl


def _run_step_response(
    env: QuadrupedWalkTask,
    idx: int,
    amplitude: float,
    settle_steps: int,
    duration_steps: int,
) -> tuple[np.ndarray, float]:
    """保持零动作 settle 后，对目标关节施加阶跃，返回时间序列与起始角。"""
    num_action = env.num_actuators
    action = np.zeros(num_action, dtype=np.float32)
    env.reset(np.array([0], dtype=np.int64))

    for _ in range(settle_steps):
        _step_once(env, action)

    q_start = env.get_dof_pos()[0, idx]
    scale = env.cfg.control_config.action_scale
    action[idx] = float(
        np.clip(amplitude / scale, env.action_space.low[idx], env.action_space.high[idx])
    )

    kp = np.asarray(env.model.others["actuator_kp"], dtype=np.float32)
    kd = np.asarray(env.model.others["actuator_kd"], dtype=np.float32)
    force_range = env.model.actuators[idx].force_range or (-np.inf, np.inf)

    rows = []
    for step in range(duration_steps):
        q, qd, ctrl = _step_once(env, action)
        tau_raw = float(kp[idx] * (ctrl[idx] - q[idx]) - kd[idx] * qd[idx])
        tau = float(np.clip(tau_raw, force_range[0], force_range[1]))
        rows.append(
            (
                (step + 1) * CTRL_DT,
                float(q[idx]),
                float(qd[idx]),
                float(ctrl[idx]),
                tau,
                float(abs(tau_raw - tau) > 1e-6),
            )
        )
    return np.asarray(rows, dtype=np.float64), float(q_start)


def _metrics(joint: str, trace: np.ndarray, q_start: float, amplitude: float, force_limit: float) -> StepMetrics:
    t = trace[:, 0]
    q = trace[:, 1]
    tau = trace[:, 4]
    saturated = trace[:, 5].astype(bool)

    target = q_start + amplitude
    delta = amplitude
    reach = (q - q_start) / delta
    t90_idx = np.nonzero(reach >= 0.9)[0]
    t10_idx = np.nonzero(reach >= 0.1)[0]
    rise = (
        float(t[t90_idx[0]] - t[t10_idx[0]])
        if len(t90_idx) and len(t10_idx) and t90_idx[0] > t10_idx[0]
        else float("nan")
    )
    overshoot = float((q.max() - target) / delta * 100.0) if delta else float("nan")
    steady = float(np.mean(q[-max(1, len(q) // 5) :]))
    sse = float(steady - target)

    band = 0.02 * abs(delta)
    outside = np.nonzero(np.abs(q - steady) > band)[0]
    # 若整段记录都还在 2% 带外（例如受重力负载产生稳态误差），调节时间无定义。
    settling = float(t[outside[-1] + 1]) if len(outside) and outside[-1] + 1 < len(t) else float("nan")

    return StepMetrics(
        joint=joint,
        amplitude_rad=amplitude,
        rise_time_s=rise,
        overshoot_pct=overshoot,
        steady_state_error_rad=sse,
        settling_time_s=settling,
        peak_torque_nm=float(np.max(np.abs(tau))),
        torque_limit_nm=force_limit,
        saturation_ratio=float(saturated.mean()),
        min_movable_command_rad=float("nan"),
    )


def _min_movable_command(env: QuadrupedWalkTask, idx: int, settle_steps: int, hold_steps: int) -> float:
    """扫描小幅指令，返回引起稳态位移的最小指令幅度（静摩擦死区）。"""
    for amplitude in (0.001, 0.002, 0.003, 0.005, 0.008, 0.012, 0.02, 0.03, 0.05):
        trace, q_start = _run_step_response(env, idx, amplitude, settle_steps, hold_steps)
        moved = abs(trace[-1, 1] - q_start)
        if moved >= 0.5 * amplitude:
            return float(amplitude)
    return float("nan")


def _write_csv(path: Path, trace: np.ndarray, joint: str) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["t_s", "joint", "position_rad", "velocity_rad_s", "ctrl_target_rad", "torque_nm", "saturated"])
        for t, q, qd, ctrl, tau, sat in trace:
            writer.writerow([f"{t:.4f}", joint, f"{q:.6f}", f"{qd:.6f}", f"{ctrl:.6f}", f"{tau:.6f}", int(sat)])


def _plot(path: Path, trace: np.ndarray, joint: str, target: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_q, ax_tau) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax_q.plot(trace[:, 0], trace[:, 1], label="q (measured)", color="#1f77b4")
    ax_q.plot(trace[:, 0], trace[:, 3], label="ctrl (target)", linestyle="--", color="#ff7f0e")
    ax_q.axhline(target, color="grey", linewidth=0.8, linestyle=":", label="step target")
    ax_q.set_ylabel("joint angle [rad]")
    ax_q.set_title(f"Go1 {joint} step response")
    ax_q.legend(loc="best", fontsize=8)
    ax_q.grid(alpha=0.3)

    ax_tau.plot(trace[:, 0], trace[:, 4], color="#d62728")
    ax_tau.set_ylabel("torque [Nm]")
    ax_tau.set_xlabel("time [s]")
    ax_tau.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--joint", default="FL_calf", help="actuator name, e.g. FL_calf")
    parser.add_argument("--amplitude", type=float, default=0.2, help="阶跃幅度 [rad]")
    parser.add_argument("--settle", type=float, default=0.4, help="阶跃前保持默认姿态的时长 [s]")
    parser.add_argument("--duration", type=float, default=0.8, help="阶跃后记录时长 [s]")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--skip-sweep", action="store_true", help="跳过最小可动指令扫描（较慢）")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = _make_env()
    idx = _actuator_index(env, args.joint)

    settle_steps = int(round(args.settle / CTRL_DT))
    duration_steps = int(round(args.duration / CTRL_DT))

    trace, q_start = _run_step_response(env, idx, args.amplitude, settle_steps, duration_steps)
    force_limit = env.model.actuators[idx].force_range or (-np.inf, np.inf)
    m = _metrics(args.joint, trace, q_start, args.amplitude, float(force_limit[1]))

    if not args.skip_sweep:
        deadzone = _min_movable_command(env, idx, settle_steps, max(duration_steps // 2, 20))
        m = StepMetrics(**{**m.__dict__, "min_movable_command_rad": deadzone})

    csv_path = args.output_dir / f"{args.joint}_step.csv"
    png_path = args.output_dir / f"{args.joint}_step.png"
    summary_path = args.output_dir / f"{args.joint}_summary.csv"

    _write_csv(csv_path, trace, args.joint)
    _plot(png_path, trace, args.joint, q_start + args.amplitude)
    with summary_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(m.__dict__))
        writer.writeheader()
        writer.writerow(m.__dict__)

    print(f"joint                     : {m.joint}")
    print(f"amplitude [rad]           : {m.amplitude_rad:.4f}")
    print(f"rise time 10-90% [s]      : {m.rise_time_s:.4f}")
    print(f"overshoot [%]             : {m.overshoot_pct:.2f}")
    print(f"steady-state error [rad]  : {m.steady_state_error_rad:+.5f}")
    print(f"settling time (2% band)[s]: {m.settling_time_s:.4f}")
    print(f"peak torque [Nm]          : {m.peak_torque_nm:.3f} / limit {m.torque_limit_nm:.3f}")
    print(f"saturated steps [%]       : {m.saturation_ratio * 100:.2f}")
    print(f"min movable command [rad] : {m.min_movable_command_rad:.4f}")
    print(f"\nwrote {csv_path}\nwrote {png_path}\nwrote {summary_path}")


if __name__ == "__main__":
    main()
