# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""P5 交付：obs → action 闭环链路测量（频率 / 推理时延 / 端到端时延）。

用法
----
    python -X utf8 scripts/verify_closed_loop.py --onnx artifacts/onnx/go1-walk-flat.onnx --seconds 10

输出
----
    artifacts/closed_loop/closed_loop.csv   每控制周期的采样
    artifacts/closed_loop/summary.csv       分位数与达成频率汇总
    控制台摘要：推理时延 p50/p95/p99/max、端到端耗时、达成控制频率、是否 10 s 不中断

测量说明
--------
* **推理时延**：``onnxruntime`` 单次 obs(49) → action(12) 的墙钟时间。
* **端到端时延**：一次推理 + 一次物理步进（``env.step``，含 10 个 0.002 s 子步）。
* **达成频率**：实测每物理秒能推进多少个控制周期。
  仿真步进比实时快，因此该值通常远高于 50 Hz；真机侧的上限是控制周期 20 ms。
* 全程不做渲染，排除渲染开销对时延的污染。
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

import motrix_envs  # noqa: F401  注册内置环境
from motrix_env_core import registry
from motrix_envs.locomotion.quadruped.walk_np import QuadrupedWalkTask

CTRL_DT = 0.02
DEFAULT_ENV = "go1-walk-flat"
DEFAULT_ONNX = Path("artifacts") / "onnx" / "go1-walk-flat.onnx"
DEFAULT_OUTPUT_DIR = Path("artifacts") / "closed_loop"


def build_env() -> QuadrupedWalkTask:
    cfg = registry.make_env_config(DEFAULT_ENV)
    cfg.randomization.enabled = False
    cfg.noise_config.level = 0.0
    return QuadrupedWalkTask(cfg, num_envs=1)


def summarize(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(np.max(values)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--seconds", type=float, default=10.0, help="闭环运行时长（物理时间）")
    parser.add_argument("--threads", type=int, default=1, help="onnxruntime 线程数（真机按单线程评估）")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    if not args.onnx.exists():
        raise SystemExit(f"ONNX not found: {args.onnx} (先跑 scripts/export_onnx.py)")

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = args.threads
    sess = ort.InferenceSession(str(args.onnx), sess_options=so, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    input_shape = sess.get_inputs()[0].shape
    output_shape = sess.get_outputs()[0].shape
    print(f"onnx input  {input_name}: {input_shape}")
    print(f"onnx output : {output_shape}")

    env = build_env()
    state = env.init_state()
    steps = int(round(args.seconds / CTRL_DT))

    infer_ms: list[float] = []
    step_ms: list[float] = []
    base_heights: list[float] = []
    abort_reason = None

    wall_start = time.perf_counter()
    for step in range(steps):
        obs = np.asarray(state.obs.policy, dtype=np.float32)

        t0 = time.perf_counter()
        actions = sess.run(None, {input_name: obs})[0]
        t1 = time.perf_counter()

        state = env.step(actions)
        t2 = time.perf_counter()

        infer_ms.append((t1 - t0) * 1e3)
        step_ms.append((t2 - t1) * 1e3)
        base_heights.append(float(env.sim_data["base_pos"][0, 2]))

        if bool(np.asarray(state.terminated)[0]):
            abort_reason = f"环境在 t={step * CTRL_DT:.2f}s 判定终止（摔倒）"
            break

    wall_elapsed = time.perf_counter() - wall_start
    simulated = (step + 1) * CTRL_DT

    infer = np.asarray(infer_ms)
    stepp = np.asarray(step_ms)
    total = infer + stepp
    heights = np.asarray(base_heights)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail = args.output_dir / "closed_loop.csv"
    with detail.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["step", "t_s", "infer_ms", "env_step_ms", "base_height_m"])
        for i, (a, b, h) in enumerate(zip(infer, stepp, heights)):
            writer.writerow([i, f"{(i + 1) * CTRL_DT:.3f}", f"{a:.3f}", f"{b:.3f}", f"{h:.4f}"])

    summary_rows = [
        {"metric": f"infer_ms_{k}", "value": round(v, 4)} for k, v in summarize(infer).items()
    ] + [
        {"metric": f"env_step_ms_{k}", "value": round(v, 4)} for k, v in summarize(stepp).items()
    ] + [
        {"metric": f"e2e_ms_{k}", "value": round(v, 4)} for k, v in summarize(total).items()
    ] + [
        {"metric": "control_steps", "value": int(step + 1)},
        {"metric": "simulated_s", "value": round(simulated, 3)},
        {"metric": "wall_s", "value": round(wall_elapsed, 3)},
        {"metric": "achieved_ctrl_hz", "value": round((step + 1) / wall_elapsed, 2)},
        {"metric": "base_height_min_m", "value": round(float(heights.min()), 4)},
        {"metric": "base_height_mean_m", "value": round(float(heights.mean()), 4)},
        {"metric": "completed_without_interrupt", "value": int(abort_reason is None)},
    ]
    summary_path = args.output_dir / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["metric", "value"])
        writer.writeheader()
        writer.writerows(summary_rows)

    s_infer, s_e2e = summarize(infer), summarize(total)
    print(f"\n控制周期            : {CTRL_DT * 1e3:.0f} ms")
    print(f"推进步数            : {step + 1} 步 = {simulated:.2f} s 仿真时间")
    print(f"墙钟耗时            : {wall_elapsed:.2f} s → 达成 {summary_rows[-4]['value']} 控制周期/秒")
    print(f"推理时延 p50/p95/max: {s_infer['p50']:.3f} / {s_infer['p95']:.3f} / {s_infer['max']:.3f} ms")
    print(f"端到端 p50/p95/max  : {s_e2e['p50']:.3f} / {s_e2e['p95']:.3f} / {s_e2e['max']:.3f} ms")
    print(f"基座高度 min/mean   : {heights.min():.3f} / {heights.mean():.3f} m")
    print(f"10 s 不中断          : {'是' if abort_reason is None else '否 — ' + abort_reason}")
    print(f"\nwrote {detail}\nwrote {summary_path}")


if __name__ == "__main__":
    main()
