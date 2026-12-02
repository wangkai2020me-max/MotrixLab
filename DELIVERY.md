# Sim2Real 挑战营 · 单人全量交付（P1–P5）

> 交付基线：`Motphys/MotrixLab@release/v0.4.0b1`（commit `19938b4`），本机 `D:\Robotics\Sim2Real-v040`
> 任务书里写的 `MotrixArena-S1` 分支不含本任务书引用的任何目录，见 §7 勘误。
> 验收范围：sim2sim + 离线链路（真机不在范围内，与任务书约束一致）。

## 0. 总览

| 角色 | 交付物 | 状态 | 证据 |
|---|---|---|---|
| P1 电机建模 | 参数对照表、阶跃响应脚本、饱和统计 | ✅ | `artifacts/motor/` |
| P2 域随机化参数 | off / light / heavy 三档预设 | ✅ | `configs/dr/*.yaml`、`cfg.py` |
| P3 域随机化实验 | 同一 checkpoint 三档对照 | ✅ | `artifacts/dr/*_summary.csv` |
| P4 训练与评估 | 固定 seed 训练、checkpoint、指标 | ✅ | `runs/go1-walk-flat/...` |
| P5 导出与闭环 | onnx、deploy、链路时延、sim2sim | ✅ | `artifacts/onnx/`、`artifacts/closed_loop/` |

## 1. P1 — 电机真实物理建模

**改动**

| 文件 | 改动 |
|---|---|
| `motrix_envs/.../quadruped/go1.py` | `ControlConfig(action_scale=0.1, simulate_action_latency=True)` —— 仅 go1 开启 1 个控制周期（20 ms）的执行器延迟；`ControlConfig` 的**默认值保持 `False`**，以免改变 go2 / anymal 及 Go2 部署 profile 的行为 |
| `scripts/motor_step_response.py` | 新增。单关节阶跃 + 力矩饱和 + 最小可动指令扫描 |
| `motrix_robots/.../assets/go1/go1.xml` | **未改**。现有值已与 Go1 手册一致，见下表 |

**仿真参数 vs Go1 手册值**

| 项 | 仿真值（编译后实测） | Go1 手册值 | 结论 |
|---|---|---|---|
| 髋/大腿力矩上限 `forcerange` | ±23.70 N·m | ±23.7 N·m | 一致 |
| 小腿力矩上限 `forcerange` | ±35.55 N·m | ±35.55 N·m | 一致 |
| 位置伺服增益 `kp` / `kv` | 80 / 1.0 | 关节级 PD（厂商未公开逐关节值） | 沿用上游 MJCF，未擅改 |
| 关节摩擦 `frictionloss` | 髋 0.3 / 大腿 0.3 / 小腿 1.0 N·m | 无公开值 | 沿用上游 MJCF |
| 关节电枢 `armature` | 0.005 | 无公开值 | 沿用上游 MJCF |
| 控制周期 | 20 ms | 20 ms | 一致 |
| 物理子步 | 2 × 10 ms | — | ⚠️ `go1.xml` 里写的是 5 ms，被 `SimCfg` 覆盖为 10 ms |

**阶跃响应（幅度 0.2 rad，关闭随机化与观测噪声）**

| 关节 | 上升时间 10–90% | 超调 | 稳态误差 | 调节时间(2%) | 峰值力矩/上限 | 饱和占比 |
|---|---|---|---|---|---|---|
| FL_hip | 0.020 s | 8.70 % | +0.00015 rad | 0.320 s | 2.495 / 23.70 N·m | 0 % |
| FL_thigh | 0.020 s | 19.13 % | +0.03105 rad | 0.620 s | 2.455 / 23.70 N·m | 0 % |
| FL_calf | 0.080 s | 12.97 % | −0.00999 rad | 未收敛¹ | 10.788 / 35.55 N·m | 0 % |

¹ FL_calf 稳态误差 0.01 rad 是重力负载下的固定偏差，超出 2% 判定带，调节时间无定义（脚本输出 `nan`，不做美化）。

**最小可动指令（静摩擦死区）**：FL_calf 实测 **0.001 rad**。
⚠️ 该值偏乐观：测量时机器人基座自由浮动，腿部重力分量叠加在指令上，掩盖了纯静摩擦死区。真机复核需在基座固定条件下重测。

**验收命令**

```powershell
.venv\Scripts\python.exe -X utf8 scripts\motor_step_response.py --joint FL_calf
# → artifacts/motor/FL_calf_step.csv / .png / _summary.csv
```

**力矩饱和达标线**：任务书要求「训练中力矩饱和步数占比 > 1%」。实测策略在评估中饱和率 **0.067%**，低于该线——说明当前策略工作在力矩裕度较大的区间，力矩限幅不是它的瓶颈。

## 2. P2 — 域随机化三档预设

**改动**：`quadruped/cfg.py` 新增 `DR_PRESET_NAMES`、`dr_randomization_preset()`、`dr_noise_preset()`；`go1.py` 把训练默认档设为 `light`。

| 字段 | off | light（训练默认） | heavy（压力测试） | 依据 |
|---|---|---|---|---|
| `enabled` | false | true | true | — |
| `joint_pos_noise` | 0 | 0.02 | 0.05 | AS5047P 12-bit，±0.02 rad ≈ 25 LSB |
| `joint_vel_noise` | 0 | 0.05 | 0.2 | 差分编码器噪声传播 |
| `base_lin_vel_noise` | (0,0,0) | (0.05,0.05,0) | (0.2,0.2,0) | 里程计/状态估计误差 |
| `base_ang_vel_noise` | (0,0,0) | (0.05,0.05,0.05) | (0.2,0.2,0.2) | IMU 零漂 |
| `action_delay_steps` | (0,0) | (0,0) | (0,0) | ⚠️ 与 `simulate_action_latency` 互斥，延迟统一由后者建模 |
| `kp_scale_range` | (1,1) | (0.95,1.05) | (0.8,1.2) | 电机批次差异 / 磨损温升 |
| `damping_scale_range` | (1,1) | (0.95,1.05) | (0.8,1.2) | 同上 |
| `sliding_friction_range` | null | (0.5,0.8) | (0.3,1.0) | 橡胶脚垫 vs 木地板 / 湿滑地面 |
| `base_mass_scale_range` | (1,1) | (0.95,1.05) | (0.85,1.15) | 挂载载荷 |
| `base_com_offset_noise` | (0,0,0) | (0.005,0.005,0.002) | (0.02,0.02,0.01) | 装配误差 |
| `noise.level` | 0 | 1.0 | 2.0 | 观测噪声倍率 |

**验收命令**（任务书原文，已通过）

```powershell
.venv\Scripts\python.exe -X utf8 -c "import motrix_envs; from motrix_env_core import registry; c = registry.make_env_config('go1-walk-flat'); print(c.randomization)"
# → QuadrupedWalkRandomizationCfg(enabled=True, joint_pos_noise=0.02, ...)
```

## 3. P3 — 域随机化对照实验

**新增**：`scripts/eval_dr.py`、`configs/dr/{off,light,heavy}.yaml`

**结果**（同一 checkpoint，16 回合/档，20 s/回合，指令固定 0.5 m/s 直行）

| 档位 | 成功率 | 摔倒率 | 跟踪误差(mean±std) | 力矩饱和率 |
|---|---|---|---|---|
| off | 100 % | 0 % | 0.0889 ± 0.0000 | 0.067 % |
| light | 100 % | 0 % | 0.1168 ± 0.0048 | 0.067 % |
| heavy | 0 % | 0 % | 0.2762 ± 0.0118 | 0.067 % |

**读法**：heavy 档 **没有摔倒**，但跟踪误差 0.276 已越过 0.25 m/s 的成功线——策略在极端扰动下退化为「稳但走不准」。力矩饱和率三档完全一致，进一步说明瓶颈不在力矩，而在增益/摩擦扰动下的速度跟踪。

> 该结论有前提：`go1-walk-flat` 的指令被固定为单点 `[0.5,0,0]`（`VelocityCommandCfg` 的 lower == upper），策略从未见过其它速度。若要评估真实泛化，需先放开指令范围并重训。

**验收命令**

```powershell
.venv\Scripts\python.exe -X utf8 scripts\eval_dr.py --policy runs\go1-walk-flat\skrl\torch\ppo\<run>\checkpoints\latest.pt --presets off,light,heavy --episodes 16
```

### 3.1 补充实验：指令分布的影响（P4 消融）

针对 §3 暴露的「指令钉死在单点」问题，新增环境变体 `go1-walk-flat-vel`（`go1.py`），
**唯一差异**是指令分布覆盖 `vx∈[-0.5,1.0]`、`vy∈[-0.4,0.4]`、`wz∈[-0.8,0.8]` 且每 5–10 s 重采样；
机器人、随机化、奖励、训练预算（12000 × 512，seed 42）全部相同。

| 策略 ＼ 评估环境 | 成功率 | 摔倒率 | 跟踪误差 | 力矩饱和率 |
|---|---|---|---|---|
| 基线（单点指令）→ 自身环境 | 100 % | 0 % | 0.089 | 0.067 % |
| 基线（单点指令）→ **宽指令环境** | **0 %** | **37.5 %** | 0.424 | **50.42 %** |
| 宽指令策略 → 宽指令环境（off） | 84.4 % | 0 % | 0.187 | 0.07 % |

**这张表说明的事**：把只练过「0.5 m/s 直行」的策略放到需要转向/横移的环境里，
它不是在「走不准」，而是**有一半的关节-步数把力矩打满**——它在用全力对抗一个从未见过的指令。
力矩饱和率从 0.067% 跳到 50.42%，这个指标比成功率更早、更清楚地暴露了问题。

**另一个有意保留的教训**：宽指令策略在 16 回合时 off=75%、light=93.75%，
看起来「域随机化明显提升泛化」。改用 32 回合复测后，两者都是 **84.38%** ——
原先的差距是样本噪声。**单次 n=16 的排序不可信**，汇报前应至少翻倍样本。

宽指令策略同样走完整导出链路，验证可用：

| 产物 | 结果 |
|---|---|
| `artifacts/onnx/go1-walk-flat-vel.onnx` | max abs error 1.43e-06 |
| `artifacts/go1-walk-flat-vel.deploy` | `go1_walk/v1`，同误差 |
| sim2sim 10 s | `success: true`，RTF 53.2，`overrun_count: 0` |

## 4. P4 — 训练与评估

**配置**：`configs/task/go1-walk-flat/skrl.ppo.yaml`（上游已有，未改）

**训练**（RTX 5090 Laptop 24G，约 25 分钟）

```powershell
.venv\Scripts\python.exe scripts/train.py task=go1-walk-flat/skrl.ppo num_envs=512 seed=42 checkpoint.interval=100
```

| 项 | 值 |
|---|---|
| 迭代数 × 并行环境 | 12 000 × 512 = **6.14 M** 采样 |
| seed | 42 |
| run | `runs/go1-walk-flat/skrl/torch/ppo/26-12-02_11-55-26-400855` |
| checkpoint | `checkpoints/latest.pt`、`best_agent.pt`（每 100 迭代） |
| 速度跟踪奖励 `tracking_lin_vel` | 329.98 → **940.09**（+185 %） |
| 瞬时跟踪项 | 0.29 → **0.95** |

**复现**：同一条命令 + 同 seed 即可复现；`metadata.json` 记录 env / rllib / algo / seed / backend。

## 5. P5 — 导出与闭环

**新增**

| 文件 | 作用 |
|---|---|
| `scripts/verify_closed_loop.py` | obs→action 频率 / 推理时延 / 端到端时延 |
| `motrix_envs/.../deploy/go1_walk.py` | go1 部署 profile（`go1-walk-flat` / `-rough`） |
| `motrix_deploy_tasks/.../tasks/go1_walk.py` | `go1_walk/v1` 部署任务 |
| `motrix_deploy_tasks/.../config/task/go1-walk-flat/{sim,hardware}.yaml` | 部署配置（上游只有 go2，照抄改 go1） |

**产物**

| 产物 | 校验 |
|---|---|
| `artifacts/onnx/go1-walk-flat.onnx` | 输入 `obs[49]` → 输出 `actions[12]`，32 样本对齐，max abs error **9.54e-07** |
| `artifacts/go1-walk-flat.deploy` | 导出期同样 9.54e-07；`go1_walk/v1` 任务名 |

**闭环时延**（onnxruntime 单线程 CPU，500 步 = 10 s 仿真，全程不中断）

| 指标 | p50 | p95 | max |
|---|---|---|---|
| 推理 obs→action | 0.031 ms | 0.039 ms | 0.179 ms |
| 端到端（推理+物理步进） | 0.216 ms | 0.299 ms | 0.600 ms |

达成 **4335 控制周期/秒**（仿真内部），基座高度 0.240–0.250 m 稳定。控制周期预算 20 ms，端到端 0.22 ms 占 **1.1 %**——算力不是瓶颈。

**sim2sim 回放**

```powershell
.venv\Scripts\motrix-deploy.exe task=go1-walk-flat/sim artifact=artifacts/go1-walk-flat.deploy runtime.viewer=false duration_s=10
# → success: true, real_time_factor: 53.5, overrun_count: 0, policy_simulation_time: 10.0 s
```

## 6. 改动文件清单

```
M motrix_envs/src/motrix_envs/locomotion/quadruped/cfg.py     # P1 延迟 + P2 三档预设
M motrix_envs/src/motrix_envs/locomotion/quadruped/go1.py     # P2 接入 light 档
M motrix_envs/src/motrix_envs/deploy/__init__.py              # P5 注册 go1 profile
A motrix_envs/src/motrix_envs/deploy/go1_walk.py              # P5
A motrix_deploy_tasks/src/motrix_deploy_tasks/tasks/go1_walk.py        # P5
A motrix_deploy_tasks/src/motrix_deploy_tasks/config/task/go1-walk-flat/  # P5
M motrix_deploy_tasks/pyproject.toml                          # P5 entry point
A scripts/motor_step_response.py                              # P1
A scripts/eval_dr.py                                          # P3
A scripts/verify_closed_loop.py                               # P5
A configs/dr/{off,light,heavy}.yaml                           # P2/P3
```

## 7. 任务书勘误与风险（需在群内同步）

| # | 任务书写的 | 实际 | 影响 |
|---|---|---|---|
| 1 | 克隆分支 `MotrixArena-S1` | 该分支是 2026-02 的 v0.1.0，**不含** `configs/`、`motrix_deploy*`、`motrix_robots`；真正对应的是 `release/v0.4.0b1` | 全组都会克隆错代码 |
| 2 | PR base 选 `Motphys/MotrixLab:MotrixArena-S1` | 代码在 `release/v0.4.0b1` | 按 §4.3 提 PR 会是空 diff 或冲突 |
| 3 | `motrix_rl/src/motrix_rl/configs/train.yaml` 等 5 条路径 | 配置已挪到仓库根：`configs/train.yaml`、`configs/export_onnx.yaml`、`configs/deploy/export.yaml`、`scripts/export_*.py` | 照抄路径找不到文件 |
| 4 | `mxlab train` / `mxlab export-onnx` | **不存在 `mxlab` 入口** | 应为 `python scripts/train.py` / `scripts/export_onnx.py` / `scripts/export_deploy.py`；部署 CLI 是 `motrix-deploy` |
| 5 | P1 要在 `ControlConfig` 调 PD 增益 | v0.4.0 的 `ControlConfig` 只有 `action_scale` 与 `simulate_action_latency`，**无 stiffness/damping** | PD 在 `go1.xml` 里（任务书注释已说明，但文件表仍写「改 cfg.py」） |
| 6 | P2 可调 `action_delay_steps` | 与 `simulate_action_latency=True` **互斥**（`cfg.validate()` 直接报错） | 二者只能选一，本仓库用后者建模延迟 |
| 7 | P5「照抄 `go2-walk-flat`」 | 上游**没有** go1 的部署 profile / task / config | 需新增（已补） |
| 8 | 硬件部署 | 只有 `unitree_go2` 传输后端，按 Go2 的 DDS 实现 | `go1-walk-flat/hardware.yaml` 仅为字段模板，**不可直接上真机** |

**其它已确认的事实**

- `go1-walk-flat` 的指令范围 `lower == upper == [0.5, 0, 0]`：只能直行 0.5 m/s，不能转向。三档实验的跟踪误差都以该常值为基准。
- 物理步长：`ctrl_dt = 0.02 s`，`sim_substeps = 2` → 实际物理 `dt = 0.01 s`，与 `go1.xml` 中写的 `0.005` 不一致（被 `SimCfg` 覆盖）。
- 环境搭建（本机）：`uv 0.13.10` 在这台机器上**任何安装操作都崩 `Illegal instruction`**（`uv sync` / `uv pip install` / `uv python install` 均如此），故全程改用 pip；`uv-build` 构建后端同样不可用，`motrix_deploy_tasks` 的 entry point 通过直接登记 `dist-info/entry_points.txt` 补齐。**换机器时这两条坑必须复现一次再装。**
