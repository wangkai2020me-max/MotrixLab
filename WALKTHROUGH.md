# 从零读懂这条链路：Go1 行走策略是怎么训练出来、又怎么跑起来的

> 这份文档是给「想自己动手改」的人看的。每个小节都对应一段真实代码和一个能复现的命令。
> 所有路径相对仓库根 `D:\Robotics\Sim2Real-v040`。

---

## 1. 一条策略的生命周期

```
环境（仿真）  →  PPO 训练  →  checkpoint(.pt)  →  ONNX(.onnx)  →  部署包(.deploy)  →  运行时
   ↓                              ↓                                                        ↓
 输出观测                     参数权重                                                 观测进/动作出
```

理解这条链路的关键是：**训练时策略看到的世界，和部署时它看到的世界，必须逐位一致**。
ONNX 导出那步的 `max_abs_error = 9.5e-07` 就是在验证这件事——同一个观测喂给 PyTorch 和 ONNX，
输出必须一样。任何一处不一致（归一化漏了、动作缩放错了），部署后就是另一个策略。

---

## 2. 环境：策略看到什么、能做什么

代码：`motrix_envs/src/motrix_envs/locomotion/quadruped/walk_np.py`

### 2.1 观测 = 49 维

`compute_observation()`（约 L346）按顺序拼接：

| 段 | 维度 | 含义 | 为什么需要 |
|---|---|---|---|
| `gyro` | 3 | 机身角速度（体坐标系） | 知道自己在不在转 |
| `-gravity` | 3 | 投影重力（体坐标系） | 相当于「倾角计」，判断身体是否歪了 |
| `dof_pos - default` | 12 | 关节角相对默认姿态的偏差 | 当前姿态 |
| `dof_vel` | 12 | 关节角速度 | 判断运动趋势 |
| `last_actions` | 12 | 上一步动作 | 让策略知道自己的历史，抑制抖动 |
| `command` | 3 | 目标速度 `[vx, vy, wz]` | 要跟的目标 |
| `feet_phase` | 4 | 步态相位（0~1 循环） | 给策略一个节拍参考 |

共 3+3+12+12+12+3+4 = **49**。价值网络额外看到 `local_linvel`（3 维真实速度），
共 52 —— 这就是所谓的 **asymmetric actor-critic**：评论家能看到策略看不到的真值，
训练时给更准的梯度，部署时策略不需要这个传感器。

### 2.2 动作 = 12 维，映射成关节目标角

`apply_action()`（L331）：

```python
targets = exec_actions * action_scale + default_angles   # action_scale = 0.1
ctrl[:] = targets
```

所以策略输出的不是力矩也不是绝对角度，而是**相对默认姿态的偏移量**，
乘 0.1 rad 后作为位置伺服的目标。这就解释了为什么 `action_scale` 是个关键旋钮：
它决定了同样的动作数值能推动关节多远。

### 2.3 时序

- 控制周期 `ctrl_dt = 0.02 s`（50 Hz）
- 每个控制周期推进 `sim_substeps = 2` 个物理子步 → 物理 `dt = 0.01 s`
- 回合长度 `max_episode_seconds = 20 s` → 每回合 1000 个控制步

> 注意：`go1.xml` 里写的是 `timestep="0.005"`，但被 `SimCfg` 覆盖成 0.01。
> 读 MJCF 时别被文件里的数字骗了，以运行时为准。

---

## 3. P1：电机建模——为什么延迟这么重要

文件：`scripts/motor_step_response.py`

```
python -X utf8 scripts/motor_step_response.py --joint FL_calf
```

它做的事：把机器人摆成默认站姿 → 只给 FL_calf 一个 0.2 rad 的阶跃指令 → 记录每个控制周期
的关节角、角速度、指令目标，并解析算出力矩：

```python
tau = kp * (ctrl - q) - kd * qd     # MuJoCo position 执行器的定义
tau = clip(tau, forcerange)          # 超出就饱和
```

**为什么要在训练里开 `simulate_action_latency`？**
真机上，策略算完动作到电机真正响应，中间有通信 + 电流环的延迟，至少一个控制周期。
如果训练时假设「指令立刻生效」，策略会学出一种依赖零延迟的步态——上真机就抖。
所以 `go1.py` 里单独给 go1 开了这一位：

```python
control_config: ControlConfig = ControlConfig(action_scale=0.1, simulate_action_latency=True)
```

⚠️ 这里有个坑：`simulate_action_latency` 和随机化里的 `action_delay_steps` **互斥**，
同时开会直接抛 `ValueError`。二者选一个，本仓库选前者（确定性的 1 周期延迟）。

---

## 4. P2：域随机化——为什么三档而不是一档

文件：`motrix_envs/.../quadruped/cfg.py` 的 `dr_randomization_preset()`

域随机化（DR）的思路：**与其追求一个精确的仿真模型，不如让策略见过足够多的「不精确」**。
每次回合重置时，从给定范围里采样一组参数写进仿真：

```python
if self._randomize_kp:
    kp_scale = rng.uniform(*cfg.randomization.kp_scale_range, size=(num_reset, num_action))
    program.buffer("kp")[env_ids] = model.others["actuator_kp"][None, :] * kp_scale
```

（见 `walk_np.py` 的 `_randomize_writes` 段，约 L540）

三档的意义：

- **off** —— 干净仿真，告诉你「上限在哪」
- **light** —— 训练默认档，覆盖真机能观测到的噪声与 5% 级偏差
- **heavy** —— 压力测试，覆盖磨损、湿滑、挂载的最坏情况

**关键理解：DR 不是越强越好。** heavy 档训练会让策略过度保守；
off 档训练会让策略过拟合仿真。真正要看的是三个档位下的性能曲线是否「平」——
平，说明策略对这个扰动不敏感。

---

## 5. P4：训练——命令是从哪来的

文件：`configs/task/go1-walk-flat/skrl.ppo.yaml`

```yaml
num_envs: 1024
seed: 1
algo:
  trainer:
    timesteps: 12000     # 注意：这里是「迭代轮数」，不是采样数
```

一次迭代 = 512/1024 个环境各走一步。所以 12000 × 512 = **614.4 万**个样本。
`observation_preprocessor` 里的 `current_count = 6144001` 正好印证了这个换算。

**这里藏着一个重要事实**：`go1-walk-flat` 的指令范围是 `lower == upper == [0.5, 0, 0]`，
意思是策略**从来只练过 0.5 m/s 直行**，没练过转向、横移、后退。

为此我加了 `go1-walk-flat-vel` 变体（`go1.py` 里），唯一差异是指令分布：
`vx∈[-0.5, 1.0]`、`vy∈[-0.4, 0.4]`、`wz∈[-0.8, 0.8]`，并且每 5~10 秒重采样一次。

```python
commands: Commands(velocity=VelocityCommandCfg(
    lower=np.array([-0.5, -0.4, -0.8]), upper=np.array([1.0, 0.4, 0.8]),
    standing_probability=0.1, resampling_seconds_range=(5.0, 10.0),
))
```

两个环境共用同一套机器人、随机化、奖励，**同预算**训练，所以两者的差异只能归因于指令分布。
这就是控制变量的做法：一次只改一个东西。

**实测结果**（详见 `DELIVERY.md` §3.1）：

| 策略 ＼ 环境 | 成功率 | 摔倒率 | 力矩饱和率 |
|---|---|---|---|
| 基线 → 自身环境 | 100 % | 0 % | 0.067 % |
| 基线 → 宽指令环境 | **0 %** | 37.5 % | **50.42 %** |
| 宽指令策略 → 宽指令环境 | 84.4 % | 0 % | 0.07 % |

看第二行：策略不是「慢慢走偏」，而是把**一半的力矩打满**在对抗没见过的指令。
所以判断一个策略泛化得好不好，别只看成功率——**力矩饱和率往往更早暴露问题**。

---

## 6. P3：对照实验——怎么判断「有没有变好」

文件：`scripts/eval_dr.py`

```python
python -X utf8 scripts/eval_dr.py --policy <run>/checkpoints/latest.pt --presets off,light,heavy --episodes 16
```

它干的事：重建 actor 网络（直接从 checkpoint 的 `policy.*` 权重读形状）→
加载观测归一化统计量 → 在三种扰动下各跑 16 回合 → 统计四个指标。

**为什么要自己重建网络？** 因为 `play` 那条路径只负责「看着它跑」，不返回指标。
要量化就得自己接管循环：

```python
actions = policy(normalizer(obs))     # 确定性动作 = 均值
state = env.step(actions)
```

四个指标各自的含义：

| 指标 | 定义 | 读法 |
|---|---|---|
| 成功率 | 没摔 且 平均跟踪误差 < 0.25 | 综合结论 |
| 摔倒率 | 回合中途 terminated | 稳定性 |
| 跟踪误差 | `‖[vx_cmd-vx, vy_cmd-vy, wz_cmd-wz]‖` 的时间均值 | 走得多准 |
| 力矩饱和率 | `τ` 触到 `forcerange` 的关节-步数占比 | 电机够不够用 |

**这次跑出来的结果很有意思**：heavy 档 0% 摔倒、但 0% 成功——它不是被摔死的，
是被「走不准」淘汰的。而且三档力矩饱和率完全相同（0.067%），说明瓶颈根本不在力矩。
这种「指标组合才能说明问题」的情况，就是为什么不能只看一个成功率。

---

## 7. P5：导出——artifact 里到底装了什么

```
python scripts/export_onnx.py run_dir=<run> output=artifacts/onnx/go1-walk-flat.onnx
python scripts/export_deploy.py env=go1-walk-flat output=artifacts/go1-walk-flat.deploy
```

`.deploy` 不是一个文件，是一个目录，核心是 `manifest.json`：

- **robot**：12 个关节的名字、默认角、位置限位、kp/kd —— 运行时不需要知道 Go1 是什么，只看这份
- **task**：动作缩放、指令上下限、步态相位、步频、站立阈值、摔倒判据
- **control**：控制周期、超时

**这就是为什么部署端能完全不依赖 PyTorch 和训练代码**——所有语义都在包里。

部署配置在 `motrix_deploy_tasks/.../config/task/go1-walk-flat/sim.yaml`，
其中 `robot_id: go1` 决定加载哪个机器人模型，`robot_translation` 是出生高度偏移：

```yaml
robot_translation: [0.0, 0.0, -0.1]   # go1.xml 根高 0.4，训练出生高度 0.3
command:
  velocity: [0.5, 0.0, 0.0]           # 必须落在 artifact 允许的范围内
```

⚠️ 我第一次写 `[0, 0, 0]` 就被拒了：`command.velocity: expected inside [[0.5,0,0],[0.5,0,0]]`。
因为 artifact 里的指令范围就是那个单点。**部署指令必须服从训练分布**，这不是配置错误，是设计。

跑起来：

```
motrix-deploy task=go1-walk-flat/sim artifact=artifacts/go1-walk-flat.deploy runtime.viewer=false duration_s=10
```

输出里的 `overrun_count: 0` 是关键——说明每个控制周期都在 20 ms 预算内完成，没有掉帧。

---

## 8. 闭环时延：算力到底够不够

文件：`scripts/verify_closed_loop.py`

```
python -X utf8 scripts/verify_closed_loop.py --onnx artifacts/onnx/go1-walk-flat.onnx --seconds 10
```

它把「观测 → 推理 → 动作 → 物理步进」整条链路的墙钟时间逐周期记下来，取分位数。
实测：推理 p50 **0.031 ms**，端到端 p50 **0.216 ms**，而控制周期预算是 **20 ms**——
占用 1.1%。结论：在这台机器上，算力远远不是瓶颈，限制性能的是策略本身和物理建模。

**为什么要用 p95 而不是只看平均值？** 实时控制里，偶发的一次超时就是一次掉帧，
平均值会被大量正常周期稀释。现场看的是尾部。

---

## 9. 自己动手可以改什么

按「改动成本 vs 能学到什么」排序：

| 想验证的事 | 改哪里 | 怎么判断有效 |
|---|---|---|
| 动作幅度够不够 | `control_config.action_scale`（现 0.1） | 阶跃响应脚本看超调与饱和 |
| 力矩限幅是否是瓶颈 | `go1.xml` 的 `forcerange` | 三档饱和率是否变化 |
| 延迟更严重会怎样 | `simulate_action_latency` + 加长仿真子步 | 摔倒率是否上升 |
| 随机化档位是否合适 | `dr_randomization_preset()` 的取值 | off→heavy 的性能曲线斜率 |
| 训练分布的影响 | `go1-walk-flat-vel` 的指令范围 | 与基线的三档对比 |
| 训练够不够 | `configs/task/*/skrl.ppo.yaml` 的 `timesteps` | `tracking_lin_vel` 奖励是否还在涨 |

---

## 10. 踩过的坑（省你几个小时）

1. **`uv` 在本机装不了任何包** —— `uv sync` / `uv pip install` / `uv python install` 全部崩在
   `Illegal instruction`（退出码 132）。只有 `uv venv`、`uv export` 这类不落盘的命令正常。
   全程改用 pip 装完。
2. **GitHub 直连被墙** —— 依赖里的 `unitree-sdk2py` 要 `git clone`。解法是全局 URL 重写：
   `git config --global url."https://ghfast.top/https://github.com/".insteadOf "https://github.com/"`
3. **系统代理是半死的** —— `127.0.0.1:3213` 端口活着但 HTTPS 握手超时，
   pip 子进程会被它拖死。装包时加 `NO_PROXY="*" no_proxy="*"` 绕过，不要动系统代理设置。
4. **`uv-build` 构建后端同样不可用** —— 新增 entry point 后重新安装 `motrix_deploy_tasks` 会失败。
   临时解法是直接追加到 `.venv/Lib/site-packages/motrix_deploy_tasks-*.dist-info/entry_points.txt`。
5. **`import motrix_env_core` 不够** —— 必须先 `import motrix_envs`，环境才会注册。
   否则 `registry.make_env_config('go1-walk-flat')` 报 "not registered"。
