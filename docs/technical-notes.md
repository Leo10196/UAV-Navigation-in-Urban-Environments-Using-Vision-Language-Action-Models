# 技术细节

简版说明见 [README](../README_zh.md)。本文写实验四用到的方法：模型输入、动作解码、动作怎样变成物理飞行、三种取图方式、教师与训练、判定，以及环境和目录。

## 1. 模型与输入

- 基础模型 `IPEC-COMMUNITY/openfly-agent-7b`，revision `21dcce235f1f2d40fc23c76998051abc5434cc99`：DINOv2 ViT-L 和 SigLIP So400m 两个视觉骨干、MLP 投影层、Llama-2-7B。
- 走公开 Hugging Face 路径（`published_hf`），指令原文进提示词（`eval_raw`），确定性生成（`do_sample=False`，seed 42）。
- 每次决策输入三帧：前两次决策用过的图像加当前新图像，开头不足三帧时重复第一帧。
- 图像按上游做法把 RGB 通道翻转后交给 PIL（`bgr_as_rgb`），缩放到 224×224。历史帧取 DINO CLS 和 SigLIP 全局均值，当前帧保留 256 个 patch，共 258 个视觉 token。
- 语言模型的 224 个线性层用 GPU NF4，视觉骨干在 CPU 上用 BF16，投影层在 GPU 上用 BF16。模型常驻在一个 worker 进程里，飞行进程通过 JSON Lines 和它通信。
- 机载相机 `SimpleFlight/0`、`Scene`，1280×960，相对机体 `[0.5, 0, 0.1]` 米，俯仰 0°。

代码：[openfly_runtime.py](../src/uav_nav/openfly_runtime.py)、[openfly_protocol.py](../src/uav_nav/openfly_protocol.py)、[openfly_hf/](../src/uav_nav/openfly_hf)、[openfly_worker.py](../scripts/openfly_worker.py)、[model_ipc.py](../src/uav_nav/model_ipc.py)。

## 2. 动作解码

模型输出 8 个动作 token。按官方 `train/eval.py` 解码：取 bin 中心，用 `norm_stats` 反归一化，`rint` 舍入后匹配官方动作字典，匹配不上就是 STOP。公开权重用 `vlnv1` 统计（和 `eval.py` 一样），LoRA 用训练时的 `vlnv11`。

| 动作 ID | 执行 |
|---:|---|
| 0 | STOP |
| 1 / 8 / 9 | 沿当前航向前进 3 / 6 / 9 米 |
| 2 / 3 | 原地左转 / 右转 30° |
| 4 / 5 | 上升 / 下降 3 米 |
| 6 / 7 | 官方字典里的左右横移，执行层不执行 |

STOP 分两种记录：向量匹配上 STOP 的是明确 STOP；匹配不上任何动作而回退成的是 fallback STOP。超时、碰撞、程序错误单独记录原因。

代码：[openfly_actions.py](../src/uav_nav/openfly_actions.py)、[action_protocol.py](../src/uav_nav/action_protocol.py)。

## 3. 动作怎样变成物理飞行

执行桥（[bridge.py](../src/uav_nav/bridge.py)）是一个独立进程，按动作自己生成参考轨迹：

- 前进：沿当前航向的直线，巡航 1.0 米/秒。
- 转向：原地有界旋转，参考角速度 7°/秒，加上反馈后命令最高 9°/秒。
- 升降：竖直 3 米的直线。

跟踪用同一个反馈律，没有积分项：

```text
v_cmd        = v_ref        + 0.5 × (p_ref − p_measured)
yaw_rate_cmd = yaw_rate_ref + 0.8 × wrap(yaw_ref − yaw_measured)
```

位置、速度和航向读仿真器真值，约 50 Hz；速度命令约 10 Hz，用 AirSim 的 `moveByVelocityAsync` 交给 SimpleFlight 飞控。障碍由模型看图判断，撞上就结束这次飞行。

每道题：起飞，以 1 米/秒爬到题目的飞行高度（45、48 或 52 米，实验四全是 45 米），然后开始导航。模型 STOP 或动作用完后悬停，关闭仿真。

代码：[scenario_flight.py](../src/uav_nav/scenario_flight.py)（一次飞行）、[navigation.py](../src/uav_nav/navigation.py)（取图、推理、下发动作的循环）、[bridge.py](../src/uav_nav/bridge.py)、[geometry.py](../src/uav_nav/geometry.py)、[velocity_control.py](../src/uav_nav/velocity_control.py)（执行桥的状态读取、参考轨迹和速度跟踪）、[takeoff.py](../src/uav_nav/takeoff.py)（起飞、爬升、收尾悬停）、[camera.py](../src/uav_nav/camera.py)（取图和相机外参）、[sim.py](../src/uav_nav/sim.py)（仿真进程）。

## 4. 三种取图方式

| 方式 | 用在 | 什么时候取图 | 指令 |
|---|---|---|---|
| `stop_then_infer_v1` | 公开权重走停（官方用法） | 每个动作停稳后 | 原文 |
| `forward_lead_preview_v1` | 公开权重连续 | 前进在终点前约 2.8 米，转向在终点前 3°，升降停稳后 | 原文 |
| `action_start_v1` | LoRA 连续 | 每个动作开始时；模型决定这个动作结束后做什么 | 原文后加 `Current action: forward 9 m.` 这类说明 |

连续的两种方式里，同方向的前进和同方向的转向在运动中交接：新动作从上一个动作的终点接着算，不减速。前进和转向之间切换时先停稳。推理没赶上就停在终点等结果。

一张图离取图时刻太久或飞机已经走远就作废、重新取图：

| 方式 | 图像最长 | 取图后最多位移 | 取图后最多转角 |
|---|---:|---:|---:|
| `stop_then_infer_v1` | 8 秒 | 2.5 米 | 8° |
| `forward_lead_preview_v1` | 8 秒 | 3.6 米 | 8° |
| `action_start_v1` | 16 秒 | 10 米 | 33° |

## 5. 教师与训练

**教师**（[teacher.py](../src/uav_nav/teacher.py)）沿题目的航段折线飞，只看动作开始时的位姿：

- 到当前航段终点的方位和航向相差 22.5° 以内就保持航向，否则转 30°。
- 前进取不越过航段终点 1.5 米的最长一步。
- 离终点 12 米内标 STOP。

**数据**：

| 轮次 | 飞行 | 行数（训练 / 验证） |
|---|---|---:|
| 第一轮 | 100 架教师飞行，每道训练题和验证题一架；起点沿航段 ±2 米、横向 ±1.5 米、航向 ±15° 随机偏移；20% 的动作故意做错再由教师纠正 | 1375（1209 / 166） |
| 第二轮 | 再加 88 架纠偏飞行（DAgger）：第一轮的模型来飞，教师给每一帧标正确动作 | 3211（3045 / 166） |

数据只用训练题和验证题的飞行。

**训练**：

- 只训练语言模型 32 层里每层 7 个线性层上的 LoRA，rank 8、alpha 16，共 19,988,480 个参数；视觉、投影层和基础权重冻结，视觉特征缓存到磁盘。
- 损失是 8 个动作 token 的交叉熵，AdamW，学习率 1e-4，梯度裁剪 1，seed 42，每步一行。
- 以“前进后接转向”结尾的行额外重复 2 次。
- 两轮都从公开权重开始：第一轮训练 2 轮次，第二轮训练 3 轮次。发布的是第二轮的第 3 轮次（`train-v1/epoch-3`，别名 `artifacts/openfly-episodes-v1`）。

代码：[scenario_dataset.py](../src/uav_nav/scenario_dataset.py)、[scenario_rows.py](../scripts/scenario_rows.py)、[scenario_train.py](../scripts/scenario_train.py)（训练循环）、[training.py](../src/uav_nav/training.py)、[openfly_lora.py](../src/uav_nav/openfly_lora.py)。

## 6. 判定

照 OpenFly 的 `train/eval.py`：

- 一道题在模型 STOP（明确或 fallback）或用完 100 个动作时结束。结束时离终点水平 20 米内、没有碰撞，就算成功。
- 程序错误让飞行提前中断的，算失败。
- 指标：SR（成功率）、OSR（途中到过终点 20 米内）、NE（结束时离终点的距离）、SPL（按路径长度加权的成功率）。
- “走对路线”只在能走错的题上统计：一段的题、起点已在拐点 25 米内的题不计。
- 每种方法从同样的起点把测试集飞 3 遍，报均值 ± 标准差。
- 比例附 Wilson 95% 区间；两种方法同题同遍逐架配对，用精确符号检验（McNemar）。

代码：[scenario_metrics.py](../src/uav_nav/scenario_metrics.py)、[scenario_eval.py](../src/uav_nav/scenario_eval.py)。

## 7. 仿真的修改

CARLA-Air v0.1.7 发行版的三处二进制修复，原文件保留，修复版写在旁边：

| 修复 | 内容 |
|---|---|
| 地面射线 | 原逻辑从机体上方 100 米向下探测，桥体会被当成地面；改为从上方 5 厘米起射 |
| 退出崩溃 | 修复 Vulkan `DumpMemory` 里的空堆引用和索引问题 |
| 相机分离 | 高空外部相机从 SpringArm 脱离，固定机位不再跟着动 |

脚本和校验在 [third_party/carla_air_patches](../third_party/carla_air_patches)。

## 8. 环境与目录

| 环境 | 用途 |
|---|---|
| `.venv-openfly/` | 模型 worker 和训练：Python 3.10，PyTorch 2.5.1（CUDA 12.4），Transformers 4.48.1，bitsandbytes 0.45.2，timm 0.9.16 |
| `miniconda3/envs/carlaAir` | 飞行进程：AirSim Python 1.8.1，CARLA 客户端 |
| `.venv-execution/` | 执行桥进程：系统 Python 3.10，AirSim 客户端包，msgpack 1.0.8 编解码器；用 [scripts/bridge-env.sh](../scripts/bridge-env.sh) 建 |

实测机器：Ubuntu 22.04，RTX 4060 Laptop（8 GB），Ryzen 9 7945HX，16 GB 内存。

| 目录 | 内容 |
|---|---|
| `configs/maps/Town10HD/` | 地标表、屋顶高度网格 |
| `configs/scenarios/town10hd-ep-*/` | 每道题一个目录：`task.json`（指令、起点、高度、预算、计分几何）和 `teacher.json` |
| `experiments/exp04-official-episodes/` | 题目、冻结的测试集、实验定义、版本登记 |
| `models/`、`artifacts/`、`outputs/`、`work/` | 权重、发布的 LoRA、飞行和训练输出 |
