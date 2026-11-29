[English](README.md) | 中文

# 基于视觉-语言-动作模型的城市无人机导航

https://github.com/user-attachments/assets/51b3e1a1-8641-4b9f-96d3-f5e29d6e55b2

这是我的毕业设计。无人机在 [CARLA-Air](https://github.com/louiszengCN/CarlaAir) 仿真里按英文指令飞行，例如 *"Fly straight to the round building, then turn right and go straight to the green park with a fountain."*，只用机载相机看路。策略模型是公开的空中导航模型 [OpenFly-Agent](https://github.com/SHAILAB-IPEC/OpenFly-Platform)（7B）。在它之上我做了两件事：

1. 连续飞行执行层：把模型的离散动作（前进 3/6/9 米、转 30°、升降 3 米、停止）飞成连续的物理飞行，推理和飞行同时进行。每个动作的用时从 12.6 秒降到 9.0 秒。
2. 动作开始时取图的 LoRA：用教师和 DAgger 飞行训练。同样连续飞行，测试成功率从 10.3% 提到 63.3%。

![导航回路和两个创新点的位置](docs/figures/exp04-overview-zh.jpg)

*导航回路：模型根据指令和最新一帧画面输出一个动作，执行层把它飞出来，下一帧画面再送回模型。① 和 ② 是本项目改动的两处。*

## 方法

### 连续飞行执行层

OpenFly 的数据和评测都在每个动作结束、飞机停稳的位置取图，模型据此给出下一个动作。照这样飞，每个动作之后都要减速、悬停、取图、推理，飞行走走停停。执行层让推理和飞行同时进行。

执行桥是一个独立进程，为每个动作生成参考轨迹：前进是沿当前航向的直线，巡航 1 米/秒；转向是原地旋转，参考角速度 7°/秒；升降是竖直 3 米。三类动作共用一个比例反馈律：

```text
v_cmd        = v_ref        + 0.5 × (p_ref − p)
yaw_rate_cmd = yaw_rate_ref + 0.8 × wrap(yaw_ref − yaw)
```

状态读仿真器真值，约 50 Hz；速度命令约 10 Hz，交给 SimpleFlight 飞控。下一个动作在当前动作执行时就推理好；同方向的前进或转向在运动中交接，新动作从上一个动作的终点算起，中间不减速。前进与转向之间切换时先停稳；推理没有按时返回，飞机就在终点悬停等待。

![测试题 e1e2-045 用同样 11 个动作走停飞和连续飞](docs/figures/exp04-timeline-zh.jpg)

*测试题 e1e2-045，同样 11 个动作的两种飞法：走停这一架按连续飞行的动作重飞，模型照样在每个动作前推理。走停时每个动作之间隔着停稳和推理，用时 132 秒；连续飞行时推理落在动作执行期间，同样的动作用时 95 秒。*

### 动作开始时取图的 LoRA

连续飞行要求模型在动作开始时就决定下一步，而它看到的是动作起点的画面，和公开权重训练时的取图位置不同。LoRA 在 Town10HD 上按这种取图方式重新训练模型。

每个动作开始时取一帧，指令后附上正在执行的动作，例如 `Current action: forward 9 m.`，模型输出这个动作结束后要做的动作。标签由教师给出：教师沿题目的航段折线飞，航向偏差在 22.5° 以内就前进，取不越过航段终点 1.5 米的最长一步，否则转 30°；离终点 12 米以内输出 STOP。

数据分两轮收集。第一轮是 100 架教师飞行，训练题和验证题各飞一架，起点随机偏移，20% 的动作故意做错再由教师纠正，共 1375 条样本。第二轮由第一轮的模型飞 88 道训练题，教师给每一帧标出正确动作（DAgger），两轮合计 3211 条样本。测试题的飞行不进训练数据。

![训练题 e1e2-050 上的两轮数据收集](docs/figures/exp04-rounds-zh.jpg)

*训练题 e1e2-050 上的两轮数据。左：一次教师飞行，红点是故意做错的动作，标签仍是教师的动作。右：第一轮的模型飞同一道题，模型动作和教师不一致的地方（红点）以教师的动作为标签。*

LoRA 加在语言模型 32 层、每层 7 个线性层上，rank 8，共 2.0×10⁷ 个参数，约为全模型的 0.3%；视觉骨干和投影层冻结，视觉特征预先缓存。损失是 8 个动作 token 的交叉熵，从公开权重开始用 AdamW 训练 3 个轮次，学习率 1e-4。语言模型以 NF4 量化，训练和飞行都在一块 8 GB 显卡上完成。

![OpenFly-Agent 中的 LoRA](docs/figures/exp04-lora-zh.jpg)

*视觉编码器、投影层和 Llama-2-7B 主干都冻结；32 个语言层里每层的 7 个线性层各加一对可训练的秩 8 矩阵 A、B。模型输出 8 个动作 token，解码成一个动作。*

## 题目设计

题目按 OpenFly 官方测试的短题设计（官方测试题中位 12 个动作、75 米）。Town10HD 上选了 9 处地标，地标间连出 25 条航段。每道题是 1 条航段或首尾相接的 2 条，最多转一次弯，全长 30–170 米。指令沿用官方句式，转向用词由两段的夹角决定：15° 以内不说转，50° 以内用 slightly turn，更大用 turn。

![Town10HD：9 处地标、25 条航段](docs/figures/exp04-legs-zh.jpg)

起飞点在第一段上，训练和验证题距第一段终点 10 米的整数倍，测试题错开 5 米。飞行高度 45 米，航线两侧 8 米内的屋顶都至少低 5 米。437 道候选题在仿真里检查起飞点，231 道通过，从中定下 200 道。

| 划分 | 题数 | 一段 / 两段 | 直飞 / 小转 / 大转 | 新组合 | 全长 最短 / 中位 / 最长（米） |
|---|---:|---:|---:|---:|---:|
| 测试 | 100 | 44 / 56 | 52 / 22 / 26 | 11 | 35 / 95 / 169 |
| 训练 | 88 | 45 / 43 | 50 / 18 / 20 | 0 | 30 / 80 / 168 |
| 验证 | 12 | 7 / 5 | 7 / 3 / 2 | 0 | 50 / 75 / 143 |

新组合（b2+b3、e1+c2、s1+s2、x01+c2、x08+x07）是只在测试集出现的两段搭配，组成它们的每条航段训练时都飞过。测试集在所有方法起飞前冻结。

## 实验结果

100 道测试题都是真实物理飞行，判定照 OpenFly 的 `eval.py`：飞行结束时离终点 20 米内且没有碰撞即成功，最多 100 个动作。每种方法从同样的起点把 100 道题飞 3 遍，表中是 3 遍的均值 ± 标准差。

| 方法 | SR (%) | OSR (%) | NE (米) | SPL (%) | 碰撞（每 100 架） | 每个动作用时（秒） |
|---|---:|---:|---:|---:|---:|---:|
| OpenFly-Agent，走停（官方用法） | 8.3 ± 2.1 | 44.7 ± 2.1 | 134.7 ± 21.2 | 7.2 ± 1.8 | 10.7 ± 3.8 | 12.6 |
| OpenFly-Agent，连续飞行 | 10.3 ± 0.6 | 43.3 ± 2.1 | 132.6 ± 14.6 | 9.2 ± 0.6 | 7.7 ± 0.6 | 9.0 |
| OpenFly-Agent + LoRA，连续飞行 | **63.3 ± 4.0** | **76.3 ± 2.9** | **36.7 ± 1.7** | **58.6 ± 3.0** | **1.3 ± 1.5** | 9.1 |

![三种方法各 300 架测试飞行的轨迹](docs/figures/exp04-tracks.jpg)

*三种方法各 300 架测试飞行（100 道题飞 3 遍）的轨迹。绿：成功；黄：碰撞；红：其他失败。白圈是终点 20 米范围。*

按题型的成功数（每种方法 300 架）：

| 方法 | 一段（132） | 两段（168） | 带转弯（144） | 新组合（33） |
|---|---:|---:|---:|---:|
| 走停 | 24 | 1 | 1 | 0 |
| 连续 | 31 | 0 | 0 | 0 |
| LoRA，连续 | 109 | 81 | 71 | 0 |

连续飞行把每个动作的用时从 12.6 秒降到 9.0 秒，成功率不变（同题同遍配对 17 比 11，符号检验 p=0.34）。逐架配对：LoRA 成功而走停失败 170 架，走停成功而 LoRA 失败 5 架（符号检验 p≈6×10⁻⁴⁴）。LoRA 3 遍都做对的题 49 道，3 遍都做错的 23 道。新组合三种方法都是 0/33。

训练数据：只用教师飞行训练的第一轮 LoRA 在测试集上飞 1 遍为 37%，加一轮纠偏（DAgger）后为 63.3%。完整结果见 [results.json](experiments/exp04-official-episodes/results.json)。

## 运行环境

- Ubuntu 22.04，8 GB 显存的 NVIDIA 显卡（实测 RTX 4060 Laptop），16 GB 内存，启动时至少 8 GB 可用
- [CARLA-Air](https://github.com/louiszengCN/CarlaAir) v0.1.7（带 [AirSim](https://github.com/microsoft/AirSim) 的 [CARLA](https://github.com/carla-simulator/carla)）
- 模型环境：Python 3.10，PyTorch 2.5.1（CUDA 12.4），Transformers 4.48.1，bitsandbytes 0.45.2，timm 0.9.16
- 仿真客户端环境：AirSim Python 1.8.1

## 安装

```bash
git clone git@github.com:Leo10196/UAV-Navigation-in-Urban-Environments-Using-Vision-Language-Action-Models.git uav-openfly
cd uav-openfly

# OpenFly-Agent 权重，所有实验都用这个版本
huggingface-cli download IPEC-COMMUNITY/openfly-agent-7b \
  --revision 21dcce235f1f2d40fc23c76998051abc5434cc99 \
  --local-dir models/openfly-agent-7b/21dcce235f1f2d40fc23c76998051abc5434cc99

# 给 CARLA-Air 发布版打三个二进制修复（地面射线、退出崩溃、相机分离）。
# 每个都在原文件旁写一个新的可执行文件；不加 --apply 只做检查。
python3 third_party/carla_air_patches/apply_shipping_ray_fix.py --apply
python3 third_party/carla_air_patches/apply_shipping_shutdown_fix.py --apply
python3 third_party/carla_air_patches/apply_shipping_camera_detach_fix.py --apply

# 执行桥的环境 .venv-execution：系统 Python 3.10、AirSim 客户端、msgpack C 编解码器
bash scripts/bridge-env.sh
```

模型在 `.venv-openfly/` 里运行，执行桥在 `.venv-execution/` 里运行，仿真客户端用 `$SIM_PYTHON`（默认是 `carlaAir` conda 环境）。仿真器在 `$CARLA_AIR_ROOT`（默认 `~/CarlaAir-v0.1.7`）。训练好的 LoRA 在 [Releases](https://github.com/Leo10196/UAV-Navigation-in-Urban-Environments-Using-Vision-Language-Action-Models/releases) 页：把 `openfly-episodes-v1.zip` 解压到 `artifacts/`，也可以按下面的步骤自己训练。

## 快速开始

飞一道测试题。脚本会启动仿真、加载模型、起飞、飞行、计分，最后关掉所有进程。

```bash
# 公开模型，官方用法：每个动作后停稳再取图
bash scripts/scenario.sh fly --scenario town10hd-ep-e1e2-045

# 加 LoRA，连续飞行
bash scripts/scenario.sh fly --scenario town10hd-ep-e1e2-045 \
  --adapter artifacts/openfly-episodes-v1 --observation-policy action_start_v1
```

每次飞行写 `outputs/scenarios/<场景>/<运行>/metrics.json`。题目在 `configs/scenarios/town10hd-ep-*`，冻结的测试集是 [eval-test-v1.json](experiments/exp04-official-episodes/eval-test-v1.json)。

## 训练

```bash
export PYTHONPATH=src
EPISODES=experiments/exp04-official-episodes/episodes-v1.json
SCENARIOS=$(python -c "import json; from uav_nav.episodes import split_scenarios as s; \
  d = s(json.load(open('$EPISODES'))); print(' '.join(d['train'] + d['validation']))")

# 1. 教师飞行：每道训练题和验证题一架（起点随机偏移，20% 故意做错再纠正）
bash scripts/scenario.sh collect --scenario town10hd-ep-b1b2-020 --seed 1001 --start-jitter --wrong-action-rate 0.2

# 2. 用训练题和验证题组装数据
python scripts/scenario_rows.py --episodes $EPISODES --output outputs/data-r1

# 3. 从公开权重训练 LoRA（rank 8，语言部分）
bash scripts/openfly-python.sh -B scripts/scenario_train.py --scenario $SCENARIOS \
  --rows outputs/data-r1/rows.json --output outputs/train-r1 --feature-cache outputs/feature-cache \
  --epochs 2 --forward-to-turn-repeat 2

# 4. 用第一轮的模型做纠偏飞行，再重新组装数据、训练 3 轮
bash scripts/scenario.sh collect --scenario town10hd-ep-b1b2-020 --seed 2001 --start-jitter \
  --follow-model outputs/train-r1/epoch-2
```

## 评测

```bash
# 给一种方法写飞行清单
python scripts/scenario_eval.py plan --eval-set experiments/exp04-official-episodes/eval-test-v1.json \
  --arm lora --output outputs/eval/lora --what "LoRA, continuous" \
  --adapter artifacts/openfly-episodes-v1 --observation-policy action_start_v1

# 按顺序飞完每道题
cut -d'|' -f2- outputs/eval/lora/jobs.txt | while read -r cmd; do bash -c "$cmd"; done

# 按方法和题型出表，附 Wilson 区间
python scripts/scenario_eval.py report --eval-set experiments/exp04-official-episodes/eval-test-v1.json \
  --arm outputs/eval/lora --output outputs/eval
```

单元测试不需要仿真：`PYTHONPATH=src python -m unittest discover -s tests -q`。

## 目录结构

```
configs/       地图、地标表、每道题一个任务目录、执行桥环境的依赖
experiments/   实验四的题目、冻结的测试集、实验定义和版本登记
scripts/       入口：scenario.sh、survey.sh、episodes.py、训练、评测、bridge-env.sh
src/uav_nav/   仿真、相机、执行桥、决策循环、教师、数据组装、训练、计分
tests/         单元测试
third_party/   OpenFly 参考代码、CARLA-Air 修复
docs/          technical-notes.md（技术细节，中文）和配图
```

## 致谢

本项目基于 [OpenFly](https://github.com/SHAILAB-IPEC/OpenFly-Platform)（模型、动作空间和评测方式）以及 [CARLA-Air](https://github.com/louiszengCN/CarlaAir)（仿真，基于 [CARLA](https://github.com/carla-simulator/carla) 和 [AirSim](https://github.com/microsoft/AirSim)）。

## 许可

MIT，见 [LICENSE](LICENSE)。`third_party/` 下的代码沿用各自原来的许可。
