English | [中文](README_zh.md)

# UAV Navigation in Urban Environments Using Vision-Language-Action Models

https://github.com/user-attachments/assets/51b3e1a1-8641-4b9f-96d3-f5e29d6e55b2

This is my graduation thesis project. A drone in the [CARLA-Air](https://github.com/louiszengCN/CarlaAir) simulator follows English instructions such as *"Fly straight to the round building, then turn right and go straight to the green park with a fountain."* using only its onboard camera. The policy is [OpenFly-Agent](https://github.com/SHAILAB-IPEC/OpenFly-Platform) (7B), a public vision-language-action model for aerial navigation. On top of it I added two things:

1. A continuous flight layer that flies the model's discrete actions (forward 3/6/9 m, turn 30°, up/down 3 m, stop) as physical flight, with inference running while the drone moves. Time per action falls from 12.6 s to 9.0 s.
2. A LoRA for images taken as each action starts, trained on teacher and DAgger flights. In the same continuous flight, test success rises from 10.3% to 63.3%.

![The navigation loop and where the two contributions sit](docs/figures/exp04-overview-en.jpg)

*The navigation loop. The model turns the instruction and the latest camera frame into one action; the execution layer flies it, and the next frame closes the loop. ① and ② mark the two parts this project changes.*

## Method

### Continuous flight layer

OpenFly's data and evaluation take each image where the previous action ended, with the drone at rest, and the model chooses the next action from it. Flown that way, every action ends in a slowdown, a hover, an image and an inference, and the flight proceeds in stops and starts. The flight layer runs inference while the drone is moving.

An execution bridge, running as its own process, turns each action into a reference trajectory: forward is a straight line along the current heading at 1 m/s, a turn is a rotation in place at 7°/s, a climb or descent is a 3 m vertical line. All three are tracked by one proportional law:

```text
v_cmd        = v_ref        + 0.5 × (p_ref − p)
yaw_rate_cmd = yaw_rate_ref + 0.8 × wrap(yaw_ref − yaw)
```

State comes from the simulator at about 50 Hz; velocity commands go to the SimpleFlight controller at about 10 Hz. The next action is inferred while the current one is flown. Consecutive forward moves, and consecutive turns in one direction, hand over in motion: the new action starts from the previous action's end point, with no slowdown. A switch between forward and turn comes to rest first, and if inference has not returned in time the drone hovers at the end point until it does.

![Test episode e1e2-045 flown stop-and-go and continuously with the same 11 actions](docs/figures/exp04-timeline-en.jpg)

*Test episode e1e2-045, the same 11 actions flown both ways: the stop-and-go flight repeats the continuous flight's actions, with the model inferring before each one. Stop-and-go settles and infers between actions and takes 132 s; in continuous flight inference overlaps the action in flight, and the same actions take 95 s.*

### LoRA for images taken as each action starts

Continuous flight asks the model for the next action as the current one starts, from an image taken at the action's start point instead of its end point. The LoRA retrains the model in Town10HD for this way of taking images.

One frame is taken as each action starts, and the action under way is appended to the instruction, for example `Current action: forward 9 m.`; the model outputs the action to take once it ends. A teacher provides the labels. It follows the episode's legs: within 22.5° of the bearing to the current leg's end it goes forward, by the longest step that does not pass that end by more than 1.5 m; otherwise it turns 30°. Within 12 m of the goal it outputs STOP.

Data come in two rounds. Round one is 100 teacher flights, one per training and validation episode, from jittered starts and with 20% of actions deliberately wrong and then corrected by the teacher: 1375 samples. In round two the round-one model flies the 88 training episodes and the teacher labels every frame (DAgger), for 3211 samples in total. No test flight enters the training data.

![Training episode e1e2-050 in both rounds of data collection](docs/figures/exp04-rounds-en.jpg)

*Training episode e1e2-050 in both rounds. Left: a teacher flight; red dots are actions flown wrong on purpose, each labelled with the teacher's action. Right: the round-1 model flies the same episode; where its action differs from the teacher's (red), the teacher's action becomes the label.*

The LoRA covers the 7 linear layers in each of the language model's 32 layers, rank 8, 2.0×10⁷ parameters or about 0.3% of the model. The vision backbones and projector are frozen and their features cached. The loss is cross-entropy on the 8 action tokens; training starts from the public weights and runs 3 epochs of AdamW at a learning rate of 1e-4. With the language model in NF4, training and flight both fit on one 8 GB GPU.

![The LoRA in OpenFly-Agent](docs/figures/exp04-lora-en.jpg)

*The vision encoders, projector and Llama-2-7B base stay frozen. Each of the 7 linear layers in each of the 32 language layers gets a trainable rank-8 pair A, B. The model writes 8 action tokens, decoded into one action.*

## Episodes

Episodes follow OpenFly's short test episodes (median 12 actions, 75 m). Nine landmarks in Town10HD are joined by 25 legs. An episode is one leg or two joined legs, with at most one turn, 30 to 170 m long. Instructions use OpenFly's phrasing, with the turn word set by the angle between the legs: none up to 15°, "slightly turn" up to 50°, "turn" beyond.

![Town10HD: 9 landmarks and 25 legs](docs/figures/exp04-legs-en.jpg)

Starts lie on the first leg, at multiples of 10 m before its end for training and validation and 5 m off that grid for test. All episodes fly at 45 m, at least 5 m above every roof within 8 m of the route. Of 437 candidate episodes, 231 passed a take-off check in the simulator and 200 were kept.

| Split | Episodes | One / two legs | Straight / slight / corner | Novel pairs | Length min / median / max (m) |
|---|---:|---:|---:|---:|---:|
| Test | 100 | 44 / 56 | 52 / 22 / 26 | 11 | 35 / 95 / 169 |
| Train | 88 | 45 / 43 | 50 / 18 / 20 | 0 | 30 / 80 / 168 |
| Validation | 12 | 7 / 5 | 7 / 3 / 2 | 0 | 50 / 75 / 143 |

Novel pairs (b2+b3, e1+c2, s1+s2, x01+c2, x08+x07) are two-leg combinations found only in the test set; each of their legs is flown in training. The test set was frozen before any method flew.

## Results

All 100 test episodes are flown physically. Scoring follows OpenFly's `eval.py`: an episode succeeds if the flight ends within 20 m of the goal without a collision, with at most 100 actions. Each method flies all 100 episodes three times from the same starts; the table gives the mean and standard deviation over the three runs.

| Method | SR (%) | OSR (%) | NE (m) | SPL (%) | Collisions / 100 | s / action |
|---|---:|---:|---:|---:|---:|---:|
| OpenFly-Agent, stop-and-go (official usage) | 8.3 ± 2.1 | 44.7 ± 2.1 | 134.7 ± 21.2 | 7.2 ± 1.8 | 10.7 ± 3.8 | 12.6 |
| OpenFly-Agent, continuous flight | 10.3 ± 0.6 | 43.3 ± 2.1 | 132.6 ± 14.6 | 9.2 ± 0.6 | 7.7 ± 0.6 | 9.0 |
| OpenFly-Agent + LoRA, continuous flight | **63.3 ± 4.0** | **76.3 ± 2.9** | **36.7 ± 1.7** | **58.6 ± 3.0** | **1.3 ± 1.5** | 9.1 |

![Trajectories of the 300 test flights of each method](docs/figures/exp04-tracks.jpg)

*The 300 test flights of each method (100 episodes, three runs). Green: success, yellow: collision, red: other failure. White circles mark the 20 m goal radius.*

Successes by episode type, over the 300 flights of each method:

| Method | One leg (132) | Two legs (168) | With a turn (144) | Novel leg pairs (33) |
|---|---:|---:|---:|---:|
| Stop-and-go | 24 | 1 | 1 | 0 |
| Continuous | 31 | 0 | 0 | 0 |
| LoRA, continuous | 109 | 81 | 71 | 0 |

Continuous flight cuts the time per action from 12.6 s to 9.0 s at the same success rate (17 against 11 flights won on the same episode and run, sign test p = 0.34). Flight by flight, the LoRA succeeds on 170 that stop-and-go misses and stop-and-go on 5 that the LoRA misses (sign test p ≈ 6e-44). The LoRA solves 49 episodes in all three runs and 23 in none. Novel leg pairs stay at 0 of 33 for every method.

Training data: the LoRA trained on teacher flights alone (round one) reaches 37% on one run of the test set; one round of DAgger raises it to 63.3%. Full results: [results.json](experiments/exp04-official-episodes/results.json).

## Requirements

- Ubuntu 22.04, an NVIDIA GPU with 8 GB (tested on an RTX 4060 Laptop), 16 GB RAM with 8 GB free at start
- [CARLA-Air](https://github.com/louiszengCN/CarlaAir) v0.1.7 ([CARLA](https://github.com/carla-simulator/carla) with [AirSim](https://github.com/microsoft/AirSim))
- Model environment: Python 3.10, PyTorch 2.5.1 (CUDA 12.4), Transformers 4.48.1, bitsandbytes 0.45.2, timm 0.9.16
- Simulator client environment: AirSim Python 1.8.1

## Installation

```bash
git clone git@github.com:Leo10196/UAV-Navigation-in-Urban-Environments-Using-Vision-Language-Action-Models.git uav-openfly
cd uav-openfly

# OpenFly-Agent weights at the revision used in all experiments
huggingface-cli download IPEC-COMMUNITY/openfly-agent-7b \
  --revision 21dcce235f1f2d40fc23c76998051abc5434cc99 \
  --local-dir models/openfly-agent-7b/21dcce235f1f2d40fc23c76998051abc5434cc99

# Three binary fixes to the CARLA-Air release (ground ray, shutdown, camera detach).
# Each writes a new executable next to the original; run without --apply to check first.
python3 third_party/carla_air_patches/apply_shipping_ray_fix.py --apply
python3 third_party/carla_air_patches/apply_shipping_shutdown_fix.py --apply
python3 third_party/carla_air_patches/apply_shipping_camera_detach_fix.py --apply

# The execution bridge's environment (.venv-execution): system Python 3.10, AirSim client, msgpack C codec
bash scripts/bridge-env.sh
```

The model runs from `.venv-openfly/`, the execution bridge from `.venv-execution/` and the simulator client from `$SIM_PYTHON` (default: the `carlaAir` conda environment). The simulator is found at `$CARLA_AIR_ROOT` (default `~/CarlaAir-v0.1.7`). The trained LoRA is on the [Releases](https://github.com/Leo10196/UAV-Navigation-in-Urban-Environments-Using-Vision-Language-Action-Models/releases) page: unpack `openfly-episodes-v1.zip` into `artifacts/`, or train it with the steps below.

## Quick start

Fly one test episode. The script starts the simulator, loads the model, takes off, flies, scores the flight and shuts everything down.

```bash
# Public model, the official way: a frame at rest after every action
bash scripts/scenario.sh fly --scenario town10hd-ep-e1e2-045

# With the LoRA, continuous flight
bash scripts/scenario.sh fly --scenario town10hd-ep-e1e2-045 \
  --adapter artifacts/openfly-episodes-v1 --observation-policy action_start_v1
```

Each run writes `outputs/scenarios/<scenario>/<run>/metrics.json`. The episodes are in `configs/scenarios/town10hd-ep-*`, and the frozen test set is [eval-test-v1.json](experiments/exp04-official-episodes/eval-test-v1.json).

## Training

```bash
export PYTHONPATH=src
EPISODES=experiments/exp04-official-episodes/episodes-v1.json
SCENARIOS=$(python -c "import json; from uav_nav.episodes import split_scenarios as s; \
  d = s(json.load(open('$EPISODES'))); print(' '.join(d['train'] + d['validation']))")

# 1. Teacher flights, one per training and validation episode (jittered start, 20% wrong actions)
bash scripts/scenario.sh collect --scenario town10hd-ep-b1b2-020 --seed 1001 --start-jitter --wrong-action-rate 0.2

# 2. Rows from the training and validation episodes
python scripts/scenario_rows.py --episodes $EPISODES --output outputs/data-r1

# 3. LoRA (rank 8, language layers) from the public weights
bash scripts/openfly-python.sh -B scripts/scenario_train.py --scenario $SCENARIOS \
  --rows outputs/data-r1/rows.json --output outputs/train-r1 --feature-cache outputs/feature-cache \
  --epochs 2 --forward-to-turn-repeat 2

# 4. DAgger flights with the model from round one, then rebuild the rows and train again for 3 epochs
bash scripts/scenario.sh collect --scenario town10hd-ep-b1b2-020 --seed 2001 --start-jitter \
  --follow-model outputs/train-r1/epoch-2
```

## Evaluation

```bash
# Write the job list for one method
python scripts/scenario_eval.py plan --eval-set experiments/exp04-official-episodes/eval-test-v1.json \
  --arm lora --output outputs/eval/lora --what "LoRA, continuous" \
  --adapter artifacts/openfly-episodes-v1 --observation-policy action_start_v1

# Fly every episode in order
cut -d'|' -f2- outputs/eval/lora/jobs.txt | while read -r cmd; do bash -c "$cmd"; done

# Tables by method and episode type, with Wilson intervals
python scripts/scenario_eval.py report --eval-set experiments/exp04-official-episodes/eval-test-v1.json \
  --arm outputs/eval/lora --output outputs/eval
```

Unit tests need no simulator: `PYTHONPATH=src python -m unittest discover -s tests -q`.

## Repository structure

```
configs/       maps, landmark table, one task folder per episode, the bridge environment's packages
experiments/   Exp04 episodes, frozen test set, definition and registered versions
scripts/       entry points: scenario.sh, survey.sh, episodes.py, training, evaluation, bridge-env.sh
src/uav_nav/   simulator, camera, execution bridge, decision loop, teacher, datasets, training, scoring
tests/         unit tests
third_party/   OpenFly reference code, CARLA-Air patches
docs/          technical-notes.md (technical details, in Chinese) and figures
```

## Acknowledgements

This project builds on [OpenFly](https://github.com/SHAILAB-IPEC/OpenFly-Platform) (model, action space and evaluation protocol) and [CARLA-Air](https://github.com/louiszengCN/CarlaAir), built on [CARLA](https://github.com/carla-simulator/carla) and [AirSim](https://github.com/microsoft/AirSim) (simulation).

## License

MIT, see [LICENSE](LICENSE). Code under `third_party/` keeps its original license.
