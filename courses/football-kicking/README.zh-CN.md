# 足球踢球

[English](README.md) | 简体中文

本课程提供基于视觉观测的 Q1 足球策略训练基线，涵盖专家控制器、轨迹数据、模仿学习与在线策略更新，并支持对观测、训练配置和策略进行改进。

![足球踢球策略演示](../../docs/assets/demos/football-kicking.gif)

## 首次体验

先按[统一环境搭建指南](../../docs/setup.md)完成安装。冒烟训练需要[足球专家 checkpoint](https://drive.google.com/file/d/1Hb_vHlk4TK_Y8A7NvUUSi5kduLvhXu7P/view?usp=sharing)；正式训练还需要完整成功轨迹数据集。这些资产不随 Git 仓库分发。先下载专家权重并保存为 `shared/supermimic/expert/checkpoints/model_17800.pth`，再运行以下冒烟流程。详见[资源准备](#资源准备)。

以下命令从仓库根目录执行。先用教师模型采集 4 个短程训练回合，再启动一次小规模训练：

```bash
python -m expert.collect --bounded-targets --episodes 4 --seed 100008 \
  --threads 1 --checkpoint shared/supermimic/expert/checkpoints/model_17800.pth \
  --output logs/football-kicking-smoke-data
python -m q1_soccer.train --config courses/football-kicking/configs/smoke.json
```

冒烟训练用于确认管线并生成可加载的 checkpoint，不代表策略已经达到可用性能。演示使用最近一次训练的模型：

```bash
python -m q1_soccer.play --checkpoint logs/latest/last.pt --headless --steps 1000
```

## 资源准备

课程正式训练使用登记的完整成功轨迹数据集。教师权重和数据均不纳入 Git：

- 专家权重：`shared/supermimic/expert/checkpoints/model_17800.pth`
- 训练数据：`shared/supermimic/expert/datasets/q1_bounded_v1/`（[云盘文件](https://drive.google.com/file/d/1xXA0tVHArtm6PNfAGGOxRq9V7wmL--lq/view?usp=sharing)）
- 留出验证集：位于上述数据集目录

下载[足球专家 checkpoint](https://drive.google.com/file/d/1Hb_vHlk4TK_Y8A7NvUUSi5kduLvhXu7P/view?usp=sharing)，并保存为 `shared/supermimic/expert/checkpoints/model_17800.pth`；上方采集和训练命令会从该路径加载。完整成功轨迹数据集是单独的资源，若本地缺失，请按 [SuperMimic 专家资源说明](../../shared/supermimic/expert/README.md) 获取。只有专家权重时，可按上方命令采集冒烟数据；采集输出目录必须为空，重跑时请使用新目录并同步修改 `configs/smoke.json` 中的 `dataset` 路径。

## 正式训练与检查

确认正式数据集和教师模型就绪后，从仓库根目录检查配置，再开始训练：

```bash
python -m q1_soccer.train --config courses/football-kicking/configs/soccer.json --check
python -m q1_soccer.train --config courses/football-kicking/configs/soccer.json
```

正式训练使用 CUDA，配置位于 `configs/soccer.json`。冒烟配置使用 CPU，位于 `configs/smoke.json`。输出包含 `best.pt`、`last.pt`、验证指标和运行配置，保存在 `logs/q1-robot-supermimic-<时间戳>/`；`logs/latest/last.pt` 指向最近一次运行。基线记录见 [baseline.json](baseline.json)。

使用训练自带的 wiring、checkpoint 往返及短 rollout 检查进行本地评估：

```bash
python -m q1_soccer.verify --config courses/football-kicking/configs/smoke.json \
  --device cpu --smoke --report logs/football-kicking-evaluation.json
```

默认在线演示可省略 `--headless --steps`。检查演示输出中的 checkpoint 路径和运行步数，便于记录与比较实验。

## 课程最终评估

### 使用自定义策略

编写 `student_policy.py` 时，可参考 [student_policy_template.py](../../student_policy_template.py)。

把以下内容保存为仓库根目录下的 `student_policy.py`。工厂可加载任意训练得到的模型，`act` 收到 `observation`（79 维）和 `history`（50×79，最新帧在前），返回按 Q1 关节顺序排列的 22 个动作值。动作按课程配置缩放并限幅。

```python
import numpy as np

class Policy:
    def reset(self, seed):
        self.rng = np.random.default_rng(seed)

    def act(self, observation):
        return np.zeros(22, dtype=np.float32)

def load(checkpoint, device):
    return Policy()
```

零动作仅用于检查接口。将 `load` 改为加载自己的模型，并在 `act` 中按相同观测约定推理。先运行一回合诊断，再去掉 `--episodes 1` 完成正式 40 回合自评。

```bash
python -m course_evaluation --task kicking --policy student_policy:load \
  --episodes 1 --output logs/course-evaluation/kicking-custom.json
```

可通过 `--checkpoint path/to/model.pt` 将权重路径传给工厂；无权重策略可省略。

从仓库根目录运行统一评估入口。评测期间控制台会逐回合显示进度条和已用时间。每项任务默认跑 40 次，全部使用仓库固定的种子（20261103 至 20261142）。每次起点位置偏移最多 5 厘米，朝向偏移最多 5 度。

```bash
python -m course_evaluation --task kicking \
  --checkpoint logs/q1-robot-supermimic-<run>/best.pt \
  --output logs/course-evaluation/kicking.json
```

提交作业时保留默认 40 次，并提交最终 checkpoint 完整运行生成的 JSON 和 CSV。报告记录每次的种子、初始条件和结果，以及成功率、进度、完成时间和 15 分制自评任务分。可用 `--episodes N` 指定 1–40 次，用于诊断。
