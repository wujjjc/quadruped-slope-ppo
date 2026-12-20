# 四足机器人坡道速度跟踪研究

在固定对角小跑和轻量单刚体仿真中，用残差 PPO 研究两种改进方法。镜像等变策略共享左右两侧的经验，带限幅和泄漏的积分项补偿持续负载。所有实验均可在 CPU 上运行。

此仓库包含仿真、训练、评估、消融分析、模型导出及绘图代码。首次运行请先完成环境安装，再执行 `bash reproduce.sh`，本地生成权重、CSV、时序轨迹和图片。仓库中不包含预训练权重及课程文档。

## 先看结果

用固定对角小跑复现平地速度跟踪任务，PPO 学习对解析支撑力分配的残差。比较加入镜像等变结构和带泄漏、限幅的积分补偿后，在四类工况下的表现。B 与 MI 在上坡工况的速度 RMSE 由 0.1730 降到 0.0522 m/s，平地则由 0.0293 增到 0.0362 m/s。单独加积分时上坡误差已经降到 0.0556 m/s。复现后的统计结果见 results/summary.csv 和 results/contrasts.csv。

本项目采用自编单刚体动力学，预设支撑时序，模拟无质量腿及摩擦约束。动作参数化为两条支撑腿的力修正，映射成等效关节力矩。没有仿真 12 个独立执行器的转子、腿惯量、碰撞或真实滑移。结论仅适用于该轻量模型。请勿把输出直接下发给硬件。

## 环境安装

支持 macOS 和 Linux 的 CPU 环境，推荐 Python 3.10。请先安装支持 C++17 的 c++ 编译器。macOS 可用 Xcode Command Line Tools，Ubuntu 可用 build-essential。首次导入会自动编译本机的 _dynamics.so，故工程目录必须可写。换机器时重新解压，或移除原机器编译的该文件再启动。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash reproduce.sh
```

原始训练和评估使用 Python 3.10、PyTorch 2.6.0、NumPy 2.2.6，图像独立使用 Python 3.12、NumPy 2.3.5 和 Pillow 12.0.0 输出。requirements.txt 允许在同一个环境执行全部流程。绘图需中文字体，macOS 默认查找华文黑体，Linux 支持 Noto Sans CJK、文泉驿正黑。可设 CJK_FONT 和 FONT_INDEX 指定字体文件和集合中的序号。仅回放无需图形界面、字体或 GPU。

## 一键复核

运行过一次完整训练后，可以按需使用以下命令。重新训练或重新评估会覆盖同编号的本地输出。

```bash
# 直接加载已保存的 TorchScript 策略并核对一个上坡回合
bash reproduce.sh --verify

# 载入 15 份已有权重，重新评估、汇总、导出、检查、绘图
bash reproduce.sh --eval-only

# 完整重训 5 种方法及每种方法的 3 个种子，再执行以上全流程
bash reproduce.sh
```

默认串行训练，每一方法内部按种子顺序运行。资源充足时可设 JOBS=3 并行运行。若运行环境出现 OpenMP 共享内存错误，请使用默认的单任务模式。用 PYTHON 指定训练解释器，PLOT_PYTHON 指定绘图解释器，CXX 指定 C++ 编译器。完整重训执行 2 880 万个环境步，耗时依 CPU 而异。训练结果可能因不同平台的浮点实现而略有变化。

最小复核使用 MI、种子 17、上坡回合 0。参考值为速度 RMSE 约 0.03826 m/s、姿态 8.094°、高度 RMSE 6.578 mm、位移 4.207 m，未失效。verify.py 将每项与本地生成的 CSV 比较，绝对差小于 0.001 时输出 PASS。此回合是接口示例，不能代替全部回合的评估。

## 工程入口

| 文件或目录 | 用途 |
|---|---|
| configs/experiment.json | 种子、五组模块开关、控制增益、奖励、课程、域随机化、测试参数和 PPO 超参数 |
| simulator.py、dynamics.cpp | 采样工况、批处理、动力学、接触、等效关节力矩、奖励和观测 |
| policy.py、train.py、run_jobs.py | 镜像网络、PPO-Clip + GAE 及批量训练 |
| evaluate.py、statistics_report.py | 确定性测试、轨迹、均值和方差、配对差值区间 |
| export.py、verify.py | 导出 TorchScript、测试接口、核验单个回合 |
| checks.py、torque_replay.py | 日志和哈希、镜像、摩擦锥和轨迹检查，逐子步力矩反算回放 |
| make_figures.py | 直接从日志和状态轨迹生成全部 8 张 PNG |
| policies、logs | 每个方法和种子的最终策略及 100 行迭代日志，另含 final.jit |
| results、figures | 逐回合数据、汇总、部分时序记录、检查结果、图片 |

仅重训一个模型可用 `python train.py --method MI --seed 17`，其余组必须已有权重才能执行完整评估。每个模型在第 100 轮保存 Actor 及配置文件的 SHA-256，不保存优化器状态。训练日志与权重按“方法_训练种子”配对，不能直接从该权重恢复优化器继续训练。改配置后应分目录保存新一轮文件并重新训练所有组。调整输入维度、支撑腿顺序或种子列表时，还需同步修改镜像掩码、统计和复核程序。

## 观测与推理

```python
from simulator import Sim
from evaluate import get_domain
import torch

actor = torch.jit.load('policies/final.jit', map_location='cpu').eval()
env = Sim('MI', get_domain('grade')[:1].copy())
with torch.inference_mode():
    for _ in range(200):
        obs = torch.from_numpy(env.observe())   # float32 [1,21]
        action = actor(obs).numpy()             # float32 [1,6]
        reward = env.step(action)
print(env.s[0, 0])                            # 沿程位移，单位 m
```

每个控制步按顺序调用一次 observe 和一次 step。observe 会在换相时更新足点。所有方法均使用以下一维起始编号，前 15 项截到 [−5, 5]。c 为沿地面前向指令，z 沿法向，角度用弧度，速度为 m/s。

| 维度 | 数值 |
|---|---|
| 1、2 | c / 1.5，2(c − vx) |
| 3、4、5 | 2vy，3vz，10(z − 0.31) |
| 6、7、8 | 横滚、俯仰、偏航各乘 3 |
| 9、10、11 | 三轴角速度各乘 0.4 |
| 12、13 | 左前支撑取 +1，右前支撑取 −1，另有 2k/8 − 1，其中 k 为相内步号 0 至 7 |
| 14、15 | 支撑足中点相对质心的纵、横向偏移，各乘 6 |
| 16 至 21 | 上一步的六个有界残差，初始均为零 |

镜像反转第 3、6、8、9、11、12、15、17、20 维观测及动作第 2、5 维。输出已含 tanh，无需再次压缩。第 1 至 3 维为前支撑腿，第 4 至 6 维为后支撑腿。每腿分别乘 [16, 10, 14] N 后与先验支撑力相加，再应用力增益、法向限幅和摩擦锥投影。等效理想支撑力矩为 −J 的转置乘以髋部坐标下的足端反力。控制器内的泄漏积分量不在 JIT 网络内，须同时使用 Sim('MI', domain)。final.jit 固定为 MI 的种子 17。其余策略仅作对照，无自动切换。

## 数据口径与实验索引

- B 为基线，M 只加镜像，I 只加积分，MI 两者均有，MI0 去掉 MI 的动作变化惩罚。Ponly 和 PIonly 关闭策略输出，无训练种子，原始表以 −1 标识。
- E0 对应训练，E1 至 E4 依次对应 flat、grade、push、step。训练种子为 17、29、43。独立测试种子为 9100、9101、9102，每批 16 回合。所有策略按相同的场景与回合号配对。单模型每工况共 48 回合。学习策略 2 880 回合，两种解析控制器共 384 回合。
- scenarios.csv 包含每个回合的参数。episodes.csv 用 method、seed、scene、episode 定位。by_test_seed.csv 按测试批次拆分，by_seed.csv 汇总每个模型的 48 个回合。summary.csv 中后缀 _var 表示三个训练种子均值的无偏样本方差。无训练种子的对照不计算训练方差。没有扰动或阶跃时恢复字段为空值 nan。
- 速度、姿态、高度误差去掉前 25 步。恢复延迟从撤力或变速开始，到首次连续 10 步误差绝对值小于 0.12 m/s 的窗口起点。未达标按剩余时长计。配对差与 t 区间位于 contrasts.csv。样本量只有三个训练种子，区间为探索性结果。
- 文件名“工况_方法_17_0.npz”保存 200 步逐帧数据。o、a、r 分别表示步前观测、动作和奖励，s 为步末状态，d 为诊断量，domain 为采样条件。以 Python 的零起始切片计，s[:,0:3] 是位置，3:6 是速度，6:9 是姿态，9:12 是角速度，12:16 是足点，16 是积分，17:23 是前一步残差，23 为失效标志。d 的第 0 项是指令，1 是支撑侧，2 是外力，3:9 是平均反力，9:11 是摩擦裁剪比例，11:17 是平均等效力矩，17:19 是最大伸长比，19:25 是关节角，25 是动作差均方。
- torque_replay.py 通过临时编译宏 TORQUE_REPLAY 在每个子步反演瞬时关节力矩，检查机身积分的代数等价性。计算时不从步均力矩反演瞬时状态。上坡和受推两套关键帧由仿真轨迹与逆运动学重建，摆动轨迹仅作图示。

## 复现边界与来源

仿真、控制、学习与作图代码均为本项目编写。复现的是平地对角小跑速度跟踪任务与 PPO 流程，未复制商业机器人模型、外部数据集或论文训练权重。本项目改动包括按前后支撑位组织的镜像投影、带泄漏与限幅的积分补偿，以及模块消融。相关研究列于下方。

- [Di Carlo 等，单刚体与地面反力](https://doi.org/10.1109/IROS.2018.8594448)
- [Schulman 等，PPO](https://arxiv.org/abs/1707.06347)
- [Johannink 等，残差强化学习](https://arxiv.org/abs/1812.03201)
- [Margolis 等，速度课程](https://doi.org/10.15607/RSS.2022.XVIII.022)
- [Lan 等，SWAP 镜像等变](https://arxiv.org/abs/2606.19928)

项目开发使用了 OpenAI ChatGPT（Codex）辅助实验设计、编程、测试和结果分析。依赖软件由使用者安装，许可见 [PyTorch](https://github.com/pytorch/pytorch/blob/v2.6.0/LICENSE)、[NumPy](https://github.com/numpy/numpy/blob/v2.2.6/LICENSE.txt) 和 [Pillow](https://github.com/python-pillow/Pillow/blob/main/LICENSE)。
