# 当代人工智能作业三——图像分类

## 1. 项目简介

本项目使用 PyTorch 完成 CIFAR-10 十分类任务，以自定义 CNN 为基线，依次开展数据增强、Residual 结构、SE 注意力和训练策略对比，最终选择 C4 模型。项目通过官方测试集、混淆矩阵、误分类样本和 Grad-CAM 评价模型表现。

| 官方测试集指标 | Baseline C0 | 最终模型 C4 |
| --- | ---: | ---: |
| Accuracy | 81.80% | 90.61% |
| Macro-F1 | 0.8218 | 0.9057 |
| 正确预测数 | 8,180 / 10,000 | 9,061 / 10,000 |

实验按 E0（基础模型）、E1（数据增强）、E2（结构改进）、E3（训练策略）、E6（综合比较）和 E7（最终评价）组织。Early Stopping 为训练日志回放模拟，并非实际提前终止训练。

## 2. 环境与依赖

| 项目 | 正式实验环境 |
| --- | --- |
| 操作系统 | Windows（环境记录：10.0.26300） |
| Python | 3.10.21 |
| PyTorch / Torchvision | 2.6.0+cpu / 0.21.0+cpu |
| CPU | AMD Ryzen 9 8945H |
| 计算线程 / DataLoader workers | 8 / 0 |
| 内存 | 约31.3 GiB |

正式实验使用CPU版PyTorch，未使用CUDA。以下命令在项目根目录的PowerShell中执行：

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

## 3. 项目结构

```text
project/
├── report.pdf                 # 正式实验报告
├── README.md                  # 项目说明
├── requirements.txt           # Python依赖
├── main.py                    # 训练、续训与验证入口
├── configs/                   # 各阶段实验配置
├── models/                    # CNN、Residual、SE及模型工厂
├── scripts/                   # 数据准备、实验运行与评价脚本
├── utils/                     # 数据、训练、绘图及Grad-CAM工具
├── tests/                     # 软件测试
├── data/                      # 数据元信息与固定划分索引
└── outputs/                   # 各阶段实验记录、权重与结果
```

主要入口：`main.py`负责训练和验证；`scripts/run_e1.py`、`run_e2.py`、`run_e3.py`分别运行相应实验；`scripts/run_e6.py`进行候选比较与模型冻结；`scripts/run_e7.py`进行最终测试和可解释性分析。模型定义位于`models/`，数据和训练工具位于`utils/`。

## 4. 数据集与预处理

数据集为 CIFAR-10，包含10类32×32 RGB图像。官方训练集按类别分层划分，随机种子为2026：

| 数据部分 | 数量 | 每类数量 | 用途 |
| --- | ---: | ---: | --- |
| 训练子集 | 45,000 | 4,500 | 梯度更新 |
| 验证子集 | 5,000 | 500 | 调参与模型选择 |
| 官方测试集 | 10,000 | 1,000 | 最终评价 |

固定索引保存在`data/splits/cifar10_seed2026.npz`，类别及归一化参数保存在`data/dataset_info.json`。归一化统计量仅由45,000张训练子集计算：

```text
mean = [0.4914998236, 0.4820972663, 0.4462991417]
std  = [0.2469549242, 0.2434267976, 0.2614775948]
```

训练增强包括RandomCrop（padding=4）、HorizontalFlip（概率0.5）和Cutout（归一化后16×16单块遮挡，填充值为0）。验证集和测试集只进行确定性预处理，不使用随机增强。E0—E3使用训练集和验证集；E6根据验证结果选择并冻结模型；E7才使用官方测试集。

首次准备原始数据可运行：

```powershell
.\.venv\Scripts\python.exe -c "from torchvision.datasets import CIFAR10; CIFAR10('data', train=True, download=True); CIFAR10('data', train=False, download=True)"
```

预期训练集、测试集数量分别为50,000和10,000。训练程序使用`download=False`。复现实验时应保留提交包中的`dataset_info.json`和固定索引；不要在已有冻结记录的交付目录运行`prepare_data.py --download`覆盖它们。

## 5. 快速开始

### 5.1 查看和核验已有结果

可直接查看`report.pdf`、`outputs/e6/comparison.csv`和`outputs/e7/test_comparison.csv`。在交付包中的冻结记录、审计文件和结果文件完整时，运行：

```powershell
.\.venv\Scripts\python.exe scripts/run_e6.py
.\.venv\Scripts\python.exe scripts/run_e7.py
```

当前交付状态下，脚本会核验已有冻结记录和结果，不会重新训练或重新生成测试预测。若相关状态文件被删除或修改，行为可能改变。

### 5.2 独立目录试运行

完成数据准备后，可在新输出目录检查训练和验证流程：

```powershell
.\.venv\Scripts\python.exe main.py --config configs/baseline.yaml --output outputs/quickstart_baseline --epochs 2
.\.venv\Scripts\python.exe main.py --mode evaluate --output outputs/quickstart_baseline
```

该示例只训练2轮，用于检查流程，不是正式50轮Baseline实验，也不能复现82.36%的验证准确率。请勿将试运行输出目录替换为正式实验目录。

## 6. 实验复现

完整重训应在独立的新代码目录中进行，不要覆盖当前含冻结记录的交付目录。按第2节安装依赖、按第4节准备数据，并依次运行以下阶段。完整重训需要相应代码、配置和数据文件；当前精简交付包主要用于查看结果和核验，未包含全部训练续训断点。

| 阶段 | 内容 | 运行入口 / 结果目录 |
| --- | --- | --- |
| E0 | Baseline CNN，50轮 | `main.py`；`outputs/e0_screening/` |
| E1 | A0—A4增强初筛，A2充分训练 | `scripts/run_e1.py`；`outputs/e1/` |
| E2 | Residual及SE位置消融 | `scripts/run_e2.py`；`outputs/e2/` |
| E3 | Cosine、WD初筛、早停日志回放 | `scripts/run_e3.py`；`outputs/e3/` |
| E6 | C0—C4综合比较、模型冻结 | `scripts/run_e6.py`；`outputs/e6/` |
| E7 | 官方测试、混淆矩阵、Grad-CAM | `scripts/run_e7.py`；`outputs/e7/` |

### 6.1 E0：基础CNN

配置为`configs/baseline.yaml`。网络包含64/128/256通道三个卷积阶段，每阶段两层3×3 Conv+BN+ReLU及池化，最后使用GAP和10类分类头。训练使用交叉熵、SGD（lr=0.1、momentum=0.9）、WD=5e-4、batch=128、seed=2026，共50轮：

```powershell
.\.venv\Scripts\python.exe main.py --config configs/baseline.yaml --output outputs/e0_screening --epochs 50
```

最佳验证结果出现在第27轮。目录名`e0_screening`沿用历史命名，实际完成50轮训练。

### 6.2 E1：数据增强

配置文件为`configs/e1_A0.yaml`至`e1_A4.yaml`，分别对应无增强、RandomCrop、HorizontalFlip、Crop+Flip、Crop+Flip+Cutout。运行：

```powershell
.\.venv\Scripts\python.exe -u scripts/run_e1.py
```

A0—A4各进行10轮初筛；选取增强候选A2（HorizontalFlip）继续训练至50轮。A0初筛结果最高，A2是增强方案中选出的候选，充分训练后验证Accuracy为83.86%。不同训练预算的结果不作为同预算排名直接比较。

### 6.3 E2：Residual与SE

配置文件为`configs/e2_S0.yaml`至`configs/e2_S4.yaml`，对应不使用SE、第一阶段、第二阶段、第三阶段和全部阶段使用SE。残差捷径采用1×1卷积投影；SE压缩比为16，放置在主分支第二个BN之后、残差相加之前。五组各进行10轮初筛，入选方案再进行充分训练：

```powershell
.\.venv\Scripts\python.exe -u scripts/run_e2.py
```

### 6.4 E3：训练策略

```powershell
.\.venv\Scripts\python.exe -u scripts/run_e3.py
```

- **Cosine：** `configs/e3_cosine.yaml`，S4+Flip，lr=0.1、T_max=50、eta_min=0.001、WD=5e-4，训练50轮；与固定学习率方案比较。
- **Weight Decay：** 比较0、1e-4、5e-4、1e-3，初筛均为10轮。对应配置为`e3_R0.yaml`、`e3_R1.yaml`、`e3_R3.yaml`；5e-4复用E2初筛结果。
- **Early Stopping：** 以`val_loss`为监控指标，patience=8、min_delta=0，对已有日志回放模拟。固定学习率方案第26轮模拟触发，停止前最佳Accuracy为84.42%，完整训练最佳结果在第34轮；Cosine在50轮内未触发。两组均实际训练50轮，未真实提前停止。

WD初筛中，0、1e-4、5e-4、1e-3的最佳验证Accuracy分别为85.86%、84.56%、83.32%、79.90%。最终保留5e-4，是因为该配置完成了50轮训练并参与后续综合验证；这不代表它已被证明优于充分训练的WD=0。

### 6.5 E6与E7：模型冻结及最终评价

在独立的新复现目录中，先运行E6比较C0—C4并冻结候选模型，再运行E7：

```powershell
.\.venv\Scripts\python.exe scripts/run_e6.py
.\.venv\Scripts\python.exe -u scripts/run_e7.py
```

E6使用验证集选择模型，保存权重快照、配置和SHA-256记录，不使用官方测试集。E7加载冻结的C0和C4，在官方测试集上计算总体及逐类指标、混淆矩阵、成对预测结果和Grad-CAM。
## 7. 实验结果

### 7.1 验证集：C0—C4综合比较

下表为相同数据划分和随机种子2026下，各候选模型在50轮预算内取得的最佳验证结果：

| 候选 | 模型与策略 | Accuracy | Macro-F1 | 最佳轮 |
| --- | --- | ---: | ---: | ---: |
| C0 | Baseline CNN，无增强 | 82.36% | 0.8272 | 27 |
| C1 | CNN + Flip | 83.86% | 0.8391 | 27 |
| C2 | Residual + Flip | 85.38% | 0.8536 | 33 |
| C3 | Residual + SE + Flip | 86.10% | 0.8596 | 34 |
| C4 | C3 + Cosine | 91.90% | 0.9188 | 44 |

数据见`outputs/e6/comparison.csv`。C4参数量为1,202,150，Baseline为1,148,874。统一CPU纯前向中位时间分别为157.23ms和133.65ms/批（batch=128），不含数据加载和预处理。

### 7.2 官方测试集

| 模型 | Accuracy | Macro-F1 | 正确数 / 10,000 |
| --- | ---: | ---: | ---: |
| Baseline C0 | 81.80% | 0.8218 | 8,180 |
| Final C4 | 90.61% | 0.9057 | 9,061 |

C4较Baseline提高8.81个百分点。逐样本比较中，C4纠正1,201个Baseline错误，同时新增320个错误；两模型均错619张、均对7,860张。10类中有9类准确率提高，鸟类由87.2%降至85.9%。C4猫类准确率为79.1%，猫被误判为狗82张；猫狗双向混淆由203次降至153次。

### 7.3 主要结果文件

| 内容 | 路径 |
| --- | --- |
| 五模型比较 | `outputs/e6/comparison.csv` |
| 冻结模型权重 | `outputs/e6/baseline_best_model.pth`、`final_best_model.pth` |
| 冻结记录与审计 | `outputs/e6/frozen_models.json`、`audit.json` |
| 测试集总体比较 | `outputs/e7/test_comparison.csv` |
| 每类指标 | `outputs/e7/per_class_comparison.csv`、`per_class_comparison.png` |
| 成对预测 | `outputs/e7/paired_predictions.csv`、`paired_outcomes.json` |
| 混淆矩阵 | `outputs/e7/baseline/`、`outputs/e7/final/` |
| Grad-CAM | `outputs/e7/gradcam/comparison.png`、`metadata.json` |
| 训练记录 | 各实验目录中的`config.json`、`training_history.csv`、`summary.json` |

CSV/JSON中的Accuracy通常为0—1比例；`delta_pp`表示百分点变化。

## 8. 结果核验

### 8.1 冻结记录与测试输出

运行第5.1节的E6、E7命令，可核验已有冻结记录、权重快照和测试结果。核验依赖提交包中的配置、数据元信息、固定划分、审计文件及结果文件，请勿随意删除或修改。

### 8.2 权重加载

以下命令在CPU上严格加载C4权重并检查最佳轮次、类别数和参数量，不执行前向预测：

```powershell
.\.venv\Scripts\python.exe -c "import torch; from models.model_factory import create_model; c=torch.load('outputs/e6/final_best_model.pth',map_location='cpu',weights_only=False); m=create_model(c['config']); print(m.load_state_dict(c['model'],strict=True)); print('epoch=',c['epoch'],'classes=',len(c['metadata']['classes']),'parameters=',sum(p.numel() for p in m.parameters()))"
```

预期为第44轮、10类、1,202,150个参数，且无missing/unexpected keys。Baseline权重对应第27轮、1,148,874个参数。

### 8.3 指标与软件测试

- 测试指标文件应记录10,000张样本，正确数分别为8,180和9,061。
- 混淆矩阵为10×10计数矩阵，每行合计1,000。
- 成对预测计数合计10,000，且1,201−320=881。
- Grad-CAM以真实类别logit为目标，原生特征图为4×4，插值至32×32；各热力图独立归一化，不宜直接比较不同模型的绝对颜色强度。

运行软件测试：

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

测试覆盖模型尺寸、增强、训练策略及冻结和评价辅助逻辑；不等同于完整CIFAR-10训练或官方测试集评价。

## 9. 已知限制

- 正式对照主要使用单一随机种子2026，尚未验证跨种子稳定性。
- 部分候选仅完成10轮初筛；WD=0未继续进行50轮充分训练，因此不能确定其充分训练后的排名。
- 未实施Label Smoothing、ResNet18/MobileNetV3对比或预训练微调，不将其作为已完成实验。
- SE在Cosine条件下的独立作用尚未通过“无SE + Cosine”对照单独验证。
- 模型改进增加了参数量和推理时间；鸟类准确率下降，猫狗混淆和个别样本退步仍然存在。
- 正式实验使用CPU，训练耗时较长。当前交付包主要用于查看已有结果、核验冻结记录及在独立目录开展新实验；完整重训需要重新准备实验目录和训练断点。
