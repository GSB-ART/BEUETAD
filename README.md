# BEUETAD

## 1. 论文说明

本仓库提供论文《基于玻尔兹曼方程的恶意流量检测》的配套实验代码。本文以网络流为检测单位，利用玻尔兹曼方程中的时间演化、统计漂移、外力驱动和碰撞四个分项构建残差，以流量偏离正常参考状态的程度判定异常。

## 2. 代码仓库说明

- 读取 TQH-C2 Testbed D 的流级 Parquet，并按固定清单匹配流记录和数据划分。
- 使用正常训练流拟合相空间参考密度，计算四项方程残差，并依据正常训练流的残差统计量设置阈值 `μ + kσ`。
- 在验证集上比较 675 组超参数组合，优先选择 F1 最高的配置，F1 并列时比较 Accuracy。
- 复核归档模型的逐流预测，输出 Accuracy、F1、Recall 和 Precision，并从归档搜索结果生成超参数网格图。

## 3. 文件目录结构

```text
BEUETAD/
├── README.md
├── protocol.json
├── run_search.py
├── verify_saved_model.py
├── plot_grid_search.py
├── experiment_support.py
├── phase_space.py
├── phase_space_refined.py
├── corrected_model.py
├── tail_preserving_model.py
├── complete_boundary_model.py
└── reference_density_model.py
```

| 文件 | 用途 |
| --- | --- |
| `protocol.json` | 记录超参数候选范围、验证集选参规则和测试评估流程 |
| `run_search.py` | 运行 675 组搜索，保存逐组指标和选中配置 |
| `verify_saved_model.py` | 加载归档模型，复算各分区指标并核对逐流预测 |
| `plot_grid_search.py` | 根据归档搜索结果导出网格图和绘图数据 |
| `experiment_support.py` | 读取并校验数据，计算流级残差和检测指标 |
| `phase_space.py`、`phase_space_refined.py` | 构建流级相空间特征，估计密度和计算离散项 |
| `corrected_model.py`、`tail_preserving_model.py` | 实现碰撞项和相空间边界处理 |
| `complete_boundary_model.py` | 处理时间窗口边界 |
| `reference_density_model.py` | 以正常训练窗口的流数为基准对密度进行归一化 |

## 4. 运行环境与依赖

归档实验使用 Windows、CPU 和 Conda 环境 `enc-ratio-tqh-d`，Python 版本为 **3.12.16**。

| 依赖 | 实验环境版本 |
| --- | --- |
| NumPy | 2.2.6 |
| SciPy | 1.18.1 |
| pandas | 2.3.3 |
| PyArrow | 21.0.0 |
| scikit-learn | 1.7.2 |
| joblib | 1.6.0 |
| Matplotlib（绘图） | 3.9.4 |

## 5. 数据准备

实验使用公开数据集 **TQH-C2 Testbed D** 的流级特征文件 `TQH-C2_features_D.zip`，读取其中的 `features_D/testbed_D.parquet`。原表包含 11,528 条流。构建划分清单时，保留 `proto = tcp` 且 JA4 指纹以 `t` 开头的记录，得到 9,919 条 TCP/TLS 流。按流开始时间排序，以约 8∶1∶1 划分。 [TQH-C2 官方发布页](https://zenodo.org/records/21523144)

| 数据分区 | 正常流 | 恶意流 | 合计 |
| --- | ---: | ---: | ---: |
| 训练集 | 6,063 | 1,872 | 7,935 |
| 验证集 | 968 | 24 | 992 |
| 测试集 | 969 | 23 | 992 |
| 合计 | 8,000 | 1,919 | 9,919 |
