# 玻尔兹曼模型论文实验代码

对应 Testbed D 完整 992 条测试流的论文结果。窗口 60 秒、每维 12 分箱、平滑带宽 0.5、阈值系数 k = 2.5。

| Accuracy | F1 | Recall | Precision |
|---:|---:|---:|---:|
| 99.50% | 88.37% | 82.61% | 95.00% |

整个目录可一起复制。模型计算代码、固定划分、原始 Parquet 压缩包和已保存的权重都随目录提供。运行使用本机 Conda 环境 enc-ratio-tqh-d（Python 3.12.16，CPU）。

## 在 VS Code 运行

打开本目录。在「运行和调试」选「复核论文结果」后按 F5，从已保存模型重新计算 9,919 条流的残差与预测。程序对照归档结果，输出完整测试集的四项指标。

要重新运行 675 组搜索，选「重新运行675组搜索」后按 F5。新运行写入 rerun_results 目录，以验证集 F1 选参，Accuracy 用于处理同分。输出目录内已有完成记录时，脚本会提示已完成。可用 run_search.py --output 新目录 指定另一次运行的位置。

| 文件或目录 | 用途 |
|---|---|
| run_search.py | 拟合、验证集网格搜索、固定配置评估 |
| verify_saved_model.py | 加载已保存模型、重算和复核指标 |
| phase_space.py、phase_space_refined.py、tail_preserving_model.py | 相空间特征、密度估计和离散计算 |
| complete_boundary_model.py | 时间窗边界修正 |
| corrected_model.py | 碰撞项及关联强度计算 |
| reference_density_model.py | 正常训练窗口计数基准 |
| experiment_support.py | 数据读取、固定划分核对、拟合和指标计算 |
| config/selected_model.json、results/selection.json | 最终配置、阈值与验证指标 |
| data/ | Testbed D 流级数据和固定 8∶1∶1 划分清单 |
| results/ | 论文模型、逐流预测、四项指标与 675 组搜索数据 |
| plot_grid_search.py | 用归档验证数据画图，需安装 Matplotlib，本机可用 pytorch Conda 环境运行 |

主要依赖为 NumPy 2.2.6、SciPy 1.18.1、pandas 2.3.3、PyArrow 21.0.0、scikit-learn 1.7.2 和 joblib 1.6.0。若在另一台电脑运行，请在 VS Code 选好该电脑的解释器并更新 .vscode 中的解释器路径。
