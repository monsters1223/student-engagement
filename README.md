# CMOSE 学生参与度识别实验

本仓库收录计算机视觉课程报告的实验实现。给定一个线上演讲辅导片段，模型使用 CMOSE 发布的 OpenFace 面部行为特征和 I3D 视频特征预测四级参与度。课程实验从预提取特征开始。报告中的 DAiSEE、CASED 等数据集用于调研，仓库历史中保留了其他数据集的准备脚本。

## 报告与代码对照

以下路径均相对于 `engagement_baseline/`。脚本编号记录开发顺序，读者可以从关心的实验直接进入。

| 问题 | 入口 | 比较内容 |
| --- | --- | --- |
| 哪些样本有可用的视觉输入？ | `02_inspect_cmose.py`、`03_audit_cmose_csv_quality.py`、`04_prepare_cmose_openface.py`、`06_prepare_cmose_visual.py` | 核查片段标签和特征，构建 OpenFace 与 I3D 输入 |
| 如何划分数据、避免同组泄漏？ | `17_freeze_data_protocol.py`、`18_prepare_baseline_inputs.py`、`22_train_cmose_group_disjoint.py` | 生成划分清单，按固定协议构造训练与评估输入 |
| 增强与时序信息有帮助吗？ | `37_train_visual_contrastive.py`、`38_prepare_frame_order.py`、`39_train_frame_order.py` | 比较遮蔽与监督对比损失，再比较分块统计、段内有序和乱序输入 |
| 两路视觉信息如何融合？ | `40_train_low_engagement.py`、`41_train_low_stability.py`、`cmose_low_engagement.py` | 比较联合训练与独立训练两个分类器后平均四类预测概率 |
| 结果是否依赖随机种子？ | `tools/analyze_low_stability.py`、`tools/verify_low_stability_runs.py` | 比较三个种子的验证结果，并检查低参与子类的变化 |

## 先运行一个无需数据的检查

以下命令从仓库根目录执行，示例使用 PowerShell 和 Python 3.11。CPU 版 PyTorch 足以运行下列测试。

```powershell
cd engagement_baseline
python -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install -r requirements-data.txt
.\.venv\Scripts\python -m unittest discover -s tests -p "test_low_engagement.py"
.\.venv\Scripts\python -m unittest discover -s tests -p "test_low_stability.py"
.\.venv\Scripts\python -m unittest discover -s tests -p "test_reliability_probe.py"
```

这些测试使用构造的输入检查模型分支、指标与分析逻辑。正式训练需要按实验配置准备数据，并使用支持 CUDA 的 PyTorch 环境。

## 数据与训练

从 [CMOSE 作者发布页](https://huggingface.co/datasets/cwuau/CMOSE) 获取特征与标签，按发布方要求使用和引用。这里的两路视觉输入来自同一片段。OpenFace 描述面部行为随时间的变化，I3D 提供片段级视觉表示。

分组划分含训练 8,180 段、验证 1,870 段、测试 1,846 段。训练入口会核对缓存、样本标签和划分。复核历史运行还需要对应版本的视觉、音频文本及 pilot 输入缓存、冻结的协议清单，以及验证集边界核查表。后两个种子的完整训练另需质量清单及种子 42 的参考运行包，以校验运行环境。公开代码可以直接运行上面的单元测试；完整复跑需要先取得或重建这些实验材料。具体文件名见训练入口中的 `CODE`、`BOUNDARY`、`QUALITY` 及下列配置。

| 实验 | 配置 | 运行示例（从 engagement_baseline 执行） |
| --- | --- | --- |
| 种子 42 | `configs/cmose_low_engagement_pilot_v1.json` | `python 40_train_low_engagement.py --model coupled --device cuda --output results/local_seed42` |
| 种子 43、44 | `configs/cmose_low_stability_v1.json` | `python 41_train_low_stability.py --seed 43 --model openface --device cuda --output results/local_stability` |

每个种子分别运行 `coupled`、`i3d` 和 `openface`。前者同时使用两路输入，后两者单独训练，按同一片段对齐预测后等权平均。每个模型的训练历史、最佳轮次和预测文件保存在指定输出目录。配套的 Colab 笔记本和运行说明位于 `colab/`。

## 如何解读结果

四分类保留 HD、DE、EG 和 HE 四个标签。评估低参与识别时，将 HD 与 DE 作为正类，两类预测概率之和作为低参与分数。AP（平均精确率）衡量模型能否把低参与样本排在前面。低参与 F1 则衡量在固定阈值 0.5 下，预测精确率与召回率的平衡。

| 三个种子的验证集均值 | 低参与 AP | 低参与 F1 |
| --- | ---: | ---: |
| M0，两路视觉特征联合训练 | 61.23% | 54.68% |
| M1，两个独立分类器的概率等权平均 | 64.86% | 58.33% |

验证集中有 45 个 HD 片段。按种子 42、43、44 排列，M0 将其中 30、30、34 段判为低参与，M1 对应为 33、33、29 段。均值上的收益没有在三个种子的 HD 子类上同时出现。这里报告的是按验证集低参与 AP 选模所得的验证结果。
