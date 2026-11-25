# DAiSEE Colab视觉基线实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 交付可恢复、可独立复核的DAiSEE视觉三种子类别平衡对照。

**Architecture:** 冻结逐帧外部编码器并缓存32帧特征，训练统一时序头，比较CE、weighted、sampler。数据与评价规则沿用v1。

**Tech Stack:** Python、PyTorch、OpenCV、NumPy、Colab/Drive；外部骨干与库版本尚待来源核实。

**Spec:** `DAiSEE_第三步_Colab视觉训练方案_v1.md`（项目根目录）。状态为方案提案，未开始训练入口实现。

## Global Constraints

- 完整GPU实验由用户在Colab运行，本地仅必要小样本检查。
- train/validation/test=5357/1429/1784；开发期间不评价测试。
- 固定实际解码32帧及协议空间变换；不增强、不静默丢样本。
- 种子42/43/44；四类Macro-F1选模，BA打破并列，仍并列保留最早。
- 9组对照的共同预算见Spec第5节；编码器候选仍须核实后冻结。

## Review Focus

- 断点对应不同权重或清单：来源不符时拒绝恢复。
- 解码图像数不同或CRC失败：报ID并中止，不能悄悄少样本。
- 冻结骨干BN变化：参数和buffer都保持，重复提取一致。
- 重采样稀有类反复出现：报告实际计数，不把期望概率说成严格配额。
- 早停后恢复：输出最佳模型而非最后模型，恢复结果与连续训练一致。

## Task 1：固定骨干并生成可恢复缓存

Files：拟新增 `24_prepare_daisee_features.py`、`daisee_visual.py`、`configs/daisee_visual_v1.json`、`tests/test_daisee_features.py`。

- [ ] 核实外部权重来源、许可及版本，记录精确标识与SHA256，完成模型配置冻结。
- [ ] 以合成数据先覆盖错来源拒绝、冻结BN、缺帧报错和分片中断恢复。
- [ ] 实现逐成员哈希核验、冻结帧采样、FP32特征缓存与分片索引；复用18入口的空间变换语义。
- [ ] 小样本核对32×512、ID和索引一致、相同样本重提取一致；不本地全量缓存。

## Task 2：训练与独立复核

Files：拟新增 `25_train_daisee_colab.py`、`tools/verify_daisee_results.py`、`tests/test_daisee_training.py`。

Interfaces：读取Task1的指纹化缓存/配置；每组输出effective_config、history、best/last checkpoint、validation_predictions与metrics。

- [ ] 用合成特征先验证仅train类权重、sampler概率、168次完整轮更新、同种子初始权重配对、最佳轮次和中断恢复。
- [ ] 训练入口实现三设置及三种子，复用既有四类指标和选模规则；禁止训练入口读取测试特征。
- [ ] 独立复核预测ID与标签、重算每组指标及ddof=1聚合，检查配置/缓存来源；人为改动一行预测应被发现。

## Task 3：Colab交付

Files：拟新增 `colab/daisee_visual_v1.ipynb`、`colab/daisee_visual_bundle_v1.zip`。

- [ ] 封装Drive路径、磁盘/源ZIP检查、一次本地复制、特征提取、smoke、9组训练、恢复与下载步骤。
- [ ] 解包到隔离临时目录，检查文件完整、相对路径可用及无数据/权重混入；Notebook语法和调用参数与入口一致。
- [ ] 交付后用户在GPU先跑8/16条2轮smoke，取得吞吐和资源数据后再运行9组。收回结果独立复核并更新研究记录。

自审：Spec的数据边界、资源估算、类别机制比较和最终测试约束均已对应上述任务；没有把尚未核实的骨干或尚未运行的GPU检查记为完成。
