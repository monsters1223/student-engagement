# MoCoRank实现与相同联合协议上的训练

本阶段延续06/07，保留已有OpenFace和visual_v1缓存。BERT、声学和第二数据集未加入。

## 1. 本次实现的组件

- `cmose_mocorank.py`：Multi-Margin Loss、动量网络、可保存恢复的FIFO池。
- `cmose_joint_training.py`：相同样本的数据加载、训练专属标准化、训练/验证、断点恢复。
- `cmose_training_io.py`：原子保存与Windows短暂文件占用的有限重试。
- `08_check_cmose_mocorank.py`：只用真实训练样本检查三步MoCoRank更新。
- `09_train_cmose_joint.py`：MLP、视觉CE、视觉MoCoRank，各运行42/43/44三个种子；全部选模后统一测试。
- `configs/cmose_joint_training_v2.json`：正式配置。配置与代码在测试前固定，文件指纹写入报告。

## 2. 论文与公开代码差异如何处理

| 项目 | 主实验采用的规则 | 原因和边界 |
|---|---|---|
| loss归约 | 全部batch×pool配对取均值，`pair_mean` | 对应论文公式；另外实现`gap_mean_sum`，与公开代码的按标签距离分组均值之和做独立数值测试。本轮正式实验不混用两者 |
| margin数值 | 标签距离1/2/3分别使用0/0.5/1.0加上0.25×(cosine+1) | 同类采用分数差绝对值；异类采用有序hinge惩罚 |
| cosine梯度 | `detach_margin=true` | 采用公开代码no_grad行为；保留可测试的false分支。主实验不是正文所有未说明细节的唯一可能解释 |
| 初始池 | 2048项，由训练集每类有放回抽512项，经动量网络得到真实分数/embedding | 不使用公开代码的人工类中心分数和全零embedding；所有入池ID必须属于训练集 |
| 动量网络 | 初始复制在线参数；EMA系数0.999；永久eval、无梯度 | 当前主干无BatchNorm；非参数buffer明确复制，不由反向传播更新 |
| 顺序 | EMA→在线/动量前向→用旧池算loss→backward→optimizer.step→写入预更新key输出 | EMA和key前向时点沿用公开实现；入池放在backward后，仍使用之前得到的key值，避免可变buffer影响反向传播 |
| FIFO | 任意批次、尾批、回绕、批次超过容量均可处理 | 修复公开实现遇到容量不被batch整除就跳过入池的行为 |
| 选模 | 每轮只评价filtered验证集，Macro-F1严格提升才换最佳权重 | 平分保留更早epoch；测试数据不进入优化器、标准化或池 |
| 测试 | 9个模型全部选定后，各自只推理一次1191条官方联合测试超集 | 1189条filtered测试结果由同一预测切片，不另训练或另选模型 |

这是明确记录的重建基线，不等同于作者所有源码行为的逐项照搬。来源为[论文4.3/5.1](https://arxiv.org/html/2312.09066v2)、[用户复制仓库版本23a56b7](https://github.com/monsters1223/CMOSE/tree/23a56b73af5c99a9c463a15483ed5444f9f22907)以及此前记录的作者仓库。

## 3. 先运行08

PyCharm解释器保持`D:\miniconda3\envs\engagement\python.exe`。右键运行`08_check_cmose_mocorank.py`。

它只用8567条训练数据拟合标准化，用训练样本初始化四类平衡池，再从训练集每类取8条构成32条检查批次。三步损失为0.569251、0.542651、0.523961，池长度始终2048，指针依次32/64/96。在线参数更新，key无梯度且维持eval。没有验证/测试推理。

当前检查输出：`D:\CV论文\engagement_baseline\results\cmose_mocorank_check_v3\report.json`。同指纹再次运行会校验复用。

## 4. 运行09进行完整数据训练

右键运行`09_train_cmose_joint.py`，无需参数。它会顺序训练三种方法×三个种子，总共9组：

| 方法 | 输入 | 输出/损失 |
|---|---|---|
| MLP | OpenFace整段196维统计，196→128→4 | 普通四类交叉熵 |
| CE | 与06/07相同的分块统计+I3D重建主干 | 普通线性四类头+交叉熵 |
| MoCoRank | 与CE相同的视觉主干 | 归一化标量头+MoCoRank |

三种方法使用同样的8567条训练、2132条验证样本；官方联合测试1191条，filtered联合测试1189条。MLP没有I3D输入，因此MLP到视觉主干的变化包含输入信息/结构差异；CE与MoCoRank的比较更接近训练机制对照。这里的CE没有启用论文表中的类别重采样，不能冒充Class Sampler+CE。

共同训练参数：CPU、4线程、AdamW、batch256、lr0.0005、weight decay0.001、余弦最低lr0.0000005、最多1200轮。使用每轮验证和patience30早停，属于本地明确增加的规则。三个种子预声明为42/43/44，不根据测试成绩挑种子或调参。不启用Center Loss。

训练日志只显示训练loss和验证指标。不同损失函数的loss数值不能直接比较，正式比较看固定测试指标。

结果目录：`D:\CV论文\engagement_baseline\results\cmose_joint_training_v2`。

主要文件：

- `plan.json`：固定配置、代码/输入指纹、9组任务、运行时Git状态。
- `preprocessing.json`：只由训练数据拟合的视觉/MLP标准化参数。
- 每个方法/种子下的`training_history.csv`、`training.json`、`best_model.pt`。
- 每个方法/种子下的`evaluation.json`、`predictions_test.csv`、`per_class_test.csv`。
- 根目录的`comparison.csv`和`summary.md`：所有种子的均值±样本标准差（ddof=1）。不是最好种子的成绩，也不代表已经通过统计显著性检验。

## 5. 中断、恢复与重复运行

每轮交替保存`last_0.pt`和`last_1.pt`，再原子更新`resume.json`指针。恢复内容包括在线/动量模型、FIFO、优化器、调度器、最佳权重、历史、Python/NumPy/Torch及DataLoader的随机状态。

训练中断后，保持代码/配置/缓存不变，再次运行09即可从最后完整轮恢复。完整训练会复用，已有测试预测会校验复用，不会反复测试。改变代码或配置会拒绝混用，需要新输出目录。

命令行分阶段执行也可用：

```powershell
& 'D:\miniconda3\envs\engagement\python.exe' -X utf8 'D:\CV论文\engagement_baseline\09_train_cmose_joint.py' --phase train
& 'D:\miniconda3\envs\engagement\python.exe' -X utf8 'D:\CV论文\engagement_baseline\09_train_cmose_joint.py' --phase evaluate
```

第二条要求9组训练全部完成，才会进入测试。默认不带phase会先全部训练，再测试。

首次开发运行遇到Windows替换resume.json时的短暂文件占用，因此加入有限重试并保存v2。早期检查v1/v2和未完成正式v1目录保留用于排错，不是有效模型对比结果；它们没有测试集推理。

## 6. 验证和研究边界

全项目73项功能测试通过：含13项损失/动量/FIFO测试、6项训练集成测试、2项原子IO测试。训练集成测试验证三种方法在Dropout及非整除尾批下，中断恢复与连续训练得到完全相同的权重和历史；另检查最佳权重恢复、旧指纹拒绝、测试超集单次推理及子集复用。

运行`10_audit_cmose_joint_results.py`可以从保存的预测独立复算全部9组混淆矩阵、Accuracy/AvgAcc/Macro-F1及三种子均值/标准差，核对首个最佳验证轮次、选模先于测试、初始化池和最终池中的训练ID。本次9组核验全部通过，报告为`data/cmose_audit/mocorank_implementation/results_verification.json`。09重复运行也已验证可复用完整训练和评价结果，不重新推理模型。

两套联合协议仍不是跨学生评估。视觉主干的T/宽度等是明确的本地设置，数据版本与论文也有差异。此阶段结果是重建基线的初步三种子实验，不能直接等同原论文数值或据此宣称新方法优势。BERT/声学、第二数据集与模型创新仍待后续。

## 7. 2026-11-03已完成的首轮结果

以下为共同filtered测试集1189条上的三种子均值±样本标准差，单位%。完整双协议结果见`results/cmose_joint_training_v2/summary.md`。

| 方法 | Accuracy | AvgAcc | Macro-F1 |
|---|---:|---:|---:|
| MLP | 72.50±0.15 | 43.27±0.76 | 46.98±0.92 |
| 视觉CE | 74.74±0.49 | 56.36±0.55 | 59.33±0.39 |
| 视觉MoCoRank | 60.56±21.78 | 46.94±5.44 | 46.71±11.64 |

CE当前最好且种子波动较小。MoCoRank没有超过CE，种子42的Macro-F1为33.27%，43/44为53.49%/53.38%；不能删除较差种子后宣称方法有效。机制功能测试通过与复现论文性能是两件事，当前尚未取得原文的性能收益。

后续优先用验证数据分析种子42的分数分布，预先声明公开代码式归约/池初始化的消融，再做新实验；当前测试结果只作最终报告，不据其调阈值或挑配置。本轮05式MLP的样本集合和训练设置都变化了，也不能直接与旧05成绩作收益比较。
