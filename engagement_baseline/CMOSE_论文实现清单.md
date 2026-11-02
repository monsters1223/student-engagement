# CMOSE 论文到代码的实现清单

更新：2026-11-02。起步阶段已提交为 `97a1efd`，包含04缓存和05统计MLP；它不是完整CMOSE复现。

## 来源与采用原则

- [论文 v2](https://arxiv.org/html/2312.09066v2)，重点为4.2、4.3、5.1节。
- [作者 model.py](https://github.com/JasonWUCHI/CMOSE/blob/main/model.py)、[data.py](https://github.com/JasonWUCHI/CMOSE/blob/main/data.py)、[main.py](https://github.com/JasonWUCHI/CMOSE/blob/main/main.py)，2026-11-02核对。
- [作者 train.py](https://github.com/JasonWUCHI/CMOSE/blob/main/train.py)、[loss.py](https://github.com/JasonWUCHI/CMOSE/blob/main/loss.py)，用于识别MoCoRank文字与代码的差异。
- [TCN 原作者实现](https://github.com/locuslab/TCN/blob/master/TCN/tcn.py)，仅作为因果空洞残差卷积结构参考。

作者当前公开model.py提供ResNet-TCN和ViViT，已明确给出部分模型参数，但在已核对版本中未找到论文OpenFace/I3D融合主干，且导入的TCN模块未随仓库提供；data.py读取原视频。不能把该仓库直接当成本地特征包的完整训练入口。正文给出的公式作为重建依据，未确认属于该主干的细节明确标注本地选择，后续找到作者说明时再建立新版本。作者ResNet-TCN参数和论文训练参数逐项列于[作者代码与参数核对](CMOSE_作者代码与参数核对.md)；“未确认目标主干配置”不等于“作者没有给出任何参数”。

## 实现与验收

| 部件 | 依据/目标 | 本地落实与验收 |
|---|---|---|
| 样本与标签 | 四类HD/DE/EG/HE，有序 | 保留发布12197条；与论文12193差异未解；按ID对齐 |
| OpenFace | gaze8+pose6+AU35=49 | 复用04逐帧缓存及valid_mask，顺序不变 |
| 短片段扩展 | 不足250帧时重复至超过250帧 | 重复原帧索引及掩码，不把失败帧压缩成连续时间 |
| 分块统计 | 每块min/max/variance，输出[147,T] | 保持时间块顺序；variance使用ddof=0；不是05整段mean/std/min/max |
| T和分块边界 | 正文没有固定T及余数分配细节 | 首版T=20，np.array_split分配余帧；这是本地选择 |
| 无效帧/空块 | 正文未完整说明 | 块内只统计valid帧；空块统计0且显式mask；注意力排除空块 |
| 数值精度 | 缓存已为float32 | 分块累积用float64，但来源是04量化后的float32；不声称与源CSV双精度逐位相同 |
| TCN | [B,147,T]→[B,C,T] | 首版C=64、3个残差块、kernel3、dilation1/2/4、dropout0.2；每块两次因果卷积+weight norm；配置为本地选择 |
| I3D | 1024维预提取向量 | 流式读final_data_1.json，核对ID/标签/split、维度与有限性；295条空向量不伪造为真特征 |
| 联合可用协议 | 输入同时具备OpenFace和I3D | 在04两套协议上取联合可用交集，保存新名字、索引、排除原因；不能冒充原MLP样本集合 |
| 标准化 | 原文细节不足 | 分块通道按训练集有效块拟合；I3D按训练样本拟合；验证/测试只变换；空块变换后置0 |
| I3D引导注意力 | MLP1(I3D)与TCN各时刻点积，时间softmax | MLP1两层，中间dropout；空块softmax概率为0，剩余和为1 |
| 高层向量 | 时序特征按注意力加权和 | 输出[B,C]，验证形状和梯度 |
| I3D拼接分支 | MLP2(I3D)→[B,C]，与高层向量拼接 | MLP2两层、中间ReLU；拼接输出[B,2C] |
| 评分头 | 特征/权重归一化、无bias，标量[-1,1] | 实现NormedScore及-0.5/0/0.5阈值；阈值相等归上一区间为本地约定 |
| 普通CE对照 | 同一主干，四类logits | 单独线性分类头，先检查前向、反向和更新；不是MoCoRank |
| MoCoRank | 在线网络+动量网络+FIFO score pool+Multi-Margin Loss | 已实现并通过08真实训练批次检查；动量0.999、pool2048；池只能来自训练集、入池detach |
| margin | 标签距离与嵌入cosine相似度共同决定 | 已对同类、正反有序、距离1/2/3及梯度归属做功能测试 |
| 池初始化/更新顺序 | 正文描述以四类三元组初始化，再循环更新 | 与公开实现有差异，见下表；正式实现必须固定版本，不能混用 |
| 正式训练 | 正文AdamW、batch256、wd1e-3、1200epoch、lr5e-4→5e-7余弦 | 09已接完整数据训练，共同协议三方法×三种子；增加每轮验证、patience30早停，非全部设置精确复现 |
| 选模与评价 | Acc、AvgAcc；本地另报Macro-F1 | 正式实验固定filtered验证选模；测试只在选模后评估，不照搬公开main.py每20轮查看测试的行为 |
| 多模态阶段 | 先视觉，冻结视觉再加语音/声学 | BERT/声学/9GB文件尚待检查，不阻塞视觉主干 |
| 泛化与创新 | 可重复比较与消融 | 同样本/同训练协议比较；多seed及第二数据集尚未完成 |

## 当前交付的范围

06/07阶段用06构建分块/I3D缓存，用07执行训练集真实批次的前向、反向、参数更新检查，标量评分头与CE头分别独立验证。后续08已接MoCoRank真实训练批次检查，09已接MLP/CE/MoCoRank的完整数据训练与统一测试流程。阶段设置、输出和差异决策见[MoCoRank与联合协议训练说明](CMOSE_第六步_MoCoRank与联合协议训练说明.md)。

后续公平比较MLP与新主干时，必须在联合可用协议上重跑MLP，不能直接用05原来的1219条测试成绩比较。

## MoCoRank正式实现前必须处理的论文/代码差异

以下是2026-11-02逐行核对所得；视觉主干检查不依赖这些选择。

| 项目 | 正文 | 当前公开代码 | 后续处理 |
|---|---|---|---|
| 损失聚合 | 全部batch×pool配对取均值 | loss.py分别对标签距离0/1/2/3求均值，再相加 | 两者权重不等价；默认按正文，代码版本单列对照 |
| cosine margin梯度 | 公式依赖两个embedding，未明确是否截断梯度 | loss.py在no_grad中算cosine | 必须在配置里明确detach策略并测试，不能默默改变 |
| 初始池 | 描述四类样本的score/embedding/label三元组 | train.py使用四类中心分数-0.75/-0.25/0.25/0.75，embedding全0 | 真正训练样本初始化和人工初始化要区分记录 |
| 更新时点 | 图示文字为在线更新、动量编码/入池、EMA | train.py先EMA，再q/k前向、算loss、入池；main.py随后backward/step | 选择并记录一种完整顺序，不能拼接不同时点的状态 |
| 不整除pool的批次 | 正文FIFO队列 | train.py遇到pool长度不被batch整除直接不入池 | 实现支持尾批与回绕的FIFO，测试覆盖；作为明确修正记录 |

上述差异现已落实为配置：主实验全配对均值、detach margin、真实训练样本初始化，以及EMA前置/预更新key值延后入池；FIFO支持尾批和回绕。另实现分组均值之和用于数值测试。完整规则见第六步说明。06/07原有CE三步检查不采用MoCoRank更新策略。
