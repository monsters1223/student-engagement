# 作者代码、数据包与参数核对

核对日期：2026-11-02。本说明补充06/07操作说明中“参数为本地选择”的适用范围，不改变已有模型、缓存或结果。

## 本地实际文件

已递归检查 `D:\CV论文\engagement_baseline\data`，包括被Git忽略的文件。当前该目录只有cmose_raw_data、cmose_audit、cmose_cache三个子目录。

cmose_raw_data中的作者发布文件为：

| 文件 | 用途 |
|---|---|
| final_data_1.json | I3D向量、标签和数据划分 |
| secondFeature.zip | OpenFace逐帧CSV特征 |
| new_bert_ac_dict.json | 预提取BERT及声学汇总特征，尚未完成本地质量检查 |
| label_results_w_audio_final.json | 语音/声学元数据，尚未完成本地解析 |
| README.md | 数据格式说明 |

secondFeature.zip共12201个条目，未发现.py、.ipynb、YAML等训练代码或配置；其有效数据为CSV，另有目录和macOS元数据。README也没有给出TCN分块数和网络配置。

因此这个路径下当前可见的是**作者数据包**。作者确实另有公开训练代码仓库。此结论只针对当前实际可读取的本地文件，不代表用户没有在其他位置下载代码。

## 作者已经明确给出的设置

以下来源均为2026-11-02核对的公开版本。

| 范围 | 参数 | 数值/位置 |
|---|---|---|
| 论文5.1正式训练 | optimizer | AdamW |
| 论文5.1正式训练 | batch size | 256 |
| 论文5.1正式训练 | weight decay | 0.001 |
| 论文5.1正式训练 | epochs | 1200 |
| 论文5.1正式训练 | learning rate | 0.0005，以余弦调度降至0.0000005 |
| 论文/公开MoCoRank代码 | momentum、pool size | 0.999、2048 |
| 作者ResNet-TCN | 输入/隐藏通道 | train.py传入ResnetTCN(128,128,output_dim) |
| 作者ResNet-TCN | TCN层级 | model.py中channel_sizes=[n_hidden]*8 |
| 作者ResNet-TCN | kernel size、dropout | 7、0.25 |
| 作者main.py当前运行示例 | backbone、loss | ResnetTCN、cbloss_ce |
| 作者main.py当前运行示例 | epochs、batch、weight decay | 400、8、0.1；不等于论文5.1设置 |

来源：[论文5.1](https://arxiv.org/html/2312.09066v2#S5.SS1)、[model.py](https://github.com/JasonWUCHI/CMOSE/blob/main/model.py)、[train.py](https://github.com/JasonWUCHI/CMOSE/blob/main/train.py)、[main.py](https://github.com/JasonWUCHI/CMOSE/blob/main/main.py)。

## 为什么06/07还写“本地选择”

已核对的model.py定义ViViT和ResNet-TCN；ResNet-TCN从原图像帧计算ResNet特征，再接TCN。我们正在重建的则是论文OpenFace分块统计+I3D引导注意力+拼接主干。两者的输入、聚合及分支不同。

当前未在所核对的论文正文/补充材料及公开代码中找到该OpenFace/I3D主干的完整类，以及与该主干明确对应的分块数T、TCN通道/层级/卷积核/dropout和全部MLP中间维度。

所以应写成：**作者公开了训练代码与部分参数；OpenFace/I3D主干的完整配置在当前核对材料中仍不完整。** 不能写成“作者没有公布参数”，也不能直接把ResNet-TCN的128/8/7/0.25当作该主干已经确认的配置。

目前06/07的T20、C64、3层级、kernel3、dropout0.2是用于主干接通检查的本地设置。07只检查32条训练样本的3次更新，未产出正式测试结果。配置文件中的unpublished_parameters字段应结合本说明理解为“当前未取得该目标主干对应配置”，不代表这些参数在作者所有模型里都没有出现。

后续正式复现优先采用可确认且适用于目标模块的作者设置；未确认项独立列明。找到另一份完整源码或作者说明后，应核对版本，再另立配置与缓存版本，不静默改写已有结果。

## 补充材料、ratings与.gitattributes的进一步核对

用户提供的补充材料截图包含行为/专家评分表，以及输入特征形状表。它明确了gaze8、pose6、AU35、I3D1024等输入维度，但没有列出目标主干的分块数T、TCN通道数或层数。音量/音高的n、m是随语音长度变化的序列长度，不是分块数T。专家的行为评分是标注依据，不是网络层数、训练超参数或模型连续输出的逐样本真值。

2026-11-02通过作者Hugging Face公开仓库实际读取：

- [ratings/video_19-rater7.json](https://huggingface.co/datasets/cwuau/CMOSE/blob/main/ratings/video_19-rater7.json)：138444字节、211个顶层片段记录。
- [ratings/video_18-rater7.json](https://huggingface.co/datasets/cwuau/CMOSE/blob/main/ratings/video_18-rater7.json)：802728字节、247个顶层片段记录。
- [.gitattributes](https://huggingface.co/datasets/cwuau/CMOSE/blob/main/.gitattributes)：Git LFS文件匹配规则，未列模型配置。

两份ratings抽查记录均含clipIdx、起止帧/时间、people，以及人物name、category、position、note等字段，属于人工标注记录。rater指标注者，不能据此当作学生身份编号；人物画面位置也不是跨会话身份映射。当前未在这些材料中取得所缺的目标主干配置。

ratings值得保留用于后续核查标注分歧/一致性；使用前应完成与发布样本的ID及时间对齐，不能直接替换目前最终标签。抽查没有下载整个ratings目录，也没有改动既有标签、配置或缓存。
