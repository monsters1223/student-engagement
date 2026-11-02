# 相同联合可用样本上的三种子比较

预声明种子：[42, 43, 44]。表中为均值±样本标准差（ddof=1），单位%。
全部模型均先在filtered验证集选定；随后各自只对官方联合测试超集推理一次，filtered结果由同一预测切片。

| 协议 | 方法 | N | Accuracy | AvgAcc | Macro-F1 |
|---|---|---:|---:|---:|---:|
| official_available_joint_visual | mlp | 1191 | 72.46±0.15 | 43.38±0.75 | 47.10±0.90 |
| official_available_joint_visual | ce | 1191 | 74.70±0.49 | 56.41±0.54 | 59.39±0.39 |
| official_available_joint_visual | mocorank | 1191 | 60.57±21.69 | 47.07±5.37 | 46.90±11.56 |
| full_csv_overlap_filtered_joint_visual | mlp | 1189 | 72.50±0.15 | 43.27±0.76 | 46.98±0.92 |
| full_csv_overlap_filtered_joint_visual | ce | 1189 | 74.74±0.49 | 56.36±0.55 | 59.33±0.39 |
| full_csv_overlap_filtered_joint_visual | mocorank | 1189 | 60.56±21.78 | 46.94±5.44 | 46.71±11.64 |

共同训练集类别数HD/DE/EG/HE：[245, 1566, 5934, 822]。
MLP仅使用196维OpenFace统计；CE和MoCoRank共享重建的OpenFace/I3D主干，因此只有CE/MoCoRank更接近训练机制消融。
主实验采用论文全配对均值、代码式detach margin和EMA时点、真实训练样本初始化。与公开代码逐距离求均值之和等差异见操作说明。
使用验证Macro-F1每轮选模及patience30早停；不等同于论文固定1200轮全部设置的精确复现。
这三组种子是初步稳定性检查，不构成显著性或创新结论；第二数据集、跨学生评估、BERT/声学尚未完成。
