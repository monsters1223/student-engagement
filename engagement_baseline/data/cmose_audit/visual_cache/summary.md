# CMOSE视觉主干输入缓存

原始样本12197；I3D缺失295；联合可用11896。

| 协议 | train | validation | test |
|---|---:|---:|---:|
| official_available_joint_visual | 8567 | 2138 | 1191 |
| full_csv_overlap_filtered_joint_visual | 8567 | 2132 | 1189 |

输入为[B,147,20]分块统计、[B,1024] I3D、[B,20]有效块标记。
空I3D行存储占位0但不进入联合可用协议；训练必须使用显式indices，不能直接使用全部行。
此步骤不拟合标准化、不训练模型。T及空块处理等本地选择见论文实现清单。
后续与MLP公平比较需在相同联合可用样本上重跑MLP。
