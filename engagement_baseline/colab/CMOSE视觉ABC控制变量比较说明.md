# CMOSE视觉A/B/C控制变量比较

在My Drive根目录保留原cmose_colab_bundle_v1.zip，上传新cmose_visual_contrastive_patch_v1.zip。在Colab打开cmose_visual_contrastive_v1.ipynb，选择GPU，从头顺序运行。无需旧模型权重。

笔记本先核对两个ZIP的SHA256，随后运行九组真实小检查（各8条train、16条validation、2轮）。检查失败会停止。通过后下一个单元启动完整训练；CPU只允许小检查，不会自动执行完整CPU训练。

完整训练为42/43/44 × ce/aug_ce/aug_supcon，共9组。每组固定30完整轮，没有patience早停，每轮8180训练样本、1870原始验证输入；batch32指原样本，两视图共64输入、尾批40输入。每组7680更新、490800训练视图。A为双原视图普通CE；B为双遮蔽视图CE；C与B相同增强，加0.1×SupCon。训练投影头128→128→64，仅C使用，推理丢弃。温度固定0.1，不搜索。

增强在标准化后对输入副本操作：每视图50%概率均匀遮一个有效OpenFace块，147维全置零并更新mask，至少保留一个有效块。I3D与剩余时序不变，不改变原缓存。此操作可能丢失关键线索，是否有效由B/A比较检验，不能提前承诺HD改善。

AdamW lr/wd=.001，float32，无scheduler、类别权重、重采样、ordinal、LA、MARC或上下文。普通CE与SupCon都训练原视觉骨干，三组共享原骨干/分类头初态和样本顺序，B/C共享增强。与历史单视图CE有训练路径差异，必须用本轮A比较。匹配主干视图/更新/轮数，额外投影计算单独记录，不声称等FLOPs。

按每轮原始validation四类Macro-F1、BA、最早轮次选best；不使用test。保留各轮原始logits、指标、顺序/遮蔽摘要、CE/SupCon、逐类正对计数、耗时/峰值显存、最佳与恢复权重及来源SHA。音频/文本状态只作自然切片报告，不进入视觉预测或增强。

默认输出My Drive/cmose_visual_contrastive_v1/cuda。每轮验证后保存恢复点；中断后从首单元重新运行，会核验已完成组并恢复未完成组最近完整轮。未完成轮重跑。环境、GPU、源码、配置或已完成文件发生变化会拒绝接续；需保留原目录，为全部组选择新的空STORE，不删除旧证据。不要在Colab里临时改参数。

全部九组结束后，笔记本核验并生成配对差值、总体与HD P/R/F1/误报、DE/HE表现及均值±样本SD，下载cmose_visual_contrastive_comparison_v1.zip。外层3个seed ZIP，每个22成员，含全部逐轮预测和检查点。请将返回包交回本项目核验，再决定研究结论。少数类正对可能仅来自同样本另一视图，日志会明确记录。

停止线：九组固定预算只跑一次，保留负结果，不追加温度/遮蔽/权重网格，不按某个种子选结论。非有限loss/梯度、ID或指纹不一致立即停止，不能自动换参数。总体三种子配对均升且平均HD F1不降才作进一步验证优先候选，仍报告误报及其他类别代价。验证集已有重复开发边界，无显著性或新颖性承诺。

本地核验入口：tools/check_visual_contrastive_delivery.py；返回结果入口：tools/audit_visual_contrastive_download.py <返回ZIP路径>。完整训练由用户在Colab完成，本地不跑全量训练。
