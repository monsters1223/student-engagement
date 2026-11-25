# 视觉参照与上下文门控：Colab操作

## 文件与步骤

1. My Drive根目录保留cmose_colab_bundle_v1.zip，上传cmose_context_gate_patch_v1.zip。
2. 用Colab打开cmose_context_gate_v1.ipynb，选择GPU，顺序运行。
3. 笔记本自动查找旧视觉最佳权重：My Drive/cmose_experiment_results/group_disjoint_visual_seed42_multiepoch_v1/best.pt，种子43/44同理。先按之前staged实验记录的SHA核验三个文件，再启动训练。若移动过目录，修改REFERENCE_STORE；本次补丁不含这些GPU最佳权重，原下载的历史结果ZIP也没有它们。不要用随机模型替代。
4. 先运行九组GPU小检查（每组8条train/16条val、2轮），通过后完整训练。
5. 输出存于My Drive/cmose_context_gate_v1/training/{42,43,44}/{full,half,learned}，最后下载cmose_context_gate_comparison_v1.zip，内含三个种子ZIP。
6. 中断后重新连接GPU，从第一个单元顺序执行，恢复最近完成轮次；未完成轮次重跑，完成组校验后复用。代码/输入/环境或GPU型号改变会拒绝混用；保留旧结果，将STORE改为新空目录重跑整组。

## 九组设置

| 设置 | 上下文幅度 | 作用 |
|---|---|---|
|full|固定1|重跑匹配的staged全强度对照|
|half|固定0.5|检查简单减小修正幅度|
|learned|每样本sigmoid门|检查动态调节能否超过固定幅度|

均使用冻结的同种子独立视觉最佳编码器和分类头（eval），仅训练上下文线性投影，以及learned组的386→1门。缺失分支按有效行计算，零占位或NaN不得影响预测。视觉特征128维，上下文投影均128维；门看视觉、两份屏蔽后上下文表示和两个mask。门权重及偏置初始0，g初始0.5。所有模式创建相同参数张量，起始权重指纹共享。

无上下文时直接保持原视觉logits，全部参数不接收该样本新增梯度；整批仅V时跳过优化器step并记录，与旧代码可能产生零梯度weight decay的行为分开声明。这也是重跑full对照的原因。无需重新训练视觉，但总成本需计入被复用的视觉预训练；元数据记录其轮数和更新数。

所有模式普通融合CE，无类别加权、重采样、熵平衡、蒸馏或单专家CE。train8180/validation1870，batch32，最多30轮，patience5，AdamW lr/wd均0.001，无调度；每轮完整train排列为default_rng(seed+零起始epoch)。选模按整体四类Macro-F1、BA、最早轮次，验证自然分布，无测试评价。每轮256批，实际优化器更新数排除全V批，二者分别记录。

保留每轮逐样本预测、冻结视觉预测、gate、自然mask/state、融合及视觉逐类指标、V/VAT/VA子集和gate按类分布、每批loss/梯度范数及有效上下文数。导出从每轮预测独立重算全部指标、训练顺序、选模和早停；核验冻结参考权重、best与resume一致性、分支优化器步数、各组共享初始化及对应参考预测。

## 怎样解释

先比较learned对half，再比较对full。若只优于full但不优于half，证据更支持降低固定强度，而非动态选择有用。看HD/DE/HE的P/R/F1、误报及支持数，避免整体小幅提高掩盖少数类损失。仅V保持是结构保证，不能宣称有上下文时也保证不退化。gate不是正确性概率或因果贡献。

本候选借鉴样本级门控思路，不是完整EMOE；可与已有EMOE结果比较，但两者结构/监督/训练阶段不同，不能作严格单因素归因。它首先是一个可解释实验候选，尚无性能或新颖性结论。

## 本地验证边界

模型和恢复测试覆盖旧staged有限输入输出一致、half与learned初始输出一致、无上下文视觉logits精确保留、冻结参数及masked NaN梯度、尾批、中断恢复和早停。

九组实际交付包检查使用必要真实小样本和明确标记的本地合成冻结参考，因为完整GPU参考权重仅在用户Drive。合成参考只在临时目录使用，full训练入口明确拒绝；它们不在交付包中、不作为研究结果。用户GPU小检查会用实际历史视觉权重并核对原预测。证据results/context_gate_delivery_v1/verification.json。完整训练由用户Colab执行。
