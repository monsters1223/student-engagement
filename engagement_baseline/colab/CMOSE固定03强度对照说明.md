# 固定g=0.3补充对照

## 运行

1. My Drive根目录保留cmose_colab_bundle_v1.zip，上传cmose_context_gate03_patch_v1.zip。
2. Colab打开cmose_context_gate03_v1.ipynb，选GPU，顺序执行。原始视觉权重仍从My Drive/cmose_experiment_results/group_disjoint_visual_seed{42,43,44}_multiepoch_v1/best.pt读取；移动过目录则改REFERENCE_STORE。三个权重先按已记录SHA校验。
3. 先三组小检查，再完整训练。本次只跑third固定0.3、种子42/43/44，不重跑之前九组。
4. 输出My Drive/cmose_context_gate03_v1/training；最后下载cmose_context_gate03_comparison_v1.zip，内含三个seed ZIP。
5. 中断后重新顺序运行恢复最近完整轮次，已完成组校验后复用。环境/GPU型号或输入代码变化时拒绝混用，请保留旧结果并更换STORE空目录重跑。

## 比较口径

本轮由上轮学习门的平均值约0.3启发，属于新一轮开发对照。只预先指定0.3，不搜索其他强度。固定0.3乘上下文修正，缺失分支按有效行处理；无上下文时gate0且精确保留视觉logits。冻结同种子视觉骨干和分类头；保留相同dummy门张量且不训练，使上下文投影初始化与原模型一致，测试已逐张量核对。

train8180/val1870，普通融合CE，batch32，max30，patience5，AdamW lr/wd均.001，无调度；选模按整体Macro-F1、BA、最早轮次。仅V全批跳过optimizerstep并记录，与上一轮相同。每轮保存预测、指标、gate及有效分支统计；验证自然分布，不用测试集。

返回后与已有learned/full/half逐种子比较。若固定0.3持平或更好，主要证据偏向强度缩放；即使learned三个种子都更好，也仅说明超过当前固定控制，不代表优于所有常数或已成立创新。继续检查HD/DE/HE的误报、召回和支持数。

## 本地验收边界

两个测试通过：独立0.3公式、旧新初始张量一致、缺失NaN不变/V-only精确保留、冻结参数；以及含尾批的中断恢复、早停、无上下文optimizer跳过。打包后三组真实小输入流程使用明确标记的临时合成冻结参照（真实完整权重仅在Drive）；合成参照不能用于完整训练，也不包含在交付包。证据results/context_gate03_delivery_v1/verification.json。完整GPU实验待用户运行。
