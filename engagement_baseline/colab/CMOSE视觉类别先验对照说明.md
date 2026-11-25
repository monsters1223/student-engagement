# 视觉类别学习：CE与训练期logit adjustment

## 本轮问题

34/45条HD验证样本没有上下文，冻结视觉的上下文门控无法改变它们。本轮把问题放回视觉分类阶段：相同模型下，改变训练类别竞争能否改善HD，同时控制误报和整体Macro-F1？logit adjustment是标准参照，不是已成立创新。

## 运行

1. My Drive根目录保留cmose_colab_bundle_v1.zip，上传cmose_visual_prior_patch_v1.zip。无需旧模型或其他结果包。
2. Colab打开cmose_visual_prior_v1.ipynb，顺序运行。优先选择GPU；无GPU时自动使用CPU，完整训练和结果核验均支持CPU，无需手改代码。CPU较慢。
3. 先六组小检查：42/43/44 × ce/la，每组8条train、16条validation、2轮；通过后运行完整训练。
4. 输出目录My Drive/cmose_visual_prior_v1/{cuda或cpu}/training/{seed}/{ce或la}。两种设备分开保存，同一比较六组尽量使用相同环境。
5. 最后下载cmose_visual_prior_comparison_v1.zip，内含seed42.zip、seed43.zip、seed44.zip。返回本地路径后核验比较。
6. 中断后从首单元顺序执行，完成组经校验跳过；未完成组恢复最近完整epoch，未完成epoch重跑。软件/GPU型号或代码变化会拒绝混用，保留旧输出并改STORE为新空目录整组重跑。不要用--smoke代替完整训练。

## 固定设置

- 六组：普通CE和LA，各seed42/43/44。重跑本轮匹配CE，而非仅与历史不同代码/环境基线比较。
- 同一CMOSEPilot visual：既有TCN/I3D输入、128维表征、线性四类头。视觉编码器与分类头均从相同随机初始化训练；不是冻结分类头，也不提新特征。
- 输入组隔离train8180、validation1870；既有train scaler复用。音频/文本数值不参与预测，只将自然可用性作为验证切片元数据导出。
- LA固定tau=1：pi由train计数[237,1477,5650,816]/8180计算。训练CE(raw_logits+log(pi),y)，验证及推理直接argmax(raw_logits)，不在推理时再次加减先验。小检查也使用完整train先验。
- batch32、AdamW lr/wd .001、max30、patience5、无调度，每轮256次更新（尾批20）；排列default_rng(seed+零起始epoch)。同种子初始化和顺序匹配。
- 按整体四类Macro-F1、BA、最早轮次选最佳。验证自然分布，保存每轮raw logits及原始CE，导出独立重算指标/原始CE/选模/恢复点和步数。无测试集评价。
- 不加上下文、门控、蒸馏、类别采样、阈值或序数损失，不搜索tau。

## 怎样读结果

比较各种子总体Macro-F1、HD P/R/F1、预测数/支持数/误报，以及DE/EG/HE是否受损。只升召回、却以精确率和总体明显下降为代价，不算解决问题。先形成一次正负结论，不再自动扫更多强度。若视觉阶段改进有证据，再决定接入既有上下文模块；不预先承诺标准方法必然有效。

## 本地验收范围

独立公式、tau0退化目标和梯度、原logits不被训练loss修改、视觉模型对音频/文本数值和mask变化不敏感、骨干及分类头实际更新、含dropout和尾批的中断恢复、早停和并列选模测试。实际基础包+更新包解压后六组CPU真实小样本流程核验来源/先验/共享初始化/每轮预测和logits/原始验证CE/最佳和恢复权重/优化器步数/文件导出；完成复用和损坏文件拒绝检查。

证据results/visual_prior_delivery_v1/verification.json。本地未跑完整训练。
