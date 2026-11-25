# 现有视觉模型：训练集与验证集诊断

## 为什么做

LA固定tau1已在全部种子降低整体和HD F1，执行停止线：不扫tau、不接上下文、不追加新损失。此前只有训练整体loss，没有HD训练集指标，无法区分训练拟合与验证泛化问题。本次对已经选定的六个最佳模型只推理一次train/validation，不训练线性探针，也不做新一轮选模。

## 操作

1. My Drive根目录保留cmose_colab_bundle_v1.zip，上传cmose_visual_fit_diagnosis_patch_v1.zip（约6MB，已含六模型）。
2. Colab打开cmose_visual_fit_diagnosis_v1.ipynb，顺序运行；GPU可用则GPU，否则CPU，无需手改。此次CPU只是推理，通常比重训省资源，但不保证具体耗时。
3. 先每模型8条train、8条validation小检查，再完整train8180/validation1870诊断。
4. 下载visual_fit_diagnosis.zip，Drive目录cmose_visual_fit_diagnosis_v1/{cpu或cuda}。
5. 中断可重新顺序运行，只重新推理，不改模型权重。旧训练和其他诊断结果不变。

## 输出及解释

使用固定的CE/LA、42/43/44最佳checkpoint，全部数据都在eval/inference_mode下推理，关闭dropout；验证输出先重放校对原导出。每个split保存raw logits、预测、自然mask/state，以及逐类PRF/支持数、混淆矩阵、平均raw CE及真类logit与最强其他类logit的差值。

训练集较好而验证HD明显较差，支持存在泛化差距，但不自动证明标签噪声或具体特征不足；训练也差可能与监督、优化、模型容量、按整体val选中的轮次等有关，不能仅凭这一步证明原特征不可分。train/val属于不同样本群体，不能把自然缺失状态的关联直接当因果。

旧训练日志中的train CE包含训练态dropout且是整轮不同参数状态的均值；不能与某个固定checkpoint的eval CE直接等同。本诊断用同一个checkpoint、同一eval模式统计两边，减少这种混淆。train好不代表泛化好，train结果绝不代替独立验证/测试。

## 此后只形成一次阶段结论

本次完成后结合已有曲线/错误表，选择表征与泛化、分类目标/选模、或必要的数据检查中的主方向，先写清证据和可推翻假设；不自动开启第三个损失或新的门值扫描。DAiSEE/CASED验证准备可并行，但本包只含CMOSE。

本地六模型各8+8真实样本的打包检查通过，含指标/真类margin重算、训练/验证ID分开、原验证预测重放和损坏checkpoint拒绝。完整数据推理由用户Colab执行。本次不使用test。
