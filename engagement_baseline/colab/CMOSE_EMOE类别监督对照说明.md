# EMOE 类别加权监督对照

用户已确认实验设计：research/EMOE下一轮_类别监督单因素设计.md。

## 运行

1. My Drive 根目录保留 cmose_colab_bundle_v1.zip，上传 cmose_emoe_weighted_patch_v1.zip；只需这两个ZIP。
2. Colab打开 cmose_emoe_weighted_v1.ipynb，选择GPU，顺序执行。先完成六组小检查，再执行完整训练。
3. 六次训练为42/43/44 × uniform/routed的加权CE。已有普通CE六组不重跑；本次不加入路由平衡或蒸馏。
4. 结果保存在 My Drive/cmose_emoe_weighted_v1/training/42、43、44，最后下载 cmose_emoe_weighted_comparison_v1.zip，包含seed42.zip、seed43.zip、seed44.zip。
5. 中断后重新顺序运行；恢复最近完整轮次，已完成组核验后跳过。环境或GPU型号变化会拒绝混用，保留旧结果并改STORE至新空目录重跑。

## 冻结条件

模型、初始化、训练顺序、骨干和掩码与普通CE一致。每轮8180训练、1870验证，batch32、AdamW lr/wd各0.001、max30、patience5；按验证Macro-F1、Balanced Accuracy、最早轮次选模。无测试集评价。

类别权重来自全体训练计数237/1477/5650/816。w=N/(4n)，再除以四类权重算术平均；实际权重约为 [2.67944, 0.42994, 0.11239, 0.77822]，完整数值保存于配置及运行签名；训练启动时核对计数，小检查也使用完整train的权重。每个样本计算融合CE与有效专家CE均值之和，批目标为sum(w_y * sample_loss)/sum(w_y)。两个监督分支共享类别权重，保持缺失专家屏蔽。每轮记录的损失均值是按批样本数加权的批目标平均，不是把整轮所有样本统一作一次权重归约。

每步保存加权融合/专家CE及普通融合/专家CE诊断、梯度与专家支持数。验证loss保持普通融合CE，所有指标由自然分布的预测计算。继续导出总体/V/VAT、逐类P/R/F1和预测数、路由及专家诊断。对应种子的历史独立视觉基线保留，普通EMOE CE结果在返回后本地合并比较。

这是标准损失对照，不是已成立的新方法。本次同时给融合与专家监督加权，后续若有效仍需分解两个监督位置的作用。

## 验收

独立逐样本公式、全1权重恢复普通目标及梯度、缺失专家梯度为0测试通过。加权训练含尾批的中断恢复、早停与选模检查通过。本地实际打包烟雾检查只用每组8条训练/16条验证、2轮；证据见 results/emoe_weighted_delivery_v1/verification.json。完整GPU训练未在本地运行。
