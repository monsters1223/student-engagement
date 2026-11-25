# EMOE 种子 43、44 补充实验

本次只补四次完整训练：43/44 × uniform/routed。已有 seed 42 及 balance/full 结果全部保留。补跑用来检验总体提升、VAT 子集下降以及少数类取舍是否跨种子重复，模型和损失保持原样。

## 操作

1. My Drive 根目录保留 `cmose_colab_bundle_v1.zip`，上传本次 `cmose_emoe_multiseed_patch_v1.zip`。只需要这两个 ZIP，无需重新上传旧实验结果。
2. 在 Colab 打开 `cmose_emoe_multiseed_v1.ipynb`，选择 GPU，然后顺序运行。两个包先核对 SHA-256，再在独立工作目录解压。
3. 第一阶段是四组 GPU 小检查，每组 8 条训练、16 条验证、2 轮；通过后执行 `run_stage('training')`。
4. 完整结果保存于 `My Drive/cmose_emoe_multiseed_v1/training/43` 和 `/44`，另各生成 `seed43.zip`、`seed44.zip`。最后下载 `cmose_emoe_multiseed_comparison_v1.zip`，里面包含这两份已核验结果包。
5. 中断后重新连接 GPU，从头顺序运行笔记本。同配置完成组验证后跳过，未完成组从最近完成的一轮恢复。环境版本或 GPU 型号改变时会拒绝混用；保留旧目录，把 STORE 改为新的空目录重跑四组。

## 固定条件与评价

输入组隔离：train 8,180、validation 1,870。每轮完整遍历训练集、batch 32、每轮 256 次更新；AdamW lr=0.001、weight decay=0.001、最多 30 轮、连续 5 轮无改善早停，无学习率调度。按验证 Macro-F1、Balanced Accuracy、最早轮次选模。每轮排列由 default_rng(seed + 零起始轮次) 生成。

同一种子的两种模式使用同一初始权重和每轮样本顺序；不同种子分别初始化。两组都使用融合 CE 与有效专家 CE，不加入路由平衡、蒸馏、类别重加权或重采样。每轮保存逐样本预测、逐类计数、各专家及自然缺失子集指标。历史独立视觉基线按种子分别匹配；它与 EMOE 内部视觉专家不同，不作严格单因素归因。

本次没有测试集评价，也不按 VAT 指标重新选模。结果返回后合并此前 seed 42，保留全部三个种子，报告均值和样本标准差，并逐种子比较总体/V/VAT Macro-F1、HD/HE精确率与召回、DE召回及融合相对视觉专家的逐类得失。不同运行的环境信息均保留，跨环境差异需要在最终核验中说明。

## 本地验收

实际 ZIP 解包后的四组 CPU 小检查分别运行两轮；核验每个种子的共享初始化、跨种子初始化差异、完整逐轮预测与最佳检查点、对应历史视觉基线、每种子 17 个归档成员、完成结果复用与损坏文件拒绝。证据保存在 `results/emoe_multiseed_delivery_v1/verification.json`。

新训练器还复用了三项恢复/早停/并列选模测试并通过。完整 GPU 训练由用户在 Colab 运行，本地没有执行完整训练。

复查命令：

```powershell
& 'D:\miniconda3\envs\engagement\python.exe' -X utf8 tools/build_emoe_multiseed_colab.py
& 'D:\miniconda3\envs\engagement\python.exe' -X utf8 tools/check_emoe_multiseed_delivery.py
```
