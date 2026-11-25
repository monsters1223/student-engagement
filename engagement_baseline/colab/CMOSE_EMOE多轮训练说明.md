# CMOSE · EMOE 完整训练集多轮开发实验

本轮检查小预算试跑暴露的问题：增加到完整训练集并多轮优化后，最低参与度类是否仍不被预测；路由平衡是否稳定改善少数类；自然缺失条件下的融合能否超过等权融合及既有视觉基线。本轮固定 seed 42，属于开发诊断。正式结果仍需种子 42/43/44，本轮不评价测试集。

## 运行

1. 在 My Drive 根目录保留 `cmose_colab_bundle_v1.zip`，上传[多轮更新包](cmose_emoe_multiepoch_patch_v1.zip)。本轮仅使用这两个 ZIP。
2. 在 Colab 打开[多轮笔记本](cmose_emoe_multiepoch_v1.ipynb)，选择 GPU 运行时，顺序执行。笔记本核验两个包的 SHA-256，再在独立目录解包。
3. 先执行 GPU 小检查：四组各用 8 条训练、16 条验证样本跑 2 轮。通过后执行完整训练集对照。
4. 输出保存在 `My Drive/cmose_emoe_multiepoch_v1/training`。最后显示学习曲线和各组最佳结果，下载 `cmose_emoe_multiepoch_comparison_v1.zip`。曲线另保存在同一 Drive 主目录的 `learning_curves.png`，逐轮绘图数据已包含在 ZIP 中。
5. 中断后重新连接 GPU 并从首个单元顺序运行。每轮完整验证后保存恢复点，继续最近完成轮次之后的训练；未完成的一轮重跑。完成的设置核验后复用。软件版本、GPU 型号、输入或配置改变时会拒绝混用，此时保留旧结果，将笔记本的 `STORE` 改为新的空目录，重新运行四组。

## 预先固定的条件

配置见 [cmose_emoe_multiepoch_v1.json](../configs/cmose_emoe_multiepoch_v1.json)。复用冻结的输入组隔离协议与训练 scaler，每轮完整遍历 8,180 条训练样本，每轮验证 1,870 条。模型、特征和损失系数延续已核验的 EMOE 适配版，保持普通四分类 CE 和自然类别分布。

| 设置 | 路由 | 融合及有效专家 CE | 路由平衡 | 蒸馏 |
|---|---|---|---|---|
| uniform | 有效专家等权 | 开 | 关 | 关 |
| routed | 学习 | 开 | 关 | 关 |
| balance | 学习 | 开 | 开 | 关 |
| full | 学习 | 开 | 开 | 开 |

相同初始化及每轮样本顺序，seed 42；AdamW、学习率 0.001、weight decay 0.001；batch 32，每轮 256 次更新，尾批 20 条；最多 30 轮，连续 5 轮无提升早停，无学习率调度。按验证 Macro-F1 最大、Balanced Accuracy 最大、最早轮次依次选模。各组共享预算上限及早停规则，实际轮次允许不同并如实报告。每轮顺序由 `default_rng(42 + 从零开始的轮次)` 产生。

本轮保留 full 以检查平衡机制启用后的蒸馏增量，未重复 distill 单项组，因此不构成完整的平衡×蒸馏二因素消融。既有五组小预算结果全部保留，不因该筛选删除任何结果。路由平衡调节模态权重，本轮尚未加入类别重加权、重采样、序数损失或新质量输入。

| 范围 | HD / 0 | DE / 1 | EG / 2 | HE / 3 |
|---|---:|---:|---:|---:|
| train | 237 | 1,477 | 5,650 | 816 |
| validation | 45 | 340 | 1,321 | 164 |

train 的 V / VA / VAT 分别为 6,246 / 1 / 1,933；validation 的 V / VAT 为 1,446 / 424，VA 和 VT 没有自然验证样本。每轮从预测重算总体、各类、各掩码和缺失状态指标，保存专家预测、路由分配和损失/梯度诊断。

## 结果解释

首先比较 routed 对 uniform，再比较 balance 对 routed、full 对 balance。检查 Macro-F1 的同时，检查 HD/HE 的预测数、precision、recall 和误报，区分少数类召回提高与多数类误判增加。V 与 VAT 子集分别报告；三模态中的 HD 仅 11 条，应保留计数解释变化。路由权重不能直接解释为模态贡献。

导出还包含同协议 seed 42 的历史独立视觉 CE 预测，并按相同验证 ID 作逐样本对比。该模型最佳第 4 轮、Macro-F1 60.53%，是判断融合是否值得保留的参照。它与本轮模型头、辅助监督和初始化不同，不能当作严格单因素消融；本轮融合模型内部的视觉专家头也不等同于该独立基线。CMOSE 原方法及既有 joint、staged、weighted、sampler 对照继续保留。

收到结果后先核验所有轮次的预测与检查点，再分析是否出现欠拟合、过拟合、少数类不预测、路由饱和或 V 子集受损。根据诊断确定后续三种子复核和待验证机制。单种子与当前数据的自然缺失组合不足以支撑普遍的缺失鲁棒性结论。

## 本地验收及可复查入口

本地仅 CPU 小样本检查。119 项项目测试通过，包括新增选模并列规则、早停保留最佳预测、含尾批的中断恢复逐张量一致检查。完整回归套件使用 engagement 环境并临时导入本机已有 OpenCV；先导入 engagement 的 NumPy，再加入 OpenCV 所在环境的包路径，导入 cv2 后移除该路径。

实际 ZIP 解包后四组各运行 2 轮、4 次更新，核验共享初始化、逐轮预测、最佳检查点、6 对设置比较、4 个历史视觉比较及 31 个归档成员；完成结果复用和损坏文件拒绝通过。证据见 [verification.json](../results/emoe_multiepoch_delivery_v1/verification.json)。本地小样本分数不作为研究成绩，尚未执行本轮 GPU 完整训练。

```powershell
& 'D:\miniconda3\envs\engagement\python.exe' -X utf8 -m unittest discover -s tests -p test_emoe_multiepoch.py -v
& 'D:\miniconda3\envs\engagement\python.exe' -X utf8 tools/build_emoe_multiepoch_colab.py
& 'D:\miniconda3\envs\engagement\python.exe' -X utf8 tools/check_emoe_multiepoch_delivery.py
```
