# 第七步：作者源码一致性审计（2026-11-03）

本轮对应论文4.3节（MoCoRank）及表2的复现准备。结果是**已建立直接与作者类对照的机制版本**，尚未取得 Our Backbone + MoCoRank 的77.48% Acc / 60.94% AvgAcc。没有新增验证或测试性能。

## 实际完成

- 在 `codex/cmose-author-audit-20261103` 分支新增独立文件；不改旧04/06/视觉主干和旧训练模块/配置，不覆盖九组预实验结果。
- 作者与用户复制仓库HEAD均为 `23a56b73af5c99a9c463a15483ed5444f9f22907`。六个公开提交的源码原字节、SHA256、提交记录保存在 `data/cmose_audit/author_reference_v1`。
- 从原loss.py提取并直接调用MultiMarginLoss，从原train.py提取并直接调用MultiEngagementPredictor；AST只选择类，不改方法体。注入受控主干，避开缺失TCN、原视频和预训练权重依赖。**注入用于隔离机制，不等于取得作者融合主干。**
- `cmose_author_compat.py` 是独立源码行为兼容版，与旧工程版 `cmose_mocorank.py` 分开。
- `11_audit_cmose_author.py` 输出直接数值/状态对照与32条训练样本三步优化，报告为 `results/cmose_author_audit_v1/report.json`、`loss_comparisons.csv`。

## 损失的直接对照

16组条件：float32/float64各8组，全距离、同类、只含距离1/2/3、零向量、极小向量、反向向量。每组对照损失、在线score梯度，并检查margin对embedding无梯度。pool为无梯度常量，与真实运行一致，不泛化为任意需梯度pool。

独立兼容版在这些输入下的损失和score梯度最大绝对误差均为0。float32示例：

| 输入 | 作者原类 | 旧group均值之和 | 旧pair均值 |
|---|---:|---:|---:|
| 四种距离 | 2.35400510 | 2.35400510 | 0.49508399 |
| 零embedding | 2.28619051 | 2.28619051 | 0.48249999 |
| 极小embedding（约1e-10） | 2.28621840 | 2.35400510 | 0.49508399 |

作者按距离0/1/2/3分别均值再相加；旧预实验用全部配对均值，两者改变不同距离的权重。另有新确认的数值差异：作者F.cosine_similarity默认eps1e-8，旧版F.normalize默认eps1e-12后做矩阵乘法并clamp。极小向量下明显不同，普通向量也可能有浮点末位差异。**仅切换旧reduction还不能称作全部行为一致。**兼容版保留原运算表达式和顺序；未改写旧成绩。

## 状态与时序

| 项目 | 作者行为（直接实测） | 旧工程版 |
|---|---|---|
| 初始化 | 每类512个中心分数，随机排列，2048个embedding为0 | 真实训练样本初始化 |
| EMA | q/k前向前，只更新参数 | 参数EMA并复制buffers |
| key梯度 | 禁止 | 禁止 |
| key模式 | 构造eval；首次验证结束的外层train使key转train | 永久eval |
| 入池时点 | loss构建后、backward之前 | optimizer.step后写此前key |
| 不整除尾批 | 不能整除2048就跳过入池 | 通用FIFO处理 |
| 不同整除批次跨末端 | 可能报切片shape错误 | 分段回绕 |

新兼容版保留左栏，未静默修复。测试包括：BN模型EMA只改参数不复制buffer；batch256连续9次正常回绕；batch3跳过而batch1入池；混合256→1024→1024，两版都触发相同RuntimeError。

原main在epoch1–20开始时没有外层train调用，所以key初始eval；epoch20验证结束调用train，之后key为train。不能概括为永久eval或从头train。当前8567条训练数据若batch256且不drop_last，尾批119不整除2048，按作者行为仍参与在线loss/更新，但不入池。这个样本数是现有协议，不等于作者最终协议已确认。

## 32条真实训练数据的三步实验

复用visual_v1缓存和只由8567条训练样本拟合的旧标准化，每类取8条训练样本。人工中心pool不对应真实sample ID。主干仍为本地T20/C64/3层/kernel3/dropout0.2，其128维输出只是满足公开queue接口。

| 步 | 作者loss | 兼容loss | 在线梯度最大误差 | 参数/queue/buffer最大误差 | 反传前指针 | key模式 |
|---|---:|---:|---:|---:|---:|---|
| 1 | 1.44023442 | 1.44023442 | 0 | 0 | 32 | eval |
| 2 | 1.28519177 | 1.28519177 | 0 | 0 | 64 | train |
| 3 | 1.16367197 | 1.16367197 | 0 | 0 | 96 | train |

AdamW lr5e-4/wd1e-3；同一参数、数据和随机数状态成对更新。第一步后模拟一次eval→train覆盖原循环的模式转换，**并未运行20个epoch**。key始终无梯度，在线梯度有限且非零。验证/测试推理次数均为0。三步loss下降没有论文性能含义。

## 历史检索与新取得的作者依据

六个公开提交中，早期model.py只含NormedLinear/ViViT，后续增加ResNetTCN；没有找到OpenFace/I3D完整融合类。目标关键词命中只有random_stuff.py的作者本地secondFeature_ready路径；该脚本生成label_split.csv依赖未发布的标签文件与目录。没有取得TCN依赖模块。

**作者已明确回复：**[issue #1](https://github.com/JasonWUCHI/CMOSE/issues/1#issuecomment-6472314129)，仓库OWNER JasonWUCHI于2026-10-28表示，缺失I3D的样本在所有实验和评估中跳过。因此排除295条空I3D现在有直接作者依据。原回复与后续追问保存在参考目录issues.json、issue1_comments.json；本轮没有发送留言或邮件。

公开后续追问已列出只排空I3D后的8571/2140/1191、12197与论文12193差异、T、success=0、标准化、TCN/MLP和loss归约。截至本轮读取，未见进一步作者答复。当前联合可用8567/2138/1191额外排除了6条全失败OpenFace（训练4、验证2），这些样本的处理仍待确认；CSV overlap过滤仍为本地辅助协议。

**仍缺：**目标T/分块边界，TCN通道/层数/kernel/dropout，两个I3D MLP与head维度，OpenFace失效帧和标准化，实际选模/随机种子/scheduler周期，以及表2实际采用哪种loss归约。不能把ResNetTCN的128/8/7/0.25当作目标主干已确认配置。

## 复跑与后续门槛

PowerShell，原输出目录存在时拒绝覆盖；复查用新目录：

```powershell
Set-Location 'D:\CV论文\engagement_baseline'
& 'D:\miniconda3\envs\engagement\python.exe' -X utf8 -m unittest discover -s tests -p test_cmose_author_compat.py -v
& 'D:\miniconda3\envs\engagement\python.exe' -X utf8 .\11_audit_cmose_author.py --output-dir .\results\cmose_author_audit_v2
```

下一步先补齐上述配置，问题草稿见《CMOSE_作者配置待确认问题_草稿.md》。取得依据后新增训练配置/结果目录，先seed42，使用来源明确的优化器、验证Acc优先/AvgAcc平分裁决规则，取消本地Macro-F1早停；选定权重后报告Acc和AvgAcc，再扩展种子。源码兼容版与工程修正版须单列。

现在尚不具备把1200轮训练称作“作者Our Backbone正式复现”的依据。本轮已完成可独立推进的源码一致性实验，缺失配置不以自选数值填补。

来源：[论文4.3/5.1及表2](https://arxiv.org/html/2312.09066v2)、[固定loss.py](https://github.com/JasonWUCHI/CMOSE/blob/23a56b73af5c99a9c463a15483ed5444f9f22907/loss.py)、[train.py](https://github.com/JasonWUCHI/CMOSE/blob/23a56b73af5c99a9c463a15483ed5444f9f22907/train.py)、[main.py](https://github.com/JasonWUCHI/CMOSE/blob/23a56b73af5c99a9c463a15483ed5444f9f22907/main.py)。
