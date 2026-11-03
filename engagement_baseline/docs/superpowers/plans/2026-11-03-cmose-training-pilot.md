# CMOSE 下一阶段：训练入口与单轮pilot

**Goal:** 等待作者邮件期间，准备来源清楚、可恢复的单种子训练入口，并仅运行一轮训练集pilot，不宣称论文性能复现。
**Spec:** 本聊天用户要求继续实验；沿用既定目标Our Backbone+MoCoRank，无Center Loss，不改主干。
**Workflow:** superpowers:executing-plans / test-driven-development / verification-before-completion；完成后一次独立只读审查。

## 已作出的范围决定

- 新增文件，旧04/06/09及其模块/配置/结果不动；不改已审计的cmose_author_compat.py。
- 当前主干T20/C64/3层/kernel3/dropout0.2依然是未确认配置，全部结果标注重建版。
- MoCoRank采用已直接对照原类的SourceCompatibleRanker；人工中心池、分组loss、EMA/入池、key模式和跳过不整除尾批均保留。
- 主协议使用official_available_joint_visual，8567训练/2138验证；额外排除6条OpenFace全失败的处理仍待作者确认，过滤重复CSV的协议不作为本次选模主协议。
- 优化器/1200轮/batch256来自论文；每20轮验证、Acc优先/AvgAcc平分裁决来自公开main。去掉Macro-F1早停，不在训练过程中推理测试集。
- 余弦T_max=1200、每epoch调用step是对论文设置的明确落实；公开main设置T_max501却没有调用scheduler.step，不能称新入口与整个公开main逐项一致。
- pilot仍保留1200轮调度周期，只执行第1轮后保存完整恢复点；不为了pilot改为1轮余弦，不验证、不测试、不选择最终权重。

## Tasks

- [x] 1. 写测试并观察失败：作者histogram指标/边界，Acc与AvgAcc选模，20轮验证节奏，key模式/尾批；断点恢复在首次验证前后均与连续训练一致。
- [x] 2. 新建cmose_author_training.py与12_train_cmose_author.py、配置cmose_author_training_v1.json；复用现有原子IO；来源指纹、checkpoint/loader/RNG/模式完整保存。
- [x] 3. 跑全量测试；单轮真实训练集pilot（seed42，8567样本，batch256），记录loss/指针/跳过119条尾批/耗时；验证及测试推理均0。
- [x] 4. 中文说明、更新复现记录，明确CPU耗时估计只是粗略外推；独立审查，保存本地提交，不推送。

## Review Focus

- 首次验证前key应eval；外层eval→train后key应train；模式不在state_dict中，恢复必须显式保存。
- 尾批参与在线优化但不入池；拒绝由pilot结果推断论文性能。
- 无验证的pilot不能伪造best权重；没有early stopping。
- 恢复点需要配置/代码/输入指纹一致；完成结果复用前校验工件。
- 作者验证histogram会忽略[-1,1]外的score；记录这种情况，不能悄悄clip后称为作者指标。

## Progress / Review

- 初始测试观察缺少新模块而失败；实现后7项新测试通过。
- 独立审查：review_training_pilot发现1项Important，最后epoch提交resume后写CSV前中断，完成路径可能保留不完整历史；无其他实质问题。
- 已复现该问题，补完整训练结束和pilot预算返回两项回归，均观察失败后修复为通过。最终全项目94项通过。
- 最终输出v3（配置协议v1）。来源修复后另建输出，不强行接用旧fingerprint；开发v1/v2源码快照与结果保留。
- v1/v2/v3三次pilot的训练历史及模型/队列张量逐项相同。真实v3重复运行禁止optimizer.step也能复用，恢复点字节不变。
- v3：loss2.14546358，34次更新，8448入池/119跳过，pointer256，key eval，scheduler T_max1200/last_epoch1，验证和测试推理0。没有启动长训练。
- 未评判：作者主干是否相同、1200轮收敛与最终性能、测试集成绩；本轮没有这些结论的证据。
- 保留本地分支；不合并、不推送。旧缓存与旧九组结果未改。
