# CMOSE 作者源码一致性审计 Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task-by-task. 已有交接文件第6节确定本轮审计范围；无需重新选择研究目标。

**Goal:** 固定作者版本，直接对照实际作者类的损失/梯度/EMA/队列行为，查清历史配置缺口，形成可重复的审计实验。
**Architecture:** 保存未经修改的公开源码及哈希。只从已核验源码中提取指定类执行，注入受控小主干以隔离缺失依赖；另建独立行为兼容模块，与既有工程实现分开。
**Tech Stack:** Python 3.11 / CPU PyTorch 2.5.1 / unittest；不新增依赖。
**Spec:** `CMOSE_新对话交接_2026-11-03.md` 第6节（用户本轮要求据此继续）。

## Global Constraints

- 不修改04/06/视觉主干、旧训练模块和配置，不覆盖旧缓存或九组结果。
- 主目标仍为表2 Our Backbone + MoCoRank；源码一致性不是论文性能复现。
- 无验证/测试集推理，不按测试指标调参；主干参数未确认前不启动长训练。
- 不向作者发送邮件；仅起草待确认问题。
- 数据不重下载、不解析9GB元数据；只复用已有视觉缓存和训练标准化。

## Review Focus

- 极小/零embedding时eps差异；直接比损失和在线梯度。
- gap缺失和四种距离权重；确保不把pair_mean误称作者归约。
- 模型首次验证前后key模式和BN缓冲区；保留原代码行为。
- 固定整批回绕、不能整除尾批、不同整除批次跨边界；保留原失败而非静默修复。
- 源码被更改、报告被重复覆盖、旧结果指纹变化；拒绝错误来源。

### Task 1: 参考快照及损失直接对照

- [x] 下载作者与复制仓库公开历史，保存六个提交源码原字节和SHA256。
- [x] 写测试：直接加载原MultiMarginLoss，对普通/同类/距离1、2、3/缺组/零/极小向量比较loss及score梯度；观察缺少审计模块而失败。
- [x] 新建 `cmose_author_compat.py`：核验参考哈希、提取原类、独立的源码兼容loss。不得改 `cmose_mocorank.py`。
- [x] 运行 `python -m unittest discover -s tests -p test_cmose_author_compat.py -v`，预期全部通过。

### Task 2: 逐状态及真实训练批次审计

- [x] 对照原MultiEngagementPredictor与独立兼容类：初始池、EMA、在线参数梯度、优化器后状态、key模式、BN缓冲区、队列整批与尾批、跨边界限制。
- [x] 新建 `11_audit_cmose_author.py`，输出每项数值误差、原类/本地/兼容结果及历史文件检索证据。
- [x] 复用缓存与旧训练scaler，对每类8条训练样本执行三步来源明确的兼容机制检查；明确主干仍为本地重建，无新测试成绩。
- [x] 运行审计脚本，预期直接比较通过、差异显式记录，报告另存 `results/cmose_author_audit_v1`。

### Task 3: 文档、核验与独立审查

- [x] 写中文审计说明、缺失配置问题草稿、后续训练门槛；更新复现记录。
- [x] 全量unittest与审计运行；核对旧模块/配置/summary与HEAD一致。
- [x] 一次独立只读审查，根据真实影响修复重要问题；在进度文件记载结论。

## Progress / Decisions

- 继续当前数据工作区，在 `codex/cmose-author-audit-20261103` 分支新增文件；不复制大缓存到worktree。
- 原类通过AST提取，方法体保持原样，避免导入缺失TCN/transformers或下载预训练权重。
- 只对运行时合理输入（旧pool无梯度）主张源码一致；不能泛化为任意Tensor输入等价。
- Task 1 complete: 16组直接loss/score梯度比较误差0；11项新测试通过。哈希缺失保护先观察AssertionError再修复为通过。
- Task 2 complete: 32条训练样本三步原类/兼容版loss、梯度、状态误差0；未对验证/测试推理。
- Task 3 verification: 新增拒绝覆盖已有结果测试；全项目85项通过，证据在results/cmose_author_audit_v1/unittest.log及verification.json。
- 新证据：公开issue OWNER已确认跳过空I3D；本轮只读获取回复，未对外发送信息。
- Final review complete: 独立review_author_audit只读复跑16组loss、15项状态、6个历史快照及真实批次，结果与报告完全一致；无Critical/Important/Minor问题。
- Review scope decision: 未判定目标融合主干/论文性能（所需配置未取得）；不将CPU受控注入实验外推为任意设备和任意主干的全流程等价。
- 保留本地审计分支，不合并main或向远端推送；公开原源码的原有空白按字节保留，以维护哈希依据。
