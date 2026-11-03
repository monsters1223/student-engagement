# 作者配置待确认问题（草稿，未发送）

本轮只读查阅公开资料，未通过邮件或GitHub发送内容。公开[issue #1](https://github.com/JasonWUCHI/CMOSE/issues/1)已有大部分问题；作者已经确认跳过空I3D，不必重复询问。

建议主题：Remaining configuration details for Table 2 “Our Backbone + MocoRank”

Dear authors,

Thank you for confirming that samples with missing I3D features are skipped for all experiments and evaluations. We have preserved this policy in our reproduction.

Our target is the visual-only Our Backbone + MocoRank, without Center Loss, in Table 2 (77.48% Acc / 60.94% AvgAcc). We checked the six public commits up to `23a56b73af5c99a9c463a15483ed5444f9f22907`. We have not located the OpenFace + TCN + I3D attention/concatenation backbone described in Section 4.2.

Could you share its complete implementation/configuration, or clarify these remaining details?

1. Architecture: segment count T/boundaries; TCN channels, residual blocks, kernel, dilation, dropout; both I3D MLP dimensions/activations and score head. Does Our Backbone also use 128-dimensional queue embeddings, as in the public ResNetTCN example?
2. OpenFace: treatment of success=0, all-failed clips and empty blocks; variance definition; standardization and whether it occurs before/after aggregation. We find six all-failed clips (four train, two validation).
3. Exact protocol: after excluding only empty I3D we obtain 8571/2140/1191. Do these match Table 2? Is an exact label_split.csv or corrected manifest available for the 12197 vs 12193 discrepancy?
4. Loss/queue: Table 2 uses the paper's mean over all pairs, or public loss.py's sum of distance-group means? Were artificial center scores/zero embeddings used initially? Was key intended to stay eval, or follow the public main.py eval→train transition? The code also skips enqueue when batch size does not divide 2048.
5. Training: could you confirm lr5e-4, wd1e-3, batch256, 1200 epochs, cosine minimum5e-7; plus scheduler T_max, seed, validation frequency, checkpoint rule and partial-batch handling? The public example uses batch8/wd0.1/400 epochs/T_max501 instead.

We directly compared your original loss and predictor methods against an isolated implementation on identical tensors, pool states and random numbers. They match in the tested cases; our remaining uncertainty is the target backbone and experimental configuration.

Thank you for your help.

[Name / affiliation to fill before sending]
