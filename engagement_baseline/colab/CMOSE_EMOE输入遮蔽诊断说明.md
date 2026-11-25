# EMOE 固定模型输入遮蔽诊断

## 运行

1. 上传cmose_emoe_diagnosis_patch_v1.zip到My Drive根目录，保留cmose_colab_bundle_v1.zip。新包已包含六个已核验最佳模型，不需上传旧结果ZIP。
2. Colab打开cmose_emoe_diagnosis_v1.ipynb，选择GPU，按顺序执行。先运行每类两条共8条VAT样本的小检查，再运行完整424条VAT验证诊断。
3. 最后下载diagnosis.zip。Drive保留目录为cmose_emoe_diagnosis_v1。

## 固定内容

普通CE的42/43/44 × uniform/routed，使用此前按整体验证规则选定的best.pt，不重新选模。每个模型在相同424条自然VAT样本上分别输入VAT、V、VA、VT。遮蔽时输入置零且关闭对应mask，原sample_id、target和自然modality_state保留。每组条件导出逐样本预测、实际使用mask、权重和可用专家输出；输出文件中的modality_state始终表示原自然状态。

原始完整输入类别、专家输出与原结果逐样本校对，路由权重容差1e-5；若不匹配即中止。视觉专家在各遮蔽条件下应保持相同。包内清单记录检查点、预测、代码的SHA-256与来源结果包SHA；运行时验证文件。结果包含每条件融合及视觉专家指标、相对完整输入及内部视觉专家的配对逐类得失。

## 解释

无训练、无优化器更新、不使用测试集。人工VA/VT不是本数据的自然验证分布，不称缺失鲁棒性成绩；遮蔽可能产生训练分布变化。视觉专家与融合头不同，V输入的融合输出不等同于视觉专家，必须分开看。删除模态造成的输出变化不能直接称为该模态的因果贡献。

若中断，可重新运行诊断。它重新推理并生成结果，不恢复训练；原checkpoint不被修改。初次完整推理通过后再做其他条件。当前仅本地8条VAT小检查，完整424条推理由用户Colab执行。

验收证据：results/emoe_diagnosis_delivery_v1/verification.json。
