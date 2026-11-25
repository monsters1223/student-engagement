# EMOE 门控替换诊断

## 运行

上传cmose_emoe_gate_diagnosis_patch_v1.zip至My Drive根目录，保留cmose_colab_bundle_v1.zip。新包约6MB已含种子42/43/44的三个普通CE路由最佳模型，不需旧结果。Colab打开cmose_emoe_gate_diagnosis_v1.ipynb，GPU顺序执行。先每类两条共8条VAT小检查，再完整424条诊断。完成后下载gate_diagnosis.zip，Drive保存目录cmose_emoe_gate_diagnosis_v1。

## 固定对照

同一模型权重、同一批自然VAT样本、同一融合头：

- VAT：完整输入、原学习门控。
- VAT_uniform：完整输入，绕过学习门控，对三个专家强制1/3权重。
- V：遮蔽音频和文本，视觉权重为1。

不训练、不重新选检查点、不使用测试。视觉专家另报。每条输出包含各专家预测、有效mask、权重，保存逐类指标和相对VAT/视觉专家的配对得失。原VAT输出须匹配原训练导出，均匀门控权重及完整输入的专家预测一致性必须通过。

## 解释

VAT_uniform不是重新训练等权模型的成绩。学习表征和融合头是在原门控下共同训练，推理突然改权重可能形成分布变化；结果只用于判断已学门控在固定模型内的作用，不能作为模块普遍有效/无效的因果证明。V列同样是受控遮蔽，不等同于自然V人群成绩。若均匀门控改善HD而损害其他类，应保留完整类别取舍。

若中断，重新运行笔记本即可重作短推理。原始模型文件只读，结果覆盖当前诊断目录。包内及基础包指纹先校验，来源原始结果包与各checkpoint指纹在manifest保存。最终完整推理仅在Colab执行；本地只做必要8条样本检查。

验收证据：results/emoe_gate_diagnosis_delivery_v1/verification.json。
