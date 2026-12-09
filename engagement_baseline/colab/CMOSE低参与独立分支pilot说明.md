# CMOSE低参与独立分支pilot：Colab运行说明

将cmose_low_engagement_patch_v1.zip上传Google Drive的My Drive根目录，保留原cmose_colab_bundle_v1.zip；打开cmose_low_engagement_v1.ipynb，选择GPU运行时并顺序执行。无需上一轮顺序来源包、增强补丁或旧权重。

本次检验两视觉来源独立训练后的能力和互补，不预设涨分。seed42固定：coupled现有耦合视觉CE、i3d独立MLP、openface独立TCN+有效块均值池化。三模型各30完整轮，固定等权概率平均不新增训练。主指标低参与AP，低参与为HD+DE；所有模型固定p_low>=.5，HD四分类召回和HD判低召回分开报告。

每模型batch32原样本/64原视图，AdamW lr=.001、weight_decay=.001；每模型7680更新、490800训练视图。M0因改用AP选模需重训，不能拿旧Macro-F1 best替代。双专家平均消耗两次模型训练/推理；不是与M0等总算力。无新增强、软标签、额外BCE、门控、分支dropout、第三专家或test评价。

先运行8train/16val/2轮的三模型小检查并自动核验；它们单独保存在smoke目录，不是研究成绩。后续training单元才跑完整8180/1870。CPU仅允许smoke；完整训练会检查CUDA及当前GPU小检查的环境与来源，不能用旧CPU检查跳过GPU检查。

结果保存在MyDrive/cmose_low_engagement_pilot_v1/cuda/。每个完整epoch保存恢复点。Colab中断后从头顺序执行笔记本，同环境/设备/代码可恢复到最近完整轮，已完成模型核验后复用。若Torch版本/GPU/源码/配置变化，程序会拒绝混用；保留已有目录，为整组三模型另选空STORE并重跑，不改原目录或参数。

完成后生成cmose_low_engagement_pilot_v1.zip，自动尝试下载并始终保留Drive副本。返回这个ZIP即可。内容包括三模型逐轮logits、CE、AP选模、权重/优化器/恢复点、固定融合预测、pilot_metrics.csv、paired_cases.csv及低参与pilot结果分析.md。

继续候选条件预先固定：平均融合AP高于耦合及两个单专家、低参与F1较耦合至少+3个百分点、HD判低召回不降；这只是开发筛选门槛，不是显著性或稳定性证明。若False，查看单源能力、配对挽回/新增FN/FP与边界切片，不扫阈值或叠模块补过线。

评级边界CSV仅供报告切片，不进入模型输入/损失。37条时间证据不足及争议样本均保留在完整验证主表。分层中的V-only表示A/T缺失，不代表视觉专家不可用。

本地核验入口：tools/audit_low_engagement_download.py <返回ZIP>。只复算证据并做每模型8条原输入CPU推理；完整训练由用户Colab执行。
