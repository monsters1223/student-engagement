# 低参与三seed确认＋集成/PR/固定轮次/质量控制

将cmose_low_stability_patch_v1.zip上传My Drive根目录，保留原cmose_colab_bundle_v1.zip；在Colab打开cmose_low_stability_v1.ipynb，选择Tesla T4 GPU并顺序运行。无需上传上一轮权重或结果，新补丁内含已核验seed42参考ZIP，永不重训42。

本轮只训练43/44各coupled、i3d、openface，共6次30完整轮，每次7680更新490800原视图，合计46080更新2944800视图。四类普通CE、网络/scaler/输入/优化器保持不变；AP选best、最早并列，固定p_HD+p_DE>=.5。新的STORE为MyDrive/cmose_low_stability_v1/cuda，和旧pilot隔离。无SAFE、增强、test或上下文改动。

先6模型8train/16val/2轮小检查，程序核验后才进入完整训练。CPU仅允许smoke；smoke输出稳定候选为null，绝不是研究结果。完整训练检查GPU/Python/Torch/NumPy/sklearn等关键环境是否与seed42匹配，环境不同会停止，避免混杂；保留旧结果，不为绕过检查修改源码。断开后从头顺序执行，可恢复最近完整轮；已完成模型经核验复用。

控制提前固定：

- anchor→partner为42→43、43→44、44→42。每个cross同seed双源平均，对照同源I3D/OF两seed平均及耦合两seed平均。只平均概率，各模型独立AP best，不搜配对/权重。三对共享模型，不是独立统计重复。
- PR曲线、R@P>=.7/.8、P@R>=.5在真实阈值点求经验包络，不能达到记null；排除人工的P1/R0无阈值端点。操作点只作验证诊断，不替换.5主结果，不宣称部署校准。
- 唯一固定轮次为最后第30轮，双专家都用第30轮；不从10/30择优。
- OF原始有效帧覆盖率固定[0,.1)/[.1,.5)/[.5,.9)/[.9,1]；I3D缺失层在当前协议为0，只报告这一限制，不补造缺失，不做质量硬门。

联合稳定判据：3/3 cross AP>M0；平均AP增益>=2pp、平均F1增益>=2pp；每seed HD判低最多比M0少1条；cross AP超过三个ens2对照最大值至少2/3 anchors。若不满足保留真实正负结果，不追加seed/改阈值补线。原seed42 pilot判定保留，新稳定性判定另列。

结果自动保存并下载cmose_low_stability_controls_v1.zip。内含seed42原包、新43/44权重及逐轮证据、main_metrics.csv、ensemble_controls.csv、operating_points.csv、fixed_final.csv、quality_slices.json、paired_cases.csv、stability.json、完整PR数据和PNG/SVG图。将这个完整ZIP返回即可；Drive保留副本。

本地返回核验入口tools/audit_low_stability_download.py，只核查证据/重算控制及每个新模型8条原输入CPU推理，完整训练仍由用户Colab执行。
