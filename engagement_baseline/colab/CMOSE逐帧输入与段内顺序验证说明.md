# 逐帧输入与段内顺序验证：Colab运行说明

上一轮：统计输入上的遮蔽增强有小幅平均收益，HD不稳定，联合SupCon未增加收益。本轮只检验输入表示与段内顺序，全部普通CE，不重新加入增强或对比。

Drive根目录需要三个ZIP：原cmose_colab_bundle_v1.zip、新cmose_frame_order_patch_v1.zip、新cmose_frame_order_sources_v1.zip。在Colab打开cmose_frame_order_v1.ipynb，选择GPU，顺序运行。无需上一轮补丁或旧权重。来源ZIP比代码补丁大，因为旧基础包没有逐帧OpenFace。

statistics用原147×20统计；ordered用同源49维逐帧特征，20段各8个子段内选中心附近有效帧，形成49×160；within_shuffle使用完全相同采样值/缺失位置，在各段有效槽内固定置换，train与validation都执行对应控制。I3D保持全片向量，不裁剪。继承旧不足250帧循环重复规则，不声称恢复无重复真实视频时间轴。

三组×42/43/44共九组，batch32原样本、两份相同输入普通CE，原dropout保留。AdamW lr/wd=.001，固定30完整轮、不早停，每组7680更新与490800训练视图。按validation Macro-F1、BA、最早轮次选best，不使用test。

逐帧模型只改第一TCN块输入通道，其余同宽/同I3D头；ordered与shuffle完全相同模型和初态。统计对逐帧有参数/长度/感受野/计算差异，记录参数量、耗时与显存；不能说是严格等FLOPs的单因素统计比较。帧序机制结论主要来自ordered对shuffle。

笔记本先准备独立24条smoke缓存（8train/16val），只用8train拟合smoke scaler；运行九组2轮并核验。小检查成功后，完整训练单元才在Colab准备8180train/1870validation缓存，归一化只拟合8180训练数据，写入独立版本。test不会构建逐帧缓存。CPU只能小检查，不会启动完整准备/训练。

默认输出My Drive/cmose_frame_order_v1/cuda。缓存与模型/源码/环境身份均核验；中断后从头执行可恢复最近完成轮，未完成轮重跑。环境/源码变化应保留旧目录并为整组更换空STORE。不要改采样长度或临时调整超参。

完成后下载cmose_frame_order_comparison_v1.zip（外层三seed包，每内层23成员，含输入准备metadata和逐轮预测/权重）。本地返回审计用tools/audit_frame_order_download.py；只重放每组8条验证样本，不全量本地准备或训练。

ordered−statistics满足三种子总体F1均升且平均HD F1不降，才列进一步视觉候选；ordered−within_shuffle同条件满足，才称有利的段内顺序证据。始终报告HD P/R/F1/误报及DE/HE变化。前者成立而后者不成立，只支持整体表示；都不成立就收束该配置，不扫采样长度或叠加loss。阴性结果不否定全部逐帧建模，正结果也不证明信息损失是唯一瓶颈。
