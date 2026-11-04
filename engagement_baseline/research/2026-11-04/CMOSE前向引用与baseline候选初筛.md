# CMOSE前向引用与baseline候选初筛

日期：2026-11-04。本文件是初筛证据和后续阅读队列，不是所有CMOSE引用论文的完整系统综述，也不是已完成的模型复现。

## 检索范围

以CMOSE的CVPR正式版本DOI 10.1109/CVPRW63382.2024.00466为入口。OpenAlex工作ID W4402916498的前向引用查询返回13条记录，原始响应保存为cmose_openalex_citations.json。Semantic Scholar公开接口本轮返回429，未取得其完整清单；公开搜索补充了未包含在此入口中的相关研究。正式版与arXiv引用可能分流，索引关系仍须用全文参考文献核实。

OpenAlex请求：[前向引用元数据](https://api.openalex.org/works?filter=cites:W4402916498&per-page=100&select=id,doi,display_name,publication_date,primary_location,type)。

## 已核查的高相关候选

| 工作 | 已证实的CMOSE关系 | 开放实现及输入条件 | 本周处理 |
|---|---|---|---|
| [Dual-Pool MoCoRank相关UBC答辩摘要](https://events.ok.ubc.ca/event/thesis-defence-controllable-student-engagement-recognition-system/) | 2026-08-11官方摘要明确介绍CMOSE四类实验，以及独立MoCoRank重实现 | 本轮未确证学位论文全文、对应公开代码及输入主干；索引中另有同主题AISE条目，不能仅由索引确认其全部细节 | **最高优先查复现材料和创新重合**。已涉及类平衡池、自然先验池及后校准，不能把这些直接称为我们的新贡献 |
| [CORE-Net / Ordinal-Aware Multimodal Engagement Recognition，WACV2026](https://openaccess.thecvf.com/content/WACV2026/papers/Tran_Ordinal-Aware_Multimodal_Engagement_Recognition_for_Collaborative_Learning_WACV_2026_paper.pdf) | 原文参考文献[34]引用CMOSE；其主要实验在自建COLER，不能列成CMOSE实验模型 | 需要骨架、全身RGB、脸RGB、课堂上下文；原文未找到作者代码链接，COLER需申请 | 精读序数监督与融合思路；当前不作为即刻可运行的CMOSE主baseline |
| [PD-EviMEA，Frontiers2026](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2026.1903940/full) | 原文§4.2.2/4.4/4.5明确使用CMOSE官方特征和划分 | I3D+BERT+acoustic；排除了OpenFace。当前输入兼容性较高，但全文未确证完整公开训练代码 | 优先审阅CMOSE子模块；需核实门控、校准和样本集合，不能只依摘要认定可复现 |
| [GLP-Fusion，TMM2026](https://doi.org/10.1109/TMM.2026.3685539)；[作者主页](https://shshen-closer.github.io/) | OpenAlex给出引用边，作者主页确认论文存在；本轮未取得可核验全文，**未独立确认CMOSE实验** | 未确证公开代码和适配现有特征的条件 | 保留优先候选，先取得全文和代码证据，再决定是否值得复现 |
| [Deep learning for student engagement analysis in educational psychology，2026](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2026.1764399/full) | 声称使用CMOSE；其数据段引用的Saleem & Aslam与Wu等原CMOSE来源不同，需要核实 | 使用16帧RGB与重新划分的学生级8:1:1；未找到明确代码链接，不匹配现有特征包 | 暂列“来源/协议待核查”。不能直接作为同协议成绩对照，也不能据此作不当研究指控 |
| [EduGage v2](https://arxiv.org/html/2605.01238v2)；[作者代码](https://github.com/ZikangLeng/EduGage) | 引用CMOSE用于数据集比较；实验针对自有EduGage，不是CMOSE实验 | 有公开代码；核心为多种传感器和1–5自评标签，任务不同 | 方法和评价参考，不作为现成CMOSE四分类baseline |

“未找到代码”只表示本轮未确证公开入口，不等于不存在。DP-MR的会议索引与UBC摘要分别记录，不将摘要当成已精读的正式论文。

额外任务匹配提醒：[UAPE-CLIP](https://link.springer.com/article/10.1007/s44443-026-01216-1)将DAiSEE四个情感维度各二值化，评价四维多标签预测；不能把它的Acc直接与只预测Engagement四级分类的Acc比较。它可作视觉语言方法阅读，不因数值高就优先当本项目同任务baseline。

## OpenAlex返回的13条记录：全清单标题级处理

下面是索引初筛；除上表已核查者，其余尚未逐篇全文审阅。

| 标题 | 索引日期 | DOI | 初筛动作 |
|---|---|---|---|
| Personality-Aware Engagement Prediction in Online Learning | 2025-10-20 | 10.1145/3746270.3760234 | 查原文数据集、人格/身份输入与代码，不先假定用CMOSE实验 |
| “Did you sleep well?”: A Multimodal Sleep Diary for Sustained Self-Reporting by Children | 2025-04-24 | 10.1145/3706598.3713425 | 非同一预测任务，背景参考，主baseline低优先 |
| A multimodal AI framework for real-time student engagement detection and adaptive feedback in higher education | 2026-03-18 | 10.1007/s44443-026-00639-0 | 主题相关，但多个数据集模态/标签与处理须逐项核实，代码未确证；不先采用其高分 |
| Student Engagement Estimation in Classroom Videos Using Video Swin Transformer | 2025-10-14 | 10.1007/978-981-95-3358-9_5 | 查原文任务与代码，列候选 |
| Ordinal-Aware Multimodal Engagement Recognition for Collaborative Learning | 2026-03-06 | 10.1109/WACV61042.2026.00239 | 已核对CORE-Net/主要在COLER实验，序数方法优先读 |
| Group Learning Integrating Behaviors and Emotions Recognition to Assess Student Engagement in Classroom Context | 2025-11-06 | 10.1109/KSE68178.2025.11309476 | 查群体/个体输出、数据及输入兼容性 |
| Making the Silent Seen: GAN Augmentation for Low-Engagement Detection | 2025-11-25 | 10.1109/CENIM67940.2025.11325760 | 稀有类增强相关，先核查是否使用公开学生参与度数据及有无代码 |
| Real-Time Prediction of Player Engagement From Multimodal Data | 2026-01-01 | 10.1109/TMM.2026.3673558 | 玩家任务，不直接等同学生参与度；融合思路可参考 |
| GLP-Fusion: A Hierarchical Multimodal Fusion Framework for Robust Student Engagement Prediction | 2026-01-01 | 10.1109/TMM.2026.3685539 | 优先取得全文，输入/数据/代码待确认；1/1可能为年度索引日期 |
| Shallow and deep learning approaches for predicting learners’ engagement in electronic learning systems: feature selection, extraction and engineering approaches | 2026-04-21 | 10.1007/s00521-026-11987-3 | 查具体任务、数据集和公开实现，列待筛 |
| Assessing multidimensional student engagement in studio-based design learning: a traceable multimodal framework for teacher-led inquiry | 2026-08-17 | 10.3389/fpsyg.2026.1903940 | PD-EviMEA；现有特征兼容性较高，优先方法子模块 |
| Deep Models for Sequential Prediction of Student States in Vocational Undergraduate Teaching Scenarios | 2026-04-24 | 10.1145/3801438.3806926 | 查原文数据、模型及可复现性，列待筛 |
| Dual-Pool MocoRank: A Controllable Accuracy–Class-Balance Frontier for Student Engagement Detection | 2026-09-01 | 10.23919/AISE.2026.000014 | 索引条目，需取得一手论文；官方UBC摘要已证实同主题CMOSE实验 |

不根据标题或期刊名判定论文可靠性，也不把所有引用边当作直接竞争方法。最终筛选表至少保留：一手链接、引用位置、实验数据、标签任务、输入、split、指标、代码入口、运行门槛、是否值得精读、拒绝/保留理由。

## 可执行性对照：已有精读论文

- [Abedi官方仓库](https://github.com/abediai/ResNet-TCN)已确认含ResTCN.py、TCN.py、datasets.py、train.py和帧提取脚本；输入为视频帧，依赖版本较旧，代码存在并不证明已在当前环境复现性能。
- 它在DAiSEE上的任务适配性较强；当前CMOSE没有原RGB，不能用已提取I3D向量冒充逐帧ResNet输出。
- CMOSE机制审计和现有缓存继续保留；缺失主干配置的精确数字复现不再占据本周全部研究时间。
