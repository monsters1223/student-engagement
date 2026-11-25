# DP-MR全文核对：CMOSE架构、训练参数与复现边界

日期：2026-11-04。最初依据聊天截图，现已用用户提供的完整PDF核对，Markdown仅作导航，图表和公式以PDF为准。本文的页码同时给出物理PDF页与期刊印刷页；两者相差255。

- PDF：`D:\downloads\Dual-Pool_MocoRank_A_Controllable_AccuracyClass-Balance_Frontier_for_Student_Engagement_Detection.pdf`，共25页，期刊pp.256–280。
- 标题：Dual-Pool MocoRank: A Controllable Accuracy–Class-Balance Frontier for Student Engagement Detection。
- 作者：Mahmoud A. Salem、Islam I. Osman、Mohamed S. Shehata、Abdallah Mohamed；通讯作者Mahmoud A. Salem。
- 出处：IEEE/SWU Artificial Intelligence Science and Engineering，2(3)，2026，DOI `10.23919/AISE.2026.000014`。
- 已逐页查看与本问题相关的完整渲染页：PDF第3、4、5、7、8、10、19、20、21页；其余正文作文本检索与交叉核对。渲染及提取文本保存在`data/cmose_cache/paper_review_dp_mr/`。

**结论：该文补充了可用的架构和训练参数，但仍属于独立重实现，不能把它当成原CMOSE完整配置的恢复。** §3.2说明沿用CMOSE架构；§8第4项同时明确不能保证精确复现原单FIFO实现。两处说法应一起引用。我们本地已经取得原作者部分公开loss/train代码，但仍缺完整OpenFace+I3D训练链，不能笼统转述为“原作者完全没有公开代码”。

对外准确表述：“依据DP-MR §3.2、图2所报告架构，结合已审计原CMOSE公开MoCoRank机制构建的视觉重实现”。若两者混合，必须逐项披露，不能称为“DP-MR作者原实现”或“精确复现原CMOSE”。

## 一、已取得的视觉参数

| 参数/操作 | PDF第3–4页，§3.2及图2 | 现有本地重建版 |
|---|---|---|
| OpenFace基础特征 | 49维：gaze8、pose6、AU35 | 相同基础维度 |
| 时间分块T | **10**，每块每特征3个统计量，输入[B,147,10] | T20，[B,147,20] |
| TCN前逐时间步投影 | **Linear147→128、ReLU、Dropout0.2** | 无单独投影，直接进入首个TemporalBlock |
| TCN层级 | §3.2明确 **4-level** | 3个TemporalBlock |
| TCN输出 | 图2为[B,128,10]，即输出通道C128 | 输出通道C64 |
| TCN卷积核 | 图2写kernel3，并注明WeightNorm和因果左填充 | kernel3；同类因果/WeightNorm结构 |
| I3D attention-query分支 | **1024→256→128**，图中标ReLU/Dropout | 1024→64→64，激活安排也不同 |
| I3D projection分支 | **1024→256→128**，中间ReLU | 1024→64→64 |
| 注意力聚合后的高层特征 | X_HL为128维 | 64维 |
| 视觉拼接与pool embedding | **128＋128＝256维** | 64＋64＝128维 |
| 视觉评分头 | 256维输入的归一化线性head，输出[-1,1]标量 | 128维输入的同类head |

这里T10指十个时间块，不是只取十帧。B是batch size。C128是TCN输出通道，不是拼接后的视觉embedding；后者是256维。只把旧配置的hidden_dim改128还不够，需要补前置投影，并把I3D MLP中间维度单独设256。

4-level通常对应4个TemporalBlock/时序层级；若每个block含两次卷积，就不能简单说总共只有4个卷积算子。全文仍没有列每个block的完整内部结构、各层通道列表或dilation序列，需向作者索取配置/代码。图上明确的Dropout0.2位于前置投影；不能自动把它认定为所有TCN block和I3D分支的dropout概率。

## 二、图文需要合并阅读的地方

§3.2提到输入BERT为768维，并说最终多模态表示为390维；图2补出了BERT的Linear768→128、ReLU、Dropout0.2。因此维度关系为：

`X_full = X_vis(256) + projected_BERT(128) + acoustics(6) = 390`。

不能直接将未投影的768维BERT与其余特征拼接后声称输出390维。先做视觉阶段时，不需要把语音分支一起实现。

## 三、训练参数已取得，但须按具体结果行选择协议

PDF第7–8页（pp.262–263）§5.2及第21页（p.276）附录A表15给出：

| 参数 | DP-MR明确报告的值 | 使用限制 |
|---|---|---|
| 优化器 | AdamW | 这是DP-MR设置，不能反推所有原CMOSE实验 |
| 视觉初始学习率/weight decay | 5e-4 / 1e-3 | scheduler为cosine annealing，未列全部调度参数 |
| batch/loader workers | 256 / 4 | WeightedRandomSampler得到近似均衡batch，并非每批严格64条/类 |
| 常规Phase 1 | 最多1200轮，验证AvgAcc早停patience150 | 与表1/4完整训练协议不同，见下文 |
| 常规Phase 2 | 300轮，patience50 | 图2/§3.5注明视觉分支解冻联合微调 |
| Phase 2视觉LR | 图2：音频分支LR的0.1倍；表15：上方视觉LR的0.1倍 | 表15未独立列音频LR，具体参数组仍需配置核实 |
| EMA momentum | 0.999 | 不能据此确定buffer处理与train/eval行为 |
| Center Loss | λ=0.2，embedding与center先L2归一化 | 图3注明center用独立SGD；SGD学习率等未给全 |
| 每个pool容量 | 2048 | B池各类512；N池配额(58,371,1422,197)，均为按类FIFO队列 |
| α | 开发方案0.3；扫描0、0.3、0.5、0.7 | α=1仅作自然池压力测试；不是原作者FIFO控制组 |
| DPMR-FULL附加项 | hard-negative×2；同类特征mixup Beta参数0.4、概率0.3；feature-group dropout0.1 | 这些不是基础单池MoCoRank设置，不应全放进原模型baseline |
| GPU | 两张RTX A6000 48GB用于并行独立实验，每个run只用一张 | 是报告硬件，不是最低显存需求 |

**表1/表4与表3不能混用。** PDF第8–10页（pp.263–265）明确区分：

- 表1/表4：DPMR-BASE、视觉单模型、固定阈值(-0.5,0,0.5)、完整1200轮、关闭早停，选择验证Acc最优的Phase-1 checkpoint。α=0.5对应76.00% Acc / 57.62% AvgAcc。
- 表3：较短训练、按验证AvgAcc早停与选模。α=0.3对应69.53% / 59.28%；α=0.5对应74.12% / 56.02%。
- 因此不能拿“α=0.3、AvgAcc早停”的日志去追76.00% / 57.62%，也不能把α=0.3称为不依赖协议的最优参数。

附录表16还给出Center Loss λ扫描、决策规则C扫描等；这些属于后续扩展，不是当前恢复视觉主干的前置条件。

## 四、仍未被全文解决的关键问题

### 1. 缺失数据与样本集合

§5.1（PDF第7页/p.262）报告官方8783/2193/1221，共12197条，使用发布特征“without modification”；§8也以1221条测试样本为分母。全文未找到缺失I3D、OpenFace success=0或空片段的处理说明。

本地审计已确认295条空I3D、6条全失败OpenFace，二者不重叠；当前联合视觉可用协议为8567/2138/1191。缺失I3D跳过有原CMOSE作者issue回复依据；额外排除全失败OpenFace是我们已披露的处理。因此DP-MR的1221条与我们的1191条尚不能认定为同一有效测试集合。

需确认DP-MR上述数字是原split规模还是实际参与评估规模；是否补零、排除、重算，或者取得不同版本文件。不能仅凭“官方split”就作同协议比较。

### 2. 预处理与TCN内部配置

T10和49×3维已确定，但分块边界、短序列、三个统计量的实际定义/顺序和variance自由度、失效帧、空块、标准化顺序/拟合范围没有完整说明。TCN逐层通道、dilation、block内卷积数、内部dropout和I3D dropout概率仍缺。

### 3. loss与队列状态的实现细节

§3.3式(3)写按所有batch–pool配对归约；同类配对文字写小L1项“toward the class target”。这与本地已直接对照原作者代码的“按标签距离分别取mean再求和；同类项约束两条score之差”不完全相同。仅凭论文不能断定DP-MR实际代码采用哪一套，必须保留差异而非悄悄覆盖已审计loss。

图3（PDF第5页/p.260）另外注明：pool未填满2048前回退到MSE；更新步骤将push写在优化之后。原公开实现的人工初始化满pool、enqueue时机等不同。图文只能作为DP-MR实现线索，尚不能替代逐行代码确认。

§7.6指出阶段切换时保留EMA连续性很重要；但参数与buffer如何更新、key encoder的train/eval状态、尾batch与每类队列填满条件等仍需源码。

### 4. 多模态设置

- DP-MR图2写第二阶段解冻视觉网络、视觉学习率为音频分支的0.1倍、约300轮。
- 原CMOSE §5.1写加入音频时冻结视觉提取器。它们是训练策略差异，不否定图2作为主干结构参照的价值。
- 原CMOSE式(6)列出包含语音长度L在内的7个声学项；DP-MR图2仍仅写6项，正文没有逐项化解差异。
- 图2表示静默片段的BERT投影和acoustic均在clip级置零；静默判定规则仍需代码。

原文对照：[CMOSE §4.2及§5.1](https://arxiv.org/html/2312.09066v2)，结合此前本地源码审计；本轮未重新联网检索。

## 五、该文不是已成功复现原MoCoRank的证据

§5.4、§7.6、§8第4项及结论（PDF第8、19–21页）共同明确：

- **MR-REPL**：α=1、单个按类别固定容量的自然先验pool，训练坍塌，仅作为下界压力测试。它不是收敛的原单FIFO MoCoRank baseline。
- α=0也是按类分层的平衡池，并非原作者随batch更新类别组成的普通FIFO。
- 77.48% / 60.94%及78.14% / 55.74%是引用原CMOSE的外部结果，不是DP-MR作者重新跑出的成绩。
- 最近似的单模型固定阈值DPMR-A05为76.00% / 57.62%，且带Center Loss。其AvgAcc比原MR+CL的55.74%高1.88个百分点，比原MoCoRank-only的60.94%低3.32个百分点。
- 表2有单模型DPMR-FULL（64.46% / 62.41%），其余主要frontier行采用三checkpoint融合再拟合决策规则。不能把这些全部称为同输入、同预算、同选模的单模型改进。
- EMBED-LR是在冻结score和embedding上拟合多项逻辑回归分类器，作者明确说它不是概率校准。此前筛选/计划中的泛称“后校准”应改为“训练后决策规则拟合/分类器重拟合”。
- 多数训练配置仅一个run；固定预测的bootstrap区间不替代多训练种子。小幅提升不应直接写成稳健优势。

这篇与我们的“类别不平衡＋序数监督”方向高度相关；平衡/自然双池及冻结表征上的决策边界重拟合都必须作为已有工作处理，不再作为未经比较的新贡献。

## 六、DAiSEE实验能借鉴什么

§5.3（PDF第8页/p.263）明确是**目标域微调**，不是zero-shot跨数据集：从CMOSE DPMR-FULL V17 seed42初始化，DAiSEE训练集拟合OpenFace normalizer，官方split，均衡采样，AdamW 1e-4、weight decay1e-3、cosine到约1e-6，最多250轮、patience80，验证AvgAcc选checkpoint，再用验证集选择阈值。

§9声称只使用公开预提取CMOSE与DAiSEE特征、不访问原视频，但本文材料未提供足够可核验的DAiSEE特征文件入口/版本。用户已取得DAiSEE，不等于已取得与该文完全相同的OpenFace/I3D/BERT/acoustic特征。应索取具体feature manifest，不能默认无额外提取成本。

报告的DAiSEE成绩依阈值选择目标变化：验证Acc选阈值为51.18% / 26.05%，验证AvgAcc选阈值为42.38% / 33.01%。测试HD仅4条，估计不稳定。这提供跨数据集诊断，不证明DAiSEE上已获得强baseline，也不能据此把原四级标签二值化。

## 七、下一版实验与索取材料的边界

1. 从原04逐帧OpenFace缓存新建T10的分块统计缓存；保留既有T20，不直接reshape，也不凭两个块的variance合并出新块variance。
2. 新建前置147→128投影、4-level TCN、两个1024→256→128分支和256维归一化score head。先按图/正文做结构与维度检查。
3. pool embedding同步设256。现有SourceCompatibleRanker接受embedding_dim参数，但第八步训练适配器明确限制128；需要新入口或明确新版本，不能硬加载旧128维权重。
4. 第一版保留我们已审计的原作者单FIFO与loss机制，先在同一新主干/同一样本集合上比较CE、类平衡对照、MoCoRank；将其标成“图2架构＋原公开机制”的受控重实现。DP-MR双池与Center Loss另作版本，不能混进单池baseline后仍追原表2数字。
5. 训练前锁定训练长度、验证频率、选模指标、阈值与有效样本ID。若目标对照DP-MR表1/4，应采用其1200轮关闭早停/验证Acc协议；若采用短程AvgAcc开发方案，应另表报告。
6. 向通讯作者索取实现、逐行配置、OpenFace预处理、实际使用样本ID/缺失处理、原loss与其实现差异、TCN细节；最好先要表1中A0/A05和表3中A03对应完整材料。论文在§5.2/§7.6及结论明确可合理请求代码/config/logs；不应说有已确认公开下载仓库。

建议阶段顺序是“新主干及受控基线→材料允许时复现DP-MR关键行→针对已知缺口设计自己的机制”。取得DP-MR实现会增加比较可信度，但不把回信作为数据审阅与其余文献学习的开工条件。

本轮完成PDF图表与正文核对、研究记录更新；未修改缓存、主干或训练代码，也未启动新训练。
