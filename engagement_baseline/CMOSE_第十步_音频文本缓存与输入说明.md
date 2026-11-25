# CMOSE 第十步：音频、文本缓存与输入协议

日期：2026-11-07。本步骤接续第九步审计，处理发布的声学特征与转写，不重新提取原始波形，也不训练模型。

## 1. 本次处理规则

所有 12,197 条样本按既有 `visual_v1/manifest.csv` 的顺序排列，标签和划分继续来自既有主标签。音频元数据中的旧标签不参与覆盖。每行保留版本冲突、时间边界差异、共享声学输入及课堂片段分组标记。

分别保存三个布尔标记：

- `metadata_known`：元数据记录存在。缺失的 386 条保持未知。
- `audio_mask`：发布元数据标为有音频，且第九步声学序列结构检查通过。
- `text_mask`：转写非空且 BERT 特征检查通过。

另有 `visual_mask` 表示现有 OpenFace＋I3D 联合可用。掩码表示发布数据中的可观察状态，不表示已人工核实目标学生的说话身份。

## 2. 保存了哪些输入

缓存目录：`data/cmose_cache/audio_text_v1/`。

| 文件 | 形状／类型 | 用途 |
|---|---|---|
| bert_released.npy | 12,197 × 768，float32 | 发布的 BERT 向量；不重新训练或分词 |
| ac6_released.npy | 12,197 × 6，float64 | 原发布六维声学值，保留数值哈希对应 |
| bert_masked.npy | 12,197 × 768，float32 | text_mask 为假的行置零；其他行保留发布值 |
| ac6_scaled_masked.npy | 12,197 × 6，float32 | 本地训练集标准化后，audio_mask 为假的行置零 |
| audio_mask.npy / text_mask.npy | 12,197，bool | 独立音频、文本掩码 |
| metadata_known.npy / visual_mask.npy | 12,197，bool | 未知状态及视觉可用性 |
| labels.npy / split_codes.npy | 与视觉缓存完全一致 | 主标签与原划分编码 |
| transcripts.jsonl | 每行一个样本 | 精确转写、样本 ID、模态状态 |
| manifest.csv | 每行一个样本 | 缓存下标、版本冲突、共享输入和协议标记 |
| scaler.json / scaler_fit_indices.npy | 参数／行索引 | 声学标准化的来源和拟合样本 |
| indices_*.npy | 各协议的行索引 | 自然缺失总体及结构完整子集 |
| metadata.json | 完成标记与 SHA256 | 来源、配置规则、文件完整性及限制 |

转写保留原字符串，包括原大小写、标点和空白。已知空转写保存为 `""`；没有元数据的样本保存为 `null`。没有补写文本、修正 ASR、拼接聊天信息或用类别信息生成文本。

默认非零向量保留在 released 文件中以便追溯，但不能直接作为有效观察输入。推荐使用 masked 文件并同时传入掩码。零向量也可能是某个真实值经变换的结果，因此模型不能仅凭“是否全零”替代掩码。

## 3. 标准化范围

仅在 **train ＋现有视觉联合可用＋audio_mask=true** 的样本上拟合六维声学均值与总体标准差（ddof=0），验证和测试只应用这些参数。标准差小于 1e-12 的维度使用 1 作为除数。缺失模态在变换后置零。

这是本地额外的训练集变换。原发布六维特征是否已经标准化、原拟合范围和六维字段顺序仍未确认；再次拟合不能证明或消除上游可能存在的问题。本缓存也不是论文七维声学输入的严格复现，没有擅自补上第七项。

BERT 仅执行缺失掩码处理，不额外逐维标准化。若以后采用新的课堂片段隔离划分，必须为新训练集合重新拟合声学参数，不能复用当前 scaler。

## 4. 两套原协议，各自保存两种样本范围

| 协议与范围 | train | validation | test |
|---|---:|---:|---:|
| official_available_joint_visual，自然缺失总体 | 8,567 | 2,138 | 1,191 |
| 同协议，视觉＋音频＋非空文本结构交集 | 1,974 | 494 | 281 |
| full_csv_overlap_filtered_joint_visual，自然缺失总体 | 8,567 | 2,132 | 1,189 |
| 同辅助协议，结构交集 | 1,974 | 493 | 280 |

自然缺失总体保留无发言、空转写及元数据未知的视觉可用样本。结构交集只用于补充分析，不能用它的测试分数与不同样本集合上的视觉分数直接比较。

现有辅助协议只处理此前发现的视觉 CSV 重叠，不解决本轮发现的共享课堂声学输入。`shared_clip_group` 为会话号＋片段号，可用于后续设计组隔离评估；本次没有生成新划分，也不将当前结果解释为跨学生泛化。

## 5. 加载示例

在项目目录使用已有 engagement 环境：

```python
from pathlib import Path
import numpy as np
from cmose_audio_text import AudioTextCache

root = Path(r'D:\CV论文\engagement_baseline')
cache = AudioTextCache(
    root / 'data/cmose_cache/audio_text_v1',
    root / 'data/cmose_cache/visual_v1',
)
indices = np.load(root / 'data/cmose_cache/audio_text_v1' /
    'indices_official_available_joint_visual__natural__train.npy')
batch = cache.batch(indices[:32])
# batch 中包含 sample_id、BERT、ac6、独立掩码、标签及配对视觉数据。
```

加载器检查缓存文件哈希、视觉清单顺序和标签一致性。视觉 chunks 与 I3D 来自已有原缓存，仍需沿用对应训练协议的视觉预处理；本步骤没有悄悄对视觉数据重新标准化，也未创建融合网络。训练时仅使用选定协议的 train 索引；缓存包含验证和测试行不代表它们可以参与拟合。

## 6. 运行与核验

```powershell
& 'D:\miniconda3\envs\engagement\python.exe' -X utf8 'D:\CV论文\engagement_baseline\14_prepare_cmose_audio_text.py'
& 'D:\miniconda3\envs\engagement\python.exe' -X utf8 'D:\CV论文\engagement_baseline\tools\verify_cmose_audio_text_cache.py'
```

首次构建流式提取约 9.15 GB 元数据中的文本。完成标记最后写入；完整同来源缓存再次运行只校验复用，部分或过期输出拒绝直接覆盖。核验结果见 [verification.json](data/cmose_audit/audio_text_cache_v1/verification.json)，构建记录见 [build_report.json](data/cmose_audit/audio_text_cache_v1/build_report.json)。

针对性测试覆盖训练集拟合、不让验证值及缺失占位值参与拟合、缺失行变换后归零、无可拟合样本和异常数值拒绝。真实缓存核验另检查全体行、文本哈希、声学数值哈希、统计参数、协议索引及多种状态的实际批次。

本次实际核验通过：12,197 行缓存，11,811 条精确转写（含已知空文本），386 条未知转写 null；1,974 条拟合样本全部来自训练集。包含四种模态状态、四类标签及三个划分的17条真实记录加载为配对批次，BERT形状17×768、ac6形状17×6、视觉分块17×147×20、I3D形状17×1024。针对性3项测试通过。本轮不产生训练或测试性能分数。

## 7. 后续实验边界

下一步可实现同协议的视觉＋声学、视觉＋文本和联合融合对照，显式使用模态掩码，并保持少数类指标及自然缺失总体评价。此前的 200 条标签版本冲突、未知模态、六维声学语义和共享语音归属问题仍应保留，不因缓存生成成功而视为已经解决。是否采用共享课堂上下文，或要求目标学生自身语音，应在方法定义中明确。
