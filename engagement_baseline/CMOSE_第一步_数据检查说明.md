# CMOSE 第一步：运行数据检查并读懂结果

这份说明对应现有数据目录 `D:\CV论文\engagement_baseline\data\cmose_raw_data`。本阶段的目标是弄清楚“一个样本是什么、标签在哪里、特征如何对应、有哪些缺失”，完成后再处理全部特征和训练模型。

检查脚本已经创建并在真实数据上运行通过。你可以按照下面的步骤自行运行一次，熟悉项目。运行会更新派生报告，原始数据保持原样。

## 1．用 PyCharm 打开项目

打开文件夹：

```text
D:\CV论文\engagement_baseline
```

如果该项目已经打开，直接在左侧项目文件列表继续操作。运行脚本前应当能看到：

```text
engagement_baseline
├─ 01_check_environment.py
├─ 02_inspect_cmose.py
├─ CMOSE_第一步_数据检查说明.md
└─ data
   ├─ cmose_raw_data
   │  ├─ final_data_1.json
   │  ├─ secondFeature.zip
   │  ├─ new_bert_ac_dict.json
   │  ├─ label_results_w_audio_final.json
   │  └─ README.md
   └─ cmose_audit
```

`cmose_raw_data` 是原始数据；`cmose_audit` 是程序生成的检查结果。两者分开放置。

## 2．确认 Python 解释器

在 PyCharm 的 Python Interpreter 设置中确认解释器路径为：

```text
D:\miniconda3\envs\engagement\python.exe
```

这个环境已经安装 PyTorch、NumPy、pandas 和 scikit-learn。`02_inspect_cmose.py` 只使用 Python 标准库，这一步不用安装新依赖。

## 3．运行已有环境检查

打开 `01_check_environment.py`，右键选择运行当前文件。检查底部 Run 窗口，解释器路径应与上面一致，最后应出现：

```text
检查通过：前向计算、反向传播和一次参数更新均正常。
```

当前 PyTorch 为 CPU 版，显示 `CUDA 是否可用：False` 是符合现有配置的。该脚本只使用两个虚构样本，说明计算环境能运行，不是参与度识别结果。

## 4．运行真实数据检查

打开 `02_inspect_cmose.py`，右键运行该文件。脚本中的默认路径已对应当前目录，不需要手动修改代码或设置工作目录。

程序依次做四件事：

1. 读取 ZIP 内文件目录，忽略 `__MACOSX` 系统元数据，建立有效 CSV 对应关系。
2. 流式读取全部 `final_data_1.json`，检查标签、划分、样本编号和 I3D 向量。
3. 从训练、验证、测试各选一个 CSV，完整读取这三个文件，检查列、时间戳、检测成功率和数值。
4. 将清单和报告写到 `data\cmose_audit`。

在 PowerShell 中运行的等价命令是：

```powershell
& 'D:\miniconda3\envs\engagement\python.exe' -X utf8 'D:\CV论文\engagement_baseline\02_inspect_cmose.py'
```

PyCharm 和 PowerShell 二选一即可。

## 5．核对底部输出

这份数据的首轮真实检查结果为：

```text
检查结束：completed_with_warnings
标签记录：12197；CSV：12197；缺CSV：0；无标签CSV：0
划分：validation 2193，train 8783，test 1221
I3D维度：1024维11902条，0维295条
```

`completed_with_warnings` 表示检查已完成，同时发现需要在后续处理的情况。首轮进程退出码为 0。若出现 `[检查未完成]`、异常回溯或非零退出码，应先解决该错误，再使用新结果；不能只看目录里是否存在旧报告。

这一轮没有发现标签与有效 CSV 对应缺失。此前按 `.csv` 扩展名统计的 12,199 个条目中，有两个属于 `__MACOSX` 元数据；真正参与匹配的是 12,197 个。

## 6．先阅读简明报告

打开：

```text
D:\CV论文\engagement_baseline\data\cmose_audit\audit_summary.md
```

当前发布文件中的划分与类别如下，后续起步基线使用这些实际划分：

| 划分 | HD：0 | DE：1 | EG：2 | HE：3 | 合计 |
|---|---:|---:|---:|---:|---:|
| train：训练 | 250 | 1591 | 6099 | 843 | 8783 |
| validation：验证 | 62 | 397 | 1524 | 210 | 2193 |
| test：测试 | 35 | 221 | 847 | 118 | 1221 |

训练集用于更新模型参数，验证集用于选择模型和超参数，测试集用于最终评价。原始 `split=unlabel` 对应验证集，这是作者 README 中明确的约定。

实际发布文件的总数与比例与论文描述不完全一致，应记录这个差异，不强行修改成论文中的数字。

## 7．看懂样本清单 manifest.csv

打开 `data\cmose_audit\manifest.csv`。这是整理后的样本目录，每行对应一个视频片段，共 12,197 行样本记录。

| 字段 | 含义 |
|---|---|
| sample_id | 样本唯一编号，用它把标签和不同特征对应起来 |
| label_text / label_id | 原始文字标签与固定的 0、1、2、3 编码 |
| source_split / split | 原始划分名称与整理后的 train、validation、test |
| session_id | 会话编号 |
| person_id_within_session | 该会话内的人物编号；不能直接假定跨会话仍是同一个人 |
| clip_index | 片段编号，后续重建时间顺序还需核对时间元数据 |
| agreement | 发布数据中的标注一致性字段，本步骤只记录 |
| has_openface_csv | 是否有对应的 OpenFace CSV；本轮全部为 1 |
| zip_member | 对应 CSV 在压缩包内部的完整名称 |
| i3d_dim | I3D 向量长度：正常为 1024，空列表为 0 |
| i3d_is_finite_1024 | 是否是长度1024且所有元素为有限数值的向量 |

例如 `video5_146_person5` 表示第5场会话中 person5 的第146个片段。它对应 ZIP 中的 `secondFeature/video5_146_person5.csv`；标签和划分在 `final_data_1.json` 中。

## 8．区分“一个样本”和“一帧特征”

一个 CSV 对应一个视频片段，也就是一个分类样本。CSV 内多行对应片段内的各帧。最终四分类预测对应整个片段，不能把每帧当成独立标注的训练样本。

抽查文件为 714 列，其中有面部关键点、凝视、头姿、AU 及元数据。第一版准备使用的核心视觉特征共49列：凝视8列、头姿6列、AU35列。确切列名已经保存在：

```text
data\cmose_audit\openface_columns.txt
```

`frame`、`timestamp` 用于定位和排序，`success`、`confidence` 用于质量检查。它们与49列核心预测特征分开保存。

打开 `sample_rows_preview.csv` 可以查看抽查文件的前几帧，先观察同一 `sample_id` 下帧号和时间如何变化，再观察各特征的数值。这个文件只用于理解格式，不是训练缓存。

## 9．理解本轮提醒

**295 个样本的 I3D 是空列表。** 对应 OpenFace CSV 仍存在，不应因为缺 I3D 就自动从视觉基线中删除它们。后续加 I3D 时，再明确缺失处理和统一比较的样本范围。

**部分抽查帧的人脸检测失败。** 例如 `video10_100_person2` 的 `success=1` 比例约89.09%。完整特征处理阶段应统计全部文件的失效帧，再固定处理规则。

**官方划分存在同一会话内同一人物跨集合。** 起步复现先保留官方划分；后续应另做人物或会话隔离的评估。官方划分结果不能直接描述为对未见学生的泛化能力。

这些提醒已经记录到报告。本步骤没有删除样本、补齐向量或调整划分。

## 10．明确检查边界和下一阶段

已完成：全部标签及 I3D 向量检查、全部合法 CSV 文件名对应检查，以及3个 CSV 的完整内容抽查。

尚未完成：其余 CSV 的逐帧质量统计、整个 ZIP 的 CRC 校验、BERT和声学特征验证、9GB语音元数据解析，以及跨会话人物身份核实。本轮结果不能代表这些项目已经通过。

下一阶段按以下顺序实现：读取所有 CSV 的49列核心特征与质量字段，固定失效帧处理规则，保存小型缓存；随后构造每片段的 mean/std/min/max 共196维统计特征；最后使用训练集拟合标准化参数，并训练小型 MLP 四分类基线。

后续已增加 `03_audit_cmose_csv_quality.py`，用于全面CSV质量统计和整个ZIP的CRC校验，操作见 `CMOSE_第二步_全面CSV检查说明.md`。视觉特征缓存安排在这项检查之后。本阶段没有训练真实模型，也没有生成可作为论文结果的准确率。

