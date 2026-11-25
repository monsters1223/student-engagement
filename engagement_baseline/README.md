# 学生参与度实验：独立环境

本项目使用独立 Conda 环境 `engagement`。

- 项目目录：`D:\CV论文\engagement_baseline`
- Python 解释器：`D:\miniconda3\envs\engagement\python.exe`
- Python：3.11.17
- PyTorch：2.5.1，CPU 版
- 数据处理依赖：见 `requirements-data.txt`

2026-10-25 已完成安装和验证：`pip check` 未发现依赖冲突，
`01_check_environment.py` 在新环境中运行通过。完整 pip 依赖版本保存在
`requirements-lock.txt`，用于记录这次已验证的环境。

## 在 PyCharm 中使用

1. 打开项目目录 `D:\CV论文\engagement_baseline`。
2. 在设置中搜索 `Python Interpreter`（Python 解释器）。
3. 添加本地已有解释器，选择 `D:\miniconda3\envs\engagement\python.exe`。不同 PyCharm 版本的菜单名称可能不同。
4. 将它设为当前项目解释器。
5. 右键运行 `01_check_environment.py`。输出中的解释器路径应包含 `envs\engagement`。

## 文件用途

`01_check_environment.py` 使用两个虚构样本，检查前向计算、反向传播和参数更新。
它不是实际参与度识别实验，不产生可用于论文的结果。

`02_inspect_cmose.py` 检查标签、官方划分、I3D以及CSV文件名对应，并抽查少量CSV。运行说明见 [第一步操作说明](CMOSE_第一步_数据检查说明.md)。

`03_audit_cmose_csv_quality.py` 完整校验ZIP内所有文件CRC，并统计全部CSV的逐帧质量。运行说明见 [第二步操作说明](CMOSE_第二步_全面CSV检查说明.md)。输出位于 `data/cmose_audit/full_csv_quality`。

`04_prepare_cmose_openface.py` 根据 [固定预处理配置](configs/openface_preprocessing_v1.json) 生成保留全部帧及有效掩码的49维序列缓存，同时计算196维统计特征。运行说明见 [第三步操作说明](CMOSE_第三步_视觉缓存说明.md)。大缓存放在 `data/cmose_cache/openface_v1` 并由Git忽略；小型清单、配置与报告放在 `data/cmose_audit/openface_cache`。本步骤不拟合标准化，也不训练模型。

`05_train_cmose_mlp.py` 运行多数类对照与196维统计特征MLP。标准化只拟合训练集合，模型只用去重叠验证集选择，选定后同一权重报告两套测试协议。配置为 [openface_mlp_v1.json](configs/openface_mlp_v1.json)，步骤见 [第四步操作说明](CMOSE_第四步_首个模型实验说明.md)，结果保存到 `results/openface_mlp_v1/seed_42`。

数据检查、版本差异及实际实验结果记录在 [复现记录](复现记录.md)。该MLP是视觉起步对照，尚未实现原论文的完整CMOSE模型或多模态方法。

`CMOSE_论文实现清单.md` 对照正文和公开代码记录实现、缺失参数及MoCoRank差异。`06_prepare_cmose_visual.py` 生成分块min/max/variance与I3D联合缓存；`cmose_visual.py` 实现TCN、I3D引导注意力、拼接、CE头和归一化评分头；`07_check_cmose_visual_backbone.py` 仅使用训练集做真实批次更新检查。详见 [视觉主干操作说明](CMOSE_第五步_视觉主干复现说明.md)。06/07主干检查已通过；MoCoRank和正式训练入口见下一段。

后续的MoCoRank损失、动量网络、FIFO已在`cmose_mocorank.py`实现并通过功能测试。`08_check_cmose_mocorank.py`核验真实训练批次；`09_train_cmose_joint.py`按相同联合可用协议运行MLP/CE/MoCoRank各3个种子，并在全部选模后统一测试。配置为`configs/cmose_joint_training_v2.json`，步骤和差异规则见[MoCoRank与联合协议训练说明](CMOSE_第六步_MoCoRank与联合协议训练说明.md)。BERT/声学尚未接入。

2026-11-07 已完成音频／文本全量检查：`13_audit_cmose_audio_text.py` 检查发布向量及9.15GB元数据；`tools/analyze_cmose_audio_text.py` 分析时间对应、未知模态状态和跨集合共享声学特征；`tools/verify_cmose_audio_text.py` 独立重算汇总。结果在 `data/cmose_audit/audio_text_v1`，详见[第九步：音频与文本检查](CMOSE_第九步_音频与文本检查说明.md)。发现386条元数据缺失、200条标签版本差异；2783条有音频记录，2749条处于视觉＋音频＋非空文本结构交集。向量存在不等于真实模态可用，缓存与融合模型尚未接入。

2026-11-07 已建立 `data/cmose_cache/audio_text_v1`：发布 BERT/ac6、独立模态掩码、精确转写、版本冲突标记及原协议索引按视觉清单对齐。`14_prepare_cmose_audio_text.py` 构建，`cmose_audio_text.AudioTextCache` 加载配对批次，`tools/verify_cmose_audio_text_cache.py` 独立核验。声学本地标准化只拟合1974条训练集可用音频；上游六维特征定义和标准化范围仍未确认。详见[第十步：缓存与输入说明](CMOSE_第十步_音频文本缓存与输入说明.md)。尚未训练融合模型。

## 需要在另一台 Windows 电脑重建时

以下命令供重建使用，当前电脑安装完成后无需再次执行。请在 Conda 终端中运行：

```text
conda create -n engagement python=3.11 pip -y
conda activate engagement
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-data.txt --index-url https://pypi.org/simple
```

PyTorch CPU 安装源来自其[官方版本安装说明](https://pytorch.org/get-started/previous-versions/#v251)。
这里固定版本是为了记录起步环境；后续若复现论文有不同依赖，再按需新建对应环境。

2026-11-09 已完成DAiSEE全量视频核查：9068个视频中9067个可读取，全部未声明音轨；1条CRC失败。75条帧数差异已独立复读并确认含空视频块，其中31条有测试标签。沿用划分CSV、排除CRC失败并保留空块标记的候选范围5357/1429/1784，尚未冻结协议。详见[DAiSEE第二步核查报告](DAiSEE_第二步_视频与模态核查.md)。

2026-11-09 数据与评价协议v1已固定并通过独立核验，详见[协议说明](数据与评价协议_v1.md)及configs/data_evaluation_protocol_v1.json。CMOSE官方8567/2138/1191，输入连接组隔离辅助8180/1870/1846；DAiSEE5357/1429/1784。17_freeze_data_protocol.py生成不可覆盖的清单和DAiSEE32帧索引；主指标四类Macro-F1，三种子42/43/44。辅助划分训练须重新拟合标准化，尚未训练融合基线。
