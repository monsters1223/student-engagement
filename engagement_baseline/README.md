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
