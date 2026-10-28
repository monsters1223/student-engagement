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

数据检查结果与版本差异记录在 [复现记录](复现记录.md)。真实模型训练尚未开始。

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
