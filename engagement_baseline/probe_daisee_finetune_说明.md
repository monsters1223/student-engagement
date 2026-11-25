# DAiSEE 表征瓶颈判别实验：Colab 运行说明

对应诊断：`DAiSEE_根因诊断_2026-11-18.md`。本脚本只回答一个问题——现有 28.15 的验证 Macro-F1，是"基线配置不当"还是"冻结特征里没有可用信号"。

## 判据

| 结果 | 解释 | 下一步 |
|---|---|---|
| 3 轮内验证 Macro-F1 ≥ 40 | 冻结表征是瓶颈 | 进端到端微调 + 人脸对齐裁剪，作为论文的 DAiSEE 主线 |
| 停在 30 附近 | 瓶颈在标签噪声或任务本身 | DAiSEE 只作失效边界报告，不作为第二个验证集 |

对照值：冻结基线 CE 28.15±0.12。

## 前提

- Drive 根目录已有 `DAiSEE.zip`（此前 `daisee_visual_v1.ipynb` 用的同一个）。
- Colab 运行时选 **GPU（T4 即可）**。
- 不修改 `data/protocols/data_evaluation_protocol_v1/` 下任何文件；脚本按冻结清单读 `daisee_main.csv`，只用 train / validation。

## 步骤

1. 打开 Colab 新笔记本，运行时 → 更改运行时类型 → T4 GPU。
2. 挂载 Drive：

```python
from google.colab import drive
drive.mount('/content/drive')
```

3. 把 `probe_daisee_finetune.py` 和 `daisee_visual.py` 两个文件上传到 `/content/`（`daisee_visual.py` 从项目根目录取，脚本靠它复用协议与解码规则）。协议清单需要同目录结构：

```python
import os, pathlib
os.makedirs('/content/data/protocols/data_evaluation_protocol_v1', exist_ok=True)
```

把本地的 `data/protocols/data_evaluation_protocol_v1/daisee_main.csv` 与 `frozen.json` 一并上传到该目录（这两个文件小，直接拖上去即可）。

4. 先跑 30 秒自检，确认解码与协议通：

```python
!cd /content && python probe_daisee_finetune.py --smoke --zip /content/drive/MyDrive/DAiSEE.zip --out /content/probe_smoke
```

`--smoke` 是 16 条训练 / 8 条验证 / 1 轮，只看有没有报错，输出不作任何判断。

5. 正式跑判别实验：

```python
!cd /content && python probe_daisee_finetune.py \
  --zip /content/drive/MyDrive/DAiSEE.zip \
  --out /content/drive/MyDrive/daisee_probe_v1 \
  --train-n 2000 --val-n 500 --epochs 3 --batch-clips 4
```

## 预期成本

T4 上 2000 条 × 每轮 500 步，约 1.5–2.5 分钟/轮（含从 Drive 读 zip 的解码开销，`--workers 2` 已开）。三轮含验证约 10 分钟。

若解码成为瓶颈，把 `DAiSEE.zip` 先复制到 `/content/` 本地盘再跑，路径换成本地即可。

## 产物

写到 `--out` 目录：

- `probe_config.json`：超参、子集规模、逐类样本数
- `probe_history.json`：逐轮训练损失与验证指标（含逐类 precision/recall/F1、预测数）
- `probe_summary.json`：与冻结基线的差值、判定结论

## 边界

- 这是分层子集诊断，不是完整协议训练，产物不能进论文结果表。
- 不碰 test，不做最终评价，不用验证成绩反推超参。
- 只改变"编码器是否解冻"这一个变量；预处理、帧索引、划分全部沿用协议 v1。
- 若磁盘或 Drive 读取超时导致中断，直接重跑，脚本无恢复点也不写中间权重。
