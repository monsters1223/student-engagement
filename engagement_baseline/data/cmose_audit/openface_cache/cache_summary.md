# CMOSE 视觉缓存与预处理

- 缓存：`D:\CV论文\engagement_baseline\data\cmose_cache\openface_v1`
- 状态：complete；本次复用已有缓存：True
- 原始片段：12197，全部保留在元数据与offsets中
- 原始帧：4,139,312；候选有效帧：3,999,662
- 序列：float32、49列；统计矩阵：[12197,196]
- 没有有效帧的片段：6，其统计为NaN且不进入视觉协议
- 缓存文件合计：874.14 MiB

## 两个实验协议

| 协议 | train | validation | test | 合计 |
|---|---:|---:|---:|---:|
| official_available_openface | 8779 | 2191 | 1221 | 12191 |
| full_csv_overlap_filtered | 8779 | 2185 | 1219 | 12183 |

主协议沿用官方split，仅将全无候选有效帧的片段标记为不适用视觉模型，不是完整论文设置的精确复现。辅助协议按完整CSV哈希，固定train>validation>test优先级排除低优先级集合中的重复输入，同集合内重复保留。两者都不代表跨学生评估，也未选择冲突标签的真值。

## 统计特征与时序

196维按mean49/std49/min49/max49排列；统计直接在源CSV的float64有效帧上计算，std的ddof=0，最后存float32。序列另以float32保存，原始帧序、时间和失效标记均保留，没有插值或重采样。

缓存阶段未做标准化；后续训练只在所选协议的训练集合上拟合标准化参数。统计特征不保留帧顺序，只作为MLP起步基线；TCN等模型使用序列缓存。

## 实际输入重叠

- official_available_openface：完整CSV跨集合组8；196维统计字节相同的跨集合组8。
- full_csv_overlap_filtered：完整CSV跨集合组0；196维统计字节相同的跨集合组0。

文件SHA256、所有offset/标签/有效帧数已验证；抽取若干原始CSV复算序列与统计，详情见cache_report.json。原始数据未改，未训练模型。
