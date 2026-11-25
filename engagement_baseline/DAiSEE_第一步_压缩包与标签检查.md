# DAiSEE 压缩包与标签基础检查

检查日期：2026-11-07。检查文件：D:/CV论文/DAiSEE.zip（15.33 GB）；D:/downloads 顶层未找到同名包。未完整解压，未改动源文件。

## 已完成

全包9080个非目录文件流式读取并检查CRC，视频字节哈希查重，标签、划分列表与目录对应检查。9068个视频；Train/Validation/Test目录分别5482/1720/1866个。三组subject目录分别70/22/21个，官方目录ID无跨集合交集；不等于独立核验了真实身份。成功读取的视频中未发现字节完全相同的文件。

## 必须保留的问题

1. 一个视频CRC失败，独立重读再次确认：`DAiSEE/DataSet/Train/210055/2100552061/2100552061.avi`。应重新取得或替换该成员后复核；当前不要作为完好样本直接使用，也不修改原ZIP。
2. 三个划分标签合计8571条，均找到对应视频；有497个视频未在这三份标签中出现。AllLabels有8925条，其中415条不在划分标签中；划分标签另有61条不在AllLabels中。共有样本的四项标签值一致，61条不是已证实的标签值冲突。机器issues中的all_labels_conflict在本包均指AllLabels缺记录，详见label_comparison_details.json。
3. 三份划分TXT与对应CSV列表均不完全一致，明细见issues.csv。暂不自动合并或删除，需要先选定可复现的标签来源和样本范围。

## Engagement四级分布（按三个划分CSV）

|划分|0|1|2|3|总数|
|---|---:|---:|---:|---:|---:|
|Train|34|213|2617|2494|5358|
|Validation|23|143|813|450|1429|
|Test|4|84|882|814|1784|

这是Engagement一个维度的四级任务，不是将Boredom/Engagement/Confusion/Frustration作为四类。测试类别0仅4条，应报告逐类样本数、召回和F1，避免只以总体准确率判断。

## 尚未完成

视频解码、实际帧数/时长/分辨率和音轨检查尚未执行：当前engagement环境无cv2/av，PATH及已检查的bundled runtime中未找到FFmpeg。CRC成功不能替代解码成功，也不能据此认定全部视频没有音频。后续可安装或定位解码工具，再按需逐个临时提取检查，不要求完整解压15GB数据。当前尚不固定最终实验协议，也没有启动训练。

## 文件

`data/daisee_audit/archive_v1/report.json`：整体统计和ZIP SHA256。
`manifest.csv`：全部视频路径及对应标签。
`issues.csv`：缺失、列表差异和CRC异常。
`crc_and_hashes.csv`：全成员CRC与视频哈希证据。
`label_comparison_details.json`：区分AllLabels缺记录与标签值冲突。

脚本：15_inspect_daisee_archive.py。只读取ZIP，重跑会重建小型审计文件，不会解压全部视频。


更新（2026-11-09）：后续已找到本机OpenCV/FFmpeg环境并完成全量视频及音轨检查。请以[第二步报告](DAiSEE_第二步_视频与模态核查.md)了解最新状态；上文“尚未完成”描述第一轮时点。
