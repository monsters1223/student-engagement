# DAiSEE视觉Colab运行说明

1. 保留My Drive根目录已有的DAiSEE.zip快捷方式，确认当前Google账号可以读取目标。
2. 另上传本批daisee_visual_bundle_v1.zip到My Drive根目录。此小代码包与CMOSE包独立。
3. 将daisee_visual_v1.ipynb上传并打开到Google Colab，选择GPU运行时。
4. 按单元格顺序：挂载Drive→核验代码与环境→复制及核验原ZIP→GPU小检查。
5. 小检查通过后继续完整特征缓存和9组训练。结果保存在My Drive/daisee_visual_v1，不覆盖CMOSE。
6. 最后下载daisee_visual_comparison_v1.zip，保存到D:/downloads后告知助理复核。

断线恢复：重新连接GPU，按顺序重新运行即可。若运行时消失，源ZIP需重新复制，Drive特征和完成轮次仍在。训练中断最多重做当前未完成轮次。GPU/库版本或代码改变会拒绝复用不同来源缓存与运行；保留旧目录，另立版本，不混用。

若快捷方式不可读：先检查是否使用了拥有访问权限的Google账号、Drive是否挂载成功，以及文件管理器显示的实际挂载路径；笔记本顶部SOURCE_ZIP可编辑。不要重新下载或重新上传15GB数据作为第一步。

本批配置：冻结ResNet18_Weights.IMAGENET1K_V1，32帧×512维，FP32；统一Conv1d时序头；CE/逆频率weighted/平衡sampler，每种42/43/44三种子。最多30轮、patience5，验证Macro-F1选模。不使用测试集，不做多模态融合，不属于作者模型严格复现或新方法结果。

源码使用现有Colab的兼容Torch/Torchvision组合，不自动升级GPU库。需要Torch>=2.5.1、Torchvision>=0.20.1以及OpenCV/NumPy，实际版本和GPU写入缓存身份。固定权重完整SHA256在第一次下载后保存并核验前缀；代码包不分发外部权重或数据。官方模型来源：https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html 。

本地验证和Colab验证分开：本地合成小训练和真实视频输入检查通过不等于Colab GPU已通过。第一次运行仍须执行笔记本GPU小检查。
