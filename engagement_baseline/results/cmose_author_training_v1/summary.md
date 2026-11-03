# CMOSE 单轮训练pilot

状态：一轮训练集pilot完成；不等于论文性能复现。

训练8567条，验证协议2138条；本轮验证推理0，测试推理0。

单轮耗时6.95秒；1200轮线性外推约2.32小时，仅供CPU预算，未含后续验证及全部运行波动。

首轮记录：{"epoch": 1, "learning_rate": 0.0005, "train_loss_batch_mean": 2.1454635823474213, "training_samples": 8567, "optimizer_steps": 34, "enqueued_samples": 8448, "skipped_enqueue_samples": 119, "queue_pointer": 256, "key_train_during_epoch": false, "validation_performed": false, "validation_accuracy": null, "validation_avgacc": null, "best_epoch": null}

已保存完整恢复点。当前不继续长训练；用--phase train可从第2轮继续。
