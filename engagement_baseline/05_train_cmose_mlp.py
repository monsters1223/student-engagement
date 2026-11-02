"""第四步：多数类对照与OpenFace统计196维MLP，使用真实CMOSE缓存。

训练集拟合标准化；filtered验证集选模；选完后只推理一次官方测试超集。
同一个checkpoint报告两套固定测试协议。不修改缓存，不训练多模态模型。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


LABEL_NAMES = ["HD", "DE", "EG", "HE"]
LABEL_IDS = [0, 1, 2, 3]
SPLIT_CODES = {"train": 0, "validation": 1, "test": 2}
DEFAULT_CONFIG = {
    "experiment_name": "openface_mlp_v1", "seed": 42,
    "selection_protocol": "full_csv_overlap_filtered",
    "report_protocols": ["official_available_openface", "full_csv_overlap_filtered"],
    "input_dim": 196, "hidden_dim": 128, "num_classes": 4, "dropout": 0.2,
    "optimizer": "Adam", "learning_rate": 0.001, "weight_decay": 0.0001,
    "loss": "cross_entropy", "class_weights": None, "batch_size": 64,
    "max_epochs": 50, "early_stopping_patience": 8, "min_delta": 0.0,
    "selection_metric": "macro_f1", "num_threads": 4, "device": "cpu",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def valid_labels(values):
    source = np.asarray(values)
    if source.ndim != 1 or not len(source) or not np.isfinite(source).all():
        raise ValueError("标签必须是一维非空有限数值数组")
    labels = source.astype(np.int64)
    if not np.array_equal(source, labels) or not np.isin(labels, LABEL_IDS).all():
        raise ValueError("标签必须是0/1/2/3整数")
    return labels


def compute_metrics(y_true, y_pred):
    truth, prediction = valid_labels(y_true), valid_labels(y_pred)
    if truth.shape != prediction.shape:
        raise ValueError("真实标签与预测长度不一致")
    matrix = confusion_matrix(truth, prediction, labels=LABEL_IDS)
    precision, recall, f1, support = precision_recall_fscore_support(truth, prediction, labels=LABEL_IDS, zero_division=0)
    return {
        "sample_count": len(truth), "accuracy": float(np.trace(matrix) / len(truth)),
        "macro_f1": float(f1.mean()), "balanced_accuracy": float(recall.mean()),
        "per_class": [{"label_id": i, "label_name": LABEL_NAMES[i], "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])} for i in LABEL_IDS],
        "confusion_matrix": matrix.tolist(),
    }


def majority_class(y_train):
    return int(np.argmax(np.bincount(valid_labels(y_train), minlength=4)))


def fit_train_scaler(x_train):
    values = np.asarray(x_train, dtype=np.float64)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError("用于拟合标准化的训练特征必须是非空有限二维矩阵")
    return StandardScaler().fit(values)


def transform_features(scaler, x):
    values = np.asarray(x, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("所选协议中存在无效统计特征，不能自动填零")
    result = scaler.transform(values).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("标准化结果存在非有限数值")
    return result


class MLP(nn.Module):
    def __init__(self, input_dim=196, hidden_dim=128, num_classes=4, dropout=0.2):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, num_classes))

    def forward(self, values):
        return self.network(values)


def forward_logits(model, x, batch_size=256):
    values = np.asarray(x, dtype=np.float32)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError("推理输入必须是非空有限二维矩阵")
    model.eval()
    batches = []
    with torch.inference_mode():
        for start in range(0, len(values), batch_size):
            logits = model(torch.from_numpy(values[start:start + batch_size]))
            if logits.shape != (len(values[start:start + batch_size]), 4) or not torch.isfinite(logits).all():
                raise ValueError("模型输出形状或数值异常")
            batches.append(logits.cpu().numpy().copy())
    return np.concatenate(batches, axis=0)


def predict_proba(model, x, batch_size=256):
    logits = forward_logits(model, x, batch_size)
    return torch.softmax(torch.from_numpy(logits), dim=1).numpy()


def evaluate_model(model, x, y, batch_size=256):
    labels = valid_labels(y)
    logits = forward_logits(model, x, batch_size)
    if len(logits) != len(labels):
        raise ValueError("验证特征与标签长度不一致")
    metrics = compute_metrics(labels, logits.argmax(axis=1))
    metrics["loss"] = float(nn.functional.cross_entropy(torch.from_numpy(logits), torch.from_numpy(labels)).item())
    return metrics


def train_mlp(x_train, y_train, x_val, y_val, config, checkpoint_path=None, model=None, verbose=True):
    """该函数只接收train/val，不能读取任何测试输入或标签。"""
    x_train, x_val = np.asarray(x_train, dtype=np.float32), np.asarray(x_val, dtype=np.float32)
    y_train, y_val = valid_labels(y_train), valid_labels(y_val)
    if not np.isfinite(x_train).all() or not np.isfinite(x_val).all() or x_train.ndim != 2 or x_val.ndim != 2 or len(x_train) != len(y_train) or len(x_val) != len(y_val):
        raise ValueError("训练或验证数组不合法")
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(int(config["num_threads"]), os.cpu_count() or 1)))
    torch.use_deterministic_algorithms(True)
    model = (model or MLP(x_train.shape[1], int(config["hidden_dim"]), 4, float(config["dropout"]))).cpu()
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)), batch_size=int(config["batch_size"]), shuffle=True, generator=generator, num_workers=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"]))
    criterion = nn.CrossEntropyLoss()
    best_score, best_epoch, best_state, best_validation = -float("inf"), 0, None, None
    history, bad_epochs = [], 0
    for epoch in range(1, int(config["max_epochs"]) + 1):
        model.train()
        loss_sum = 0.0
        for features, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), labels)
            if not torch.isfinite(loss):
                raise ValueError("训练损失出现非有限数值")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(labels)
        validation = evaluate_model(model, x_val, y_val, batch_size=256)
        score = validation["macro_f1"]
        improved = score > best_score + float(config["min_delta"])
        if improved:
            best_score, best_epoch = score, epoch
            best_validation = validation
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            bad_epochs = 0
            if checkpoint_path is not None:
                checkpoint_path = Path(checkpoint_path)
                temporary = checkpoint_path.with_name(checkpoint_path.stem + ".partial.pt")
                torch.save(best_state, temporary)
                temporary.replace(checkpoint_path)
        else:
            bad_epochs += 1
        history.append({"epoch": epoch, "train_loss": loss_sum / len(y_train), "validation_loss": validation["loss"], "validation_accuracy": validation["accuracy"], "validation_macro_f1": score, "validation_balanced_accuracy": validation["balanced_accuracy"], "best_epoch_so_far": best_epoch, "bad_epochs": bad_epochs})
        if verbose:
            print(f"epoch {epoch:02d}：train_loss={history[-1]['train_loss']:.4f}；val_macroF1={score:.4f}；val_AvgAcc={validation['balanced_accuracy']:.4f}；best={best_epoch}", flush=True)
        if bad_epochs >= int(config["early_stopping_patience"]):
            break
    if best_state is None:
        raise ValueError("未生成有效的最佳模型")
    if checkpoint_path is not None:
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    else:
        model.load_state_dict(best_state)
    model.eval()
    return {"model": model, "history": history, "best_epoch": best_epoch, "best_state": best_state, "selected_validation": best_validation, "stopped_early": len(history) < int(config["max_epochs"])}


def evaluate_test_protocols(model, x_test, y_test, test_indices, protocol_test_indices, majority_label, batch_size=256):
    indices = np.asarray(test_indices, dtype=np.int64)
    labels = valid_labels(y_test)
    if len(indices) != len(set(indices.tolist())) or len(indices) != len(labels):
        raise ValueError("测试索引重复或与标签不对应")
    # 唯一一次测试模型推理；各协议指标只切片这些已固定的预测。
    probabilities = predict_proba(model, x_test, batch_size)
    if probabilities.shape != (len(labels), 4) or not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5):
        raise ValueError("测试概率异常")
    predictions = probabilities.argmax(axis=1)
    majority_predictions = np.full(len(labels), int(majority_label), dtype=np.int64)
    masks, metrics = {}, {}
    for name, selected in protocol_test_indices.items():
        selected = np.asarray(selected, dtype=np.int64)
        if len(selected) != len(np.unique(selected)) or not len(selected) or not np.isin(selected, indices).all():
            raise ValueError("协议测试索引不是官方测试超集的合法子集")
        mask = np.isin(indices, selected)
        masks[name] = mask
        metrics[name] = {"majority": compute_metrics(labels[mask], majority_predictions[mask]), "mlp": compute_metrics(labels[mask], predictions[mask])}
    return {"metrics": metrics, "probabilities": probabilities, "mlp_predictions": predictions, "majority_predictions": majority_predictions, "protocol_masks": masks}


def validate_config(config):
    if set(config) != set(DEFAULT_CONFIG):
        raise ValueError("配置字段与openface_mlp_v1不一致")
    fixed = ["selection_protocol", "report_protocols", "input_dim", "num_classes", "optimizer", "loss", "class_weights", "selection_metric", "device"]
    if any(config[key] != DEFAULT_CONFIG[key] for key in fixed):
        raise ValueError("此脚本仅支持196维、四类、CPU、plain CE/Adam及当前预声明协议")
    for key in ("batch_size", "max_epochs", "early_stopping_patience", "hidden_dim", "num_threads"):
        if not isinstance(config[key], int) or isinstance(config[key], bool) or config[key] < 1:
            raise ValueError(f"配置项{key}必须是正整数")
    if not isinstance(config["seed"], int) or isinstance(config["seed"], bool) or not 0 <= config["seed"] < 2 ** 32:
        raise ValueError("seed必须是0至2^32-1的整数")
    for key in ("dropout", "learning_rate", "weight_decay", "min_delta"):
        if not np.isfinite(config[key]):
            raise ValueError(f"配置项{key}必须有限")
    if not 0 <= config["dropout"] < 1 or config["learning_rate"] <= 0 or config["weight_decay"] < 0 or config["min_delta"] < 0:
        raise ValueError("Dropout、学习率或早停设置不合法")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", config["experiment_name"]):
        raise ValueError("实验名只能使用字母、数字、下划线、点和短横线")


def load_dataset(cache_dir, config):
    cache_dir = Path(cache_dir)
    metadata_path = cache_dir / "cache_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["status"] != "complete":
        raise ValueError("视觉缓存尚未完整生成")
    names = ["stats196.npy", "labels.npy", "split_codes.npy", "cached_manifest.csv"] + [f"indices_{name}.npy" for name in config["report_protocols"]]
    hashes = {}
    for name in names:
        path = cache_dir / name
        info = metadata["files"][name]
        digest = sha256_file(path)
        if path.stat().st_size != info["bytes"] or digest != info["sha256"]:
            raise ValueError(f"训练输入缓存校验失败：{name}")
        hashes[name] = digest
    x = np.load(cache_dir / "stats196.npy", allow_pickle=False)
    y = valid_labels(np.load(cache_dir / "labels.npy", allow_pickle=False))
    split_codes = np.load(cache_dir / "split_codes.npy", allow_pickle=False)
    manifest = read_csv(cache_dir / "cached_manifest.csv")
    n = metadata["sample_count"]
    if x.shape != (n, 196) or y.shape != (n,) or split_codes.shape != (n,) or len(manifest) != n:
        raise ValueError("统计、标签、划分或清单长度不一致")
    if len({row["sample_id"] for row in manifest}) != n:
        raise ValueError("缓存清单存在重复ID")
    for i, row in enumerate(manifest):
        if int(row["cache_index"]) != i or int(row["label_id"]) != y[i] or SPLIT_CODES[row["split"]] != split_codes[i]:
            raise ValueError("缓存清单的行、标签与划分未对齐")
    protocol_indices = {}
    protocol_splits = {}
    for name in config["report_protocols"]:
        indices = np.load(cache_dir / f"indices_{name}.npy", allow_pickle=False)
        if indices.ndim != 1 or indices.dtype != np.dtype("int64") or len(indices) != len(np.unique(indices)) or np.any(indices < 0) or np.any(indices >= n):
            raise ValueError(f"协议索引非法：{name}")
        if not np.isfinite(x[indices]).all():
            raise ValueError("协议包含无效统计行，禁止隐式填充")
        protocol_indices[name] = indices
        protocol_splits[name] = {split: indices[split_codes[indices] == code] for split, code in SPLIT_CODES.items()}
        if any(not len(value) for value in protocol_splits[name].values()):
            raise ValueError("协议存在空划分")
        if {split: len(value) for split, value in protocol_splits[name].items()} != metadata["protocol_counts"][name]:
            raise ValueError("协议集合数量与缓存记录不一致")
    selection = config["selection_protocol"]
    train_indices = protocol_splits[selection]["train"]
    for name in config["report_protocols"]:
        if not np.array_equal(protocol_splits[name]["train"], train_indices):
            raise ValueError("两协议训练集合不同，不能共享本轮训练结果")
    for key in ("source_csv_sha256", "statistics_sha256"):
        sets = {split: {manifest[int(i)][key] for i in indices} for split, indices in protocol_splits[selection].items()}
        if sets["train"] & sets["validation"] or sets["train"] & sets["test"] or sets["validation"] & sets["test"]:
            raise ValueError(f"选模协议仍有完全相同输入跨集合：{key}")
    official_test = protocol_splits["official_available_openface"]["test"]
    test_protocols = {name: values["test"] for name, values in protocol_splits.items()}
    if any(not np.isin(indices, official_test).all() for indices in test_protocols.values()):
        raise ValueError("测试协议不是官方测试超集的子集")
    return {
        "x": x, "y": y, "split_codes": split_codes, "manifest": manifest, "metadata": metadata,
        "protocol_indices": protocol_indices, "protocol_splits": protocol_splits,
        "train_indices": train_indices, "validation_indices": protocol_splits[selection]["validation"],
        "test_indices": official_test, "protocol_test_indices": test_protocols,
        "fingerprints": {"cache_metadata_sha256": sha256_file(metadata_path), "training_input_file_hashes": hashes},
    }


def git_snapshot(project):
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project, capture_output=True, text=True, timeout=5)
        status = subprocess.run(["git", "status", "--porcelain", "--", "engagement_baseline"], cwd=project.parent, capture_output=True, text=True, timeout=5)
        return {"head": head.stdout.strip() if head.returncode == 0 else None, "worktree_had_uncommitted_project_changes": bool(status.stdout.strip())}
    except (OSError, subprocess.TimeoutExpired):
        return {"head": None, "worktree_had_uncommitted_project_changes": None}


def save_experiment_outputs(output_dir, dataset, config, training, testing, scaler, majority_label, input_fingerprints, git_info, elapsed):
    train_indices, val_indices, test_indices = dataset["train_indices"], dataset["validation_indices"], dataset["test_indices"]
    history = training["history"]
    write_csv(output_dir / "training_history.csv", history, list(history[0]))
    per_class, summary_rows, matrices = [], [], {}
    for protocol, models in testing["metrics"].items():
        matrices[protocol] = {}
        for model_name, metrics in models.items():
            summary_rows.append({"protocol": protocol, "model": model_name, "sample_count": metrics["sample_count"], "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"], "balanced_accuracy": metrics["balanced_accuracy"]})
            matrices[protocol][model_name] = metrics["confusion_matrix"]
            per_class.extend({"protocol": protocol, "model": model_name, **row} for row in metrics["per_class"])
    write_csv(output_dir / "summary_metrics.csv", summary_rows, list(summary_rows[0]))
    write_csv(output_dir / "per_class_test.csv", per_class, ["protocol", "model", "label_id", "label_name", "precision", "recall", "f1", "support"])
    save_json(output_dir / "confusion_matrices.json", {"labels": LABEL_NAMES, "row": "true", "column": "predicted", "matrices": matrices})
    predictions = []
    for position, index in enumerate(test_indices):
        predictions.append({
            "cache_index": int(index), "sample_id": dataset["manifest"][int(index)]["sample_id"],
            "true_label": int(dataset["y"][index]), "majority_prediction": int(testing["majority_predictions"][position]),
            "mlp_prediction": int(testing["mlp_predictions"][position]),
            **{f"p_{name}": float(testing["probabilities"][position, i]) for i, name in enumerate(LABEL_NAMES)},
            **{name: int(mask[position]) for name, mask in testing["protocol_masks"].items()},
        })
    write_csv(output_dir / "predictions_test.csv", predictions, list(predictions[0]))
    counts = {name: {split: len(indices) for split, indices in splits.items()} for name, splits in dataset["protocol_splits"].items()}
    lines = ["# 首轮CMOSE视觉起步实验：多数类与统计特征MLP", "", f"- 随机种子：{config['seed']}；CPU；单次运行，未计算多种子均值或方差", f"- 输入：196维OpenFace统计；MLP 196→{config['hidden_dim']}→4，ReLU和Dropout={config['dropout']}", f"- 标准化仅拟合{len(train_indices)}条训练数据", f"- 唯一选模集合：{config['selection_protocol']}验证集，{len(val_indices)}条", f"- 选模：验证Macro-F1严格提升；最佳epoch={training['best_epoch']}；实际训练{len(history)}轮", f"- 最佳验证Macro-F1：{training['selected_validation']['macro_f1']:.4f}", f"- 多数类预测：只根据训练标签确定，始终预测{LABEL_NAMES[majority_label]}({majority_label})", f"- 同一个最佳模型仅对官方测试超集推理一次，随后按两套预定义索引报告", "", "## 固定测试协议结果", "", "| 协议 | 模型 | 样本数 | Accuracy(%) | AvgAcc(%) | Macro-F1(%) |", "|---|---|---:|---:|---:|---:|"]
    for row in summary_rows:
        lines.append(f"| {row['protocol']} | {row['model']} | {row['sample_count']} | {row['accuracy'] * 100:.2f} | {row['balanced_accuracy'] * 100:.2f} | {row['macro_f1'] * 100:.2f} |")
    lines += ["", "AvgAcc为固定四类召回率均值。CSV/JSON中的指标采用0至1；本表转成百分数。高Accuracy可能受EG多数类影响，需同时看Macro-F1和逐类Recall。", "", "## MLP在去重叠测试协议上的混淆矩阵", "", "行是真实类别，列是预测类别。", "", "| 真实\\预测 | HD | DE | EG | HE |", "|---|---:|---:|---:|---:|"]
    matrix = testing["metrics"][config["selection_protocol"]]["mlp"]["confusion_matrix"]
    for label, row in zip(LABEL_NAMES, matrix):
        lines.append(f"| {label} | " + " | ".join(str(value) for value in row) + " |")
    lines += ["", "## 实验边界", "", "这是视觉统计特征起步基线，没有训练TCN、MocoRank或多模态模型；不是完整CMOSE原方法复现。主测试协议保留已知官方划分输入重叠，辅助协议排除完整CSV跨集合重叠，两者均不是跨学生评估。模型在去重叠验证集上选定，不能称为完全沿用官方选模流程。", "", "本次只有一个预先固定随机种子，未基于测试成绩调参。后续比较新模型需沿用相同协议、预处理和选模规则，再扩展多随机种子和第二个数据集。", "", "best_model.pt是已选定的权重，由Git忽略；配置、标准化参数、历史和小型指标可提交。原始数据及缓存保持原样。", ""]
    (output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    results = {
        "status": "complete", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_name": config["experiment_name"], "config": config, "input_fingerprints": input_fingerprints,
        "git_at_start": git_info, "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__},
        "protocol_counts": counts, "selected_validation_protocol": config["selection_protocol"],
        "best_epoch": training["best_epoch"], "epochs_run": len(history), "stopped_early": training["stopped_early"],
        "selected_validation": training["selected_validation"], "majority_label_from_train": majority_label,
        "train_class_counts": np.bincount(dataset["y"][train_indices], minlength=4).tolist(),
        "scaler_fit_sample_count": int(scaler.n_samples_seen_), "zero_variance_feature_count": int((scaler.var_ == 0).sum()),
        "test_metrics": testing["metrics"], "test_inference_pass_count": 1,
        "test_used_for_model_selection": False, "elapsed_seconds": round(elapsed, 3),
        "limits": ["单seed起步对照", "仅视觉统计特征", "非完整原论文复现", "两协议仍是同一数据集且非跨学生评估"],
    }
    artifacts = ["config_snapshot.json", "scaler.json", "best_model.pt", "training_history.csv", "summary_metrics.csv", "per_class_test.csv", "confusion_matrices.json", "predictions_test.csv", "summary.md"]
    results["artifacts"] = {name: {"sha256": sha256_file(output_dir / name), "bytes": (output_dir / name).stat().st_size} for name in artifacts}
    save_json(output_dir / "results.json", results)
    save_json(output_dir / "run_status.json", {"status": "complete"})
    return results


def print_results(results, output_dir, reused=False):
    print("已有完整实验且指纹一致，校验复用结果。" if reused else "首轮真实实验完成。", flush=True)
    print(f"最佳epoch={results['best_epoch']}；实际训练{results['epochs_run']}轮；测试集未用于选模。", flush=True)
    for protocol, models in results["test_metrics"].items():
        for model_name, metrics in models.items():
            print(f"{protocol} / {model_name}：Acc={metrics['accuracy']:.4f}；AvgAcc={metrics['balanced_accuracy']:.4f}；Macro-F1={metrics['macro_f1']:.4f}；N={metrics['sample_count']}", flush=True)
    print(f"先阅读：{output_dir / 'summary.md'}", flush=True)


def run_experiment(cache_dir, output_dir, config_path):
    cache_dir, output_dir, config_path = (Path(path).resolve() for path in (cache_dir, output_dir, config_path))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_config(config)
    if output_dir == cache_dir or cache_dir in output_dir.parents or output_dir in cache_dir.parents:
        raise ValueError("结果目录应与缓存目录分开放置")
    project = Path(__file__).resolve().parent
    raw_dir = project / "data" / "cmose_raw_data"
    if output_dir == raw_dir or raw_dir in output_dir.parents:
        raise ValueError("结果不能写入原始数据目录")
    started = time.monotonic()
    git_info = git_snapshot(project)
    print("[1/4] 检查196维统计、标签、固定协议及输入指纹。", flush=True)
    data = load_dataset(cache_dir, config)
    fingerprints = {**data["fingerprints"], "config_sha256": sha256_file(config_path), "script_sha256": sha256_file(Path(__file__))}
    result_path = output_dir / "results.json"
    if result_path.is_file():
        results = json.loads(result_path.read_text(encoding="utf-8"))
        if results["status"] != "complete" or results["input_fingerprints"] != fingerprints:
            raise ValueError("已有实验不是相同完整版本，请使用--output-dir指定新目录。")
        for name, info in results["artifacts"].items():
            path = output_dir / name
            if path.stat().st_size != info["bytes"] or sha256_file(path) != info["sha256"]:
                raise ValueError(f"已有实验文件校验失败：{name}")
        print_results(results, output_dir, reused=True)
        return results
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("结果目录含未完成实验，请保留排错并指定新--output-dir。")
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "run_status.json", {"status": "training", "started_at_utc": datetime.now(timezone.utc).isoformat()})
    save_json(output_dir / "config_snapshot.json", config)
    train_indices, val_indices = data["train_indices"], data["validation_indices"]
    print(f"[2/4] 只在训练集{len(train_indices)}条拟合StandardScaler；验证集{len(val_indices)}条用于选模。", flush=True)
    scaler = fit_train_scaler(data["x"][train_indices])
    train_x = transform_features(scaler, data["x"][train_indices])
    val_x = transform_features(scaler, data["x"][val_indices])
    majority_label = majority_class(data["y"][train_indices])
    save_json(output_dir / "scaler.json", {"fit_scope": "training_only", "fit_sample_count": int(scaler.n_samples_seen_), "train_indices_sha256": hashlib.sha256(train_indices.tobytes()).hexdigest(), "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(), "variance": scaler.var_.tolist(), "feature_names": data["metadata"]["statistics_columns"]})
    print("[3/4] 开始MLP训练；每轮只报告训练损失与验证指标。", flush=True)
    training = train_mlp(train_x, data["y"][train_indices], val_x, data["y"][val_indices], config, checkpoint_path=output_dir / "best_model.pt")
    print(f"[4/4] 最佳模型已按验证集固定(epoch={training['best_epoch']})，现在进行唯一一次测试模型推理。", flush=True)
    test_indices = data["test_indices"]
    test_x = transform_features(scaler, data["x"][test_indices])
    testing = evaluate_test_protocols(training["model"], test_x, data["y"][test_indices], test_indices, data["protocol_test_indices"], majority_label)
    results = save_experiment_outputs(output_dir, data, config, training, testing, scaler, majority_label, fingerprints, git_info, time.monotonic() - started)
    print_results(results, output_dir)
    return results


def main():
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=project / "data" / "cmose_cache" / "openface_v1")
    parser.add_argument("--config", type=Path, default=project / "configs" / "openface_mlp_v1.json")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        validate_config(config)
        output_dir = args.output_dir or project / "results" / config["experiment_name"] / f"seed_{config['seed']}"
        run_experiment(args.cache_dir, output_dir, args.config)
        return 0
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"[实验未完成] {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
