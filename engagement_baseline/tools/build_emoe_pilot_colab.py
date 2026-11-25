"""Package the seed-42 CMOSE EMOE pilot on top of the existing data bundle."""
import hashlib
import json
import zipfile
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]
COLAB = ROOT / "colab"
PATCH = "cmose_emoe_pilot_patch_v1.zip"
BASE = "cmose_colab_bundle_v1.zip"
FILES = (
    "27_train_cmose_emoe_pilot.py", "cmose_emoe.py", "emoe_pilot_diagnostics.py",
    "tools/summarize_emoe_pilot.py", "cmose_training_io.py",
    "data/cmose_cache/pilot_inputs_v1/cmose_group_disjoint_scaler.json",
    "data/cmose_cache/pilot_inputs_v1/cmose_report.json",
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_patch():
    target = COLAB / PATCH
    partial = target.with_suffix(".zip.partial")
    with zipfile.ZipFile(partial, "w") as archive:
        for name in FILES:
            entry = zipfile.ZipInfo(name, (2026, 11, 20, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, (ROOT / name).read_bytes())
    partial.replace(target)
    return digest(target)


def notebook(base_hash, patch_hash):
    cells = []

    def add(kind, content):
        cell = {"cell_type": kind, "metadata": {}, "source": dedent(content).strip().splitlines(True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add("markdown", """
        # CMOSE · EMOE 四分类小预算试跑

        将 `cmose_emoe_pilot_patch_v1.zip` 放到 My Drive 根目录，保留原有的 `cmose_colab_bundle_v1.zip`。选择 GPU 运行时，按顺序运行各单元。上传的更新包和此笔记本应来自同一次交付。

        使用输入组隔离协议。五个设置共享 seed 42、相同初始化与训练顺序。每组用 1,024 条自然分布训练样本做 32 次更新（batch 32），随后评估固定的 1,870 条验证样本。只评估最后一步。GPU 小检查单独存放。
    """)
    add("code", """
        from pathlib import Path
        from google.colab import drive
        import hashlib, json, os, shutil, subprocess, sys, tempfile, zipfile
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("请在「运行时 → 更改运行时类型」中选择 GPU 后重试。")
        print("GPU", torch.cuda.get_device_name(0), "Torch", torch.__version__)
        drive.mount("/content/drive")
        DRIVE = Path("/content/drive/MyDrive")
        WORK = Path("/content")
        STORE = DRIVE / "cmose_emoe_pilot_v1"
        DEVICE = "cuda"
    """)
    add("code", f"""
        expected = { {BASE: base_hash, PATCH: patch_hash}!r}
        workdir = Path(tempfile.mkdtemp(prefix="cmose_emoe_", dir=WORK))
        project = workdir / "cmose_colab"
        def file_sha(path):
            h = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
                    h.update(chunk)
            return h.hexdigest()

        for filename, folder in [("{BASE}", workdir), ("{PATCH}", project)]:
            source = DRIVE / filename
            if not source.is_file():
                raise FileNotFoundError(f"My Drive 根目录缺少 {{filename}}")
            local = workdir / filename
            shutil.copyfile(source, local)
            if file_sha(local) != expected[filename]:
                raise ValueError(f"文件版本不匹配，请使用配套 ZIP：{{filename}}")
            with zipfile.ZipFile(local) as archive:
                archive.extractall(folder)
        STORE.mkdir(parents=True, exist_ok=True)
        print("两个包已校验，实验输出目录", STORE)
    """)
    add("markdown", """
        ## GPU 小样本检查

        用真实训练与验证小批次跑通五种设置及汇总校验。若运行时断开，重新挂载 Drive 并运行本笔记本。已完成的同配置设置经核验后复用；未完成的一组从头重跑。
    """)
    add("code", """
        modes = ["uniform", "routed", "balance", "distill", "full"]
        def run_stage(stage):
            if stage not in ("smoke", "pilot"):
                raise ValueError(stage)
            output = STORE / stage
            flag = ["--smoke"] if stage == "smoke" else []
            for mode in modes:
                print(f"{stage} · {mode}", flush=True)
                subprocess.run([sys.executable, "27_train_cmose_emoe_pilot.py", "--output", str(output),
                                "--mode", mode, "--device", DEVICE, *flag], cwd=project, check=True)
            args = [sys.executable, "tools/summarize_emoe_pilot.py", "--output", str(output), *flag]
            if stage == "pilot":
                args.extend(["--archive", str(STORE / "cmose_emoe_pilot_comparison_v1.zip")])
            subprocess.run(args, cwd=project, check=True)
        run_stage("smoke")
    """)
    add("markdown", """
        ## 固定预算对照

        等权（uniform）与学习路由（routed）都使用融合 CE 和可用专家 CE；在学习路由上分别加入路由平衡项（balance）、单模态蒸馏（distill），再同时加入两项（full）。比较 routed 与 uniform 可观察路由作用；比较其余三个设置与 routed 可观察附加损失。此处的平衡项约束模态权重，五组都采用相同的普通分类 CE。
    """)
    add("code", """
        run_stage("pilot")
    """)
    add("code", """
        for mode in modes:
            result = json.loads((STORE / "pilot" / mode / "validation.json").read_text())
            d = result["diagnostics"]
            print(f"{mode:8}  总体 Macro-F1 {d['overall']['macro_f1']:.4f}  "
                  f"仅视觉 {d['by_mask']['V']['macro_f1']:.4f}  "
                  f"三模态 {d['by_mask']['V+A+T']['macro_f1']:.4f}")
        from google.colab import files
        result_zip = STORE / "cmose_emoe_pilot_comparison_v1.zip"
        print("已保存", result_zip)
        files.download(str(result_zip))
    """)
    return {"nbformat": 4, "nbformat_minor": 4, "metadata": {"accelerator": "GPU",
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            "cells": cells}


if __name__ == "__main__":
    patch_hash = write_patch()
    nb = notebook(digest(COLAB / BASE), patch_hash)
    (COLAB / "cmose_emoe_pilot_v1.ipynb").write_text(
        json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(PATCH, patch_hash)
