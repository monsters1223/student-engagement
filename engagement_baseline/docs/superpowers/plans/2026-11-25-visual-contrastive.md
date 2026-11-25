# CMOSE visual contrastive implementation plan

> Execution: inline, no subagents (user requirement). Preserve the user's current checkout and existing uncommitted handoff files; no branch changes or commits requested.

Goal: deliver the approved nine-run Colab comparison, without full local training.

Spec: research/2026-11-25_CMOSE视觉ABC比较设计_v1.md, approved by user on 2026-11-25.

Architecture: independent augmentation/loss module, independent runner reusing verified data/model/IO, independent audit/export, reproducible patch/notebook. No changes to existing model or context files.

Global constraints: seeds42/43/44; ce/aug_ce/aug_supcon; group train8180/val1870; train-only scaler; two views; block p=.5; temperature=.1; loss weight=.1; AdamW lr/wd=.001; batch32 original samples; fixed30 epochs; no early stopping; original validation; no test evaluation.

Review focus: single-valid-block inputs; singleton tail with two views; projection RNG isolation and original classifier initialization; interrupted epoch exact restart; completed artifact/source tamper and packaged execution.

- [x] Task 1: tests first for deterministic masking, unchanged source/I3D, hand-computed SupCon, tail/gradients; implement visual_contrastive.py. Run targeted unittest.
- [x] Task 2: tests first for three-arm matching and interruption recovery with dropout/tail; implement 37_train_visual_contrastive.py and fixed config. Run recovery tests.
- [x] Task 3: implement independent audit/export and download audit plus nine-run aggregation; test audit tamper handling and packaged real smoke. Build tools/build_visual_contrastive_colab.py and Chinese instructions.
- [x] Task 4: execute extracted-package CPU smoke with real tiny inputs, verify notebook/ZIP hashes and all metrics, run relevant regression tests, self-review, update research handoff. Full regression has one unrelated missing-cv2 error, recorded in ledger; all five new tests and packaged smoke pass.

Commands use D:/miniconda3/envs/engagement/python.exe -X utf8. Evidence and execution ledger: results/visual_contrastive_delivery_v1/. Source tests run with unittest discover; no network/dependencies needed locally.
