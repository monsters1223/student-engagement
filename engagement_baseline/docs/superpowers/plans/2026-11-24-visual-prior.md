# Visual CE versus training-time logit adjustment

Spec: research/2026-11-24_研究主线重整/下一轮_视觉类别先验对照.md. User requested implementation.

- [x] Test independently computed CE(z+log prior), tau0 equivalence and gradients, raw-logit inference and context invariance.
- [x] Independent versioned trainer/model unchanged from CMOSEPilot visual; both backbone/head train, no frozen reference. Six runs ce/la ×42/43/44, train-only prior, max30patience5batch32lr/wd .001.
- [x] Epoch-atomic recovery and verifier: source/ID/order, all raw-logit predictions/metrics/loss, best/stopping, optimizer counts, shared init, actual prior counts.
- [x] Base+smallpatch notebook with GPU/CPU full support (separate environment STORE), six actual packaged smoke runs; targeted recovery tests and read-only review.
- [x] Record delivery and handoff. No full local training or test evaluation.
