# EMOE weighted supervision implementation plan

**Goal:** Deliver six Colab runs, seeds42/43/44 × uniform/routed weighted CE.
**Architecture:** Independent loss helper and versioned runner/verifier; preserve prior files and results. Reuse unchanged model and complete-epoch fit.
**Spec:** research/EMOE下一轮_类别监督单因素设计.md (user approved).
**Tech Stack:** PyTorch, Python, existing Colab base bundle.

- [ ] Test independent weighted per-sample objective, all-one equivalence including gradients, missing-expert gradient exclusion.
- [ ] Implement loss and training-only weights, separate runner/config and verifier. All1 objective equals CE. Validation stays unweighted.
- [ ] Build three-seed ZIP/notebook and execute six tiny packaged CPU runs, verify recovery and artifact refusal. No full local training.
- [ ] Review implementation, record checks, update handoff and provide focused EMOE reading guide.

Constraints: train8180/val1870; batch32 max30 patience5 lr/wd .001; seeds42/43/44; no test, sampling, entropy or distillation training loss. Class weights N/(4n) normalized to mean1, batch normalized by sum sample weights. Class count check before smoke subsampling.
