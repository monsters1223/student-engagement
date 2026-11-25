# Frozen visual context gate implementation plan

Approved spec: research/EMOE后续候选_视觉参照与上下文门控.md.
Goal: nine matched second-stage runs seeds42/43/44 × full/half/learned gate, reusing pinned same-seed visual references from Drive. Old result ZIPs have no full reference weights; checkpoint hashes are available in historical staged provenance. Rerun full control to isolate implementation/environment differences.

- [x] Independent model tests: full equals oldstaged on valid finite inputs; half equals learned initial output; no-context exact visual logits and masked NaN invariance; reference frozen/eval, backward updates context/gate only.
- [x] Versioned runner with full input/ref hash validation, all train epochs, val selection, epoch-boundary atomic resume, predictions every epoch, train losses and gradient counts.
- [x] Independent export verification: ID/label/mask/gate, all metrics, batch/order, frozen reference states, best/resume tensors, early stopping and shared initialization.
- [x] Package notebook/base+patch, runtime discover existing Drive references by exact path and checksum. Check actual package with synthetic frozen references on tiny real rows (explicit fixture never full training).
- [x] Review and handoff; GPU full training user only.

Same inputs/split/ordinary CE, max30 patience5 batch32 lr/wd .001. Fixed1 and fixed.5 gate and learned sigmoid386→1 initializedzero. No-context optimizer step skipped when no gradient, logged separately from batches. Total cost includes reused visual training. No test. Novelty unclaimed.
