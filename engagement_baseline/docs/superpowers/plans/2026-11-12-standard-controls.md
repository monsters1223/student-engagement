# Standard controls execution plan

Implement under the fixed group-disjoint protocol. User authorized staged fusion and imbalance controls.

1. Reuse trainer 22 semantics in a new versioned entry with explicit control identifiers.
2. Weighted CE uses train-only N/(4*n_c), normalized mean weights. Balanced sampling uses inverse-frequency per-row probabilities, N replacement draws per epoch, unweighted CE. Each receives the same maximum epochs, batch size and validation selection.
3. Run visual and joint three-input models with each imbalance method (four controls). Add staged three-input CE (one control), three seeds each, 15 new runs.
4. Staged CE loads the same-protocol same-seed visual best checkpoint, freezes visual backbone and classifier including eval mode, trains masked audio/text projections using observed-audio/text training records. Missing modalities route exactly to the frozen visual result. Record differing stage-two training size and inherited first-stage cost.
5. Validate CPU backward, frozen weights and missing-input invariance, sampler class probabilities, train-only weights and recovery behavior. Ship small patch and Colab notebook, with independent output directories and aggregation of existing unweighted controls.
6. Explain experiment documentation versus chat archive. Save a current handoff file as durable project context.
