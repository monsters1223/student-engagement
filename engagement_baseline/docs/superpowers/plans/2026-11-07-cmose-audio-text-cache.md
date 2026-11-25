# CMOSE audio/text cache plan

Use the already authorized next processing step; work locally without changing existing training or visual caches.

1. Test training-only scaling, post-transform masking, and empty fitting-set rejection.
2. Implement cmose_audio_text.py numerical helpers and an ID-checked batch loader.
3. Implement 14_prepare_cmose_audio_text.py: source hashes, visual-order alignment, exact transcripts (null for unknown), published vectors, separate masks, conflict flags and original protocol indices. Stream metadata; retain no raw waveform claim.
4. Run full build in a new audio_text_v1 cache; save provenance, output hashes and completed marker last. Reuse only matching complete cache; reject partial/stale output.
5. Independently verify real cache values, training statistics, text hashes, masks and loader batch. Document boundaries and next step. No training or new split construction.
