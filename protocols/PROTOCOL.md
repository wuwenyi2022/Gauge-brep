# Gauge-BRep final evaluation protocols

The four protocols are frozen as `frozen_charts_common_v2_20261018`. The code
in `gauge_protocols.py` is self-contained and deliberately contains no dataset,
checkpoint, or baseline code.

## Common sampling and aggregation

The official train/validation/test split is used. A CAD identifier is the
dataset-specific class/name identifier already present in the stored graph.
For each seed, canonical uses one draw and each transformed protocol uses three
draws. We average the draws within a seed, then report the mean and sample
standard deviation (`ddof=1`) over five independent seeds. The same CAD IDs,
face ordering, labels, and transform manifest are used for every model in a
comparison. No test result is used for checkpoint selection.

## Canonical

The stored graph is cloned and evaluated without changing any feature.

## D4

Each face receives an independently generated non-identity element `k` in
`{1,...,7}`. The element is generated from
`SHA256(VERSION/dataset/CAD_ID/draw/face_index/d4)`. For Gauge-BRep, `x` and
`x_local` UV tensors are reindexed by `rot90(k mod 4)` and, for `k >= 4`, a
second-axis flip. Physical vectors, scalar channels, edge curves, topology,
visibility, and labels are not changed.

## SO(3)

One deterministic Haar rotation is generated from
`SHA256(VERSION/dataset/CAD_ID/draw/so3)`. Global position and normal channels in
`x`, the six-channel `geom` field, and an optional face-centroid slice
`face_feat[...,7:10]` are multiplied as row vectors by `R.T`. Local UV charts,
ray scalars, topology, and labels remain fixed. This is a fixed-chart robustness
test; it does not rebuild STEP geometry or local reference frames.

## Mixed

The same draw's D4 face reindexing and SO(3) rotation are applied together.
Thus Mixed is a paired composition, rather than a new random distribution.

## Fairness and reproducibility

The protocol code clones graphs before every draw, prevents cross-draw mutation,
and exposes `rotation`, `face_d4`, `apply_transform`, and aggregation helpers.
The evaluator should record the protocol version, sorted CAD-ID hash, label hash,
transform hashes, checkpoint hash, seed, and output precision. Training uses BF16 autocast with FP32 cross-entropy in the documented runs. SolidLetters task evaluation uses BF16; Fusion360 task evaluation and dedicated numerical invariance checks use FP32. Consult the manuscript for dataset-specific settings. This release check uses CPU FP32.
