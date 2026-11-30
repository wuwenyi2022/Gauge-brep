# Numerical result data

This directory contains aggregate numerical reporting data for the Gauge-BRep manuscript.

- `reported_tables.json`: main Tables 1-7, preserving their displayed values. Cells with mean and sample SD are structured objects; scalar timing and numerical-residual cells retain their printed representation. In Tables 1-2, columns follow Canonical, D4, SO(3), and Mixed; Table 2 lists accuracy before mIoU within each condition. Tables 3-4 list four SolidLetters accuracies followed by four Fusion360 mIoUs in the same protocol order. Table 5 lists ID, angular grid, rays per face, Mixed score, ray-casting seconds/CAD, inference milliseconds/CAD, and peak GPU MiB. Table 6 lists protocol, SolidLetters flip percentage, SolidLetters maximum logit difference, Fusion360 flip percentage, and Fusion360 maximum logit difference. Table 7 lists ID, SolidLetters latency and throughput, and Fusion360 latency and throughput.
- `mfcad_data_efficiency.json`: Figure 9 and Supplementary Tables S3-S4. Keys identify metric, condition, and model; each array follows `budgets`. Means and SDs use the displayed precision. Each interval is one sample SD, not a confidence interval or standard error.
- `segmentation_diagnostics.json`: class-IoU and prediction-change summaries used for Figure 6 and Supplementary Figure S1/Table S1. Metrics are percentages. The exported aggregates retain available numerical precision. Class IDs are dataset-local.

The four protocols are defined in `../protocols/PROTOCOL.md`. Transformed scores average three draws per training seed before five-seed mean/SD aggregation. In non-full data-efficiency runs, repeats include both subset sampling and model initialization; full-data repeats vary initialization.

These files are aggregate reporting data, not raw predictions, training logs, synthetic reconstructions of seed values, or trained checkpoints. Qualitative CAD meshes and per-face prediction files are not included. See `../DATASETS.md` for original benchmark sources. The numerical data in this directory are provided under the repository's GPL-3.0 terms.
