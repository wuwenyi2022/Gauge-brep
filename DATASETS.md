# Benchmark sources

Obtain CAD models, annotations, and split definitions from their original providers and follow their licenses. Dataset files are not redistributed in this core-code repository.

| Benchmark | Original source / access information |
|---|---|
| SolidLetters | [UV-Net dataset instructions](https://github.com/AutodeskAILab/UV-Net#solidletters) |
| TMCAD (Truly Mechanical CAD) | [BRT project and dataset instructions](https://github.com/Qiang-Zou/BRT), accompanying [Bringing Attention to CAD](https://doi.org/10.1016/j.cad.2025.103940) |
| Fusion360 Gallery | [Fusion 360 Gallery Dataset](https://github.com/AutodeskAILab/Fusion360GalleryDataset); use the segmentation task |
| MFCAD++ | [Hierarchical CADNet](https://gitlab.com/qub_femg/machine-learning/hierarchical-cadnet); [AAGNet access and preprocessing information](https://github.com/whjdark/AAGNet) |
| MFInstSeg | [AAGNet dataset access instructions](https://github.com/whjdark/AAGNet) |

The dataset providers' precomputed graph formats need not match Gauge-BRep's input schema. `INPUT_SCHEMA.md` specifies the descriptors expected by the released model. Local-frame UV and visibility descriptor construction follows [FoV-Net](https://github.com/UGent-CVAMO/fovnet). Our release does not bundle an end-to-end STEP preprocessing workflow.

The `results/` directory contains aggregate numerical reporting data with documented precision and protocol order. It is distinct from the source datasets and from per-CAD predictions or model checkpoints.
