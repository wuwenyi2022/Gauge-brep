# Gauge-BRep

Core implementation for **Gauge-BRep: Chart-Invariant Encoding with Geometric Context for CAD Classification and Face Segmentation**.

The selected model is `gauge_context_meanmax_globalattr_invgeom`. This release provides the network, classification and face-segmentation heads, paired evaluation transforms, an input specification, and executable verification examples. It expects precomputed B-Rep graph descriptors. It does not include raw CAD datasets, preprocessing executables, trained weights, baseline implementations, or the complete experimental training pipeline.

## Architecture

Each face is encoded using the complete eight-view D4 chart orbit. Shared surface-CNN responses are aggregated by mean, max, and attention queried by invariant current-face and neighbor summaries, with a mean residual. Outward/inward visibility and analytic attributes complement the surface token. Invariant inter-face geometry enriches token content and conditions the four-layer, four-head Transformer together with topology, visibility, and joint relation biases.

Exact chart invariance concerns D4 reindexing of fixed sampled grids and fixed local frames. It does not assert invariance to arbitrary continuous reparameterization, resampling, CAD reimport, or a recomputed local frame.

## Environment

The release checks use Python 3.10, PyTorch 2.0.1, DGL 2.0.0, NumPy 1.26.4, and SciPy 1.15.2. Install matching PyTorch/DGL wheels for your operating system and CUDA version before running the examples. The checks run on CPU; a GPU is not required for them.

```bash
python -m pip install -r requirements.txt
python -m checks.verify_core
```

Run commands from the repository root. GPU installations may need the PyTorch and DGL wheel indexes documented by those projects.

## Use the model

```python
from model.gauge_brep import make_model

model = make_model(num_classes=26, task="classification").eval()
# graph is a DGL graph/batch with the fields documented in INPUT_SCHEMA.md
logits = model(graph)

segmentor = make_model(num_classes=25, task="segmentation").eval()
face_logits = segmentor(graph)
```

| Dataset | Task | Classes |
|---|---|---:|
| SolidLetters | classification | 26 |
| TMCAD | classification | 10 |
| Fusion360 Gallery | segmentation | 8 |
| MFCAD++ | segmentation | 25 |
| MFInstSeg | segmentation | 25 |

See `INPUT_SCHEMA.md` for tensor layouts, trim masks, and visibility face IDs. See `examples/infer.py` for strict loading of a user-supplied state dictionary and inference on user-supplied DGL graphs.

```bash
python -m examples.infer --graphs prepared_graphs.bin --checkpoint model.pt --task segmentation --num-classes 25 --output predictions.pt
```

Checkpoint files must come from a trusted source. The example uses the restricted tensor-loading path and does not silently repair or discard mismatched parameters.

## Paired transformations

`protocols/gauge_protocols.py` defines Canonical, D4, SO(3), and Mixed tests on stored descriptors. Apply a transform to each individual CAD **before batching**, with the same dataset/CAD identifier and draw across models. Local-frame tensors and visibility scalars remain fixed under the stored-input pose action. Read `protocols/PROTOCOL.md` for the exact construction and aggregation.

The synthetic graphs in `checks/verify_core.py` test execution and invariance; they are not benchmark examples and produce no paper performance numbers. Historical server checkpoint parity is documented separately in `checks/PARITY.md`; release checks do not rerun those dataset experiments.

## Reproducibility and provenance

Aggregate numerical data for the manuscript tables and plots are available in [`results/`](results/README.md), with the reporting precision and aggregation conventions documented there. Original benchmark sources are linked in [`DATASETS.md`](DATASETS.md).

The network files are preserved from the extracted final implementation. `config/final_model.json` records the architecture and source hashes. The source hash for the audited model classes is `3ea7d69ca3d59fcb678bc64b85f793fd16e9a0b741a1df630341eca910aa072f`; the relation-transformer hash is `5b0ab437fe0eca87203563e3bc7dd28db0c3271b7cb6222d020c76ec99c6eb92`.

The paper is in preparation; no journal acceptance or publication DOI is claimed here. When citing this implementation, use the manuscript title and authors in `CITATION.cff`.

## License and acknowledgements

The combined code is distributed under GPL-3.0. See `LICENSE` and `THIRD_PARTY_NOTICES.md`. FoV-Net supplies the local-frame surface and visibility descriptor foundation, and the surface-encoder lineage includes UV-Net. This research was supported by the National Natural Science Foundation of China (Grant No. 12572336).
