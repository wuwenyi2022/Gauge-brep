# Server parity checks

These checks load existing server checkpoints only for verification; no
checkpoint is included in this package.

- gau-11 classification: 1,432,486 parameters; strict state-dict load passed;
  initialization and CPU FP32 logits were bitwise identical to the deployed
  `ContextGaugeInvariantGeom` factory. The synthetic D4 output difference was
  below `1e-6`.
- gau-31 segmentation: Fusion360 (1,431,970 parameters), MFCAD++ and MFInstSeg
  (1,436,356 parameters); strict loads, initialization and CPU FP32 logits all
  matched the deployed `FinalFusionInvariantGeom` factory. Synthetic D4 output
  differences were `2.9e-6`, `4.8e-6`, and `5.7e-6`, respectively.
- The four protocol transforms were bitwise identical to the deployed
  `gauge_v2_transforms.py` implementation and the original graph stayed
  unmodified after every draw.
