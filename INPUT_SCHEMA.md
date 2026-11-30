# Input graph specification

Input is a DGL graph or batch of nonempty face-adjacency graphs. Nodes index trimmed faces; adjacency should include both directions. Face ordering must agree across every descriptor and label. Floating-point descriptors are float32 before optional autocast.

| Node field | Shape | Meaning |
|---|---|---|
| `x_local` | N x H x H x 7 | Local-frame position (3), normal (3), trim mask (1); final paper uses H=10 |
| `x` | N x H x H x 7 | Global positions/normals/mask; required if the segmentation adapter must derive `geom` |
| `vision_grids` | N x 6 x 12 x 6 | Outward hit, distance, incidence; inward hit, distance, incidence |
| `vision_face_ids` | N x 6 x 12 x 2 | Per-ray outward/inward hit-face IDs; local IDs within each CAD; -1 for a miss |
| `face_feat` | N x at least 7 | Plane/cylinder/cone/sphere/torus indicators, area, rational flag |
| `geom` | N x at least 6 | Global face center (3), mean normal (3) |

The model applies log1p to the nonnegative area channel. Do not log-transform it a second time. Geometry relations normalize centers internally. Classification requires `geom`. The segmentation adapter derives it from mask-weighted global UV samples when it is absent.

Visibility IDs remain local to each CAD after DGL batching. Do not add batch node offsets. Missing visibility IDs silently imply zero visibility relations in the frozen low-level backbone; the inference example checks for them to prevent accidentally using a reduced-information input.

Optional `_ri_relation_cache` contains per-CAD `topo_rel` and `vis_rel` matrices. Omit it unless its contents and device transfer are handled correctly. The backbone reconstructs these relations from the graph when there is no cache. This release does not reconstruct UV grids, local reference frames, or ray casts from STEP files; the paper describes those descriptors and attributes their construction to FoV-Net.
