"""CPU execution and invariance checks on synthetic descriptors, not benchmark scores."""
import json
import platform
from pathlib import Path

import dgl
import numpy as np
import scipy
import torch

from model.gauge_brep import ARCHITECTURE, make_model
from protocols.gauge_protocols import apply_transform


def graph_fixture(n):
    src = torch.arange(n)
    dst = (src + 1) % n
    g = dgl.graph((torch.cat((src, dst)), torch.cat((dst, src))), num_nodes=n)
    x = torch.randn(n, 10, 10, 7)
    x[..., 3:6] = torch.nn.functional.normalize(x[..., 3:6], dim=-1)
    x[..., 6] = 1
    g.ndata['x'] = x
    g.ndata['x_local'] = x.clone()
    g.ndata['vision_grids'] = torch.rand(n, 6, 12, 6)
    g.ndata['vision_face_ids'] = torch.randint(-1, n, (n, 6, 12, 2))
    attr = torch.zeros(n, 7)
    attr[torch.arange(n), torch.arange(n) % 5] = 1
    attr[:, 5] = torch.rand(n) + 0.1
    g.ndata['face_feat'] = attr
    geom = torch.randn(n, 6)
    geom[:, 3:6] = torch.nn.functional.normalize(geom[:, 3:6], dim=-1)
    g.ndata['geom'] = geom
    return g


def main():
    torch.set_num_threads(2)
    torch.manual_seed(7)
    graphs = [graph_fixture(5), graph_fixture(4)]
    original = [{k: v.clone() for k, v in g.ndata.items()} for g in graphs]
    report = {'architecture': ARCHITECTURE, 'scope': 'synthetic CPU FP32 verification',
              'versions': {'python': platform.python_version(), 'torch': torch.__version__,
                           'dgl': dgl.__version__, 'numpy': np.__version__, 'scipy': scipy.__version__},
              'models': []}
    for task, classes in [('classification', 26), ('classification', 10),
                          ('segmentation', 8), ('segmentation', 25)]:
        model = make_model(classes, task).eval()
        with torch.inference_mode():
            ref = model(dgl.batch(graphs))
            expected = (2 if task == 'classification' else 9, classes)
            assert tuple(ref.shape) == expected and torch.isfinite(ref).all()
            errors = {}
            for protocol in ['canonical', 'd4', 'so3', 'mixed']:
                transformed = [apply_transform(g, protocol, 'synthetic', str(i), 0)
                               for i, g in enumerate(graphs)]
                z = model(dgl.batch(transformed))
                error = float((z-ref).abs().max())
                torch.testing.assert_close(z, ref, atol=5e-5, rtol=1e-4)
                errors[protocol] = error
        for g, before in zip(graphs, original):
            assert all(torch.equal(g.ndata[k], v) for k, v in before.items())
        report['models'].append({'task': task, 'classes': classes,
                                 'parameters': sum(p.numel() for p in model.parameters()),
                                 'shape': list(ref.shape), 'max_logit_errors': errors})
    # Verify the published segmentation fallback on missing pooled geometry.
    g = graph_fixture(5)
    del g.ndata['geom']
    with torch.inference_mode():
        z = make_model(8, 'segmentation').eval()(g)
    assert z.shape == (5, 8) and torch.isfinite(z).all()
    report['segmentation_geometry_fallback'] = 'passed'
    report['input_transform_mutation_check'] = 'passed'
    print(json.dumps(report, indent=2))
    Path('checks/release_verification.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
