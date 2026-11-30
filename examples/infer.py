"""Infer on prepared DGL graphs using a user-supplied, trusted checkpoint."""
import argparse
import dgl
import torch
from model.gauge_brep import make_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graphs', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--task', choices=['classification', 'segmentation'], required=True)
    parser.add_argument('--num-classes', type=int, required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    graphs, _ = dgl.load_graphs(args.graphs)
    model = make_model(args.num_classes, args.task).to(args.device).eval()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    state = checkpoint.get('state_dict', checkpoint.get('model', checkpoint))
    model.load_state_dict(state, strict=True)
    results = []
    with torch.inference_mode():
        for i, graph in enumerate(graphs):
            if graph.num_nodes() == 0:
                raise ValueError(f'Graph {i} has no faces')
            required = ['x_local', 'vision_grids', 'vision_face_ids', 'face_feat']
            if args.task == 'classification':
                required.append('geom')
            elif 'geom' not in graph.ndata:
                required.append('x')
            missing = [k for k in required if k not in graph.ndata]
            if missing:
                raise ValueError(f'Graph {i} missing fields: {missing}')
            logits = model(graph.to(args.device)).cpu()
            results.append({'graph_index': i, 'logits': logits,
                            'prediction': logits.argmax(-1)})
    torch.save(results, args.output)


if __name__ == '__main__':
    main()
