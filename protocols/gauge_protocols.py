"""Gauge-BRep evaluation transforms; no datasets or checkpoints are bundled.

The implementation is frozen as frozen_charts_common_v2_20261018. Every random
choice is derived from the dataset/CAD identifier, so all models can consume the
same manifest without sharing mutable RNG state.
"""
from __future__ import annotations
import hashlib
from typing import Iterable
import numpy as np
import torch
from scipy.spatial.transform import Rotation

VERSION = "frozen_charts_common_v2_20261018"
PROTOCOLS = ("canonical", "d4", "so3", "mixed")

def rotation(dataset: str, cad_id: str, draw: int) -> torch.Tensor:
    """Return the deterministic Haar SO(3) matrix for one CAD/draw."""
    key = f"{VERSION}/{dataset}/{cad_id}/draw/{draw}/so3"
    digest = hashlib.sha256(key.encode()).digest()
    rng = np.random.RandomState(int.from_bytes(digest[:4], "little"))
    return torch.tensor(Rotation.random(random_state=rng).as_matrix(), dtype=torch.float32)

def face_d4(dataset: str, cad_id: str, n_faces: int, draw: int) -> torch.Tensor:
    """Return independent non-identity D4 element 1..7 for every face."""
    return torch.tensor([
        1 + int.from_bytes(hashlib.sha256(
            f"{VERSION}/{dataset}/{cad_id}/draw/{draw}/face/{face}/d4".encode()
        ).digest()[:4], "little") % 7
        for face in range(n_faces)
    ], dtype=torch.long)

def clone_graph(graph):
    """Clone a DGL graph and all feature tensors before applying a transform."""
    out = graph.clone()
    for key in graph.ndata:
        out.ndata[key] = graph.ndata[key].clone()
    for key in graph.edata:
        out.edata[key] = graph.edata[key].clone()
    return out

def _rotate(x: torch.Tensor, R: torch.Tensor, channels_last: bool = True) -> torch.Tensor:
    if not channels_last:
        return _rotate(x.movedim(1, -1), R, True).movedim(-1, 1).contiguous()
    if x.shape[-1] < 6:
        raise ValueError("a rotated tensor must contain position and normal channels")
    out = x.clone()
    out[..., :3] = x[..., :3] @ R.T
    out[..., 3:6] = x[..., 3:6] @ R.T
    return out

def _d4(x: torch.Tensor, ks: torch.Tensor, channels_last: bool = True) -> torch.Tensor:
    out = x.clone()
    axes = (1, 2) if channels_last else (2, 3)
    for k in range(1, 8):
        mask = ks == k
        if bool(mask.any()):
            value = torch.rot90(x[mask], k % 4, axes)
            if k >= 4:
                value = value.flip(axes[1])
            out[mask] = value
    return out

def apply_transform(graph, protocol: str, dataset: str, cad_id: str,
                    draw: int, architecture: str = "gauge"):
    """Apply one protocol draw to a stored canonical graph.

    For Gauge-BRep, D4 reindexes only stored UV charts (``x`` and ``x_local``).
    SO(3) rotates global positions/normals and optional face centroids; local UV
    charts, scalar ray channels, topology and labels stay unchanged.
    """
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol: {protocol}")
    if protocol == "canonical":
        return clone_graph(graph)
    n_faces = int(graph.num_nodes())
    ks = face_d4(dataset, cad_id, n_faces, draw)
    R = rotation(dataset, cad_id, draw)
    out = clone_graph(graph)
    if protocol in ("d4", "mixed"):
        keys = ["x", "x_local"] if architecture == "gauge" else []
        for key in keys:
            if key in out.ndata and out.ndata[key].ndim == 4:
                out.ndata[key] = _d4(out.ndata[key], ks, channels_last=True)
    if protocol in ("so3", "mixed"):
        if "x" in out.ndata and out.ndata["x"].ndim == 4:
            out.ndata["x"] = _rotate(out.ndata["x"], R, channels_last=True)
        if "geom" in out.ndata:
            out.ndata["geom"] = _rotate(out.ndata["geom"], R, channels_last=True)
        if "face_feat" in out.ndata and out.ndata["face_feat"].shape[-1] >= 10:
            out.ndata["face_feat"][:, 7:10] = out.ndata["face_feat"][:, 7:10] @ R.T
    return out

def draws_for(protocol: str) -> int:
    """Number of deterministic draws used in the paper aggregation."""
    return 1 if protocol == "canonical" else 3

def seed_protocol_mean(values: Iterable[float]) -> float:
    values = np.asarray(list(values), dtype=float)
    return float(values.mean())

def five_seed_mean_sd(seed_values: Iterable[float]) -> tuple[float, float]:
    values = np.asarray(list(seed_values), dtype=float)
    if values.size < 2:
        raise ValueError("sample standard deviation requires at least two seeds")
    return float(values.mean()), float(values.std(ddof=1))
