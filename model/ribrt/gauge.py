"""Exact discrete chart action used inside the full D4 orbit encoder."""
import torch

def d4_transform(x: torch.Tensor, k: int, layout: str = "auto") -> torch.Tensor:
    """Apply one of eight D4 chart transforms to NHWC or NCHW tensors."""
    k = int(k) % 8
    if x.ndim != 4:
        raise ValueError(f"Expected a 4-D UV tensor, got {tuple(x.shape)}")
    if layout == "nhwc" or (layout == "auto" and x.shape[-1] <= 8):
        y = torch.rot90(x, k % 4, dims=(1, 2))
        if k >= 4:
            y = torch.flip(y, dims=(2,))
    else:  # NCHW used inside the encoder
        y = torch.rot90(x, k % 4, dims=(2, 3))
        if k >= 4:
            y = torch.flip(y, dims=(3,))
    return y.contiguous()
