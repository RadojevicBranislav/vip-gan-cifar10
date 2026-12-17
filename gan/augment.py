"""Jednostavna diferencijabilna augmentacija (DiffAugment: translacija + horizontalni flip),
primenjuje se i na stvarne i na lazne slike pre diskriminatora."""
import torch
import torch.nn.functional as F


def diff_augment(x: torch.Tensor, shift: int = 4) -> torch.Tensor:
    n = x.size(0)
    flip = torch.rand(n, 1, 1, 1, device=x.device) < 0.5
    x = torch.where(flip, x.flip(3), x)
    pad = F.pad(x, [shift] * 4, mode="reflect")
    dx = torch.randint(0, 2 * shift + 1, (1,)).item()
    dy = torch.randint(0, 2 * shift + 1, (1,)).item()
    return pad[:, :, dy:dy + x.size(2), dx:dx + x.size(3)]
