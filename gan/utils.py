"""Pomocne funkcije: reproduktivnost (seed) i podesavanje uredjaja."""
import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Fiksira sve izvore slucajnosti radi reproduktivnosti eksperimenata."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
