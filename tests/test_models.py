"""Quick check: every model accepts a batch of windows and returns 8 class scores.

Run:  python tests/test_models.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from models import MODEL_NAMES, build_model  # noqa: E402


def main():
    x = torch.randn(3, 200, 24)                     # 3 windows, 200 time steps, 24 channels
    for name in MODEL_NAMES:
        model = build_model(name)
        out = model(x)
        assert out.shape == (3, 8), (name, out.shape)
        out.sum().backward()                        # gradients flow
        n = sum(p.numel() for p in model.parameters())
        print(f"OK  {name:24s} output {tuple(out.shape)}  parameters {n:,}")


if __name__ == "__main__":
    main()
