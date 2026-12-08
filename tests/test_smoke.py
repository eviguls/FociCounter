import pytest


def test_imports():
    """Full environment check (cellpose, spotiflow, torch); skipped where they are not installed."""
    pytest.importorskip("cellpose")
    pytest.importorskip("spotiflow")
    import torch

    import focicounter

    print(f"\nfocicounter {focicounter.__version__}, torch {torch.__version__}")
    print(f"torch.cuda.is_available() = {torch.cuda.is_available()}")
