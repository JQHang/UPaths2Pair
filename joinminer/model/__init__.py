"""Model module."""

from .upathsnn import UPathsNN

MODEL_REGISTRY = {
    "upathsnn": UPathsNN,
}

__all__ = ["MODEL_REGISTRY"]
