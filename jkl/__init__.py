"""JKLinenet: lightweight anime lineart extraction."""
from __future__ import annotations

from .model import JKLinenet, load_jkl
from .infer import infer_whole_page, prob_to_lineart_u8

__all__ = ["JKLinenet", "load_jkl", "infer_whole_page", "prob_to_lineart_u8"]
__version__ = "1.0.0"