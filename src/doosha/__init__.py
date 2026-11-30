"""Doosha: a small text-to-speech model (began as tiny-voca, see NOTICE).

The speech model loads no pretrained weights. A pretrained phoneme recogniser
is used only by the annotation step, and an ASR model only by evaluation.
"""

from .config import Config
from .model import Doosha

__all__ = ["Config", "Doosha"]
