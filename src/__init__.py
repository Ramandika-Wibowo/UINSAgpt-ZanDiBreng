"""Paket inti UinsaGPT (Hybrid RAG + Fine-Tuned IndoT5-base)."""

import os

# Mencegah hang unduhan hf_xet pada beberapa lingkungan Windows/jaringan
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

__version__ = "1.10.0"

__all__ = ["__version__"]
