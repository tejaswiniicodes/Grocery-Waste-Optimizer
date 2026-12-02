"""Stable per-factor random inputs for paired simulations."""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np


def _stable_u32(value: Any) -> int:
    digest = hashlib.blake2s(str(value).encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little", signed=False)


def keyed_rng(seed: int, scenario: str, namespace: str, *keys: Any) -> np.random.Generator:
    """Create a draw stream from explicit stable keys; no global RNG ordering."""
    words = [int(seed) & 0xFFFFFFFF, _stable_u32(scenario), _stable_u32(namespace)]
    words.extend(_stable_u32(key) for key in keys)
    return np.random.default_rng(np.random.SeedSequence(words))


def paired_uniform(seed: int, scenario: str, namespace: str, *keys: Any) -> float:
    return float(keyed_rng(seed, scenario, namespace, *keys).random())
