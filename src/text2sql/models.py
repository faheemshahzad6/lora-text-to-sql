"""The models this project measures, pinned to exact Hugging Face revisions."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    repo: str
    revision: str
    params: str
    precision: str
    licence: str


SMALL = ModelSpec(
    repo="Qwen/Qwen3-1.7B",
    revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    params="1.7B",
    precision="bf16",
    licence="Apache-2.0",
)

LARGE = ModelSpec(
    repo="mlx-community/Qwen3-8B-4bit",
    revision="545dc4251c05440727734bcd94334791f6ab0192",
    params="8B",
    precision="4-bit",
    licence="Apache-2.0",
)

MODELS = {"small": SMALL, "large": LARGE}
