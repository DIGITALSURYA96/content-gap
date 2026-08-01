"""Loads brands.yaml - the list of client brands this tool can run against."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

BRANDS_YAML_PATH = Path(os.getenv("BRANDS_YAML_PATH", Path(__file__).resolve().parent.parent / "brands.yaml"))


@dataclass(frozen=True)
class Brand:
    name: str
    domain: str
    sitemap: str
    blog_url_pattern: str


def load_brands(path: Optional[Path] = None) -> list[Brand]:
    """Parse brands.yaml into a list of Brand records."""
    path = path or BRANDS_YAML_PATH
    if not path.exists():
        raise FileNotFoundError(f"brands.yaml not found at {path}")

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    raw_brands = data.get("brands", [])
    brands: list[Brand] = []
    for entry in raw_brands:
        missing = {"name", "domain", "sitemap", "blog_url_pattern"} - set(entry.keys())
        if missing:
            raise ValueError(f"brands.yaml entry {entry!r} is missing required fields: {sorted(missing)}")
        brands.append(
            Brand(
                name=entry["name"],
                domain=entry["domain"],
                sitemap=entry["sitemap"],
                blog_url_pattern=entry["blog_url_pattern"],
            )
        )
    return brands


def get_brand(name: str, path: Optional[Path] = None) -> Optional[Brand]:
    """Look up a single brand by its exact display name."""
    for brand in load_brands(path):
        if brand.name == name:
            return brand
    return None
