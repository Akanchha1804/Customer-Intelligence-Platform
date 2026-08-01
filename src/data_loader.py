"""Data acquisition and loading utilities for the Olist dataset.

Downloads the 9 Olist CSVs either via the Kaggle API (requires credentials
in ~/.kaggle/kaggle.json) or from a public HuggingFace mirror, then exposes
a convenient loader returning a dict of DataFrames keyed by base filename.
"""
from __future__ import annotations

import os
import shutil
import urllib.request
from pathlib import Path

import pandas as pd

EXPECTED_FILES = [
    "olist_customers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "product_category_name_translation.csv",
]


def _all_files_present(raw_dir: Path) -> bool:
    return all((raw_dir / f).exists() and (raw_dir / f).stat().st_size > 0 for f in EXPECTED_FILES)


def _download_from_huggingface(cfg: dict, raw_dir: Path) -> None:
    base = cfg["data"]["hf_mirror_base"]
    for fname in EXPECTED_FILES:
        dst = raw_dir / fname
        if dst.exists() and dst.stat().st_size > 0:
            continue
        url = f"{base}/{fname}"
        print(f"[data] downloading {fname} from HuggingFace mirror...")
        urllib.request.urlretrieve(url, dst)
        print(f"[data] saved {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


def _download_from_kaggle(cfg: dict, raw_dir: Path) -> None:
    try:
        import kaggle  # noqa: F401
    except ImportError:
        raise RuntimeError("`kaggle` package not installed.")
    dataset = cfg["data"]["kaggle_dataset"]
    print(f"[data] downloading {dataset} via Kaggle API...")
    kaggle.api.dataset_download_files(dataset, path=str(raw_dir), unzip=True)
    print("[data] kaggle download complete.")


def ensure_data(cfg: dict) -> Path:
    """Download the raw CSVs into data/raw if not already present."""
    raw_dir = Path(cfg["project"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    if _all_files_present(raw_dir):
        print(f"[data] all raw files already present in {raw_dir}")
        return raw_dir

    source = cfg["data"].get("source", "kaggle")
    if source == "huggingface":
        _download_from_huggingface(cfg, raw_dir)
    else:
        # prefer Kaggle; fall back to the HF mirror if no credentials.
        kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
        try:
            if kaggle_json.exists():
                _download_from_kaggle(cfg, raw_dir)
            else:
                raise RuntimeError("no kaggle credentials found")
        except Exception as exc:  # noqa: BLE001
            print(f"[data] Kaggle path failed ({exc}); falling back to HuggingFace mirror")
            _download_from_huggingface(cfg, raw_dir)

    if not _all_files_present(raw_dir):
        raise FileNotFoundError("Some raw dataset files are still missing after download.")
    return raw_dir


def load_all(cfg: dict) -> dict[str, pd.DataFrame]:
    """Load all 9 CSVs into a dict of DataFrames."""
    raw_dir = ensure_data(cfg)
    frames: dict[str, pd.DataFrame] = {}
    for fname in EXPECTED_FILES:
        key = fname.replace("olist_", "").replace("_dataset", "").replace(
            ".csv", ""
        ).replace("product_", "")
        frames[key] = pd.read_csv(raw_dir / fname)
    # prettier keys
    frames["orders"] = frames.pop("orders")
    frames["order_items"] = frames.pop("order_items")
    frames["order_payments"] = frames.pop("order_payments")
    frames["order_reviews"] = frames.pop("order_reviews")
    frames["customers"] = frames.pop("customers")
    frames["products"] = frames.pop("products")
    frames["sellers"] = frames.pop("sellers")
    frames["geolocation"] = frames.pop("geolocation")
    frames["category"] = frames.pop("category_name_translation")
    return frames
