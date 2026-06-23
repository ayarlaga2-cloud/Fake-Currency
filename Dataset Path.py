"""
Dataset path resolver for the Fake Currency Detection project.
================================================================

This is the single, clear place that figures out WHERE the dataset lives and
prints the resolved paths in a structured way. It works in three environments
without any code changes:

    1. Manual override      -> set DATASET_ROOT_OVERRIDE below
    2. A folder on disk      -> any folder that contains train/ and test/
    3. A local .zip file     -> auto-extracted (Google Colab: /content/archive.zip)
    4. Kaggle via kagglehub  -> dataset 'jayaprakashpondy/indian-currency-dataset'

Expected layout (binary classification: real vs fake)
------------------------------------------------------
    <DATASET_ROOT>/
        train/
            fake/   *.jpg ...
            real/   *.jpg ...
        test/
            fake/   *.jpg ...
            real/   *.jpg ...

Usage
-----
    from importlib import import_module
    paths = import_module("Dataset Path").get_paths()
    print(paths["train_dir"], paths["test_dir"])

or simply run it directly:

    python "Dataset Path.py"
"""

import os
import zipfile

# ---------------------------------------------------------------------------
# CONFIG  -- edit only this block if auto-detection fails
# ---------------------------------------------------------------------------
DATASET_ROOT_OVERRIDE = None            # e.g. r"C:\data\Indian Currency Dataset"

LOCAL_ZIP_CANDIDATES = [
    "/content/archive.zip",             # Google Colab default
    "archive.zip",
    "Indian_Currency_Dataset.zip",
]

KAGGLE_DATASET_SLUG = "jayaprakashpondy/indian-currency-dataset"


# ---------------------------------------------------------------------------
# Resolution logic
# ---------------------------------------------------------------------------
def _find_split_root(start):
    """Return the directory that directly contains BOTH 'train' and 'test'."""
    if not start or not os.path.isdir(start):
        return None
    for root, dirs, _ in os.walk(start):
        names = {d.lower() for d in dirs}
        if {"train", "test"}.issubset(names):
            return root
    return None


def _maybe_extract_zip():
    for zp in LOCAL_ZIP_CANDIDATES:
        if os.path.exists(zp):
            out = os.path.splitext(zp)[0] + "_extracted"
            if not os.path.isdir(out):
                print(f"Extracting {zp} -> {out}")
                with zipfile.ZipFile(zp) as zf:
                    zf.extractall(out)
            return out
    return None


def _maybe_kagglehub():
    try:
        import kagglehub
        path = kagglehub.dataset_download(KAGGLE_DATASET_SLUG)
        print(f"kagglehub dataset downloaded to: {path}")
        return path
    except Exception as exc:
        print(f"kagglehub unavailable / skipped: {exc}")
        return None


def resolve_dataset_root():
    """Locate the folder that contains train/ and test/, trying several sources."""
    if DATASET_ROOT_OVERRIDE:
        return _find_split_root(DATASET_ROOT_OVERRIDE) or DATASET_ROOT_OVERRIDE

    for guess in [".", "/content", "data", "dataset", "Indian_Currency_Dataset"]:
        found = _find_split_root(guess)
        if found:
            return found

    extracted = _maybe_extract_zip()
    found = _find_split_root(extracted)
    if found:
        return found

    kh = _maybe_kagglehub()
    found = _find_split_root(kh)
    if found:
        return found

    raise FileNotFoundError(
        "Could not find a dataset folder containing train/ and test/. "
        "Set DATASET_ROOT_OVERRIDE at the top of this file."
    )


def get_paths():
    """Return a dict of resolved dataset paths."""
    root = resolve_dataset_root()
    return {
        "dataset_root": root,
        "train_dir": os.path.join(root, "train"),
        "test_dir": os.path.join(root, "test"),
    }


if __name__ == "__main__":
    paths = get_paths()
    print("\n================= RESOLVED PATHS =================")
    print("DATASET_ROOT :", paths["dataset_root"])
    print("TRAIN_DIR    :", paths["train_dir"])
    print("TEST_DIR     :", paths["test_dir"])
    print("==================================================")
    print("Data source import complete.")
