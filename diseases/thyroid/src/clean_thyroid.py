"""Clean the UCI ann-thyroid train/test files.

Usage: put ann-train.data and ann-test.data in the same folder as this
script (or change DATA_DIR), then run: python clean_thyroid.py
"""
from pathlib import Path
import pandas as pd

DATA_DIR = Path(".")
OUT_DIR = Path(".")

# The raw files have no header: age, 15 binary clinical flags, 5 lab values, class.
cols = ["age_scaled"] + [f"clinical_{i}" for i in range(1, 16)] + ["TSH", "T3", "TT4", "T4U", "FTI"]

for split in ["train", "test"]:
    raw = pd.read_csv(DATA_DIR / f"ann-{split}.data", sep=r"\s+", header=None)
    raw.columns = cols + ["original_class"]

    # Sanity checks: no missing values, classes are 1/2/3.
    assert raw.notna().all().all()
    assert set(raw.original_class.unique()) == {1, 2, 3}

    # Keep the original row number so each record can be traced back.
    raw.insert(0, "source_row", raw.index)

    # Binary target: class 3 = normal (0), classes 1 and 2 = abnormal (1).
    raw["abnormal"] = (raw.original_class != 3).astype(int)

    # Remove exact duplicate records (compared on the 20 feature columns).
    clean = raw.drop_duplicates(cols)
    assert not clean.duplicated(cols).any()

    print(f"{split}: {len(raw)} -> {len(clean)} rows ({len(raw) - len(clean)} duplicates removed)")
    clean.to_csv(OUT_DIR / f"ann_{split}_clean.csv", index=False)
