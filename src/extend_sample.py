"""Draw extra test essays for a larger one-run follow-up (added after the main run).

Takes N essays from the official test file that are NOT in the 200-essay sample,
stratified on Overall with seed 42 (same procedure as prepare_data.py), and writes
data/processed/test_ext_sample.csv plus ext_info.json with its md5.

Usage: python -m src.extend_sample --n 1000
"""
import argparse
import json

import pandas as pd

from src import config as C
from src.prepare_data import fetch_corpus, md5, stratified_sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    args = ap.parse_args()
    _, test = fetch_corpus()
    first = pd.read_csv(C.DATA_PROCESSED / "test_sample.csv", dtype={"text_id_kaggle": str})
    rest = test[~test["text_id_kaggle"].isin(first["text_id_kaggle"])].reset_index(drop=True)
    ext = stratified_sample(rest, args.n, C.STRATIFY_COL, C.SEED)[list(first.columns)]
    assert not set(ext.text_id_kaggle) & set(first.text_id_kaggle)
    ext.to_csv(C.DATA_PROCESSED / "test_ext_sample.csv", index=False)
    info = {"n_available": len(rest), "n_ext_sample": len(ext), "seed": C.SEED,
            "overall_dist": ext[C.STRATIFY_COL].value_counts(normalize=True).sort_index().round(4).to_dict(),
            "md5": md5(ext)}
    (C.DATA_PROCESSED / "ext_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
