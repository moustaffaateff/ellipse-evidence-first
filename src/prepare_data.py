"""Download ELLIPSE, choose the held-out set, and draw the fixed samples.

Rule (PREREGISTRATION.md, 4.3-4.4): the official test file is the held-out set if it
holds >= 20% of the corpus; otherwise the train file is split 80/20 stratified on
Overall. Then 200 test essays and 20 development essays (training portion) are drawn
by stratified sampling on Overall, seed 42.

Usage: python -m src.prepare_data
"""
import hashlib
import json
import subprocess
import zipfile

import numpy as np
import pandas as pd

from src import config as C


def fetch_corpus():
    if not (C.ELLIPSE_DIR / C.TRAIN_FILE).exists():
        C.DATA_RAW.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", C.ELLIPSE_REPO, str(C.ELLIPSE_DIR)], check=True)
    test_csv = C.ELLIPSE_DIR / C.TEST_FILE
    if not test_csv.exists():
        with zipfile.ZipFile(C.ELLIPSE_DIR / C.TEST_ZIP) as z:
            z.extractall(C.ELLIPSE_DIR, pwd=C.TEST_ZIP_PASSWORD)
    read = lambda p: pd.read_csv(p, dtype={"text_id_kaggle": str})
    return read(C.ELLIPSE_DIR / C.TRAIN_FILE), read(test_csv)


def stratified_sample(df, n, col, seed):
    """Proportional allocation by largest remainder, then random draw within each stratum."""
    rng = np.random.default_rng(seed)
    counts = df[col].value_counts().sort_index()
    exact = counts / counts.sum() * n
    alloc = np.floor(exact).astype(int)
    for level in (exact - alloc).sort_values(ascending=False).index[: n - alloc.sum()]:
        alloc[level] += 1
    parts = []
    for level, k in alloc.items():
        if k == 0:
            continue
        idx = df.index[df[col] == level].to_numpy()
        parts.append(df.loc[np.sort(rng.choice(idx, size=k, replace=False))])
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def stratified_split(df, test_share, col, seed):
    """Used only if the official test file is unavailable or too small."""
    test = stratified_sample(df, round(len(df) * test_share), col, seed)
    train = df[~df["text_id_kaggle"].isin(test["text_id_kaggle"])].reset_index(drop=True)
    return train, test


def md5(df):
    return hashlib.md5(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()


def main():
    train, test = fetch_corpus()
    share = len(test) / (len(train) + len(test))
    if share >= C.MIN_TEST_SHARE:
        split_rule = f"official test file ({share:.1%} of corpus >= {C.MIN_TEST_SHARE:.0%})"
    else:
        train, test = stratified_split(train, 0.20, C.STRATIFY_COL, C.SEED)
        split_rule = "official train file split 80/20, stratified on Overall"

    test_sample = stratified_sample(test, C.N_TEST, C.STRATIFY_COL, C.SEED)
    dev_sample = stratified_sample(train, C.N_DEV, C.STRATIFY_COL, C.SEED)
    baseline = {c: float(train[c].mean()) for c in C.CRITERIA}

    C.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    keep = ["text_id_kaggle", "full_text", "prompt", "num_words", "Overall"] + C.CRITERIA
    test_sample[keep].to_csv(C.DATA_PROCESSED / "test_sample.csv", index=False)
    dev_sample[keep].to_csv(C.DATA_PROCESSED / "dev_sample.csv", index=False)

    info = {
        "split_rule": split_rule,
        "n_train_portion": len(train),
        "n_test_portion": len(test),
        "n_test_sample": len(test_sample),
        "n_dev_sample": len(dev_sample),
        "seed": C.SEED,
        "overall_distribution": {
            "test_portion": test[C.STRATIFY_COL].value_counts(normalize=True).sort_index().round(4).to_dict(),
            "test_sample": test_sample[C.STRATIFY_COL].value_counts(normalize=True).sort_index().round(4).to_dict(),
        },
        "baseline_train_means": baseline,
        "md5": {"test_sample": md5(test_sample[keep]), "dev_sample": md5(dev_sample[keep])},
    }
    (C.DATA_PROCESSED / "split_info.json").write_text(json.dumps(info, indent=2, default=str))
    print(json.dumps(info, indent=2, default=str))


if __name__ == "__main__":
    main()
