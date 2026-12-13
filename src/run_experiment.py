"""Run the experiment: every essay x both conditions x 5 runs, logged to JSONL.

Order (PREREGISTRATION.md, 4.2): essays in sample order; for each essay the two
conditions are interleaved, with the A/B order per essay randomized by seed 42; each
condition is run with seeds 1-5. The log is append-only and the script resumes where it
stopped, so it is safe to re-run after an interruption.

Calls can run in parallel across several Ollama servers (e.g. one per GPU on Kaggle):
tasks are submitted in the interleaved order above and each result is logged as it
finishes, so conditions stay interleaved in time.

Usage:
  python -m src.run_experiment --sample dev  --limit 5    # pilot on training essays
  python -m src.run_experiment --sample test              # the confirmatory run
  python -m src.run_experiment --sample test --urls http://localhost:11434,http://localhost:11435 --workers 8
"""
import argparse
import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

from src import config as C
from src.prompts import load_rubric
from src.scorer import score_essay

SAMPLES = {"dev": "dev_sample.csv", "test": "test_sample.csv", "ext": "test_ext_sample.csv"}  # ext: extra essays, see extend_sample.py


def ab_orders(n, seed=C.SEED):
    rng = np.random.default_rng(seed)
    return [["A", "B"] if rng.random() < 0.5 else ["B", "A"] for _ in range(n)]


def runtime_info(url, model):
    info = {"model_tag": model, "python": platform.python_version(),
            "started_utc": datetime.now(timezone.utc).isoformat()}
    try:
        info["ollama_version"] = requests.get(f"{url}/api/version", timeout=10).json().get("version")
        tags = requests.get(f"{url}/api/tags", timeout=10).json().get("models", [])
        info["model_digest"] = next((m.get("digest") for m in tags if m.get("name") == model), None)
        show = requests.post(f"{url}/api/show", json={"model": model}, timeout=30).json()
        info["model_details"] = show.get("details")
    except requests.RequestException as e:
        info["runtime_error"] = str(e)
    return info


def done_keys(path):
    keys = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if "essay_id" in rec:
                keys.add((rec["essay_id"], rec["condition"], rec["run"]))
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", choices=SAMPLES, required=True)
    ap.add_argument("--limit", type=int, default=None, help="only the first N essays (pilot)")
    ap.add_argument("--urls", default=C.OLLAMA_URL, help="comma-separated Ollama servers")
    ap.add_argument("--workers", type=int, default=1, help="parallel calls in total")
    ap.add_argument("--model", default=C.MODEL_TAG)
    ap.add_argument("--prompt", choices=["v1", "v2"], default="v2", help="v2 = wording used for the results; v1 = pre-registered wording")
    ap.add_argument("--think", action="store_true", help="let a reasoning model think before answering")
    ap.add_argument("--runs", type=int, default=C.N_RUNS, help="use only the first N run seeds")
    ap.add_argument("--name", default="", help="suffix for the log files, e.g. reasoning")
    args = ap.parse_args()

    df = pd.read_csv(C.DATA_PROCESSED / SAMPLES[args.sample], dtype={"text_id_kaggle": str})
    orders = ab_orders(len(df))
    if args.limit:
        df, orders = df.head(args.limit), orders[: args.limit]

    out_dir = C.RESULTS / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.name}" if args.name else ""
    log_path = out_dir / f"{args.sample}_outputs{tag}.jsonl"
    meta_path = out_dir / f"{args.sample}_runtime{tag}.json"
    urls = args.urls.split(",")
    info = {**runtime_info(urls[0], args.model), "urls": urls, "workers": args.workers,
            "prompt_version": args.prompt, "think": args.think, "runs": args.runs, "essays": len(df)}
    runs_meta = json.loads(meta_path.read_text()) if meta_path.exists() else []
    meta_path.write_text(json.dumps(runs_meta + [info], indent=2))
    print(json.dumps(info, indent=2))

    rubric = load_rubric()
    done = done_keys(log_path)
    tasks = [(i, row, condition, run, seed)
             for i, (row, order) in enumerate(zip(df.itertuples(index=False), orders))
             for condition in order
             for run, seed in enumerate(C.RUN_SEEDS[: args.runs], start=1)
             if (row.text_id_kaggle, condition, run) not in done]
    total, n_new, t_start = len(df) * 2 * args.runs, 0, time.time()

    def work(k, task):
        i, row, condition, run, seed = task
        rec = score_essay(row.full_text, row.prompt, condition, seed, rubric=rubric,
                          url=urls[k % len(urls)], model=args.model, prompt_version=args.prompt,
                          think=True if args.think else None)
        rec.update({"essay_id": row.text_id_kaggle, "condition": condition, "run": run,
                    "seed": seed, "essay_index": i, "model_tag": args.model, "prompt_version": args.prompt, "think": args.think,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat()})
        return rec

    with log_path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(work, k, t) for k, t in enumerate(tasks)]
        for fut in as_completed(futures):
            try:
                rec = fut.result()
            except Exception:  # connection error: stop now; re-running resumes from the log
                pool.shutdown(cancel_futures=True)
                raise
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n_new += 1
            eta_min = (time.time() - t_start) / n_new * (len(tasks) - n_new) / 60
            print(f"[{len(done) + n_new}/{total}] essay {rec['essay_index']} {rec['condition']} "
                  f"run {rec['run']}: {rec['status']} ({rec.get('seconds')}s, attempts "
                  f"{rec['attempts']}) ETA {eta_min:.0f} min", flush=True)

if __name__ == "__main__":
    main()
