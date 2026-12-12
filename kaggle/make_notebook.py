"""Writes kaggle/run_experiment_kaggle.ipynb. Run: python kaggle/make_notebook.py"""
from pathlib import Path

import nbformat as nbf

cells = [
    nbf.v4.new_markdown_cell("""# Run the experiment on Kaggle

Repository: https://github.com/moustaffaateff/ellipse-evidence-first

**Settings (right panel):** Accelerator **GPU T4 x2** (or **GPU P100** / **GPU T4 x1** if T4 x2 is queued), Internet **On**.
The notebook starts one Ollama server per GPU it finds, so it works on any of them.

1. Run the cells up to and including the **pilot** interactively and check its summary.
2. Then **Save Version → Save & Run All (Commit)** so the full run continues in the background (up to 12 h).
3. When it finishes, download `results.zip` from the version's **Output** tab.

One Ollama server runs on each GPU, with 4 parallel slots each (4 calls at a time per GPU).
Re-running the run cell resumes from the log, so an interruption loses nothing that was logged."""),
    nbf.v4.new_code_cell("!nvidia-smi --query-gpu=index,name,memory.total --format=csv"),
    nbf.v4.new_code_cell("""# Install Ollama
!apt-get -qq update > /dev/null && apt-get -qq install -y zstd > /dev/null
!curl -fsSL https://ollama.com/install.sh | sh"""),
    nbf.v4.new_code_cell("""# Start one Ollama server per GPU
import os, subprocess, time, requests

n_gpus = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines())
assert n_gpus >= 1, "No GPU found: set Accelerator to a GPU in the right panel"
ports = [11434 + g for g in range(n_gpus)]
for gpu, port in enumerate(ports):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "OLLAMA_HOST": f"127.0.0.1:{port}",
           "OLLAMA_NUM_PARALLEL": "4", "OLLAMA_KEEP_ALIVE": "-1"}
    subprocess.Popen(["ollama", "serve"], env=env, stdout=open(f"/kaggle/working/ollama_{port}.log", "w"),
                     stderr=subprocess.STDOUT)
time.sleep(15)
for port in ports:
    print(port, requests.get(f"http://127.0.0.1:{port}/api/version").json())
URLS = ",".join(f"http://127.0.0.1:{p}" for p in ports)
WORKERS = 4 * n_gpus
print("servers:", URLS, "| parallel calls:", WORKERS)"""),
    nbf.v4.new_code_cell("""# Download the model (both servers share the same model folder)
!OLLAMA_HOST=127.0.0.1:11434 ollama pull qwen2.5:7b-instruct-q4_K_M"""),
    nbf.v4.new_code_cell("""# Get the code
!rm -rf /kaggle/working/repo
!git clone -q https://github.com/moustaffaateff/ellipse-evidence-first /kaggle/working/repo
%cd /kaggle/working/repo
!git log --oneline | head -5
!pip install -q ollama==0.6.5 "pydantic>=2.7\""""),
    nbf.v4.new_code_cell("""# Pilot: 3 development essays (training data, not the test set)
!python -m src.run_experiment --sample dev --limit 3 --urls $URLS --workers $WORKERS"""),
    nbf.v4.new_code_cell("""# Pilot summary: failures, field-order check, speed
import json, pandas as pd
recs = [json.loads(l) for l in open("results/raw/dev_outputs.jsonl")]
df = pd.DataFrame(recs)
print(df.groupby("condition")[["status"]].value_counts())
print("mean attempts:", df.groupby("condition")["attempts"].mean().round(2).to_dict())
print("mean seconds per call:", df.groupby("condition")["seconds"].mean().round(1).to_dict())
print("mean output tokens:", df.groupby("condition")["output_tokens"].mean().round(0).to_dict())
ok = df[df.status == "ok"]
order_ok = ok.apply(lambda r: sum(v["order_ok"] for v in r.criteria.values()) / 6, axis=1)
print("field order as required:", order_ok.groupby(ok.condition).mean().round(3).to_dict())
print(json.dumps(ok.iloc[0].criteria["Grammar"], indent=2, ensure_ascii=False))"""),
    nbf.v4.new_code_cell("""# Confirmatory run: 200 test essays x 2 conditions x 5 runs = 2,000 calls
!python -m src.run_experiment --sample test --urls $URLS --workers $WORKERS"""),
    nbf.v4.new_code_cell("""# Package the outputs for download
!cp /kaggle/working/ollama_*.log results/raw/ 2>/dev/null; cd /kaggle/working/repo && zip -qr /kaggle/working/results.zip results
!ls -la /kaggle/working/results.zip results/raw"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
out = Path(__file__).with_name("run_experiment_kaggle.ipynb")
nbf.write(nb, out)
print("wrote", out)

# Extra experiments (exploratory, added after pre-registration): same notebook, other prompt/model.
EXTRA = {
    "exp2": ("v2", "qwen2.5:7b-instruct-q4_K_M", "Exp 2 · prompt v2 (criterion-specific evidence) · Qwen 2.5 7B"),
    "exp3": ("v2", "llama3.1:8b-instruct-q4_K_M", "Exp 3 · prompt v2 (criterion-specific evidence) · Llama 3.1 8B"),
}
for name, (prompt, model, title) in EXTRA.items():
    flags = f"--prompt {prompt} --exp {name} --model {model}"
    nb_x = nbf.v4.new_notebook(metadata=nb.metadata)
    for cell in nb.cells:
        src = (cell.source.replace("# Run the experiment on Kaggle", f"# {title}\n\nExploratory experiment, not in the pre-registration.")
               .replace("ollama pull qwen2.5:7b-instruct-q4_K_M", f"ollama pull {model}")
               .replace("--workers $WORKERS", f"--workers $WORKERS {flags}")
               .replace("results/raw/dev_outputs.jsonl", f"results/raw/dev_outputs_{name}.jsonl")
               .replace("/kaggle/working/results.zip", f"/kaggle/working/results_{name}.zip")
               .replace("2,000 calls", f"2,000 calls ({name})"))
        nb_x.cells.append(nbf.v4.new_markdown_cell(src) if cell.cell_type == "markdown" else nbf.v4.new_code_cell(src))
    out_x = Path(__file__).with_name(f"run_{name}_kaggle.ipynb")
    nbf.write(nb_x, out_x)
    print("wrote", out_x)
