# Evidence-First vs. Score-First LLM Scoring of Learner Essays

Take-home research challenge CIS-AI-MER-01 (Nile University), Research Question 4:
*Does evidence-grounded scoring agree better with humans?*

An open-weight LLM scores ELLIPSE learner essays on six analytic criteria under two conditions that differ only in the order of the output fields:

- **A, evidence-first:** quote evidence from the essay → justification → score → confidence
- **B, score-first:** score → confidence → justification → quote evidence

The two conditions are compared on agreement with expert human scores (QWK, MAE) and on run-to-run consistency. The full plan, fixed before any test-set result, is in [`PREREGISTRATION.md`](PREREGISTRATION.md).

> **Status:** work in progress. Data, rubric, prompts, scorer and experiment runner are done; analysis, demo and report are being added.

## Repository structure

```
PREREGISTRATION.md      Hypotheses, design and analysis plan (committed before results)
src/
  config.py             Every fixed setting: seeds, model, decoding, sample sizes
  prepare_data.py       Downloads ELLIPSE, chooses the held-out set, draws the samples
  build_rubric.py       Encodes the official rubric (ELL_Rubrics.docx) as JSON
  prompts.py            Builds the prompt; conditions A and B differ only in field order
  scorer.py             Calls Ollama, validates the JSON with Pydantic, records field order
  run_experiment.py     Essays x conditions x 5 runs, interleaved, resumable JSONL log
  analyze.py            Pre-registered analysis: QWK/MAE, bootstrap, Wilcoxon, Holm, figures
  demo.py               Gradio demo: score a new essay with the same scorer and settings
kaggle/
  run_experiment_kaggle.ipynb   Installs Ollama on Kaggle (2 x T4) and runs pilot + experiment
  make_notebook.py              Regenerates the notebook
rubric/rubric.json      The six analytic criteria, levels 1–5, plus key-term definitions
data/processed/         Fixed samples used in the experiment (committed)
  test_sample.csv       200 held-out essays, stratified on the Overall score
  dev_sample.csv        20 training essays for prompt/parser development only
  split_info.json       Split rule outcome, distributions, baseline means, checksums
data/raw/               Original corpus (downloaded by prepare_data.py, not committed)
results/                Model outputs and analysis (added later)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproduce the data preparation

```bash
python -m src.prepare_data    # clones ELLIPSE into data/raw/, writes data/processed/
python -m src.build_rubric    # writes rubric/rubric.json
```

Both scripts are deterministic (seed 42). `split_info.json` stores checksums of the samples so a re-run can be verified.

## Run the experiment

On Kaggle (GPU T4 x2, Internet on): open `kaggle/run_experiment_kaggle.ipynb` and follow its first cell.

Locally, with [Ollama](https://ollama.com) running:

```bash
ollama pull qwen2.5:7b-instruct-q4_K_M
python -m src.scorer                                  # parser self-check
python -m src.run_experiment --sample dev --limit 3   # pilot on training essays
python -m src.run_experiment --sample test            # confirmatory run (2,000 calls)
python -m src.analyze                                 # results/analysis/: RESULTS.md, figures
```

## Demo

With Ollama running and the model pulled (`ollama pull qwen2.5:7b-instruct-q4_K_M`):

```bash
python -m src.demo     # http://127.0.0.1:7860
```

Paste an essay, choose the condition, and get six scores with their quotes, each marked as found or not found in the essay.

## Data

ELLIPSE corpus: Crossley, S. A., Tian, Y., Baffour, P., Franklin, A., Kim, Y., Morris, W., Benner, M., Picou, A., & Boser, U. (2023). Measuring second language proficiency using the English Language Learner Insight, Proficiency and Skills Evaluation (ELLIPSE) Corpus. *International Journal of Learner Corpus Research, 9*(2), 248–269. Data and rubric from [github.com/scrosseye/ELLIPSE-Corpus](https://github.com/scrosseye/ELLIPSE-Corpus), CC BY 4.0 per the repository README.
