# Evidence-First vs. Score-First LLM Scoring of Learner Essays

Take-home research challenge CIS-AI-MER-01 (Nile University), Research Question 4:
*Does evidence-grounded scoring agree better with humans?*

An open-weight LLM scores ELLIPSE learner essays on six analytic criteria under two conditions that differ only in the order of the output fields:

- **A, evidence-first:** quote evidence from the essay → justification → score → confidence
- **B, score-first:** score → confidence → justification → quote evidence

The two conditions are compared on agreement with expert human scores (QWK, MAE) and on run-to-run consistency. The full plan, fixed before any test-set result, is in [`PREREGISTRATION.md`](PREREGISTRATION.md).

> **Status:** work in progress. Data preparation and rubric encoding are done; scorer, experiment, analysis and demo are being added.

## Repository structure

```
PREREGISTRATION.md      Hypotheses, design and analysis plan (committed before results)
src/
  config.py             Every fixed setting: seeds, model, decoding, sample sizes
  prepare_data.py       Downloads ELLIPSE, chooses the held-out set, draws the samples
  build_rubric.py       Encodes the official rubric (ELL_Rubrics.docx) as JSON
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

## Data

ELLIPSE corpus: Crossley, S. A., Tian, Y., Baffour, P., Franklin, A., Kim, Y., Morris, W., Benner, M., Picou, A., & Boser, U. (2023). Measuring second language proficiency using the English Language Learner Insight, Proficiency and Skills Evaluation (ELLIPSE) Corpus. *International Journal of Learner Corpus Research, 9*(2), 248–269. Data and rubric from [github.com/scrosseye/ELLIPSE-Corpus](https://github.com/scrosseye/ELLIPSE-Corpus), CC BY 4.0 per the repository README.
