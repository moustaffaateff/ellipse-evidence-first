# Pre-registration: Evidence-First vs. Score-First LLM Scoring of Learner Essays

**Challenge:** CIS-AI-MER-01, Research Question 4 ("Does evidence-grounded scoring agree better with humans?")
**Author:** Moustafa Atef Farouk
**Date of registration:** 2026-12-11 (committed before any experiment is run on the held-out test set)

> Everything below was decided before any test-set results were seen. Any later change is recorded in Section 12 (Deviations), with its date and reason.

---

## 1. Research question

On ELLIPSE learner essays, does requiring an open-weight LLM to quote verbatim evidence from the essay **before** assigning each analytic score (evidence-first) improve (a) agreement with expert human raters and (b) run-to-run consistency, compared with assigning the score **first** and quoting evidence afterwards (score-first)?

## 2. Rationale and expectations

LLMs generate output autoregressively: each token is conditioned on everything generated before it. In the evidence-first condition, the score is generated after, and conditioned on, verbatim quotes from the essay, so concrete textual evidence becomes the starting point of the judgment. In the score-first condition, the quotes are generated after the score and may act as post-hoc rationalization of a decision already made (Turpin et al., 2023). Prior work found that asking an LLM to explain its rating improved correlation with human ratings (Chiang & Lee, 2023), but evidence for rationale-based essay scoring is mixed, and most of it uses native-speaker essays (ASAP), fine-tuned models, or non-essay tasks, without measuring run-to-run consistency or checking that quotes are real.

**Expectation (descriptive, not formally tested):** anchoring on an excerpt should help most for criteria whose errors are visible in a single sentence (e.g., Grammar, Conventions) and least, or even hurt, for criteria judged across the whole essay (e.g., Cohesion, Syntax). This expectation is examined descriptively from the per-criterion results (Section 6.3); criteria are not grouped and no test is run on it. Whether it held is discussed in the report's conclusion.

## 3. Hypotheses

| ID | Status | Hypothesis | Expected direction |
|---|---|---|---|
| **H1** | **Co-primary** | Evidence-first yields higher agreement with human scores (mean QWK across the six criteria) than score-first. | A > B |
| **H2** | **Co-primary** | Evidence-first yields more consistent scores across repeated runs (lower within-essay SD) than score-first. | A < B on SD (lower SD = more consistent) |

The research question compares the two conditions on agreement and consistency only, so these are the only hypotheses. Whether quotes are real and support the scores is examined descriptively as part of the error analysis (Section 5.3), without a hypothesis or a test.

## 4. Design

### 4.1 Independent variable (the only thing that changes)

Order of the fields the model writes for each criterion:

- **Condition A, evidence-first:** `evidence → justification → score → confidence`
- **Condition B, score-first:** `score → confidence → justification → evidence`

Both conditions request exactly the same fields, with the same instructions on length and number of quotes (1–3 verbatim quotes per criterion, covering strengths and/or weaknesses). Only the order differs. The confidence value sits next to the score in both conditions.

### 4.2 Controlled variables

| Variable | Fixed value |
|---|---|
| Model | Qwen 2.5 7B Instruct, 4-bit quantized (Ollama tag `qwen2.5:7b-instruct-q4_K_M`; the exact model digest and Ollama version are recorded). A non-reasoning model, so both conditions differ only in the visible output order |
| Runtime | Ollama on a Kaggle GPU notebook. The live demo runs the same model tag on the author's laptop |
| Decoding | temperature = 0.7, top_p = 1.0, context length (num_ctx) = 8192, maximum output (num_predict) = 2048 tokens |
| Seeds per run | Run *r* (1–5) uses seed *r* in both conditions, so runs differ from each other (needed for H2) but are reproducible |
| Output format | Ollama JSON mode (`format: "json"`) in both conditions |
| Rubric | Official ELLIPSE analytic rubric (`ELL_Rubrics.docx`), including its key-term definitions, encoded once as `rubric/rubric.json` by `src/build_rubric.py`, identical in both conditions |
| System prompt | Identical text in both conditions, except the sentence stating the required field order |
| Calls | One call per essay scores all six criteria, in the fixed order Cohesion, Syntax, Vocabulary, Phraseology, Grammar, Conventions |
| Scoring approach | Best fit: the model selects the rubric level whose descriptor best matches the essay as a whole, as ELLIPSE raters were trained to do. No error-counting rules are imposed |
| Essays | The same 200 test essays in both conditions |
| Runs | 5 per essay per condition |
| Score scale | 1.0–5.0 in steps of 0.5 |
| Run order | Conditions are interleaved per essay (A and B for essay 1, then essay 2, …). The A/B order within each essay is randomized with a fixed seed (42), so any runtime drift affects both conditions equally |

Temperature 0.7 is used rather than 0 because H2 concerns run-to-run variability, and prior work shows variance persists even at temperature 0.

### 4.3 Data and split

- **Dataset:** ELLIPSE corpus (Crossley et al., 2023), from `github.com/scrosseye/ELLIPSE-Corpus`. The repository README states CC BY 4.0; the challenge brief states CC BY-NC-SA 4.0. The data is used for non-commercial research with attribution, which satisfies both.
- **Held-out test set:** if the official test file is accessible and contains ≥ 20% of the corpus, it is the held-out set. Otherwise the official train file is split 80/20, stratified by the Overall score, with `seed = 42`. The split is created and saved **before** any prompt development.
  - *Outcome of this rule (recorded at registration, before any model call):* the official test file was accessible (password published in the corpus README) and holds 2,571 of 6,482 essays (39.7%), so it is the held-out set. The training portion is the official train file (3,911 essays).
- **Development:** prompt and parser development uses at most 20 essays from the training portion (`data/processed/dev_sample.csv`). The test set is not used until the final run.

### 4.4 Sample size

- **N = 200 essays**, drawn from the held-out test set by random sampling stratified on the Overall score (`seed = 42`).
- Calls: 200 essays × 2 conditions × 5 runs = **2,000 calls** (plus any retries).
- N is fixed and will not be changed.

### 4.5 Score handling

- Scores are rounded to the nearest 0.5 and clipped to [1.0, 5.0].
- For QWK, scores are mapped to 9 ordinal categories: `category = (score − 1) × 2` (0–8).

### 4.6 Baseline and ceiling

- **Baseline:** predict the training-portion mean of each criterion, rounded to the nearest 0.5. Its QWK is 0 by construction (constant prediction), so it is compared on MAE.
- **Ceiling:** human inter-rater reliability as reported by Crossley et al. (2023, Table 1): Cohen's kappa of 0.562 (Cohesion), 0.559 (Syntax), 0.518 (Vocabulary), 0.561 (Phraseology), 0.593 (Grammar), 0.580 (Conventions). These values are unweighted kappa, pre-adjudication, and computed on the 8,890-essay corpus before pruning, so they are a reference point, not a like-for-like comparison with the model's QWK. This limitation is stated in the report.

## 5. Outcome measures

### 5.1 H1: agreement

**Mean QWK.** For each condition, QWK between model and human scores is computed for each criterion within each run, averaged over the 5 runs, then averaged over the 6 criteria. MAE per criterion is reported alongside.

### 5.2 H2: consistency

For each essay, criterion and condition: the SD of the 5 run scores. The per-essay consistency score is the mean of these SDs over the 6 criteria. Also reported: the proportion of essay-criterion pairs where all 5 runs give the same score.

### 5.3 Quote checks (descriptive, part of the error analysis)

- **Quote validity:** the proportion of quotes that appear verbatim in the essay, after normalizing case, whitespace and quotation-mark characters, reported per condition. No hypothesis and no significance test.
- **Quote support (manual):** 60 randomly sampled essay-criterion outputs (30 per condition), shown with the condition label hidden, are rated by the author as supporting the score (yes / partly / no).

### 5.4 Other measures

- **Manipulation check:** the proportion of outputs whose fields appear in the raw text in the order required by their condition.
- **Output length:** output tokens per call, per condition.
- **Failure rate:** proportion of runs recorded as missing, per condition (Section 8).

## 6. Statistical analysis

### 6.1 Co-primary hypotheses (H1, H2)

- **H1:** paired bootstrap over essays (10,000 resamples, `seed = 42`). Each resample draws essays with replacement and keeps all runs and both conditions of each essay together. Statistic: ΔQWK = mean QWK(A) − mean QWK(B). Reported: ΔQWK, its 95% percentile CI, and a two-sided bootstrap p-value. Additional effect size: Cohen's d_z on the per-essay difference in MAE.
- **H2:** Wilcoxon signed-rank test (two-sided) on per-essay consistency scores, A vs. B. Effect size: rank-biserial correlation.
- **Multiplicity:** Holm correction across the two co-primary p-values (family-wise α = 0.05).

### 6.2 Per-criterion results

QWK and MAE for each criterion and condition, and the per-criterion ΔQWK (A − B), each with a 95% bootstrap CI. Reported descriptively, without significance tests.

### 6.3 Expectation about criteria (descriptive)

The per-criterion ΔQWK values from 6.2 are used to discuss the expectation in Section 2, without grouping criteria or running a test.

## 7. Decision rules (what would refute each hypothesis)

| Hypothesis | Supported if | Not supported if | Opposite direction if |
|---|---|---|---|
| H1 | Holm-adjusted p < 0.05 and ΔQWK > 0 | Holm-adjusted p ≥ 0.05 | Holm-adjusted p < 0.05 and ΔQWK < 0 |
| H2 | Holm-adjusted p < 0.05 and median consistency SD lower in A | Holm-adjusted p ≥ 0.05 | Holm-adjusted p < 0.05 and median SD lower in B |

A null or opposite result will be reported with the same detail as a positive one.

## 8. Data quality and exclusions

- All calls use Ollama JSON mode. A call whose output is not valid JSON, or is missing a required field or criterion, is retried up to 2 times with the same settings and a new seed (run seed + 1000 × retry number), because repeating the same seed would reproduce the same output. The same retry seeds are used in both conditions. If it still fails, that run is recorded as missing.
- The co-primary analyses use essays with complete data in all runs of both conditions. The failure rate per condition is reported; if it exceeds 10% in either condition, this is reported as a finding, because output order itself may affect output reliability.
- **Manipulation check:** outputs whose field order does not match their condition are counted and reported per condition. The confirmatory analysis keeps them (intention-to-treat); a sensitivity analysis excluding them is reported as exploratory.
- No essay is excluded for any other reason.

## 9. Threats to validity

| Threat | Mitigation or reporting |
|---|---|
| **Data contamination:** part of ELLIPSE was released on Kaggle in 2022 (60% with scores according to the corpus paper; the authors' competition announcement mentions 80%). The official train file (3,911 essays, 60.3% of the corpus) appears to correspond to the Kaggle training data; the official test file, used here, was not released with scores during the competition. The full corpus, including test scores, has been public on GitHub since 2023, before the model's release, so contamination cannot be ruled out | Reported as a limitation. Using the official test file reduces, but does not remove, the risk |
| **Prompt sensitivity:** another wording could change the result | One fixed wording in both conditions. Testing paraphrased prompts is named as the next experiment |
| **Output-length confound** | Identical fields and quote limits in both conditions. Output length reported per condition |
| **Anchoring on one excerpt** | 1–3 quotes allowed per criterion. Discussed with the per-criterion results |
| **JSON mode altering field order** | Manipulation check (Sections 5.4 and 8) |
| **Quantization** | The 4-bit model may score differently from the full-precision model. Reported as a limitation; chosen so the experiment and the live demo use the same model |
| **Runtime nondeterminism** | Seeds fixed per run, versions and timestamps logged, conditions interleaved |
| **Ceiling comparability** | Published kappa values are unweighted, pre-adjudication and pre-pruning (Section 4.6) |
| **Pruned corpus:** essays with unreliable human scores were removed from ELLIPSE, so it may be easier than real-world data | Reported as a limitation on generalization |
| **Single model** | Reported as a limitation. Replication on a second model is named as a next experiment |

## 10. Exploratory analyses (not confirmatory)

- Errors by criterion, by human score level (1–2, 2.5–3.5, 4–5) and by essay length.
- Sensitivity analysis excluding outputs that fail the manipulation check.
- Qualitative review of the largest model–human disagreements and of quotes that do not support their score.

Results from this section are labelled exploratory in the report.

## 11. Reproducibility

- Fixed seeds: data split, test sample, A/B order and bootstrap (`42`); per-run decoding seeds (1–5).
- Pinned library versions in `requirements.txt`. Exact model tag, model digest and Ollama version recorded.
- All raw model outputs saved to disk with timestamps.
- One command regenerates all results from the saved raw outputs; one command re-runs the model calls.

## 12. Deviations from this pre-registration

*(Empty at registration. Any change is added here with its date, what changed, and why.)*

- **2026-12-12, before any model call on the test set — parallel execution.** To fit Kaggle's 12-hour session limit, calls run in parallel: one Ollama server per GPU (2 × T4), 4 parallel slots each, 8 calls at a time. Tasks are still submitted in the pre-registered interleaved order, so the two conditions stay interleaved in time. Parallel batching can add small numerical nondeterminism; it affects both conditions equally. No other setting changed.

---

## References

- Chiang, C.-H., & Lee, H.-y. (2023). A Closer Look into Using Large Language Models for Automatic Evaluation. *Findings of EMNLP 2023*, 8928–8942.
- Crossley, S. A., Tian, Y., Baffour, P., Franklin, A., Kim, Y., Morris, W., Benner, M., Picou, A., & Boser, U. (2023). Measuring second language proficiency using the English Language Learner Insight, Proficiency and Skills Evaluation (ELLIPSE) Corpus. *International Journal of Learner Corpus Research*.
- Turpin, M., Michael, J., Perez, E., & Bowman, S. R. (2023). Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting. *NeurIPS 2023*.
