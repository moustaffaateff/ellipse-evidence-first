"""Live demo: score a new essay with the same scorer, prompt and settings as the experiment.

Needs Ollama running locally with the model pulled:
  ollama pull qwen2.5:7b-instruct-q4_K_M
  python -m src.demo            # opens http://127.0.0.1:7860
"""
import gradio as gr
import pandas as pd

from src import config as C
from src.analyze import norm_text, quote_found
from src.scorer import score_essay

CONDITION_NAMES = {"A · evidence-first (quote, then score)": "A", "B · score-first (score, then quote)": "B"}


def run(essay, topic, condition_name, seed, prompt_version="v1"):
    if not essay.strip():
        raise gr.Error("Paste an essay first.")
    condition = CONDITION_NAMES[condition_name]
    rec = score_essay(essay, topic or "not given", condition, int(seed), prompt_version=prompt_version)
    if rec["status"] != "ok":
        raise gr.Error(f"No valid output after {rec['attempts']} attempts: {rec['errors'][-1]}")
    essay_norm = norm_text(essay)
    table, notes = [], []
    for crit in C.CRITERIA:
        v = rec["criteria"][crit]
        found = [quote_found(q, essay_norm) for q in v["evidence"]]
        table.append([crit, v["score"], v["confidence"], f"{sum(found)}/{len(found)}",
                      "yes" if v["order_ok"] else "no"])
        quotes = "\n".join(f"- {'✓' if ok else '✗ not in essay'} “{q['quote'] if isinstance(q, dict) else q}”"
                           + (f" — {q['shows']}" if isinstance(q, dict) else "")
                           for q, ok in zip(v["evidence"], found))
        notes.append(f"**{crit} — {v['score']}**\n\n{quotes}\n\n{v['justification']}")
    footer = (f"\n\n---\nCondition {condition} · prompt {prompt_version} · seed {rec['seed_used']} · attempts {rec['attempts']} · "
              f"{rec['output_tokens']} output tokens · {rec['seconds']} s · model {C.MODEL_TAG}")
    df = pd.DataFrame(table, columns=["Criterion", "Score (1–5)", "Confidence", "Quotes found", "Field order OK"])
    return df, "\n\n".join(notes) + footer


dev = pd.read_csv(C.DATA_PROCESSED / "dev_sample.csv").head(2)  # training essays only, never the test set

with gr.Blocks(title="Evidence-first essay scorer") as demo:
    gr.Markdown("# Evidence-first essay scorer\nELLIPSE analytic rubric · six criteria · "
                f"`{C.MODEL_TAG}` via Ollama · temperature {C.DECODING['temperature']}")
    with gr.Row():
        with gr.Column(scale=3):
            essay = gr.Textbox(label="Essay", lines=16, placeholder="Paste the essay here")
            topic = gr.Textbox(label="Essay topic (optional)")
            with gr.Row():
                condition = gr.Radio(list(CONDITION_NAMES), value=list(CONDITION_NAMES)[0], label="Condition")
                prompt_version = gr.Radio(["v1", "v2"], value="v2", label="Prompt (v2 = criterion-specific evidence)")
                seed = gr.Number(value=1, precision=0, label="Seed")
            go = gr.Button("Score", variant="primary")
        with gr.Column(scale=4):
            scores = gr.Dataframe(label="Scores", interactive=False)
            details = gr.Markdown()
    gr.Examples([[r.full_text, r.prompt] for r in dev.itertuples()], [essay, topic], label="Training essays")
    go.click(run, [essay, topic, condition, seed, prompt_version], [scores, details])

if __name__ == "__main__":
    demo.launch()
