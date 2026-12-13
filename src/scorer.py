"""Score one essay under one condition with a local Ollama model.

The model's JSON is validated by the Pydantic models below. An output that fails
validation is retried up to MAX_RETRIES times with a new seed, then recorded as missing
(PREREGISTRATION.md, 8). Connection errors are not retried: they stop the run, which
resumes on re-run.
"""
import time

import httpx
import ollama
from pydantic import BaseModel, field_validator, model_validator

from src import config as C
from src.prompts import build_messages, load_rubric

FIELDS = ("evidence", "justification", "score", "confidence")


class Criterion(BaseModel):
    evidence: list[str]
    justification: str
    score: float
    confidence: float | None  # required key; None if not a number (not used in any hypothesis)
    field_order: list[str] = []  # order the model wrote the fields: the manipulation check

    @model_validator(mode="before")
    @classmethod
    def record_field_order(cls, data):
        if isinstance(data, dict):  # dicts keep the JSON key order
            data = {**data, "field_order": [k for k in data if k in FIELDS]}
        return data

    @field_validator("evidence", mode="before")
    @classmethod
    def wrap_single_quote(cls, v):
        return [v] if isinstance(v, str) else v

    @field_validator("evidence")
    @classmethod
    def drop_empty_quotes(cls, v):
        return [q for q in v if q.strip()]

    @field_validator("score")
    @classmethod
    def round_to_half_point(cls, v):
        if v != v:
            raise ValueError("score is NaN")
        return min(max(round(v * 2) / 2, C.SCORE_MIN), C.SCORE_MAX)

    @field_validator("confidence", mode="before")
    @classmethod
    def lenient_confidence(cls, v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None


class EvidenceItem(BaseModel):  # prompt v2: a quote plus what it shows
    quote: str
    shows: str


class CriterionV2(Criterion):
    evidence: list[EvidenceItem]

    @field_validator("evidence", mode="before")
    @classmethod
    def wrap_single_quote(cls, v):
        return [v] if isinstance(v, dict) else v

    @field_validator("evidence")
    @classmethod
    def drop_empty_quotes(cls, v):
        return [e for e in v if e.quote.strip()]


class ScoringOutput(BaseModel):  # one field per criterion, names as in C.CRITERIA
    Cohesion: Criterion
    Syntax: Criterion
    Vocabulary: Criterion
    Phraseology: Criterion
    Grammar: Criterion
    Conventions: Criterion


class ScoringOutputV2(BaseModel):
    Cohesion: CriterionV2
    Syntax: CriterionV2
    Vocabulary: CriterionV2
    Phraseology: CriterionV2
    Grammar: CriterionV2
    Conventions: CriterionV2


OUTPUT_MODEL = {"v1": ScoringOutput, "v2": ScoringOutputV2}
assert list(ScoringOutput.model_fields) == list(ScoringOutputV2.model_fields) == C.CRITERIA


def score_essay(essay, task, condition, seed, rubric=None, url=C.OLLAMA_URL, model=C.MODEL_TAG,
                prompt_version="v1", think=None):
    messages = build_messages(condition, essay, task, rubric or load_rubric(), prompt_version)
    expected_order = C.CONDITIONS[condition]
    client = ollama.Client(host=url, timeout=900)
    errors, last = [], {}
    for attempt in range(1 + C.MAX_RETRIES):
        attempt_seed = seed + 1000 * attempt  # same seed would repeat the same output
        t0 = time.time()
        try:
            resp = client.chat(model=model, messages=messages, format="json", think=think,
                               options={**C.DECODING, **(C.THINK_DECODING if think else {}), "seed": attempt_seed})
        except httpx.TimeoutException as e:
            # no answer within 15 min (e.g. a reasoning model thinking in a loop): invalid output, retry
            errors.append(f"timed out: {e}")
            last = {"raw": "", "seconds": round(time.time() - t0, 2), "seed_used": attempt_seed}
            continue
        except ollama.ResponseError as e:
            if "repeat limit" not in str(e):
                raise  # any other server error stops the run
            # Ollama aborted a looping generation: no valid output, so retry like invalid JSON
            errors.append(f"generation aborted: {e}")
            last = {"raw": "", "seconds": round(time.time() - t0, 2), "seed_used": attempt_seed}
            continue
        text = resp.message.content
        last = {"raw": text, "seconds": round(time.time() - t0, 2), "seed_used": attempt_seed,
                "prompt_tokens": resp.prompt_eval_count, "output_tokens": resp.eval_count,
                "thinking_chars": len(resp.message.thinking or "")}
        try:
            out = OUTPUT_MODEL[prompt_version].model_validate_json(text)
        except ValueError as e:  # pydantic.ValidationError is a ValueError
            errors.append(" | ".join(str(e).splitlines()[:3]))
            continue
        criteria = {c: {**getattr(out, c).model_dump(),
                        "order_ok": getattr(out, c).field_order == expected_order}
                    for c in C.CRITERIA}
        return {"status": "ok", "attempts": attempt + 1, "errors": errors,
                "criteria": criteria, **last}
    return {"status": "missing", "attempts": 1 + C.MAX_RETRIES, "errors": errors,
            "criteria": None, **last}


if __name__ == "__main__":  # self-check of the validation: python -m src.scorer
    import json
    values = {"evidence": "a quote", "justification": "j", "score": "3.7", "confidence": "high"}
    text_b = json.dumps({c: {f: values[f] for f in C.CONDITIONS["B"]} for c in C.CRITERIA})
    g = ScoringOutput.model_validate_json(text_b).Grammar
    assert g.score == 3.5 and g.evidence == ["a quote"] and g.confidence is None
    assert g.field_order == C.CONDITIONS["B"] != C.CONDITIONS["A"]
    for bad in ["not json", json.dumps({"Cohesion": {"score": 3}}),
                text_b.replace('"3.7"', '"NaN"')]:
        try:
            ScoringOutput.model_validate_json(bad)
            raise AssertionError(f"invalid output was accepted: {bad[:40]}")
        except ValueError:
            pass
    v2 = {"evidence": [{"quote": "we has", "shows": "agreement error"}, {"quote": " ", "shows": "x"}],
          "justification": "j", "score": 2.2, "confidence": 0.7}
    g2 = ScoringOutputV2.model_validate_json(json.dumps({c: v2 for c in C.CRITERIA})).Grammar
    assert g2.score == 2.0 and len(g2.evidence) == 1 and g2.evidence[0].quote == "we has"
    try:
        ScoringOutputV2.model_validate_json(text_b)  # v1 shape is not valid v2 output
        raise AssertionError("v1 evidence accepted as v2")
    except ValueError:
        pass
    print("scorer self-check passed")
