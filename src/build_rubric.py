"""Encode the official ELLIPSE analytic rubric (ELL_Rubrics.docx) as rubric/rubric.json.

Text is copied from the docx; only line-break artifacts are cleaned (whitespace and
words split across lines such as "capitalizatio n"). Wording is otherwise unchanged.

Usage: python -m src.build_rubric
"""
import json
import re

import docx

from src import config as C

SPLIT_WORD_FIXES = {"capitalizatio n": "capitalization", "inappropri ately": "inappropriately"}


def clean(text):
    text = text.replace("\n", " ").replace(" / ", " ")
    text = re.sub(r"\s+", " ", text).strip()
    for broken, fixed in SPLIT_WORD_FIXES.items():
        text = text.replace(broken, fixed)
    return text


def main():
    doc = docx.Document(C.ELLIPSE_DIR / C.RUBRIC_DOCX)
    paras = [clean(p.text) for p in doc.paragraphs if p.text.strip()]

    definitions = {}
    for p in paras:
        m = re.match(r"^(Phrase|Grammar|Syntax|Cohesive device|Chunks|Idioms):\s*(.+)$", p)
        if m:
            definitions[m.group(1)] = m.group(2)
        if p.startswith("Lexical bundles:"):
            lb, coll = p.split("Collocations:")
            definitions["Lexical bundles"] = lb.replace("Lexical bundles:", "").strip()
            definitions["Collocations"] = coll.strip()
    sentence_types = {
        "Simple": "Independent clause",
        "Complex": "Independent and dependent clauses",
        "Compound": "Two of more independent clauses",
    }  # copied verbatim from the docx key terms (including its typo "Two of more")

    table = doc.tables[0]
    header = [clean(c.text) for c in table.rows[1].cells]
    criteria = []
    for name in C.CRITERIA:
        col = header.index(name)
        levels = {}
        for row in table.rows[2:]:
            level = clean(row.cells[0].text)
            levels[level] = clean(row.cells[col].text)
        criteria.append({"name": name, "levels": {k: levels[k] for k in ["5", "4", "3", "2", "1"]}})

    rubric = {
        "title": "English Proficiency Scoring Rubric for English Language Learners (analytic criteria)",
        "source": "ELL_Rubrics.docx, ELLIPSE corpus repository (github.com/scrosseye/ELLIPSE-Corpus); "
                  "Crossley et al. (2023)",
        "license": "CC BY 4.0 per the corpus repository README",
        "scale": {
            "min": C.SCORE_MIN, "max": C.SCORE_MAX, "step": C.SCORE_STEP,
            "note": "Levels 1-5 are defined below. A half point (e.g. 3.5) may be given when the "
                    "essay falls between two adjacent level descriptors.",
        },
        "key_terms": {**definitions, "Sentence types": sentence_types},
        "criteria": criteria,
    }
    C.RUBRIC_DIR.mkdir(exist_ok=True)
    out = C.RUBRIC_DIR / "rubric.json"
    out.write_text(json.dumps(rubric, indent=2, ensure_ascii=False))
    print(f"Wrote {out} with {len(criteria)} criteria and {len(rubric['key_terms'])} key terms")


if __name__ == "__main__":
    main()
