"""Answer correctness.

Rules first (no LLM): unanswerable questions are correct iff the system abstained;
yes/no questions are correct iff the first word matches the majority reference.
Everything else goes to an LLM judge, which must not be the generator's model family.
"""
import json
import re
from collections import Counter

from ra_bench import llm
from ra_bench import prompts


def references(q):
    return [a["text"] for a in q["answers"] if a["type"] != "unanswerable"] or ["Unanswerable"]


def rule_label(q, answer, abstained):
    if q["unanswerable"]:
        return "correct" if abstained else "incorrect", "rule:unanswerable"
    if abstained:
        return "incorrect", "rule:false_abstention"
    if q["answer_type"] == "yes_no":
        votes = Counter(a["text"] for a in q["answers"] if a["type"] == "yes_no")
        gold = votes.most_common(1)[0][0].lower()
        first = re.sub(r"[^a-z]", "", (answer.strip().split() or [""])[0].lower())
        return ("correct" if first == gold else "incorrect"), "rule:yes_no"
    return None, None


def parse_judge(text):
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if obj.get("label") in ("correct", "incorrect"):
                return obj["label"], obj.get("reason", "")
        except json.JSONDecodeError:
            pass
    low = text.lower()
    if '"incorrect"' in low or low.strip().startswith("incorrect"):
        return "incorrect", "unparsed:" + text[:100]
    if '"correct"' in low or low.strip().startswith("correct"):
        return "correct", "unparsed:" + text[:100]
    return "unparsed", text[:200]


def judge(q, answer, abstained, judge_model, dry_run=False):
    label, how = rule_label(q, answer, abstained)
    if label:
        return {"label": label, "how": how, "judge_cost": 0.0}
    clean = re.sub(r"\[\d+\]", "", answer).strip()
    out = llm.generate(prompts.judge_prompt(q["question"], references(q), clean), judge_model,
                       system=prompts.JUDGE_SYSTEM, max_tokens=1000, effort="low",
                       dry_run=dry_run)
    if out.get("dry_run"):
        return {"label": "dry_run", "how": "dry_run", "judge_cost": out["cost"]}
    label, reason = parse_judge(out["text"])
    return {"label": label, "how": f"llm:{judge_model}", "reason": reason,
            "judge_cost": out["cost"]}
