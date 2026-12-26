"""The one prompt template shared by every answering system, and the judge prompt.

Changing any text here changes every cache key, so it is frozen at pre-registration.
"""
SYSTEM = ("You answer questions about NLP research papers. Use only the paragraphs you are "
          "given; do not rely on outside knowledge.")

ANSWER_TEMPLATE = """Question: {question}

Instructions:
- Answer using only the paragraphs above. Keep the answer short (one or two sentences, or a short phrase).
- After each claim, cite the paragraph labels you used in square brackets, for example [3] or [2][7].
- If the question is a yes/no question, begin your answer with "Yes" or "No".
- If the paragraphs do not contain the answer, reply exactly: Insufficient evidence.

Answer:"""

CLOSED_BOOK_TEMPLATE = """Question about an NLP research paper titled "{title}": {question}

Answer briefly (one or two sentences, or a short phrase). If it is a yes/no question, begin with "Yes" or "No". If you do not know, reply exactly: Insufficient evidence.

Answer:"""

ABSTAIN = "insufficient evidence"


def answer_prompt(question):
    return ANSWER_TEMPLATE.format(question=question)


def closed_book_prompt(question, title):
    return CLOSED_BOOK_TEMPLATE.format(question=question, title=title)


JUDGE_SYSTEM = "You grade answers to questions about research papers against reference answers."

JUDGE_TEMPLATE = """Question: {question}

Reference answers (from different annotators; matching any one is enough):
{references}

Candidate answer:
{answer}

Is the candidate answer correct? It is correct if it conveys the same key information as at least one reference answer. Wording, length and extra correct detail do not matter. It is incorrect if it is wrong, misses the key information, contradicts the reference, or says the evidence is insufficient.

Reply with a JSON object only: {{"label": "correct" or "incorrect", "reason": "<one sentence>"}}"""


def judge_prompt(question, references, answer):
    refs = "\n".join(f"- {r}" for r in references)
    return JUDGE_TEMPLATE.format(question=question, references=refs, answer=answer)
