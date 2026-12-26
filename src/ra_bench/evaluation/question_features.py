"""Question properties used as covariates and strata (answer type and evidence count come
from ra_bench.data). Lexical overlap = share of the question's content words that appear in its
gold paragraphs; H3 compares retrievers on the top tercile of this."""
import re

STOP = set("""a an the of in on for to and or is are was were be been by with from at as that this these those
what which who whom whose how why when where do does did can could would should will shall may might
their they them it its we our you your he she his her not no than then there here into about over such
used use using any all some each other more most also only very""".split())


def content_words(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 1}


def lexical_overlap(question, gold_texts):
    q = content_words(question)
    if not q:
        return 0.0
    g = set().union(*(content_words(t) for t in gold_texts)) if gold_texts else set()
    return len(q & g) / len(q)
