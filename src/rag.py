"""RAG retrieval layer: character n-gram TF-IDF baseline + hybrid title boost.

Only retrieval is evaluated (Top-1 / Recall@3 / MRR@3); no generative answer
quality is claimed. Below-threshold queries are refused with empty sources.
"""
import json
import math
import re
from collections import Counter

import pandas as pd

from .common import DOCUMENTS, EVALUATION, RESULTS

REFUSAL_THRESHOLD = 0.08


def load_documents():
    docs = []
    for path in sorted(DOCUMENTS.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = text.splitlines()[0].lstrip("# ").strip()
        docs.append({"doc_id": path.name.split("_")[0], "title": title,
                     "path": f"data/documents/{path.name}", "text": text})
    return docs


def _ngrams(text, lo=2, hi=4):
    text = re.sub(r"\s+", "", text)
    return [text[i:i + n] for n in range(lo, hi + 1)
            for i in range(len(text) - n + 1)]


class TfidfIndex:
    def __init__(self, docs):
        self.docs = docs
        self.doc_tf = [Counter(_ngrams(d["text"])) for d in docs]
        df = Counter()
        for tf in self.doc_tf:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {g: math.log((n + 1) / (c + 1)) + 1 for g, c in df.items()}
        self.doc_vec = [self._vec(tf) for tf in self.doc_tf]

    def _vec(self, tf):
        vec = {g: (1 + math.log(c)) * self.idf.get(g, 0.0) for g, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {g: v / norm for g, v in vec.items()}

    def search(self, query, top_k=3, hybrid=False):
        qvec = self._vec(Counter(_ngrams(query)))
        scored = []
        for doc, dvec in zip(self.docs, self.doc_vec):
            score = sum(w * dvec.get(g, 0.0) for g, w in qvec.items())
            if hybrid:
                # Title/keyword boost: exact 2-gram overlap with the title.
                title_grams = set(_ngrams(doc["title"], 2, 2))
                query_grams = set(_ngrams(query, 2, 2))
                score += 0.15 * len(title_grams & query_grams) / max(len(title_grams), 1)
            scored.append((score, doc))
        scored.sort(key=lambda x: -x[0])
        return [{"doc_id": d["doc_id"], "title": d["title"], "path": d["path"],
                 "score": round(s, 4), "text": d["text"]}
                for s, d in scored[:top_k]]


_INDEX = None


def get_index():
    global _INDEX
    if _INDEX is None:
        _INDEX = TfidfIndex(load_documents())
    return _INDEX


def rag_answer(query, hybrid=True):
    hits = get_index().search(query, top_k=3, hybrid=hybrid)
    if not hits or hits[0]["score"] < REFUSAL_THRESHOLD:
        return {"answer": "知识库中没有找到足够证据，无法回答该问题。",
                "sources": [], "evidence": {"hits": hits, "refused": True}}
    top = hits[0]
    body = top["text"].split("\n\n", 1)[-1].strip()
    return {"answer": body, "sources": [top["path"]],
            "evidence": {"hits": [{k: h[k] for k in ("doc_id", "title", "score")}
                                  for h in hits], "refused": False}}


def evaluate(hybrid):
    index = get_index()
    queries = pd.read_csv(EVALUATION / "rag_queries.csv")
    rows = []
    for _, q in queries.iterrows():
        hits = index.search(q.question, top_k=3, hybrid=hybrid)
        ids = [h["doc_id"] for h in hits]
        rank = ids.index(q.relevant_doc_id) + 1 if q.relevant_doc_id in ids else None
        rows.append({"query_id": q.query_id, "question": q.question,
                     "relevant_doc_id": q.relevant_doc_id,
                     "top3": ",".join(ids), "rank": rank,
                     "hit_at_1": int(rank == 1), "hit_at_3": int(rank is not None),
                     "rr": 1.0 / rank if rank else 0.0})
    df = pd.DataFrame(rows)
    metrics = {"documents": len(index.docs), "queries": len(df),
               "top1_accuracy": round(df.hit_at_1.mean(), 4),
               "recall_at_3": round(df.hit_at_3.mean(), 4),
               "mrr_at_3": round(df.rr.mean(), 4),
               "boundary": "12篇自写教学文档、16条定向问题；仅评价本地检索"}
    return df, metrics


def run_rag_eval():
    base_df, base = evaluate(hybrid=False)
    hyb_df, hyb = evaluate(hybrid=True)
    hyb_df.to_csv(RESULTS / "rag_predictions.csv", index=False)
    summary = {"baseline_tfidf": base, "hybrid_title_boost": hyb,
               "misretrieved_hybrid": hyb_df[hyb_df.hit_at_1 == 0].to_dict("records")}
    (RESULTS / "rag_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_rag_eval(), ensure_ascii=False, indent=2))
