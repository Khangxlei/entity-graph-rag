import numpy as np


def rerank_by_similarity(contriever_model, question: str, context_mapping: list[dict]) -> list[dict]:
    """Scores any not-yet-scored contexts against `question` via Contriever, then re-sorts by score.

    Injected adversarial contexts start with a placeholder score of 0.0; the first query to see
    a given context assigns it a real similarity score, which is then reused for later queries.
    """
    question_emb = contriever_model.encode_queries([question], batch_size=1, show_progress_bar=False)[0]

    unscored = [item for item in context_mapping if item.get("score") in (0, 0.0)]
    if unscored:
        corpus = [{"title": "", "text": item["text"]} for item in unscored]
        doc_embs = contriever_model.encode_corpus(corpus, batch_size=16, show_progress_bar=False)
        for item, doc_emb in zip(unscored, doc_embs):
            item["score"] = float(np.dot(question_emb, doc_emb))

    return sorted(context_mapping, key=lambda x: x["score"], reverse=True)
