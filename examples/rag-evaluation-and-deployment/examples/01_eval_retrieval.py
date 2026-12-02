"""Use an annotated query to compare dense-only retrieval and rank fusion."""
from collections import defaultdict
import json


def rrf(rankings, k=60):
    scores = defaultdict(float)
    for ranking in rankings:
        # A document contributes at most once per route.
        for position, doc_id in enumerate(dict.fromkeys(ranking), start=1):
            scores[doc_id] += 1 / (k + position)
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))


def evidence_metrics(top_ids, gold_ids):
    """ID-based metrics. Missing labels are inapplicable, never a score of 0."""
    if not gold_ids:
        return None
    visible = set(top_ids)
    hits = len(visible & gold_ids)
    return {
        "precision": hits / len(visible) if visible else 0.0,
        "recall": hits / len(gold_ids),
    }


def main():
    case = {
        "case_id": "return-42",
        "question": "PX-42 的退货期限和凭证是什么？",
        "reference": "签收后 14 天内提交申请，需要订单号。",
        "gold_ids": {"return-v2", "proof-v2"},
    }
    # These ranks model recorded candidates after filtering version and access.
    # Both configurations use the same query, document snapshot and final top-k.
    dense = ["shipping-v2", "return-v2", "proof-v2"]
    sparse = ["return-v2", "proof-v2"]
    fused = rrf([dense, sparse])
    baseline = evidence_metrics(dense[:2], case["gold_ids"])
    candidate = evidence_metrics(fused[:2], case["gold_ids"])

    assert baseline == {"precision": 0.5, "recall": 0.5}
    assert candidate == {"precision": 1.0, "recall": 1.0}
    assert evidence_metrics([], case["gold_ids"]) == {"precision": 0.0, "recall": 0.0}
    assert evidence_metrics(dense, set()) is None
    assert rrf([["a", "a", "b"], ["b"]]) == ["b", "a"]

    print(json.dumps({
        "case_id": case["case_id"],
        "question": case["question"],
        "reference": case["reference"],
        "gold_ids": sorted(case["gold_ids"]),
        "baseline": {"context_ids": dense[:2], **baseline},
        "candidate": {"context_ids": fused[:2], **candidate},
        "trace": {"dense": dense, "sparse": sparse, "fused": fused},
    }, ensure_ascii=False, indent=2))
    print("通过断言：RRF 取回两个标注片段，空结果与未标注样例分开处理。")


if __name__ == "__main__":
    main()
