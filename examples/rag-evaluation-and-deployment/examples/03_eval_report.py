"""Join an independent golden CSV to recorded traces and export reviewable outcomes."""
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def read_csv(name):
    with (HERE / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def ids(joined):
    return set(joined.split("|")) if joined else set()


def assess(case, trace):
    if not trace:
        return "query_error", "未找到查询记录"
    if trace["query_status"] != "ok":
        return "query_error", trace["query_status"]

    expected = case["expected_behavior"]
    if not expected:
        return "unlabeled", "缺少业务标注"
    if trace["observed_behavior"] != expected:
        return "bad_case", "应答或拒答行为不符"
    if expected == "insufficient_evidence":
        return "pass", "按预期拒答"

    missing = ids(case["reference_context_ids"]) - ids(trace["context_ids"])
    if missing:
        return "bad_case", "缺少必需证据 " + "|".join(sorted(missing))
    try:
        judge_score = float(trace["judge_score"] or "NaN")
    except ValueError:
        return "eval_error", "裁判分数无法解析"
    if not 0 <= judge_score <= 1:
        return "eval_error", "裁判未给出有效分数"
    if judge_score < 0.7:  # 教学阈值，生产应使用人评校准。
        return "bad_case", "裁判低于复核阈值"
    return "pass", "证据齐全且通过示例阈值"


def main():
    traces = {row["case_id"]: row for row in read_csv("query-traces.csv")}
    results = []
    for case in read_csv("golden.csv"):
        trace = traces.get(case["case_id"], {})
        status, detail = assess(case, trace)
        results.append({
            "case_id": case["case_id"],
            "status": status,
            "context_ids": trace.get("context_ids", ""),
            "judge_score": trace.get("judge_score", ""),
            "detail": detail,
        })
    writer = csv.DictWriter(
        sys.stdout, fieldnames=["case_id", "status", "context_ids", "judge_score", "detail"],
    )
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    main()
