import sys


def validate(report):
    indexes = {}
    for collection, id_field in [
        ("sources", "source_id"),
        ("facts", "fact_id"),
        ("evidence_chains", "evidence_chain_id"),
    ]:
        items = report[collection]
        index = {item[id_field]: item for item in items}
        if not items or len(index) != len(items) or any(not key for key in index):
            raise ValueError(f"集合为空或编号无效 {collection}")
        indexes[collection] = index
    if not report["key_findings"]:
        raise ValueError("关键发现不能为空")
    groups = [
        (report["facts"], "source_ids", indexes["sources"]),
        (report["evidence_chains"], "fact_ids", indexes["facts"]),
        (report["evidence_chains"], "source_ids", indexes["sources"]),
        (report["key_findings"], "evidence_chain_ids", indexes["evidence_chains"]),
    ]
    for items, field, known in groups:
        for item in items:
            refs = set(item[field])
            if not refs or not refs.issubset(known):
                raise ValueError(f"引用无效 {field} = {sorted(refs)}")
    for chain in report["evidence_chains"]:
        for fact_id in chain["fact_ids"]:
            fact_sources = set(indexes["facts"][fact_id]["source_ids"])
            if not fact_sources.issubset(chain["source_ids"]):
                raise ValueError("证据链遗漏了事实来源")


report = {
    "sources": [{"source_id": "src-1", "url": "https://sqlite.org/wal.html"}],
    "facts": [{"fact_id": "fact-1", "source_ids": ["src-1"]}],
    "evidence_chains": [{
        "evidence_chain_id": "ev-1",
        "fact_ids": ["fact-1"],
        "source_ids": ["src-1"],
    }],
    "key_findings": [{"evidence_chain_ids": ["ev-1"]}],
}
if "--broken" in sys.argv:
    report["evidence_chains"][0]["fact_ids"] = ["missing-fact"]
validate(report)
print("引用完整")
