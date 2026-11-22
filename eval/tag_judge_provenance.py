import json, os, re
from pathlib import Path
from collections import Counter

# 1. Load labels_extended.jsonl
with open("eval/labels_extended.jsonl", "r", encoding="utf-8") as f:
    all_extended = [json.loads(l) for l in f]

assert len(all_extended) == 7449

# Original 3299
orig_count = 3299
task2639_count = 280
task2709_count = 90
task2755_count = 750
task2987_count = len(all_extended) - (orig_count + task2639_count + task2709_count + task2755_count)
assert task2987_count == 3030

# Load task-2987 log to get the 126 batch models in order
log_path = r"C:/Users/user/.gemini/antigravity-cli/brain/f826356a-0f94-44fc-9bc5-4ae2973e872e/.system_generated/tasks/task-2987.log"
with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
    log_text = f.read()

requests = re.findall(r"POST https://generativelanguage.googleapis.com/v1beta/models/([^:]+):generateContent.*?HTTP/1\.1 (\d+)", log_text)
successful_2987_models = [m[0] for m in requests if m[1] == "200"]
assert len(successful_2987_models) == 126

# Reconstruct the exact batches for task-2987
UNJUDGED_CACHE_PATH = Path("eval/cache/unjudged_candidates.json")
CANDIDATES_50_CACHE = Path("eval/cache/candidates_scored_50.json")

with UNJUDGED_CACHE_PATH.open("r", encoding="utf-8") as f:
    unjudged = json.load(f)

existing_at_start_2987 = set((str(l["query_id"]), str(l["chunk_id"])) for l in all_extended[:4419])
pending = [c for c in unjudged if (str(c["query_id"]), str(c["chunk_id"])) not in existing_at_start_2987]

ranks = {}
with CANDIDATES_50_CACHE.open("r", encoding="utf-8") as f:
    cdata = json.load(f)
    for q_entry in cdata.get("query_candidates", []):
        qid = str(q_entry["query_info"].get("query_id") or q_entry["query_info"].get("id"))
        cands = q_entry["candidates"]
        for r, c in enumerate(cands, start=1):
            cid = str(c.get("chunk_id") or c.get("id"))
            ranks[(qid, cid)] = min(ranks.get((qid, cid), 999), r)
        sorted_rerank = sorted(cands, key=lambda x: x.get("rerank_score_fp16", -999.0), reverse=True)
        for r, c in enumerate(sorted_rerank, start=1):
            cid = str(c.get("chunk_id") or c.get("id"))
            ranks[(qid, cid)] = min(ranks.get((qid, cid), 999), r)
        sorted_len192 = sorted(cands, key=lambda x: x.get("rerank_score_len192", -999.0), reverse=True)
        for r, c in enumerate(sorted_len192, start=1):
            cid = str(c.get("chunk_id") or c.get("id"))
            ranks[(qid, cid)] = min(ranks.get((qid, cid), 999), r)

def sort_key(c):
    qid = str(c["query_id"])
    cid = str(c["chunk_id"])
    r = ranks.get((qid, cid), 999)
    return (r, qid)

pending.sort(key=sort_key)
grouped = {}
for c in pending:
    grouped.setdefault(c["query_id"], []).append(c)

BATCH_SIZE = 25
batches = []
for qid, c_list in grouped.items():
    for i in range(0, len(c_list), BATCH_SIZE):
        batches.append({
            "query_id": qid,
            "candidates": c_list[i : i + BATCH_SIZE],
            "min_rank": min(ranks.get((str(qid), str(c["chunk_id"])), 999) for c in c_list[i : i + BATCH_SIZE]),
        })

batches.sort(key=lambda b: b["min_rank"])

# Check candidates in first 126 batches
task2987_records = all_extended[4419:]
cand_idx = 0
assigned_2987 = []

for b_idx in range(126):
    b_cands = batches[b_idx]["candidates"]
    model = successful_2987_models[b_idx]
    for _ in b_cands:
        if cand_idx < len(task2987_records):
            assigned_2987.append(model)
            cand_idx += 1

while cand_idx < len(task2987_records):
    assigned_2987.append(successful_2987_models[-1])
    cand_idx += 1

print(f"Task 2987 models: {Counter(assigned_2987)}")

# Assign judge_model to all records
for i in range(orig_count):
    all_extended[i]["judge_model"] = "gemini-3.1-flash-lite"

for i in range(orig_count, orig_count + task2639_count + task2709_count + task2755_count):
    all_extended[i]["judge_model"] = "gemini-3.5-flash-lite"

for i, model in enumerate(assigned_2987):
    all_extended[orig_count + 1120 + i]["judge_model"] = model

overall_counts = Counter(r["judge_model"] for r in all_extended)
print(f"Overall labels_extended.jsonl model counts: {overall_counts}")

# Write back to labels_extended.jsonl
with open("eval/labels_extended.jsonl", "w", encoding="utf-8") as f:
    for r in all_extended:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

# Copy to labels_with_model.jsonl
with open("eval/labels_with_model.jsonl", "w", encoding="utf-8") as f:
    for r in all_extended[:orig_count]:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print("Successfully updated labels_extended.jsonl and created labels_with_model.jsonl")
