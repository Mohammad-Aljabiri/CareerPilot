import json, re
from pathlib import Path

# 1. Load labels_extended.jsonl
with open("eval/labels_extended.jsonl", "r", encoding="utf-8") as f:
    all_lines = [json.loads(l) for l in f]

print(f"Total lines: {len(all_lines)}")
orig = all_lines[:3299]
added_task2639 = all_lines[3299 : 3299 + 280]
added_task2709 = all_lines[3299 + 280 : 3299 + 280 + 90]
added_task2755 = all_lines[3299 + 370 : 3299 + 370 + 750]
added_task2987 = all_lines[3299 + 1120 :]

print(f"Original: {len(orig)}")
print(f"Task-2639: {len(added_task2639)} (all gemini-3.5-flash-lite)")
print(f"Task-2709: {len(added_task2709)} (all gemini-3.5-flash-lite)")
print(f"Task-2755: {len(added_task2755)} (all gemini-3.5-flash-lite)")
print(f"Task-2987: {len(added_task2987)}")

# In task-2987, let's map each of the 126 batches to the successful model from the log
with open(r"C:/Users/user/.gemini/antigravity-cli/brain/f826356a-0f94-44fc-9bc5-4ae2973e872e/.system_generated/tasks/task-2987.log", "r", encoding="utf-8", errors="ignore") as f:
    log_text = f.read()

# Pattern for requests
requests = re.findall(r"POST https://generativelanguage.googleapis.com/v1beta/models/([^:]+):generateContent.*?HTTP/1\.1 (\d+)", log_text)
successful_models = [m[0] for m in requests if m[1] == "200"]
print(f"Successful models in log: {len(successful_models)}")

# In task-2987, how many candidates per batch?
# The loop in judge_extended_labels.py wrote batch_candidates one by one.
# Let's verify by re-simulating the batching of task-2987:
UNJUDGED_CACHE_PATH = Path("eval/cache/unjudged_candidates.json")
CANDIDATES_50_CACHE = Path("eval/cache/candidates_scored_50.json")

with UNJUDGED_CACHE_PATH.open("r", encoding="utf-8") as f:
    unjudged = json.load(f)

existing_at_start_2987 = set((str(l["query_id"]), str(l["chunk_id"])) for l in all_lines[:4419])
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
    q_text = c_list[0]["query"]
    for i in range(0, len(c_list), BATCH_SIZE):
        batches.append({
            "query_id": qid,
            "candidates": c_list[i : i + BATCH_SIZE],
            "min_rank": min(ranks.get((str(qid), str(c["chunk_id"])), 999) for c in c_list[i : i + BATCH_SIZE]),
        })

batches.sort(key=lambda b: b["min_rank"])
print(f"Total batches planned for task-2987: {len(batches)}")

# The first 126 batches were evaluated!
batch_cands_count = [len(b["candidates"]) for b in batches[:126]]
print(f"Total candidates in first 126 batches: {sum(batch_cands_count)}")
print(f"Matches added_task2987 ({len(added_task2987)})? {sum(batch_cands_count) == len(added_task2987)}")
