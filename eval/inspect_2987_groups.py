import json

with open("eval/labels_extended.jsonl", "r", encoding="utf-8") as f:
    all_lines = [json.loads(l) for l in f]

lines_2987 = all_lines[4419:]

# Let's inspect the query_id groupings of lines_2987
query_groups = []
curr_q = None
curr_count = 0
for l in lines_2987:
    qid = l["query_id"]
    if qid != curr_q:
        if curr_q is not None:
            query_groups.append((curr_q, curr_count))
        curr_q = qid
        curr_count = 1
    else:
        curr_count += 1
if curr_q is not None:
    query_groups.append((curr_q, curr_count))

print("Total query groups in 2987:", len(query_groups))
print("First 10 query groups:", query_groups[:10])
print("Last 10 query groups:", query_groups[-10:])
