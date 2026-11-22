import json, re

with open(r"C:/Users/user/.gemini/antigravity-cli/brain/f826356a-0f94-44fc-9bc5-4ae2973e872e/.system_generated/tasks/task-2987.log", "r", encoding="utf-8", errors="ignore") as f:
    log_lines = f.readlines()

# Each batch execution in judge_extended_labels.py calls call_judge_api
# Let's track: for each batch, what model ultimately returned 200 OK.
batch_models = []
current_batch_reqs = []

for line in log_lines:
    m = re.search(r"POST https://generativelanguage.googleapis.com/v1beta/models/([^:]+):generateContent.*?HTTP/1\.1 (\d+)", line)
    if m:
        model, code = m.group(1), int(m.group(2))
        current_batch_reqs.append((model, code))
        if code == 200:
            batch_models.append(model)
            current_batch_reqs = []

print("Total batches in task-2987 log with 200 OK:", len(batch_models))
from collections import Counter
print("Batch models distribution:", Counter(batch_models))
