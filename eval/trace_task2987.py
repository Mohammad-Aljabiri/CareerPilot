import re

with open(r"C:/Users/user/.gemini/antigravity-cli/brain/f826356a-0f94-44fc-9bc5-4ae2973e872e/.system_generated/tasks/task-2987.log", "r", encoding="utf-8", errors="ignore") as f:
    lines = f.readlines()

print("task-2987 total lines:", len(lines))

# Find all 200 responses and any retry/model switches
events = []
for line in lines:
    m = re.search(r"POST https://generativelanguage.googleapis.com/v1beta/models/([^:]+):generateContent.*?HTTP/1\.1 (\d+)", line)
    if m:
        events.append((m.group(1), int(m.group(2))))

print("Total HTTP events:", len(events))
# Let's see the sequence of successful requests
batch_success_models = []
curr_attempt = 1
for model, status in events:
    if status == 200:
        batch_success_models.append(model)

print(f"Total successful batches in task-2987: {len(batch_success_models)}")
from collections import Counter
print(Counter(batch_success_models))
