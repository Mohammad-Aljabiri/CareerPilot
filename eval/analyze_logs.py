import glob, os, re
from collections import Counter

task_dir = r"C:/Users/user/.gemini/antigravity-cli/brain/f826356a-0f94-44fc-9bc5-4ae2973e872e/.system_generated/tasks"
tasks = ["task-2639.log", "task-2709.log", "task-2755.log", "task-2987.log"]

for t in tasks:
    p = os.path.join(task_dir, t)
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            reqs = []
            for line in f:
                m = re.search(r"POST https://generativelanguage.googleapis.com/v1beta/models/([^:]+):generateContent.*?HTTP/1\.1 (\d+)", line)
                if m:
                    reqs.append((m.group(1), m.group(2)))
            print(f"{t}: {len(reqs)} requests")
            print(" ", Counter(reqs))
