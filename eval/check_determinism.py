import json
import math
import sys

def extract_metric_floats(obj, path=''):
    metrics = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ('timestamp', 'p50_latency_ms', 'p95_latency_ms', 'stage_latency', 'lats', 'elapsed_s', 'encoding_ms', 'search_ms', 'rerank_ms', 'total_ms'):
                continue
            new_path = f'{path}.{k}' if path else k
            metrics.update(extract_metric_floats(v, new_path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            new_path = f'{path}[{idx}]'
            metrics.update(extract_metric_floats(item, new_path))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        metrics[path] = float(obj)
    return metrics

def compare_results(file1, file2):
    with open(file1, encoding='utf-8') as f:
        r1 = json.load(f)
    with open(file2, encoding='utf-8') as f:
        r2 = json.load(f)

    m1 = extract_metric_floats(r1)
    m2 = extract_metric_floats(r2)

    print(f"Extracted {len(m1)} metrics from {file1} and {len(m2)} from {file2}.")
    discrepancies = []
    for k in sorted(m1.keys()):
        if k not in m2:
            discrepancies.append(f'Missing in Run 2: {k}')
        else:
            v1, v2 = m1[k], m2[k]
            if not math.isclose(v1, v2, abs_tol=1e-5):
                discrepancies.append(f'Mismatch at {k}: {v1} vs {v2}')

    if discrepancies:
        print(f"FAILED: Found {len(discrepancies)} discrepancies:")
        for d in discrepancies[:10]:
            print("  *", d)
        sys.exit(1)
    else:
        print(f"SUCCESS: All {len(m1)} metrics are programmatically IDENTICAL across runs!")

if __name__ == '__main__':
    f1 = sys.argv[1] if len(sys.argv) > 1 else 'eval/cache/results_run1.json'
    f2 = sys.argv[2] if len(sys.argv) > 2 else 'eval/results.json'
    compare_results(f1, f2)
