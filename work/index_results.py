import csv
import json
from pathlib import Path

root = Path.cwd()
files = [
    *sorted((root / 'outputs').glob('*.json')),
    *sorted((root / 'work').glob('*.json')),
    *sorted((root / 'work/analysis').glob('*.json')),
    *sorted((root / 'work/plan_analysis').glob('*.json')),
    *sorted((root / 'output/png').glob('*.json')),
]
rows = []
for path in files:
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        runs = data.get('runs')
        if not isinstance(runs, list):
            continue
        global_params = {k: v for k, v in data.items() if k not in {'runs', 'files'}}
    elif isinstance(data, list) and data and isinstance(data[0], dict):
        runs = data
        global_params = {}
    else:
        continue
    for index, run in enumerate(runs):
        if not isinstance(run, dict):
            continue
        row = {'source_file': str(path.relative_to(root)), 'run_index': index}
        row['global_parameters'] = json.dumps(global_params, ensure_ascii=False, sort_keys=True)
        for key, value in run.items():
            if isinstance(value, (str, int, float, bool)) or value is None:
                row[key] = value
            elif key == 'metric' and isinstance(value, dict):
                for metric, number in value.items():
                    row[metric] = number
        rows.append(row)
fields = ['source_file', 'run_index', 'global_parameters'] + sorted(set().union(*(r.keys() for r in rows)) - {'source_file', 'run_index', 'global_parameters'})
with (root / 'results/run_index.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
print(len(files), 'result files scanned;', len(rows), 'run rows indexed')
