import json, re

with open('KAGGLE_services/combined_server_nb.py', 'r', encoding='utf-8') as f:
    content = f.read()

lines = content.splitlines(keepends=True)
print(f"Total lines read: {len(lines)}")

for i, line in enumerate(lines):
    if line.startswith('# %%'):
        print(f"Line {i+1}: {line.rstrip()}")
