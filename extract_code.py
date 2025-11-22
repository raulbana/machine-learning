import json

with open('GLM_Linear_Model.ipynb', 'r') as f:
    nb = json.load(f)

for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        print("--- CELL ---")
        print(''.join(cell['source']))
