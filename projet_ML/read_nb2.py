import json, sys

path = r'c:/Users/Dell/Desktop/Dauphine/projet_ML/Machine-Learning-Project/ML_Project_Stage 3 - Nathan_FLEURY, Alix_LANOTTE--MORO, Antoine_CHANDECLERC et Julien_GILLES.ipynb'
out_path = r'c:/Users/Dell/Desktop/Dauphine/projet_ML/nb_structure.txt'

with open(path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

cells = nb['cells']

with open(out_path, 'w', encoding='utf-8') as out:
    out.write(f'Total cells: {len(cells)}\n\n')
    for i, cell in enumerate(cells):
        ct = cell['cell_type']
        src = ''.join(cell['source'])
        preview = src[:300].replace('\n', ' ')
        out.write(f'[{i}] {ct}: {preview}\n---\n')
