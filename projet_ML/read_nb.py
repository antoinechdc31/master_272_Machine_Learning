import json
path = 'c:/Users/Dell/Desktop/Dauphine/projet_ML/Machine-Learning-Project/ML_Project_Stage 3 - Nathan_FLEURY, Alix_LANOTTE--MORO, Antoine_CHANDECLERC et Julien_GILLES.ipynb'
with open(path, 'r', encoding='utf-8') as f:
    nb = json.load(f)
cells = nb['cells']
print(f'Total cells: {len(cells)}')
for i, cell in enumerate(cells):
    ct = cell['cell_type']
    src = ''.join(cell['source'])
    preview = src[:300].replace('\n', ' ')
    print(f'[{i}] {ct}: {preview}')
    print('---')
