"""Write nb_text.json: the markdown of the ML cells (tag ml_v3) of /scratch/ralbe/ipole_abc_dataset_v3/viewer.ipynb, keyed as ml.py's
md() calls expect (the cell numbers of the v2 notebook the pages were first ported from; Part 4 and the reading are new keys).
Notebook-only wording (kernel, widgets, caches) is replaced by app wording.
    /scratch/ralbe/miniconda3/envs/astro/bin/python make_nb_text.py
Since 2026-12-11 nb_text.json is edited by hand (BHEx, plot colours, Part 5, less bold): re-running this overwrites those edits.
"""
import json, os
import nbformat

NB = '/scratch/ralbe/ipole_abc_dataset_v3/viewer.ipynb'
KEYS = ['5', '6', '8', '10', '11', '13', '15', '17', '19', '21', '23', '25', '27', '29', '31', '33', '35', '37', '39', '41', '43', '45',
        '47', '49', '51', '53', '55', '57', '59', '61', 'p4_1', 'p4_2', 'reading']
SUBS = [('a reading of the results closes the notebook. The notebook builds its own caches of pixel errors and centroid angles if missing.\n'
         'Sliders and check boxes need a live kernel; a static run (`NB_HEADLESS=1`) shows one default movie instead.',
         'a reading of the results closes the ML pages. Each part has its own page (sidebar).'),
        ('Untick settings / pick parameters in a live kernel.', 'Untick settings / pick parameters below.')]

cells = [c.source.strip() for c in nbformat.read(NB, 4).cells
         if c.cell_type == 'markdown' and 'ml_v3' in c.get('metadata', {}).get('tags', [])]
assert len(cells) == len(KEYS), (len(cells), len(KEYS))
text = dict(zip(KEYS, cells))
for k, s in text.items():
    for a, b in SUBS:
        s = s.replace(a, b)
    text[k] = s
for a, _ in SUBS:
    assert not any(a in s for s in text.values()), a
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nb_text.json'), 'w', encoding='utf-8') as f:
    json.dump(text, f, ensure_ascii=False, indent=0)
print('wrote', len(text), 'cells')
