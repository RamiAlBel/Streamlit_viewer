"""Stage the v3 ML results for the HF repo next to the v3 dataset (hf_stage_v3/dataset/ is staged already and left alone).

    hf_stage_v3/ml/   code/, data/{movies,frames}.csv, data_obs/<tag>/movies.csv, dpa/, nb_cache/,
                      results/<run>/ (no checkpoints), results_params/<run>/ (no checkpoints), run_status.csv,
                      test_arrays/<tag>/{A,B,C}.npy + test_g.npy + test_m.npy (test rows only, same order as test_pred.npy / test_B.npy),
                      web/B_summary.csv (Section 1.8 table, incl. the v3 disk variation),
                      v2/results/<run>/test_frames.csv, v2/nb_cache/pix_<run>.csv, v2/results_params/<run>/pred_test.csv (Part 4)

Re-running only refreshes what changed. Then upload with commit_rest.py (upload_v3_job.sh).
    /scratch/ralbe/miniconda3/envs/astro/bin/python stage_v3_ml.py
"""
import glob, os
import numpy as np, pandas as pd

ML, ML2, OUT = '/scratch/ralbe/ipole_abc_ml_v3', '/scratch/ralbe/ipole_abc_ml_v2', '/scratch/ralbe/ipole_abc_web/hf_stage_v3/ml'
TAGS = {'none': f'{ML}/data', **{t: f'{ML}/data_obs/{t}' for t in ('bhex_n0', 'ngeht_n0', 'eht_n0') if os.path.exists(f'{ML}/data_obs/{t}/movies.csv')}}


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.islink(dst) or os.path.exists(dst):
        os.remove(dst)
    os.symlink(os.path.realpath(src), dst)


def link_tree(src, dst, skip=('.pt',)):
    for f in glob.glob(f'{src}/**/*', recursive=True):
        if os.path.isfile(f) and not f.endswith(skip) and '__pycache__' not in f:
            link(f, f'{dst}/{os.path.relpath(f, src)}')


# small files
link_tree(f'{ML}/code', f'{OUT}/code')
for f in ['movies.csv', 'frames.csv']:
    link(f'{ML}/data/{f}', f'{OUT}/data/{f}')
for tag in [t for t in TAGS if t != 'none']:
    link(f'{TAGS[tag]}/movies.csv', f'{OUT}/data_obs/{tag}/movies.csv')
for d in ['dpa', 'nb_cache', 'results', 'results_params', 'detect']:
    link_tree(f'{ML}/{d}', f'{OUT}/{d}')

# run status (all v3 runs finished on 2026-11-03; kept so ml.py can tell 'not online' from 'not run')
rows = []
for d, f in [('results', 'test_frames.csv'), ('results_params', 'pred_test.csv')]:
    for r in sorted(os.listdir(f'{ML}/{d}')):
        if os.path.isdir(f'{ML}/{d}/{r}'):
            rows.append((r, d, 'finished' if os.path.exists(f'{ML}/{d}/{r}/{f}') else 'stopped' if os.path.exists(f'{ML}/{d}/{r}/last.pt') else 'not run'))
pd.DataFrame(rows, columns=['run', 'dir', 'status']).to_csv(f'{OUT}/run_status.csv', index=False)
print(pd.Series([s for *_, s in rows]).value_counts().to_dict())

# test-only slices of A, B, C per data version
mov = pd.read_csv(f'{ML}/data/movies.csv')
te = mov[mov.split == 'test']
test_g = np.concatenate([o + np.arange(n) for o, n in zip(te.off, te['T'])])
test_m = te.index.to_numpy()
for tag, src in TAGS.items():
    out = f'{OUT}/test_arrays/{tag}'
    os.makedirs(out, exist_ok=True)
    np.save(f'{out}/test_g.npy', test_g)
    np.save(f'{out}/test_m.npy', test_m)
    for name, idx in [('A', test_g), ('C', test_g), ('B', test_m)]:
        dst = f'{out}/{name}.npy'
        if os.path.exists(dst) and os.path.getmtime(dst) > os.path.getmtime(f'{src}/{name}.npy'):
            continue
        np.save(dst + '.tmp.npy', np.load(f'{src}/{name}.npy', mmap_mode='r')[idx])
        os.replace(dst + '.tmp.npy', dst)
        print(tag, name, np.load(dst, mmap_mode='r').shape, flush=True)

# Section 1.8 table: B-hat of the method-4 / 5 runs against the window-mean disk (median over test movies) + disk variation
DV = pd.read_csv(f'{ML}/nb_cache/disk_var_test.csv').set_index('id').dvar
rows = {}
for r in sorted(os.listdir(f'{ML}/results')):
    p = r.split('_'); tag = '_'.join(p[2:]) or 'none'
    if p[0] not in ('opt4', 'opt5') or not os.path.exists(f'{ML}/results/{r}/test_B.npy'):
        continue
    bh = np.load(f'{ML}/results/{r}/test_B.npy').astype(np.float32); b = np.load(f'{OUT}/test_arrays/{tag}/B.npy', mmap_mode='r')[:, 0].astype(np.float32)
    s = pd.read_csv(f'{TAGS[tag]}/movies.csv').scale.to_numpy()[test_m]; e = bh - b
    rows[r] = {'tag': tag, 'relL2 of B̂ (median)': np.median(np.linalg.norm(e, axis=(1, 2)) / np.linalg.norm(b, axis=(1, 2))),
               '|B̂−B| [µJy/px] (median)': np.median(np.abs(e).mean((1, 2)) * s * 1e6),
               'Σ(B̂−B) [mJy] (median)': np.median(e.sum((1, 2)) * s * 1e3), 'mean B [µJy/px]': np.median(b.mean((1, 2)) * s * 1e6),
               'disk variation [µJy/px] (median)': np.median(DV[te.id.astype(int)].to_numpy() * 1e6) if tag == 'none' else np.nan}
os.makedirs(f'{OUT}/web', exist_ok=True)
pd.DataFrame(rows).T.rename_axis('run').to_csv(f'{OUT}/web/B_summary.csv')
print('B_summary:', len(rows), 'runs')

# Part 4: the v2 per-frame / per-movie test results of the runs that exist on both datasets
for r in sorted(os.listdir(f'{ML}/results')):
    if os.path.exists(f'{ML2}/results/{r}/test_frames.csv'):
        link(f'{ML2}/results/{r}/test_frames.csv', f'{OUT}/v2/results/{r}/test_frames.csv')
        if os.path.exists(f'{ML2}/nb_cache/pix_{r}.csv'):
            link(f'{ML2}/nb_cache/pix_{r}.csv', f'{OUT}/v2/nb_cache/pix_{r}.csv')
for r in sorted(os.listdir(f'{ML}/results_params')):
    if os.path.exists(f'{ML2}/results_params/{r}/pred_test.csv'):
        link(f'{ML2}/results_params/{r}/pred_test.csv', f'{OUT}/v2/results_params/{r}/pred_test.csv')
print('staged', sum(len(fs) for _, _, fs in os.walk(OUT)), 'files under', OUT)
