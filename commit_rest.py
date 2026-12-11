"""Commit every staged file that is not in the HF repo yet, or whose content differs from the online copy, in a few big commits
(upload-large-folder makes one commit per ~20 files and hits the 128 commits/hour limit).
Changed = different size, or (files < 50 MB) a different git blob sha1 / LFS sha256; bigger files are compared by size only.
    HF_HOME=~/.cache/huggingface .venv311/bin/python -u commit_rest.py [subfolder ...]   (default: the whole stage; e.g. ml)
"""
import hashlib, os, sys, time
from huggingface_hub import HfApi, CommitOperationAdd

REPO, STAGE, CHUNK = 'Rami1997/ipole_inoisy', '/scratch/ralbe/ipole_abc_web/hf_stage_v3', 100
SUB = sys.argv[1:] or ['']
api = HfApi()


def online_files():
    out = {}
    for sub in SUB:
        try:
            for f in api.list_repo_tree(REPO, path_in_repo=sub or None, recursive=True, repo_type='dataset'):
                if hasattr(f, 'size'):
                    out[f.path] = f
        except Exception as e:                       # folder not online yet
            print('list', sub or '/', type(e).__name__, flush=True)
    return out


def changed(path, f):
    local = os.path.realpath(f'{STAGE}/{path}'); size = os.path.getsize(local)
    if size != f.size: return True
    if size >= 50e6: return False
    data = open(local, 'rb').read()
    if f.lfs is not None: return hashlib.sha256(data).hexdigest() != f.lfs.sha256
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest() != f.blob_id


online = online_files()
local = sorted(p for sub in SUB for p in (os.path.relpath(os.path.join(r, f), STAGE) for r, _, fs in os.walk(os.path.join(STAGE, sub))
                                         if '.cache' not in r for f in fs))
todo = [p for p in local if p not in online or changed(p, online[p])]
print(len(local), 'staged,', len(todo), 'to commit (', sum(p not in online for p in todo), 'new )', flush=True)
for a in range(0, len(todo), CHUNK):
    part = todo[a:a + CHUNK]
    ops = [CommitOperationAdd(p, os.path.realpath(f'{STAGE}/{p}')) for p in part]
    for attempt in range(6):
        try:
            api.create_commit(REPO, ops, commit_message=f'Add / update files ({a + len(part)}/{len(todo)})', repo_type='dataset')
            print('committed', a + len(part), '/', len(todo), flush=True); break
        except Exception as e:
            print('retry in 5 min:', type(e).__name__, str(e)[:800], flush=True); time.sleep(300)
    else:
        sys.exit('gave up')
online = online_files()
print('done; missing or different now:', sum(p not in online or changed(p, online[p]) for p in local))
