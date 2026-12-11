"""ML results pages of the app: port of the v3 ML cells of ipole_abc_dataset_v3/viewer.ipynb (written by
ipole_abc_ml_v3/code/add_viewer_results.py: Parts 0-4 and the reading) on the files of the HF repo (store.py), staged by stage_v3_ml.py.
The text is nb_text.json (make_nb_text.py); the v2 version of these pages is in git history (main branch).

Imported on the first visit of an ML page; the module-level code below is the notebook's setup cell (loads the test results of every
finished run). Figures are drawn by the fig_* functions (the notebook's plotting code) and cached as PNGs.
"""
import io, json, os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde
import streamlit as st
import dpa_lib as dpa
from store import exists, fetch, read_csv, npy_rows, npy_rows_multi

# ---- one look for every figure: quiet axes and grid, colour only where it means something.
#      INK = the truth (always the dark line), SPOT = the hot spot, GREY = disk only / reference.
INK, MUTED, GREY, SPOT = '#191919', '#666666', '#9c9c9c', '#f47230'
plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
    'axes.edgecolor': '#bdbdbd', 'axes.linewidth': .8, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': False, 'grid.color': '#c8c8c8', 'grid.linewidth': .6, 'grid.alpha': .5,
    'axes.labelcolor': '#444444', 'axes.labelsize': 9, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'xtick.major.size': 3, 'ytick.major.size': 3,
    'axes.titlesize': 10, 'axes.titleweight': 'normal', 'axes.titlelocation': 'left', 'axes.titlecolor': INK,
    'figure.titlesize': 11, 'figure.titleweight': 'normal', 'legend.frameon': False, 'legend.fontsize': 8,
    'lines.linewidth': 1.6, 'lines.markersize': 4, 'errorbar.capsize': 0, 'font.family': 'DejaVu Sans',
    'axes.prop_cycle': matplotlib.cycler(color=['#257de0', '#00b894', '#6a4ce2', '#f2a600', GREY])})

MD = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nb_text.json'), encoding='utf-8'))
FOV = 32.0
EXT = [-FOV / 2, FOV / 2, -FOV / 2, FOV / 2]


def md(i, *subs):
    s = MD[str(i)]
    for a, b in subs:
        s = s.replace(a, b)
    st.markdown(s)


def _png(fig, dpi=100):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    return buf.getvalue()


@st.cache_data(max_entries=400, ttl=6 * 3600, show_spinner=False)
def _fig_png(name, args):
    return _png(globals()[name](*args))


def plot(fn, *args):
    """draw fig_<name>(*args) (cached by its arguments)"""
    with st.spinner('plotting'):
        st.image(_fig_png(fn.__name__, args))


def table(sty):
    st.dataframe(sty)


# ======================================================================================= cell 7: setup
TAGS = ['none', 'bhex_n0', 'ngeht_n0', 'eht_n0']            # data versions: unblurred, BHEx / ngEHT / EHT beam (no noise), sharpest first
TAG_LAB = {'none': 'unblurred', 'bhex_n0': 'BHEx (6 µas = 1.16 M)', 'ngeht_n0': 'ngEHT (8/3 M)', 'eht_n0': 'EHT (4 M)'}
ddir = lambda tag: 'ml/data' if tag == 'none' else f'ml/data_obs/{tag}'
TAGS = [t for t in TAGS if exists(f'{ddir(t)}/movies.csv')]          # BHEx only once its data are online
MOV = {tag: read_csv(f'{ddir(tag)}/movies.csv') for tag in TAGS}     # same movies, split and frames; only 'scale' differs
mov = MOV['none']; fra = read_csv('ml/data/frames.csv')
mov['cos_inc'] = np.cos(np.radians(mov.inc))
row_of_id = {int(i): m for m, i in enumerate(mov.id)}
te = mov[mov.split == 'test']
test_g = np.concatenate([o + np.arange(n) for o, n in zip(te.off, te['T'])])
row_of = {int(g): i for i, g in enumerate(test_g)}            # global frame index -> row of test_pred.npy and test_arrays/<tag>/{A,C}.npy
test_m = te.index.to_numpy()                                  # movie rows of the test movies (row order of test_B.npy and B.npy)

OPTS = (1, 2, 4, 5)                                           # method 3 (3D U-Net) was not run on v3
METHOD = {1: '1 single frame', 2: '2 frame + neighbours', 4: '4 disk subtraction', 5: '5 disk subtr. + neighbours'}
MCOL = {1: '#257de0', 2: '#00b894', 4: '#6a4ce2', 5: '#f2a600'}        # categorical, checked for colour-blind separation
BAR_LAB = {1: 'single\nframe', 2: 'frame +\nneigh.', 4: 'disk\nsubtract', 5: 'disk sub.\n+ neigh.'}
TCOL = {'none': '#0e3d7e', 'bhex_n0': '#2370cd', 'ngeht_n0': '#519ced', 'eht_n0': '#84b9f3'}   # one blue, lighter = blurrier
run1 = lambda o, s, tag='none': f'opt{o}_{s}' + ('' if tag == 'none' else f'_{tag}')
def parse1(r):                                                # 'opt2_I_eht_n0' -> (2, 'I', 'eht_n0')
    p = r.split('_'); return int(p[0][3]), p[1], '_'.join(p[2:]) or 'none'
ls_of = lambda r: '-' if r.split('_')[1] == 'I' else '--'     # solid = input I, dashed = input IQU
T1 = [run1(o, s, tag) for tag in TAGS for o in OPTS for s in ('I', 'IQU')]

# ---- run status: test results online = finished; otherwise the state on the cluster when the data were staged (run_status.csv)
RUN_STATUS = read_csv('ml/run_status.csv').set_index('run').status.to_dict()
def status(run):
    d, f = ('ml/results', 'test_frames.csv') if run.startswith('opt') else ('ml/results_params', 'pred_test.csv')
    if exists(f'{d}/{run}/{f}'): return 'finished'
    s = RUN_STATUS.get(run, 'not run')
    return 'not online yet' if s == 'finished' else s
STATUS_COLOR = {'finished': '#c7e9c0', 'running': '#fdd0a2', 'queued': '#fff3b0', 'stopped': '#e0e0e0', 'not run': '#ffffff',
                'not online yet': '#fdd0a2'}
def status_grid(runs, row_of_, col_of_, rows, cols):
    g = pd.DataFrame('', index=rows, columns=cols)
    for r in runs: g.loc[row_of_(r), col_of_(r)] = status(r)
    return g.style.map(lambda s: f'background-color: {STATUS_COLOR.get(s, "#ffffff")}; color: black')

# ---- task-1 test results, one row per test frame (+ pixel errors in physical units, from nb_cache/)
def load_t1(r):
    t = read_csv(f'ml/results/{r}/test_frames.csv')
    t['flux_err'] = np.abs(np.log(t.flux_pred.clip(1e-12) / t.flux_true.clip(1e-12)))
    t['pos'] = t.k - mov.spot_first.to_numpy()[t.movie]                  # frame number inside the window
    px = read_csv(f'ml/nb_cache/pix_{r}.csv'); assert (px.g.to_numpy() == t.g.to_numpy()).all()
    t['mae'], t['zero'], t['dF'] = px.mae.to_numpy() * 1e6, px.zero.to_numpy() * 1e6, px.dF.to_numpy() * 1e3   # µJy/px, µJy/px, mJy
    return t
done1 = [r for r in T1 if status(r) == 'finished' and exists(f'ml/nb_cache/pix_{r}.csv')]
with ThreadPoolExecutor(8) as _ex:
    T = dict(zip(done1, _ex.map(load_t1, done1)))


# ======================================================================================= cell 12: scores
def scores1(t):
    n1 = t[~t.has_n0]
    return {'relL2 median': t.relL2.median(), 'relL2 p90': t.relL2.quantile(.9), 'relL2 with n=0': t[t.has_n0].relL2.median(),
            'relL2 only n≥1': n1.relL2.median(), 'flux err median': t.flux_err.median(), 'flux err only n≥1': n1.flux_err.median(),
            'frames relL2<0.05': (t.relL2 < 0.05).mean(), 'MAE [µJy/px]': t.mae.mean(), 'MAE / empty': t.mae.sum() / t.zero.sum(),
            '|ΔF| median [mJy]': t.dF.abs().median()}
FMT1 = {'frames relL2<0.05': '{:.0%}', 'MAE / empty': '{:.1%}', 'MAE [µJy/px]': '{:.3f}', '|ΔF| median [mJy]': '{:.2f}'}
def style_scores(tab, sc):
    bad = [c for c in sc if c != 'frames relL2<0.05']
    return tab.style.format({c: FMT1.get(c, '{:.3f}') for c in sc}, na_rep='') \
              .background_gradient(cmap='RdYlGn_r', subset=bad).background_gradient(cmap='RdYlGn', subset=['frames relL2<0.05'])
R0 = [r for r in T if parse1(r)[2] == 'none']                         # finished unblurred runs
tab1 = pd.DataFrame({r: {'method': METHOD[parse1(r)[0]], 'input': parse1(r)[1], **scores1(T[r])} for r in R0}).T
SC1 = list(tab1.columns[2:]); tab1[SC1] = tab1[SC1].astype(float)
t0 = T[R0[0]]


# ======================================================================================= cell 14: bars
def fig_bars():
    scores = ['relL2 median', 'relL2 p90', 'relL2 with n=0', 'relL2 only n≥1', 'flux err median', 'MAE [µJy/px]']
    fig, ax = plt.subplots(1, len(scores), figsize=(3.9 * len(scores), 3.7), squeeze=False); ax = ax[0]
    for a_, sc in zip(ax, scores):
        for o in OPTS:
            for j, s in enumerate(('I', 'IQU')):
                r = run1(o, s)
                if r in tab1.index:
                    a_.bar(OPTS.index(o) + (j - .5) * .38, tab1.loc[r, sc], .36, color=MCOL[o], hatch='//' if s == 'IQU' else None,
                           edgecolor='white', lw=.8)
        a_.set_xticks(range(len(OPTS))); a_.set_xticklabels([BAR_LAB[o] for o in OPTS], fontsize=8)
        a_.set_title(sc, fontsize=10)
    ax[0].legend([plt.Rectangle((0, 0), 1, 1, fc=GREY, ec='white', lw=.8, hatch=h) for h in (None, '//')], ['input I', 'input IQU'], fontsize=8)
    plt.tight_layout(); return fig


# ======================================================================================= cell 16: bootstrap in µJy/px
def boot_means(runs, col='mae', B=2000, seed=0):
    # bootstrap of the frame-averaged `col` over test movies: (B, len(runs)) array, plus the point estimates
    S = pd.DataFrame({r: T[r].groupby('movie')[col].sum() for r in runs}); N = T[runs[0]].groupby('movie').size()
    Wb = np.random.default_rng(seed).multinomial(len(N), np.full(len(N), 1 / len(N)), size=B).astype(float)
    return (Wb @ S.to_numpy()) / (Wb @ N.to_numpy())[:, None], S.sum().to_numpy() / N.sum()

@st.cache_data(show_spinner=False)
def delta_table(pairs):
    rows = {}
    for lab, ra, rb in pairs:                                 # rb - ra
        bt, pt = boot_means([ra, rb]); d = bt[:, 1] - bt[:, 0]; lo, hi = np.quantile(d, [.025, .975])
        rows[lab] = {'MAE ref [µJy/px]': pt[0], 'MAE [µJy/px]': pt[1], 'Δ [µJy/px]': pt[1] - pt[0], 'Δ 95% lo': lo, 'Δ 95% hi': hi,
                     'Δ [%]': 100 * (pt[1] / pt[0] - 1), 'Δ summed per frame [mJy]': (pt[1] - pt[0]) * 128 ** 2 * 1e-3,
                     'significant': '*' if lo > 0 or hi < 0 else ''}
    return pd.DataFrame(rows).T

def fig_delta_matrix(runs, title):
    runs = list(runs)
    bt, pt = boot_means(runs); n = len(runs); M = np.full((n, n), np.nan); sig = np.zeros((n, n), bool)
    for i in range(n):
        for j in range(n):
            if i != j:
                d = bt[:, i] - bt[:, j]; M[i, j] = pt[i] - pt[j]; lo, hi = np.quantile(d, [.025, .975]); sig[i, j] = lo > 0 or hi < 0
    v = np.nanmax(np.abs(M)) if n > 1 else 1
    fig, a_ = plt.subplots(figsize=(1.15 * n + 2.5, 0.9 * n + 1.2))
    im = a_.imshow(M, cmap='RdYlGn_r', norm=mcolors.TwoSlopeNorm(0, -v, v))
    for i in range(n):
        for j in range(n):
            if i != j: a_.text(j, i, f'{M[i, j]:+.3f}' + ('*' if sig[i, j] else ''), ha='center', va='center', fontsize=8)
    a_.set_xticks(range(n)); a_.set_xticklabels(runs, rotation=45, ha='right'); a_.set_yticks(range(n)); a_.set_yticklabels(runs)
    a_.set_title(title, fontsize=10); plt.colorbar(im, label='µJy / px'); plt.tight_layout(); return fig


# ======================================================================================= cell 18: head-to-head
def fig_head_to_head(runs):
    n = len(runs); M = np.full((n, n), np.nan)
    for i, r1 in enumerate(runs):
        for j, r2 in enumerate(runs):
            if i != j: M[i, j] = (T[r1].relL2.to_numpy() < T[r2].relL2.to_numpy()).mean()
    fig, a_ = plt.subplots(figsize=(1.1 * n + 2, 0.9 * n + 1))
    im = a_.imshow(M, cmap='RdYlGn', vmin=0.2, vmax=0.8)
    for i in range(n):
        for j in range(n):
            if i != j: a_.text(j, i, f'{M[i, j]:.0%}', ha='center', va='center', fontsize=9)
    a_.set_xticks(range(n)); a_.set_xticklabels(runs, rotation=45, ha='right'); a_.set_yticks(range(n)); a_.set_yticklabels(runs)
    a_.set_title('share of test frames where row beats column (relL2)'); plt.colorbar(im); plt.tight_layout(); return fig


# ======================================================================================= cell 20: errors against parameters
# x-axis parameters: name -> (label, plotted as log10)
XPAR = {'logR': ('log R = log10 <F_C>/F_B0', False), 'share': ('spot share <F_C>/<F_A>', False), 'FA_mean': ('<F_A> [Jy]', False),
        'a': ('spin a', False), 'inc': ('inclination [deg]', False), 'r_spot': ('r_spot [M]', False), 'th_spot': ('θ_spot [deg]', False),
        'diam': ('spot diameter [M]', False), 'K': ('K (× Kepler)', False), 'f_n': ('f_n', True), 'f_T': ('f_T', True), 'f_B': ('f_B', True),
        'ne5': ('n_e,5 [cm⁻³]', True), 'th5': ('Θ_e,5', True), 'b5': ('B_5 [G]', True), 'ne_slope': ('p_n (density slope)', False),
        'P_min': ('period P [min]', True), 'cadence_min': ('cadence [min]', True), 'T': ('frames in the window T', False),
        'inside_isco': ('spot inside the ISCO (0/1)', False),
        # new in v3: smooth disk flux, field geometry, disk noise field (GRF), hot pixels
        'FB0': ('smooth disk F_B0 [Jy]', False), 'w_t': ('w_t (toroidal field weight)', False), 'f_v': ('f_v (vertical share of the rest)', False),
        'sigma': ('σ (GRF log-density amplitude)', False), 'lam': ('λ (GRF corr. length / r)', True), 'tau': ('τ (GRF corr. time × Ω_K/2π)', True),
        'r12': ('r12 (GRF minor / major axis)', True), 'pitch': ('GRF pitch angle [deg]', False), 'w_pat': ('w_pat (GRF pattern speed / Ω_K)', True),
        'peak_hot': ('peak_hot (movie peak / its 3×3 median)', True)}
xlab = lambda p: ('log10 ' if XPAR[p][1] else '') + XPAR[p][0]
def xval(p, movie_rows):
    v = mov[p].to_numpy()[np.asarray(movie_rows)].astype(float)
    return np.log10(v) if XPAR[p][1] else v
def binned(x, y, nb=8):
    # median of y in bins of x with equal counts (or per value, for discrete x); x position = median x of the bin
    x, y = np.asarray(x, float), np.asarray(y, float); ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]
    if len(x) == 0: return np.array([]), np.array([])
    if len(np.unique(x)) <= 12:
        g = pd.Series(y).groupby(x).median(); return g.index.to_numpy(), g.to_numpy()
    e = np.unique(np.quantile(x, np.linspace(0, 1, nb + 1))); b = np.clip(np.digitize(x, e[1:-1]), 0, len(e) - 2)
    g = pd.DataFrame({'b': b, 'x': x, 'y': y}).groupby('b'); return g.x.median().to_numpy(), g.y.median().to_numpy()

MET1 = {'relL2, all frames': ('relL2', None), 'relL2, frames with n=0': ('relL2', True), 'relL2, only-n≥1 frames': ('relL2', False),
        'flux error |ln F̂/F|': ('flux_err', None), 'error per pixel [µJy/px]': ('mae', None)}
def sel(t, has): return t if has is None else t[t.has_n0 == has]
def style1(r): o, s, tag = parse1(r); return dict(c=MCOL[o], ls=ls_of(r), marker='o', ms=3, label=r)

def fig_metric_vs(p, metrics, runs):
    fig, ax = plt.subplots(1, len(metrics), figsize=(4.8 * len(metrics), 3.9), squeeze=False); ax = ax[0]
    for a_, mt in zip(ax, metrics):
        col, has = MET1[mt]
        for r in runs:
            t = sel(T[r], has); a_.plot(*binned(xval(p, t.movie), t[col]), **style1(r))
        a_.set_yscale('log'); a_.set_xlabel(xlab(p)); a_.set_title(f'median {mt}', fontsize=10); a_.grid(alpha=.3, which='both')
    ax[0].legend(fontsize=7, ncol=2); plt.tight_layout(); return fig


# ======================================================================================= cell 22: every parameter
def fig_param_grid(runs, metric, params, title='', ncol=5):
    params = list(params); col, has = MET1[metric]; nr = -(-len(params) // ncol)
    fig, ax = plt.subplots(nr, ncol, figsize=(3.7 * ncol, 2.9 * nr + 0.6), squeeze=False)
    for a_, p in zip(ax.flat, params):
        for r in runs:
            t = sel(T[r], has); a_.plot(*binned(xval(p, t.movie), t[col]), **style1(r))
        a_.set_yscale('log'); a_.set_xlabel(xlab(p), fontsize=8); a_.tick_params(labelsize=7); a_.grid(alpha=.3, which='both')
    for a_ in ax.flat[len(params):]: a_.axis('off')
    for a_ in ax[:, 0]: a_.set_ylabel(f'median {metric}', fontsize=8)
    h, l = ax.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=min(len(l), 8), fontsize=8, frameon=False, title=title, title_fontsize=11)
    plt.tight_layout(rect=(0, 0, 1, 1 - 0.5 / (2.9 * nr + 0.6))); return fig


# ======================================================================================= cell 24: along the movie
def fig_along():
    fig, a_ = plt.subplots(figsize=(10, 4.2)); a2 = a_.twinx()
    share_n1 = t0.groupby('pos').has_n0.apply(lambda x: (~x).mean())
    a2.bar(share_n1.index, share_n1.values, color='0.85', zorder=0); a2.set_ylabel('share of frames with only n≥1 light'); a2.set_ylim(0, 1.05)
    a_.set_zorder(1); a_.patch.set_visible(False)
    for r in R0:
        g = T[r].groupby('pos').relL2.median(); a_.plot(g.index, g.values, **style1(r))
    a_.set_yscale('log'); a_.set_xlabel('frame position in the window'); a_.set_ylabel('median relL2'); a_.legend(fontsize=8, ncol=2)
    return fig


# ======================================================================================= cell 26: IQU against I
def iqu_pairs(tag):
    return [o for o in OPTS if run1(o, 'I', tag) in T and run1(o, 'IQU', tag) in T]

def fig_iqu_vs_i(tag='none'):
    pairs = iqu_pairs(tag)
    fig, ax = plt.subplots(1, len(pairs), figsize=(4.6 * len(pairs), 4.4), squeeze=False); ax = ax[0]
    for a_, o in zip(ax, pairs):
        x, y = T[run1(o, 'I', tag)].relL2.to_numpy(), T[run1(o, 'IQU', tag)].relL2.to_numpy()
        a_.hist2d(np.log10(x), np.log10(y), 60, range=[[-3, 0.5], [-3, 0.5]], cmap='magma_r', cmin=1)
        a_.plot([-3, .5], [-3, .5], c=INK, ls=':', lw=.9)
        a_.set_title(f'{METHOD[o]}\nIQU better on {(y < x).mean():.0%} of frames, median ratio {np.median(y / x):.2f}', fontsize=10)
        a_.set_xlabel('log10 relL2, input I'); a_.set_ylabel('log10 relL2, input IQU')
    fig.suptitle(TAG_LAB[tag], fontsize=11); plt.tight_layout(); return fig


# ======================================================================================= cell 28: the test movies
def soft(x, vmax, stretch='asinh'):
    if stretch == 'linear': return np.clip(x / vmax, 0, 1)
    return np.arcsinh(np.clip(x, 0, None) / (0.01 * vmax)) / np.arcsinh(100)    # 1 % of vmax -> ~0.18 of the colour range

MOVIE_IDS = [int(r.id) for r in te.sort_values('share').itertuples()]
MOVIE_LAB = {int(r.id): f'{int(r.id)}   share {r.share:.2f}, log R {r.logR:+.2f}, inc {r.inc:.0f}°, a {r.a:+.2f}' for r in te.itertuples()}
MID0 = int(te.id[(te.share - te.share.median()).abs().idxmin()])          # default: the test movie with the median spot share

def frames_of(movie_id):
    """movie row, number of window frames, global index of its first frame, row of that frame in the test arrays"""
    m = row_of_id[movie_id]; Tm, off = int(mov['T'][m]), int(mov.off[m])
    return m, Tm, off, row_of[off]

def picked(tag, c):
    # finished runs among the ticked methods / inputs, and the ticked ones that are missing (with their status)
    want = [run1(o, s, tag) for o in OPTS if c.get(f'opt{o}') for s in ('I', 'IQU') if c.get(s)]
    miss = [r for r in want if r not in T]
    if miss: st.caption('not available: ' + ', '.join(f'{r} ({status(r)})' for r in miss))
    return tuple(r for r in want if r in T)

def fig_movie(movie_id, tag, runs, n_frames=7, stretch='asinh'):
    m, Tm, off, i0 = frames_of(movie_id)
    js = np.unique(np.linspace(0, Tm - 1, n_frames).round().astype(int))
    A_, C_, *P = npy_rows_multi((f'ml/test_arrays/{tag}/A.npy', f'ml/test_arrays/{tag}/C.npy')
                                + tuple(f'ml/results/{r}/test_pred.npy' for r in runs), i0, i0 + Tm)
    vC = float(np.max(C_))
    nr = 2 + len(runs); fig, ax = plt.subplots(nr, len(js), figsize=(1.9 * len(js), 1.95 * nr), squeeze=False)
    for c, j in enumerate(js):
        g = off + j; ct = C_[j].astype(float); f = fra.iloc[g]
        ax[0, c].imshow(soft(A_[j, 0].astype(float), float(A_[j, 0].max()), stretch).T, origin='lower', cmap='afmhot', vmin=0, vmax=1)
        ax[0, c].set_title(f'frame {int(f.k)}, {f.t_min:.0f} min  ' + ('n=0' if f.has_n0 else 'n≥1'), fontsize=7)
        ax[1, c].imshow(soft(ct, vC, stretch).T, origin='lower', cmap='afmhot', vmin=0, vmax=1)
        for k, r in enumerate(runs):
            p = P[k][j].astype(float)
            ax[2 + k, c].imshow(soft(p, vC, stretch).T, origin='lower', cmap='afmhot', vmin=0, vmax=1)
            ax[2 + k, c].text(2, 124, f'relL2 {np.linalg.norm(p - ct) / np.linalg.norm(ct):.3f}', color='w', fontsize=7, va='top')
    for k, lab in enumerate(['A (input)', 'true C'] + [f'pred. {r}' for r in runs]): ax[k, 0].set_ylabel(lab, fontsize=8)
    for a_ in ax.flat: a_.set_xticks([]); a_.set_yticks([])
    fig.suptitle(f'{TAG_LAB[tag]} · test movie {movie_id}: share {mov.share[m]:.2f}, log R {mov.logR[m]:.2f}, <F_A> {mov.FA_mean[m]:.2f} Jy, '
                 f'inc {mov.inc[m]:.0f}°, a {mov.a[m]:.2f}, θ_spot {mov.th_spot[m]:.0f}°, r_spot {mov.r_spot[m]:.1f} M, {Tm} frames, '
                 f'cadence {mov.cadence_min[m]:.1f} min', fontsize=9)
    plt.tight_layout(); return fig

def controls(key, tag='none'):
    """the notebook's shared controls of Sections 1.6-1.9 (key 'p1') and 3.5-3.6 (key 'p3')"""
    c = {'movie': st.select_slider('test movie (ordered by spot share)', options=MOVIE_IDS, value=MID0, format_func=MOVIE_LAB.get,
                                   key=f'{key}_movie')}
    a, b, d = st.columns(3)
    c['tag'] = a.selectbox('data', TAGS, index=TAGS.index(tag), format_func=TAG_LAB.get, key=f'{key}_tag')
    c['n_frames'] = b.slider('frames', 3, 19, 7, key=f'{key}_nf')
    c['stretch'] = d.selectbox('scale', ['asinh', 'linear'], key=f'{key}_stretch')
    cols = st.columns([1.2, 1.4, 1.3, 1.6, 0.9, 1])
    for k, o in enumerate(OPTS):
        c[f'opt{o}'] = cols[k].checkbox(METHOD[o], True, key=f'{key}_opt{o}')
    c['I'] = cols[4].checkbox('input I', True, key=f'{key}_I')
    c['IQU'] = cols[5].checkbox('input IQU', False, key=f'{key}_IQU')
    return c


# ======================================================================================= cell 30: light curves
def fig_lc(movie, tag, runs):
    m = row_of_id[movie]; f = fra[fra.movie == m]; s = MOV[tag].scale[m]
    nz = lambda y: y.where(y > 0)
    fig, ax = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    ax[0].plot(f.t_min, nz(f.FC), c=INK, lw=2.5, label='truth (n=0 + n≥1)'); ax[0].plot(f.t_min, nz(f.FC_n0), c=INK, ls=':', label='truth, n=0')
    ax[0].plot(f.t_min, nz(f.FC_n1), c=INK, ls='-.', label='truth, n≥1')
    for r in runs:
        tm = T[r][T[r].movie == m]; st_ = style1(r)
        ax[0].plot(tm.t_min, nz(tm.flux_pred * s), **st_); ax[1].plot(tm.t_min, tm.dF, **st_)
    ax[0].set_yscale('log'); ax[0].set_ylabel('spot flux [Jy]'); ax[0].legend(fontsize=7, ncol=2); ax[0].grid(alpha=.3, which='both')
    ax[1].axhline(0, c=INK, lw=.8); ax[1].set_ylabel('ΔF = F̂ − F [mJy]'); ax[1].set_xlabel('time [min]'); ax[1].grid(alpha=.3)
    ax[0].set_title(f'{TAG_LAB[tag]} · test movie {movie}: share {mov.share[m]:.2f}, log R {mov.logR[m]:.2f}', fontsize=10)
    plt.tight_layout(); return fig


# ======================================================================================= cell 32: the recovered disk
def runs_B(tag, runs=None):
    return tuple(r for r in (runs if runs is not None else T) if parse1(r)[0] in (4, 5) and parse1(r)[2] == tag
                 and exists(f'ml/results/{r}/test_B.npy'))

DV = read_csv('ml/nb_cache/disk_var_test.csv').set_index('id').dvar   # v3: mean |B_t − window mean| per pixel [Jy/px], unblurred


def fig_disk(movie, tag, rr):
    m = row_of_id[movie]; s = MOV[tag].scale[m]; k = int(np.searchsorted(test_m, m))
    b = npy_rows(f'ml/test_arrays/{tag}/B.npy', k, k + 1)[0, 0].astype(float); vb = b.max()
    BH = npy_rows_multi(tuple(f'ml/results/{r}/test_B.npy' for r in rr), k, k + 1)
    fig, ax = plt.subplots(len(rr), 3, figsize=(9.6, 3.2 * len(rr)), squeeze=False)
    for i, r in enumerate(rr):
        bh = BH[i][0].astype(float); res = bh - b
        ax[i, 0].imshow(soft(b, vb).T, origin='lower', cmap='afmhot', vmin=0, vmax=1, extent=EXT); ax[i, 0].set_title('true disk B', fontsize=9)
        ax[i, 1].imshow(soft(bh, vb).T, origin='lower', cmap='afmhot', vmin=0, vmax=1, extent=EXT)
        ax[i, 1].set_title(f'{r}: B̂, relL2 {np.linalg.norm(res) / np.linalg.norm(b):.3f}', fontsize=9)
        ax[i, 2].imshow((np.sign(res) * np.arcsinh(np.abs(res) / (0.01 * vb)) / np.arcsinh(100)).T, origin='lower', cmap='RdBu_r', vmin=-1, vmax=1, extent=EXT)
        ax[i, 2].set_title(f'B̂ − B: {np.abs(res).mean() * s * 1e6:.2f} µJy/px, Σ = {res.sum() * s * 1e3:+.1f} mJy', fontsize=9)
        ax[i, 0].set_ylabel(r, fontsize=8)
    for a_ in ax.flat: a_.set_xticks([]); a_.set_yticks([])
    fig.suptitle(f'{TAG_LAB[tag]} · test movie {movie}: window-mean F_B = {b.sum() * s:.2f} Jy, share {mov.share[m]:.2f}, '
                 f'disk variation (unblurred) {DV[movie] * 1e6:.2f} µJy/px', fontsize=10)
    plt.tight_layout(); return fig


# ======================================================================================= cells 34-40: position angles
@lru_cache(None)
def pa_data():
    PA = read_csv('ml/dpa/pa_test.csv')
    need = [r for r in done1 if parse1(r)[2] == 'none']
    RUNS_PA = [r for r in need if r in set(PA.src)]
    BEST = min(RUNS_PA, key=lambda r: tab1.loc[r, 'relL2 median'])
    return PA, RUNS_PA, BEST

def cn0(i):
    """exact direct (n=0) image of the window frames, movie-normalised like C (from the dataset's Cn0)"""
    r = mov.iloc[row_of_id[i]]
    with np.load(fetch(f'dataset/samples/{i}.npz')) as z:
        return z['Cn0'][int(r.spot_first):int(r.spot_last) + 1].astype(float) / r.scale

def draw_seg(a_, img, m0, m1, vmax, cx, cy, half=12):
    a_.imshow(soft(img, vmax).T, origin='lower', cmap='afmhot', vmin=0, vmax=1, extent=EXT)
    a_.plot(cx, cy, c='c', lw=0.4, alpha=0.6)
    for msk, col, mk in ((m0, 'cyan', 'x'), (m1, 'lime', '+')):
        if msk.sum() > 0:
            a_.contour(dpa.XC, dpa.XC, (msk > 0).T.astype(float), [0.5], colors=col, linewidths=0.8)
            F, x, y, pa = dpa.centroid_pa(msk)
            a_.plot([0, x], [0, y], c=col, lw=0.6); a_.plot(x, y, mk, c=col, ms=9, mew=2)
    a_.set_xlim(-half, half); a_.set_ylim(-half, half); a_.set_xticks([]); a_.set_yticks([])
SEG_LEGEND = ([Line2D([], [], c='cyan', marker='x', mew=2), Line2D([], [], c='lime', marker='+', mew=2), Line2D([], [], c='c', lw=0.6)],
              ['n = 0 part / centroid', 'n ≥ 1 part / centroid', 'critical curve'])

def fig_seg(movie_id, run, n_frames=7):
    m, Tm, off, i0 = frames_of(movie_id); r = mov.iloc[m]
    C_, P_ = (x.astype(float) for x in npy_rows_multi(('ml/test_arrays/none/C.npy', f'ml/results/{run}/test_pred.npy'), i0, i0 + Tm))
    n0 = cn0(movie_id)
    cx, cy = dpa.curve_xy(r.a, r.inc); dmap = dpa.dist_map(cx, cy)
    js = np.unique(np.linspace(0, Tm - 1, n_frames).round().astype(int)); vC = C_.max()
    rows_ = [('exact split', C_), ('true C, segmented', C_), (f'{run}, segmented', P_)]
    fig, ax = plt.subplots(3, len(js), figsize=(2.1 * len(js), 6.6), squeeze=False)
    for i, (lab, imgs) in enumerate(rows_):
        for c, j in enumerate(js):
            m0, m1 = dpa.exact_split(n0[j], imgs[j]) if i == 0 else dpa.segment(imgs[j], dmap)[:2]
            draw_seg(ax[i, c], imgs[j], m0, m1, vC, cx, cy)
            if i == 0: ax[i, c].set_title(f'frame {j}  (t = {j * r.cadence_min:.0f} min)', fontsize=8)
        ax[i, 0].set_ylabel(lab, fontsize=8)
    fig.legend(*SEG_LEGEND, loc='lower center', ncol=3, fontsize=8, frameon=False)
    fig.suptitle(f'test movie {movie_id}: share {r.share:.2f}, log R {r.logR:.2f}, inc {r.inc:.0f}°, a {r.a:.2f}, r_spot {r.r_spot:.1f} M  '
                 f'(central 24 M × 24 M, soft-log scale)', fontsize=10)
    plt.tight_layout(rect=(0, 0.04, 1, 1)); return fig

def pa_series(d, src, comp):
    s = d[(d.src == src) & (d.comp == comp)].set_index('k'); return s.PA, s.R

def fig_dpa(movie_id, runs):
    # exact truth black; segmented true C grey dashed; segmented predictions in colour; every curve unwrapped onto the truth
    PA = pa_data()[0]; d = PA[PA.id == movie_id]
    m = row_of_id[movie_id]; cad = mov.cadence_min[m]; srcs = ['exact', 'GT'] + list(runs)
    fig, ax = plt.subplots(1, 3, figsize=(17, 3.8))
    for a_, what in zip(ax, ('PA₀  (n = 0 centroid)', 'PA₁  (n ≥ 1 centroid)', 'DPA = PA₁ − PA₀')):
        ref = None
        for s in srcs:
            p0, _ = pa_series(d, s, 'n0'); p1, R1 = pa_series(d, s, 'n1')
            y = (p0 if what.startswith('PA₀') else p1 if what.startswith('PA₁') else dpa.wrap(p1 - p0)).reindex(range(int(d.k.max()) + 1))
            if ref is None:
                v = y.to_numpy(float).copy(); ok = np.isfinite(v); v[ok] = np.degrees(np.unwrap(np.radians(v[ok]))); y = ref = pd.Series(v, y.index)
            else:
                y = pd.Series(np.where(ref.notna(), ref + dpa.wrap(y - ref), y), y.index)
            st_ = dict(c=INK, lw=2.5, ls='-') if s == 'exact' else dict(c='0.55', lw=1.5, ls='--') if s == 'GT' else dict(c=MCOL[parse1(s)[0]], lw=1.2, ls=ls_of(s))
            st_['zorder'] = 3 if s in ('exact', 'GT') else 2
            a_.plot(y.index * cad, y, marker='o', ms=4, label={'exact': 'exact (dataset)', 'GT': 'true C, segmented'}.get(s, s), **st_)
            if not what.startswith('PA₀'):
                bad = (R1 < 2).reindex(y.index).fillna(False).astype(bool)
                a_.plot(y.index[bad] * cad, y[bad], 'o', mfc='w', mec=st_['c'], ms=7)
        a_.set_title(what); a_.set_xlabel('time since the spot appears [min]'); a_.set_ylabel('angle [deg]'); a_.grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    fig.suptitle(f'test movie {movie_id}: share {mov.share[m]:.2f}, log R {mov.logR[m]:.2f}, inc {mov.inc[m]:.0f}°, a {mov.a[m]:.2f}', fontsize=10)
    plt.tight_layout(); return fig

@lru_cache(None)
def pa_frames_all():
    PA, RUNS_PA, _ = pa_data()
    WP = PA.pivot_table(index=['id', 'k', 'comp'], columns='src', values=['PA', 'R', 'F'], aggfunc='first')
    WP.columns = [f'{v}_{s}' for v, s in WP.columns]; WP = WP.reset_index()
    P0, P1 = WP[WP.comp == 'n0'].set_index(['id', 'k']), WP[WP.comp == 'n1'].set_index(['id', 'k'])

    def pa_frames(src, ref='exact'):
        # per test frame: PA errors of the two parts, true and predicted DPA, DPA error (NaN where undefined)
        out = pd.DataFrame(index=P0.index)
        ok0 = (P0[f'F_{ref}'] > 0) & (P0[f'F_{src}'] > 0); ok1 = (P1[f'F_{ref}'] > 0) & (P1[f'F_{src}'] > 0) & (P1[f'R_{ref}'] >= 2)
        out['e0'] = np.abs(dpa.wrap(P0[f'PA_{src}'] - P0[f'PA_{ref}'])).where(ok0)
        out['e1'] = np.abs(dpa.wrap(P1[f'PA_{src}'] - P1[f'PA_{ref}'])).where(ok1)
        out['dpa_true'] = dpa.wrap(P1[f'PA_{ref}'] - P0[f'PA_{ref}']).where(P1[f'R_{ref}'] >= 2)
        out['dpa_pred'] = dpa.wrap(P1[f'PA_{src}'] - P0[f'PA_{src}'])
        out['eD'] = np.abs(dpa.wrap(out.dpa_pred - out.dpa_true))
        for c, P_ in (('0', P0), ('1', P1)):
            out[f'has{c}_t'], out[f'has{c}_p'] = P_[f'F_{ref}'] > 0, P_[f'F_{src}'] > 0
        out = out.reset_index(); out['movie'] = out.id.map(row_of_id); return out
    return {'true C, segmented (floor)': pa_frames('GT')} | {r: pa_frames(r) for r in RUNS_PA}

def pa_summary(f):
    r = {}
    for c, e in (('n0', 'e0'), ('n1', 'e1')):
        ht, hp = f[f'has{c[1]}_t'], f[f'has{c[1]}_p']
        r[f'{c} |ΔPA| med'] = f[e].median(); r[f'{c} |ΔPA| p90'] = f[e].quantile(.9)
        r[f'{c} missed %'] = 100 * (ht & ~hp).sum() / max(ht.sum(), 1); r[f'{c} invented %'] = 100 * (~ht & hp).sum() / max((~ht).sum(), 1)
    r['DPA |Δ| med'] = f.eD.median(); r['DPA |Δ| p90'] = f.eD.quantile(.9); r['DPA frames'] = int(f.eD.notna().sum())
    return r

def fig_dpa_hist():
    PF = pa_frames_all()
    nc = 4; fig, ax = plt.subplots(-(-len(PF) // nc), nc, figsize=(4.1 * nc, 4 * -(-len(PF) // nc)), squeeze=False)
    for a_ in ax.flat[len(PF):]: a_.axis('off')
    for a_, (k, f) in zip(ax.flat, PF.items()):
        ok = f.dpa_true.notna() & f.dpa_pred.notna()
        a_.hist2d(f.dpa_true[ok], f.dpa_pred[ok], 72, range=[[-180, 180], [-180, 180]], cmap='magma_r', cmin=1, norm=mcolors.LogNorm())
        a_.plot([-180, 180], [-180, 180], c=INK, ls=':', lw=.8)
        a_.set_title(f'{k}\nmedian |ΔDPA| {f.eD.median():.2f}°, within 10°: {(f.eD[ok] < 10).mean():.0%}', fontsize=9)
        a_.set_xlabel('exact DPA [deg]'); a_.set_ylabel('recovered DPA [deg]')
    plt.tight_layout(); return fig

def fig_pa_params():
    PPAR = ['logR', 'share', 'inc', 'a', 'r_spot', 'th_spot', 'diam', 'K']
    fig, ax = plt.subplots(3, len(PPAR), figsize=(3.2 * len(PPAR), 8.4), squeeze=False)
    for k, f in pa_frames_all().items():
        st_ = dict(c='0.55', ls='--', lw=1.5, label=k) if k.startswith('true') else style1(k)
        for i, e in enumerate(('e0', 'e1', 'eD')):
            for j, p in enumerate(PPAR): ax[i, j].plot(*binned(xval(p, f.movie), f[e]), **st_)
    for i, lab in enumerate(('|ΔPA₀| [deg]', '|ΔPA₁| [deg]', '|ΔDPA| [deg]')):
        ax[i, 0].set_ylabel(f'median {lab}')
        for j, p in enumerate(PPAR):
            ax[i, j].set_yscale('log'); ax[i, j].grid(alpha=.3, which='both'); ax[i, j].tick_params(labelsize=7)
            if i == 2: ax[i, j].set_xlabel(xlab(p), fontsize=8)
    ax[0, 0].legend(fontsize=7); plt.tight_layout(); return fig


# ======================================================================================= task 1: primary / secondary images and DPA, every version
# per test frame and source: n=0 / n≥1 flux [Jy], centroid PA, R (ml/dpa/seg/<src>.csv, ipole_abc_ml_v3/code/seg_stats.py)
SEG = 'ml/dpa/seg'
THR = {'1 %': 0.01, '3 %': 0.03, '10 %': 0.10}
SEG_TXT = r"""
### Primary and secondary images: angles and hallucinations, every network and data version

Every spot image C (true or predicted) is split into its **primary** (n = 0, direct) and **secondary** (n ≥ 1, lensed) part with the
segmentation of Section 1.9: connected blobs above 0.3 % of the frame's brightest pixel, the blob farthest from the critical curve is
the primary, all others are secondary. Each part's **position angle** PA is the angle of its flux centroid (counter-clockwise from up),
and **DPA = PA₁ − PA₀** (secondary minus primary, wrapped to ±180°).

* **Truth** is always the dataset's exact split of the unblurred C (the renderer knows which light is n = 0), whatever the data
  version: blur changes what the networks see, not where the light is. A part is **present** in the truth by the dataset rule:
  its flux is above 1 % of its own peak over the movie.
* A part is **present in a prediction** when its flux is above a threshold (choose below: 1, 3 or 10 %) of the true part's peak over
  the movie, both in Jy. A blurred network predicts the blurred C; its flux is converted to Jy with that version's scale.
* **Hallucinated primary (secondary)**: present in the prediction in a frame where the truth has none. The rate is the share of
  the truth-absent frames. **Missed**: the reverse, as a share of the truth-present frames.
* **\|ΔDPA\|** = \|predicted DPA − true DPA\| on frames where both parts are present in truth and prediction and the true secondary
  centroid lies ≥ 2 M from the centre (a nearly full ring has no meaningful angle). **DPA measured** = share of the frames with a true
  DPA on which the prediction also gives one.
* **Floor** ("true C, segmented"): the same segmentation applied to the true C of that data version. It shows what blur and the
  segmentation rule alone cost; a network cannot be expected to beat it by much.

**Reading the blurred rows.** Under the ngEHT and EHT beams the secondary often merges into the primary's blob, so the floor itself
loses most DPAs (EHT: the true C gives a DPA in only about a third of the frames). And once the real primary has faded, the blurred
secondary arc is the blob farthest from the critical curve and gets *labelled* primary: the floor then shows ~65 % "hallucinated
primaries". That is the segmentation of a blurred image, not the network inventing light. Compare each network with the floor of its
data version, or switch the reference below to **the segmented true C of the same data version**: then every rate and angle error is
the network's own (prediction against what the same rule finds in the true blurred C), and the floors drop out.
"""

def seg_srcs():
    return [f'GT_{t}' for t in TAGS] + [r for r in T1 if r in T]

@lru_cache(None)
def seg_raw():
    ex = read_csv(f'{SEG}/exact.csv')
    E = ex.pivot(index=['id', 'k'], columns='comp', values=['F', 'present', 'peak', 'PA', 'R']); E.columns = [f'{a}_{b}' for a, b in E.columns]
    def one(s):
        d = read_csv(f'{SEG}/{s}.csv').pivot(index=['id', 'k'], columns='comp', values=['F', 'PA', 'R'])
        d.columns = [f'{a}_{b}' for a, b in d.columns]; return d.reindex(E.index)
    ok = [s for s in seg_srcs() if exists(f'{SEG}/{s}.csv')]
    with ThreadPoolExecutor(8) as ex_:
        return E, dict(zip(ok, ex_.map(one, ok)))

@lru_cache(None)
def seg_frames(src, thr, ref='exact'):
    """per test frame: reference / prediction presence of both parts, PA errors and DPA error (NaN where undefined).
    ref 'exact' = the dataset's split of the unblurred C; 'gt' = the segmented true C of the same data version (network-only errors)"""
    E, S = seg_raw(); d = S[src]
    p0, p1 = d.F_n0 >= thr * E.peak_n0, d.F_n1 >= thr * E.peak_n1
    if ref == 'gt':
        G = S[f'GT_{seg_tag(src)}']; t0, t1 = G.F_n0 >= thr * E.peak_n0, G.F_n1 >= thr * E.peak_n1
        E = pd.DataFrame({'PA_n0': G.PA_n0, 'PA_n1': G.PA_n1, 'R_n1': G.R_n1}, index=E.index)
    else:
        t0, t1 = E.present_n0.astype(bool), E.present_n1.astype(bool)
    ring = E.R_n1 >= 2
    o = pd.DataFrame({'t0': t0, 't1': t1, 'p0': p0, 'p1': p1})
    o['dpa_t'] = dpa.wrap(E.PA_n1 - E.PA_n0).where(t0 & t1 & ring)
    o['dpa_p'] = dpa.wrap(d.PA_n1 - d.PA_n0).where(p0 & p1)
    o['eD'] = np.abs(dpa.wrap(o.dpa_p - o.dpa_t))
    o['e0'] = np.abs(dpa.wrap(d.PA_n0 - E.PA_n0)).where(t0 & p0)
    o['e1'] = np.abs(dpa.wrap(d.PA_n1 - E.PA_n1)).where(t1 & p1 & ring)
    o = o.reset_index(); o['movie'] = o.id.map(row_of_id); return o

def rate(num, den):
    return 100 * num.sum() / den.sum() if den.sum() else np.nan

def seg_summary(f):
    has_t = f.dpa_t.notna()
    return {'|ΔDPA| median [deg]': f.eD.median(), '|ΔDPA| p90 [deg]': f.eD.quantile(.9), 'within 10° [%]': rate(f.eD < 10, f.eD.notna()),
            'DPA measured [%]': rate(has_t & f.dpa_p.notna(), has_t), '|ΔPA₀| median [deg]': f.e0.median(), '|ΔPA₁| median [deg]': f.e1.median(),
            'halluc. primary [%]': rate(~f.t0 & f.p0, ~f.t0), 'halluc. secondary [%]': rate(~f.t1 & f.p1, ~f.t1),
            'missed primary [%]': rate(f.t0 & ~f.p0, f.t0), 'missed secondary [%]': rate(f.t1 & ~f.p1, f.t1)}
SEG_LOW = ['|ΔDPA| median [deg]', '|ΔDPA| p90 [deg]', '|ΔPA₀| median [deg]', '|ΔPA₁| median [deg]', 'halluc. primary [%]', 'halluc. secondary [%]',
           'missed primary [%]', 'missed secondary [%]']                                    # lower = better
SEG_HIGH = ['within 10° [%]', 'DPA measured [%]']
seg_tag = lambda s: s[3:] if s.startswith('GT_') else parse1(s)[2]
seg_lab = lambda s: f'true C, segmented, {TAG_LAB[s[3:]]}' if s.startswith('GT_') else s

@st.cache_data(show_spinner=False)
def seg_table(srcs, thr, ref='exact'):
    E, S = seg_raw()
    rows = {}
    for s in srcs:
        if s not in S or (ref == 'gt' and s.startswith('GT_')): continue
        lab = {'data': TAG_LAB[seg_tag(s)]} | ({'method': 'floor (true C)', 'input': ''} if s.startswith('GT_') else {'method': METHOD[parse1(s)[0]], 'input': parse1(s)[1]})
        rows[s] = lab | seg_summary(seg_frames(s, thr, ref))
    return pd.DataFrame(rows).T

# metric for the curves / grids: name -> (per-frame values, aggregation)
SEG_MET = {'|ΔDPA| median [deg]': lambda f: (f.eD, 'median'), '|ΔPA₀| median [deg]': lambda f: (f.e0, 'median'),
           '|ΔPA₁| median [deg]': lambda f: (f.e1, 'median'),
           'DPA measured [%]': lambda f: ((f.dpa_p.notna() * 100.).where(f.dpa_t.notna()), 'mean'),
           'halluc. primary [%]': lambda f: ((f.p0 * 100.).where(~f.t0), 'mean'), 'halluc. secondary [%]': lambda f: ((f.p1 * 100.).where(~f.t1), 'mean'),
           'missed primary [%]': lambda f: (((~f.p0) * 100.).where(f.t0), 'mean'), 'missed secondary [%]': lambda f: (((~f.p1) * 100.).where(f.t1), 'mean')}

def binned_agg(x, y, how, nb=8, min_n=20):
    # aggregate y in equal-count bins of x (per value for discrete x), over frames where y is defined; drops bins with < min_n frames
    x, y = np.asarray(x, float), np.asarray(y, float); ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]
    if len(x) < min_n: return np.array([]), np.array([])
    if len(np.unique(x)) <= 12: b = x
    else:
        e = np.unique(np.quantile(x, np.linspace(0, 1, nb + 1))); b = np.clip(np.digitize(x, e[1:-1]), 0, len(e) - 2)
    g = pd.DataFrame({'b': b, 'x': x, 'y': y}).groupby('b'); n = g.size() >= min_n
    return g.x.median()[n].to_numpy(), getattr(g.y, how)()[n].to_numpy()

def style_seg(s):
    if s.startswith('GT_'): return dict(c=TCOL[s[3:]], ls=':', lw=2.2, label=f'floor, {TAG_LAB[s[3:]]}')
    o, st_, tag = parse1(s)
    return dict(c=TCOL[tag], ls='-' if st_ == 'I' else '--', marker='o' if st_ == 'I' else 's', ms=3, mfc=TCOL[tag] if st_ == 'I' else 'w',
                label=f'{TAG_LAB[tag]}, {st_}')

def fig_seg_vs(p, metrics, srcs, thr, title, ref='exact'):
    fig, ax = plt.subplots(1, len(metrics), figsize=(4.3 * len(metrics), 3.9), squeeze=False); ax = ax[0]
    for a_, mt in zip(ax, metrics):
        for s in srcs:
            f = seg_frames(s, thr, ref); y, how = SEG_MET[mt](f); a_.plot(*binned_agg(xval(p, f.movie), y, how), **style_seg(s))
        a_.set_xlabel(xlab(p), fontsize=8); a_.set_title(mt, fontsize=10); a_.grid(alpha=.3); a_.tick_params(labelsize=7)
        if '%' in mt: a_.set_ylim(-3, 103)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=min(len(l), 6), fontsize=8, frameon=False, title=title, title_fontsize=10)
    plt.tight_layout(rect=(0, 0, 1, 0.8)); return fig

def fig_seg_grid(metric, srcs, thr, params, title, ref='exact', ncol=5):
    params = list(params); nr = -(-len(params) // ncol)
    fig, ax = plt.subplots(nr, ncol, figsize=(3.7 * ncol, 2.9 * nr + 0.9), squeeze=False)
    for a_, p in zip(ax.flat, params):
        for s in srcs:
            f = seg_frames(s, thr, ref); y, how = SEG_MET[metric](f); a_.plot(*binned_agg(xval(p, f.movie), y, how), **style_seg(s))
        a_.set_xlabel(xlab(p), fontsize=8); a_.tick_params(labelsize=7); a_.grid(alpha=.3)
        if '%' in metric: a_.set_ylim(-3, 103)
    for a_ in ax.flat[len(params):]: a_.axis('off')
    for a_ in ax[:, 0]: a_.set_ylabel(metric, fontsize=8)
    h, l = ax.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=min(len(l), 6), fontsize=8, frameon=False, title=title, title_fontsize=11)
    plt.tight_layout(rect=(0, 0, 1, 1 - 0.9 / (2.9 * nr + 0.9))); return fig

def fig_seg_heat(metric, thr, ref='exact'):
    rows_ = ['floor (true C)'] + [METHOD[o] for o in OPTS]
    tab = seg_table(tuple(seg_srcs()), thr, ref)
    fig, ax = plt.subplots(1, 2, figsize=(2.3 * len(TAGS) * 2 + 2.5, 3.6), squeeze=False); ax = ax[0]
    for a_, s_ in zip(ax, ('I', 'IQU')):
        v = np.full((len(rows_), len(TAGS)), np.nan)
        for j, t in enumerate(TAGS):
            if f'GT_{t}' in tab.index: v[0, j] = tab.loc[f'GT_{t}', metric]
            for i, o in enumerate(OPTS):
                if run1(o, s_, t) in tab.index: v[i + 1, j] = tab.loc[run1(o, s_, t), metric]
        fin = np.isfinite(v)
        a_.imshow(np.where(fin, v, np.nan), cmap='RdYlGn' if metric in SEG_HIGH else 'RdYlGn_r', aspect='auto',
                  vmin=np.nanmin(v) if fin.any() else 0, vmax=np.nanmax(v) if fin.any() else 1)
        for (i, j), x in np.ndenumerate(v):
            a_.text(j, i, f'{x:.3g}' if np.isfinite(x) else 'not run', ha='center', va='center', fontsize=8, c=INK if np.isfinite(x) else '0.5')
        a_.set_xticks(range(len(TAGS))); a_.set_xticklabels([TAG_LAB[t] for t in TAGS], fontsize=8)
        a_.set_yticks(range(len(rows_))); a_.set_yticklabels(rows_ if a_ is ax[0] else [], fontsize=8)
        a_.axhline(0.5, c=INK, lw=1); a_.set_title(f'{metric}, input {s_}', fontsize=10)
    plt.tight_layout(); return fig

def fig_dpa_scatter(srcs, thr, ref='exact'):
    n = len(srcs); nc = min(n, 4); nr = -(-n // nc)
    fig, ax = plt.subplots(nr, nc, figsize=(4 * nc, 4 * nr), squeeze=False)
    for a_ in ax.flat[n:]: a_.axis('off')
    for a_, s in zip(ax.flat, srcs):
        f = seg_frames(s, thr, ref); ok = f.dpa_t.notna() & f.dpa_p.notna()
        if ok.sum():
            a_.hist2d(f.dpa_t[ok], f.dpa_p[ok], 72, range=[[-180, 180], [-180, 180]], cmap='magma_r', cmin=1, norm=mcolors.LogNorm())
        a_.plot([-180, 180], [-180, 180], c=INK, ls=':', lw=.8); a_.set_xlim(-180, 180); a_.set_ylim(-180, 180)
        a_.set_title(f'{seg_lab(s)}\n{ok.sum()} frames, median |ΔDPA| {f.eD.median():.1f}°, ≤10°: {rate(f.eD < 10, f.eD.notna()):.0f} %', fontsize=8)
        a_.set_xlabel('true DPA [deg]' if ref == 'exact' else 'DPA of the segmented true C [deg]', fontsize=8); a_.set_ylabel('predicted DPA [deg]', fontsize=8); a_.tick_params(labelsize=7)
    plt.tight_layout(); return fig


def page_seg():
    st.markdown(SEG_TXT)
    if not exists(f'{SEG}/exact.csv'):
        st.info('the segmentation results are not online yet'); return
    ref = 'gt' if st.radio('compare the predictions against', ['the exact truth (unblurred, physical)',
                                                                 'the segmented true C of the same data version (network-only errors)'],
                           horizontal=True, key='sg_ref').startswith('the segmented') else 'exact'
    a, b, c_ = st.columns([1, 2, 1])
    thr = THR[a.selectbox("presence threshold in a prediction (of the true part's peak)", list(THR), key='sg_thr')]
    tags = b.multiselect('data versions', TAGS, default=TAGS, format_func=TAG_LAB.get, key='sg_tags')
    inputs = c_.multiselect('input', ['I', 'IQU'], default=['I', 'IQU'], key='sg_in')
    E, S = seg_raw()
    st.caption(f'{len(E)} test frames from {E.index.get_level_values(0).nunique()} test movies; truth: primary absent in '
               f'{int((~E.present_n0.astype(bool)).sum())} frames, secondary absent in {int((~E.present_n1.astype(bool)).sum())}, '
               f'true DPA defined in {int(seg_frames("GT_none", thr).dpa_t.notna().sum())}.')
    srcs = tuple(s for s in seg_srcs() if s in S and seg_tag(s) in tags and (parse1(s)[1] in inputs if not s.startswith('GT_') else ref == 'exact'))
    if not srcs:
        st.info('nothing selected'); return
    st.markdown('**Summary.** One row per network, plus the floor of each data version. Green = better.')
    table(seg_table(srcs, thr, ref).style.format({c: '{:.1f}' for c in SEG_LOW + SEG_HIGH}, na_rep='')
          .background_gradient(cmap='RdYlGn_r', subset=SEG_LOW).background_gradient(cmap='RdYlGn', subset=SEG_HIGH))
    st.markdown('**Method × data version.** One score for every method (rows; top row = the floor) and data version (columns); '
                'input I left, input IQU right.')
    hm = st.selectbox('score', ['|ΔDPA| median [deg]', 'within 10° [%]', 'DPA measured [%]', 'halluc. primary [%]', 'halluc. secondary [%]',
                                'missed primary [%]', 'missed secondary [%]', '|ΔPA₀| median [deg]', '|ΔPA₁| median [deg]'], key='sg_hm')
    plot(fig_seg_heat, hm, thr, ref)

    st.markdown('**Against one parameter.** For one method: each score in equal-count bins of the chosen parameter (bins with fewer than '
                '20 frames are dropped). Colour = data version, solid ● = input I, dashed ■ = input IQU, dotted = the floor of that version. '
                'Hallucination rates are over the frames where the truth lacks that part, missed rates over the frames where it has it.')
    a, b = st.columns(2)
    o = a.selectbox('method', OPTS, index=OPTS.index(5), format_func=METHOD.get, key='sg_m')
    p = b.selectbox('parameter', list(XPAR), index=list(XPAR).index('inc'), format_func=xlab, key='sg_p')
    runs = tuple(s for s in srcs if s.startswith('GT_') or parse1(s)[0] == o)
    plot(fig_seg_vs, p, ('|ΔDPA| median [deg]', 'DPA measured [%]', 'halluc. primary [%]', 'halluc. secondary [%]'), runs, thr, METHOD[o], ref)
    plot(fig_seg_vs, p, ('missed primary [%]', 'missed secondary [%]', '|ΔPA₀| median [deg]', '|ΔPA₁| median [deg]'), runs, thr, METHOD[o], ref)

    st.markdown('**Against every parameter.** One score, the same method, every movie parameter.')
    mt = st.selectbox('score', list(SEG_MET), key='sg_gm')
    params = st.multiselect('parameters', list(XPAR), default=list(XPAR), format_func=xlab, key='sg_gp')
    if params: plot(fig_seg_grid, mt, runs, thr, tuple(params), f'{mt}, {METHOD[o]}', ref)

    st.markdown('**Predicted against true DPA.** Test frames with a DPA in both, one panel per source (log colour scale); '
                'points on the dotted diagonal are exact.')
    plot(fig_dpa_scatter, runs, thr, ref)


# ======================================================================================= cells 42-46: task 2
RP = 'ml/results_params'
TGT = {'inc': 'inclination [deg]', 'a': 'spin a', 'th_spot': 'θ_spot [deg]', 'r_spot': 'r_spot [M]', 'logP': 'period: |P̂/P − 1|'}
SET2 = [(arch, st_, tag) for tag in TAGS for arch in ('pool', 'xattn') for st_ in ('I', 'IQU')]
base2 = lambda arch, st_, tag: f'{arch}_{st_}' + ('' if tag == 'none' else f'_{tag}')
KEYS2 = [base2(*k) for k in SET2]

def load_t2(arch, st_, tag, rp=RP):
    # test predictions of the joint run of one setting (movie, id, <t>_true/_pred/_sig), or None (v3 has joint runs only)
    f = f'{rp}/{base2(arch, st_, tag)}_rP/pred_test.csv'
    return read_csv(f) if exists(f) else None

@lru_cache(None)
def task2():
    return {base2(*k): d for k in SET2 if (d := load_t2(*k)) is not None}

def t2_err(d, n):
    return np.abs(10 ** (d.logP_pred - d.logP_true) - 1) if n == 'logP' else np.abs(d[n + '_pred'] - d[n + '_true'])

MK2 = {'I': dict(marker='o'), 'IQU': dict(marker='o', mfc='w')}
def style2(k):
    p = k.split('_'); tag = '_'.join(p[2:]) or 'none'
    return dict(c=TCOL[tag], ls='-' if p[0] == 'pool' else '--', ms=4, lw=1.2, label=k, **MK2[p[1]])

T2LAB = {'inc': 'inclination [deg]', 'a': 'spin a', 'th_spot': 'θ_spot [deg]', 'r_spot': 'r_spot [M]', 'logP': 'period P [min]'}
def fig_t2_scatter(arch, stokes):
    """predicted against true value of every target, one column per target, one row per data version (test movies; bars = predicted σ)"""
    P2 = task2(); tags = [t for t in TAGS if base2(arch, stokes, t) in P2]
    fig, ax = plt.subplots(len(tags), len(TGT), figsize=(3.3 * len(TGT), 3.1 * len(tags)), squeeze=False)
    for i, t in enumerate(tags):
        d = P2[base2(arch, stokes, t)]
        for j, n in enumerate(TGT):
            x, y, e = d[n + '_true'], d[n + '_pred'], d[n + '_sig']
            if n == 'logP': x, y, e = 10 ** x, 10 ** y, np.log(10) * 10 ** y * e
            a_ = ax[i, j]; a_.errorbar(x, y, e, fmt='.', ms=3, c=TCOL[t], ecolor=TCOL[t], elinewidth=.4, alpha=.6)
            lo, hi = min(x.min(), y.min()), max(x.max(), y.max()); a_.plot([lo, hi], [lo, hi], c=INK, ls=':', lw=.8)
            rm = np.sqrt(((y - x) ** 2).mean()); a_.set_title(f'{TAG_LAB[t]}: RMSE {rm:.3g}', fontsize=8)
            if n == 'logP': a_.set_xscale('log'); a_.set_yscale('log'); log_ticks(a_)
            a_.tick_params(labelsize=7); a_.grid(alpha=.3)
            if i == len(tags) - 1: a_.set_xlabel(f'true {T2LAB[n]}', fontsize=8)
            if j == 0: a_.set_ylabel('predicted', fontsize=8)
    fig.suptitle(f'{arch}, input {stokes}: predicted against true (bars: the network\'s 1σ)', fontsize=10)
    plt.tight_layout(); return fig

# ---- task 2 on one movie (shown under the task-1 movie), and the distributions of predictions and of σ
PRIOR = {'inc': (120, 179), 'a': (-0.99, 0.99), 'th_spot': (60, 120), 'r_spot': (3, 7)}          # sampling ranges of the dataset
T2NAME = {'inc': 'inclination', 'a': 'spin a', 'th_spot': 'θ_spot', 'r_spot': 'r_spot', 'logP': 'period P'}
T2UNIT = {'inc': '°', 'a': '', 'th_spot': '°', 'r_spot': ' M', 'logP': ' min'}
NET2 = [(a, s) for a in ('pool', 'xattn') for s in ('I', 'IQU')]

def t2_movie(movie_id, tag):
    """{'pool, I': row, ...}: test predictions of the task-2 networks of one data version for one movie"""
    P2 = task2(); out = {}
    for a, s in NET2:
        k = base2(a, s, tag)
        if k in P2 and (r := P2[k][P2[k].id == movie_id]).shape[0]: out[f'{a}, {s}'] = r.iloc[0]
    return out

def t2_val(r, n, what='pred'):
    """value and its 1σ interval in display units (P in minutes)"""
    if what == 'true': v = r[n + '_true']; return (10 ** v,) * 3 if n == 'logP' else (v,) * 3
    v, e = r[n + '_pred'], r[n + '_sig']
    return (10 ** v, 10 ** (v - e), 10 ** (v + e)) if n == 'logP' else (v, v - e, v + e)

def t2_fmt(n, v):
    return f'{v:+.2f}' if n == 'a' else f'{v:.1f}' if n in ('inc', 'th_spot', 'logP') else f'{v:.2f}'

def fig_t2_movie(movie_id, tag):
    """one panel per parameter: grey band = sampling range, ink line = truth, orange = each network's estimate ± 1σ"""
    rows = t2_movie(movie_id, tag); names = list(rows); r0 = rows[names[0]]
    fig, ax = plt.subplots(1, len(TGT), figsize=(2.75 * len(TGT), 0.36 * len(names) + 1.35), sharey=True)
    for a_, n in zip(ax, TGT):
        lo, hi = PRIOR.get(n, (mov.P_min.min(), mov.P_min.max())); tv = t2_val(r0, n, 'true')[0]
        a_.axvspan(lo, hi, color='#f1f1ef', lw=0, zorder=0)
        a_.axvline(tv, c=INK, lw=1.6, zorder=2)
        for i, k in enumerate(names):
            v, l, h = t2_val(rows[k], n)
            a_.plot([l, h], [i, i], c=SPOT, lw=2.2, solid_capstyle='round', zorder=3)
            a_.plot(v, i, 'o', ms=6.5, mfc=SPOT if k.endswith(' I') else 'white', mec=SPOT, mew=1.6, zorder=4)
        xs = np.array([tv] + [x for k in names for x in t2_val(rows[k], n)], float)      # zoom on truth and estimates
        w = max(np.abs(xs - tv).max() * 1.3, .02 * (hi - lo)); a_.set_xlim(tv - w, tv + w)
        a_.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        a_.set_title(f'{T2NAME[n]}, true {t2_fmt(n, tv)}{T2UNIT[n]}', fontsize=9)
        a_.spines['left'].set_visible(False); a_.tick_params(axis='y', length=0); a_.grid(axis='x')
    ax[0].set_yticks(range(len(names))); ax[0].set_yticklabels(names, fontsize=8.5, color=INK); ax[0].set_ylim(len(names) - .4, -.6)
    plt.tight_layout(w_pad=1.2); return fig

def t2_movie_table(movie_id, tag):
    rows = t2_movie(movie_id, tag); r0 = next(iter(rows.values())); out = {}
    out['true'] = {T2NAME[n]: t2_fmt(n, t2_val(r0, n, 'true')[0]) for n in TGT} | {f'{T2NAME[n]} error / σ': '' for n in TGT}
    for k, r in rows.items():
        out[k] = {}
        for n in TGT:
            v, l, h = t2_val(r, n); out[k][T2NAME[n]] = f'{t2_fmt(n, v)} ± {t2_fmt(n, (h - l) / 2).lstrip("+")}'
            out[k][f'{T2NAME[n]} error / σ'] = f"{(r[n + '_pred'] - r[n + '_true']) / r[n + '_sig']:+.1f}"
    return pd.DataFrame(out).T[[c for n in TGT for c in (T2NAME[n], f'{T2NAME[n]} error / σ')]]

def t2_disp(d, n):
    """true, predicted and 1σ of every test movie in display units: P in minutes, its σ as a fraction σ_P / P"""
    t, p, s = d[n + '_true'].to_numpy(), d[n + '_pred'].to_numpy(), d[n + '_sig'].to_numpy()
    return (10 ** t, 10 ** p, np.log(10) * s) if n == 'logP' else (t, p, s)

def fig_t2_dists(arch, stokes):
    """row 1: predicted values against the true distribution; row 2: the 1σ the network reports (dotted: the RMSE it actually
    makes); row 3: error / σ against a unit normal (ink), with the share inside ±1σ per data version (68 % if σ is right)"""
    P2 = task2(); tags = [t for t in TAGS if base2(arch, stokes, t) in P2]
    fig, ax = plt.subplots(3, len(TGT), figsize=(3.15 * len(TGT), 8.4), squeeze=False)
    zz = np.linspace(-4, 4, 200)
    for j, n in enumerate(TGT):
        D = {t: t2_disp(P2[base2(arch, stokes, t)], n) for t in tags}
        tv = D[tags[0]][0]
        allp = np.concatenate([D[t][1] for t in tags] + [tv])
        if n == 'logP':
            bins = np.geomspace(np.quantile(allp, .002), np.quantile(allp, .998), 31)
        else:
            bins = np.linspace(np.quantile(allp, .002), np.quantile(allp, .998), 31)
        ax[0, j].hist(tv, bins, color='#e4e4e2', label='true (test movies)', density=True)
        allsig = np.concatenate([D[t][2] for t in tags]); sb = np.linspace(0, np.quantile(allsig, .98), 200)
        xg = np.geomspace(bins[0], bins[-1], 200) if n == 'logP' else np.linspace(bins[0], bins[-1], 200)
        for t in tags:
            t_, p_, s_ = D[t]; c = TCOL[t]
            if n == 'logP':                                  # density per unit of P on the log axis
                k = gaussian_kde(np.log10(p_)); ax[0, j].plot(xg, k(np.log10(xg)) / (xg * np.log(10)), c=c, lw=1.7, label=TAG_LAB[t])
            else:
                ax[0, j].plot(xg, gaussian_kde(p_)(xg), c=c, lw=1.7, label=TAG_LAB[t])
            ax[1, j].plot(sb, gaussian_kde(s_, bw_method=.25)(sb), c=c, lw=1.7)
            e = (p_ / t_ - 1) if n == 'logP' else (p_ - t_)
            ax[1, j].axvline(np.sqrt(np.mean(e ** 2)), c=c, ls=':', lw=1.4)
            z = (P2[base2(arch, stokes, t)][n + '_pred'] - P2[base2(arch, stokes, t)][n + '_true']) / P2[base2(arch, stokes, t)][n + '_sig']
            ax[2, j].plot(zz, gaussian_kde(z.clip(-6, 6), bw_method=.3)(zz), c=c, lw=1.7)
        ax[2, j].plot(zz, np.exp(-zz ** 2 / 2) / np.sqrt(2 * np.pi), c=INK, ls='--', lw=1.1)
        cov = ' / '.join(f'{100 * (np.abs((P2[base2(arch, stokes, t)][n + "_pred"] - P2[base2(arch, stokes, t)][n + "_true"]) / P2[base2(arch, stokes, t)][n + "_sig"]) < 1).mean():.0f}%'
                           for t in tags)
        ax[2, j].set_title(f'inside ±1σ: {cov}', fontsize=8, color=MUTED)
        if n == 'logP': ax[0, j].set_xscale('log'); log_ticks(ax[0, j])
        ax[0, j].set_title(T2LAB[n], fontsize=9)
        ax[1, j].set_xlabel('σ_P / P' if n == 'logP' else f'1σ{T2UNIT[n]}'.replace('1σ°', '1σ [deg]').replace('1σ M', '1σ [M]'), fontsize=8)
        ax[2, j].set_xlabel('(predicted − true) / σ', fontsize=8)
        for i in range(3): ax[i, j].set_yticks([]); ax[i, j].spines['left'].set_visible(False)
    for i, lab in enumerate(('predicted values', 'the 1σ it reports', 'error in units of σ')):
        ax[i, 0].set_ylabel(lab, fontsize=9, color=INK)
    h, l = ax[0, 0].get_legend_handles_labels()
    h += [Line2D([], [], c=MUTED, ls=':', lw=1.4), Line2D([], [], c=INK, ls='--', lw=1.1)]; l += ['RMSE (row 2)', 'unit normal (row 3)']
    fig.legend(h, l, loc='upper center', ncol=len(l), fontsize=8, frameon=False)
    plt.tight_layout(rect=(0, 0, 1, .955)); return fig

def fig_t2_grid(keys, params):
    P2 = task2()
    params = list(params); nt = len(TGT)
    fig, ax = plt.subplots(len(params), nt, figsize=(3.6 * nt, 2.5 * len(params) + 0.8), squeeze=False)
    for k in keys:
        d = P2[k]; mr = d.movie.to_numpy()
        for j, n in enumerate(TGT):
            if n + '_pred' not in d: continue
            e = t2_err(d, n).to_numpy()
            for i, p in enumerate(params): ax[i, j].plot(*binned(xval(p, mr), e, 8), **style2(k))
    for j, n in enumerate(TGT): ax[0, j].set_title(TGT[n], fontsize=10)
    for i, p in enumerate(params):
        for j in range(nt):
            a_ = ax[i, j]; a_.set_yscale('log'); a_.grid(alpha=.3, which='both'); a_.tick_params(labelsize=7); a_.set_xlabel(xlab(p), fontsize=8)
        ax[i, 0].set_ylabel('median |error|', fontsize=8)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=6, fontsize=8, frameon=False)
    plt.tight_layout(rect=(0, 0, 1, 1 - 0.8 / (2.5 * len(params) + 0.8))); return fig


# ======================================================================================= cells 48-62: blurred movies
RB = [r for r in T if parse1(r)[2] != 'none']
_rows = {}
for r in T1:
    o, s, tag = parse1(r)
    _rows[r] = {'method': METHOD[o], 'input': s, 'data': TAG_LAB[tag], 'status': status(r), **(scores1(T[r]) if r in T else {})}
tabO = pd.DataFrame(_rows).T
for c in SC1: tabO[c] = tabO[c].astype(float) if c in tabO else np.nan
tabO = tabO.loc[sorted(tabO.index, key=lambda r: (parse1(r)[0], parse1(r)[1], TAGS.index(parse1(r)[2])))]

def fig_31():
    m = row_of_id[MID0]; f = fra[fra.movie == m]; g = int(f.index[f.has_n0][len(f.index[f.has_n0]) // 2])
    fig, ax = plt.subplots(3, len(TAGS), figsize=(2.8 * len(TAGS), 8.4), squeeze=False)
    for j, tag in enumerate(TAGS):
        a = npy_rows(f'ml/test_arrays/{tag}/A.npy', row_of[g], row_of[g] + 1)[0, 0].astype(float)
        c = npy_rows(f'ml/test_arrays/{tag}/C.npy', row_of[g], row_of[g] + 1)[0].astype(float)
        for i, (img, st_) in enumerate(((a, 'asinh'), (a, 'linear'), (c, 'asinh'))):
            ax[i, j].imshow(soft(img, img.max(), st_).T, origin='lower', cmap='afmhot', vmin=0, vmax=1, extent=EXT)
            ax[i, j].set_title(f"{'AAC'[i]}, {TAG_LAB[tag]} ({st_})", fontsize=8); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
    fig.suptitle(f'test movie {MID0}, frame {int(fra.k[g])}: share {mov.share[m]:.2f}, log R {mov.logR[m]:.2f}, inc {mov.inc[m]:.0f}°', fontsize=10)
    plt.tight_layout(); return fig

def fig_32():
    pan = ['relL2 median', 'relL2 p90', 'relL2 only n≥1', 'flux err median', 'MAE [µJy/px]', '|ΔF| median [mJy]']
    fig, ax = plt.subplots(2, len(pan), figsize=(4.3 * len(pan), 6.6), squeeze=False)
    for i, s in enumerate(('I', 'IQU')):
        for a_, sc in zip(ax[i], pan):
            v = np.array([[tabO.loc[run1(o, s, tag), sc] for tag in TAGS] for o in OPTS], float); ok = np.isfinite(v)
            if ok.any(): a_.imshow(v, cmap='RdYlGn_r', norm=mcolors.LogNorm(np.nanmin(v), max(np.nanmax(v), np.nanmin(v) * 1.01)), aspect='auto')
            else: a_.imshow(np.zeros_like(v), cmap='Greys', vmin=0, vmax=1, aspect='auto')
            for (p, q) in zip(*np.nonzero(ok)): a_.text(q, p, f'{v[p, q]:.3g}', ha='center', va='center', fontsize=8)
            for (p, q) in zip(*np.nonzero(~ok)): a_.text(q, p, status(run1(OPTS[p], s, TAGS[q])), ha='center', va='center', fontsize=7, c='0.5')
            a_.set_xticks(range(len(TAGS))); a_.set_xticklabels([TAG_LAB[t] for t in TAGS], fontsize=8)
            a_.set_yticks(range(len(OPTS))); a_.set_yticklabels([METHOD[o] for o in OPTS] if a_ is ax[i, 0] else [], fontsize=8)
            a_.set_title(f'{sc}, input {s}', fontsize=9)
    plt.tight_layout(); return fig

def style3(r): o, s, tag = parse1(r); return dict(c=TCOL[tag], ls=ls_of(r), marker='o', ms=3, label=f'{TAG_LAB[tag]}, {s}')
def fig_survive(p):
    meths = [o for o in OPTS if any(parse1(r)[0] == o for r in RB)]
    mets = ['relL2, frames with n=0', 'relL2, only-n≥1 frames', 'error per pixel [µJy/px]']
    fig, ax = plt.subplots(3, len(meths), figsize=(4.6 * len(meths), 10), squeeze=False, sharey='row')
    for j, o in enumerate(meths):
        for r in [run1(o, s, tag) for tag in TAGS for s in ('I', 'IQU')]:
            if r not in T: continue
            for i, mt in enumerate(mets):
                col, has = MET1[mt]; t = sel(T[r], has); ax[i, j].plot(*binned(xval(p, t.movie), t[col]), **style3(r))
        ax[0, j].set_title(METHOD[o], fontsize=10)
        for a_ in ax[:, j]: a_.set_yscale('log'); a_.set_xlabel(xlab(p), fontsize=8); a_.grid(alpha=.3, which='both')
    for i, mt in enumerate(mets): ax[i, 0].set_ylabel(f'median {mt}', fontsize=8)
    ax[0, 0].legend(fontsize=7); plt.tight_layout(); return fig

def fig_lc_blur(movie, method, stokes):
    m = row_of_id[movie]; f = fra[fra.movie == m]; nz = lambda y: y.where(y > 0)
    fig, ax = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    ax[0].plot(f.t_min, nz(f.FC), c=INK, lw=2.5, label='truth')
    for tag in TAGS:
        r = run1(method, stokes, tag)
        if r not in T: continue
        tm = T[r][T[r].movie == m]; kw = dict(c=TCOL[tag], lw=2.2 if tag == 'none' else 1.6)
        ax[0].plot(tm.t_min, nz(tm.flux_pred * MOV[tag].scale[m]), marker='.', label=TAG_LAB[tag], **kw); ax[1].plot(tm.t_min, tm.dF, marker='.', **kw)
    ax[0].set_yscale('log'); ax[0].set_ylabel('spot flux [Jy]'); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3, which='both')
    ax[1].axhline(0, c=INK, lw=.8); ax[1].set_ylabel('ΔF [mJy]'); ax[1].set_xlabel('time [min]'); ax[1].grid(alpha=.3)
    ax[0].set_title(f'{METHOD[method]}, input {stokes} · test movie {movie}: share {mov.share[m]:.2f}, log R {mov.logR[m]:.2f}', fontsize=10)
    plt.tight_layout(); return fig


# ======================================================================================= pages
DELTA_FMT = {c: '{:+.4f}' for c in ['Δ [µJy/px]', 'Δ 95% lo', 'Δ 95% hi']}


def page_overview():
    md(5)
    md(6)
    md(8)
    st.caption(f'task-1 runs with test results: {len(done1)} of {len(T1)}')
    table(status_grid(T1, lambda r: '_'.join(r.split('_')[:2]), lambda r: TAG_LAB[parse1(r)[2]],
                      [f'opt{o}_{s}' for o in OPTS for s in ('I', 'IQU')], [TAG_LAB[t] for t in TAGS]))


def page_scores():
    md(10)
    md(11)
    st.caption(f'{len(t0)} test frames from {t0.movie.nunique()} test movies; {(~t0.has_n0).mean():.0%} contain only n≥1 light.  '
               f'Truth per pixel: mean |C| = {t0.zero.mean():.2f} µJy/px; mean spot flux per frame = '
               f'{(t0.flux_true * mov.scale.to_numpy()[t0.movie]).mean() * 1e3:.0f} mJy')
    table(style_scores(tab1, SC1))
    md(13)
    plot(fig_bars)
    md(15)
    pairs = tuple((METHOD[o], run1(o, 'I'), run1(o, 'IQU')) for o in OPTS if run1(o, 'I') in T and run1(o, 'IQU') in T)
    if pairs:
        table(delta_table(pairs).rename(columns={'MAE ref [µJy/px]': 'MAE input I', 'MAE [µJy/px]': 'MAE input IQU'})
              .style.format(DELTA_FMT | {'MAE input I': '{:.4f}', 'MAE input IQU': '{:.4f}', 'Δ [%]': '{:+.1f}', 'Δ summed per frame [mJy]': '{:+.2f}'}))
    if len(R0) > 1:
        plot(fig_delta_matrix, tuple(R0), 'MAE(row) − MAE(column) [µJy/px], unblurred test frames  (* = 95 % bootstrap interval excludes 0)')
    md(17)
    plot(fig_head_to_head, tuple(R0))
    md(19)
    plot(fig_metric_vs, 'logR', ('relL2, frames with n=0', 'relL2, only-n≥1 frames', 'flux error |ln F̂/F|', 'error per pixel [µJy/px]'), tuple(R0))
    md(21, ('\n(static view: relL2 over all frames and the error per pixel, unblurred).', '.'))
    a, b = st.columns(2)
    metric = a.selectbox('error', list(MET1), key='g_m')
    tag = b.selectbox('data', TAGS, format_func=TAG_LAB.get, key='g_t')
    params = st.multiselect('parameters', list(XPAR), default=list(XPAR), format_func=xlab, key='g_p')
    runs = tuple(r for r in T if parse1(r)[2] == tag)
    if not runs: st.info(f'no finished runs for {TAG_LAB[tag]}')
    elif params: plot(fig_param_grid, runs, metric, tuple(params), f'{metric}, {TAG_LAB[tag]}')
    md(23)
    plot(fig_along)
    md(25)
    if iqu_pairs('none'): plot(fig_iqu_vs_i, 'none')
    else: st.info('need both I and IQU runs of at least one method')


def page_movies():
    md(27, ('Pick a test movie with the slider', 'Pick a test movie with the slider below'))
    c = controls('p1')
    movie, tag = c['movie'], c['tag']
    runs = picked(tag, c)
    try:
        plot(fig_movie, movie, tag, runs, c['n_frames'], c['stretch'])
    except Exception as e:
        st.info(f'could not read the arrays of this movie ({type(e).__name__}: {e}); some files may still be uploading')
    st.markdown('#### The hot-spot parameters of this movie (task 2)')
    if t2_movie(movie, tag):
        st.caption('The task-2 networks of the same data version on the same test movie. Grey band: the range the dataset samples; '
                   'ink line: the true value; orange: each network\'s estimate with its 1σ (filled dot: input I, open: IQU). '
                   'The table gives the numbers and the error in units of the network\'s own σ.')
        plot(fig_t2_movie, movie, tag)
        table(t2_movie_table(movie, tag))
    else:
        st.info(f'no task-2 test predictions for {TAG_LAB[tag]} yet')
    md(29)
    plot(fig_lc, movie, tag, runs)
    md(31)
    rr = runs_B(tag, runs)
    if rr:
        plot(fig_disk, movie, tag, rr)
    else:
        st.info('tick a finished method-4 or method-5 network for this data version')
    if exists('ml/web/B_summary.csv'):
        bs = read_csv('ml/web/B_summary.csv', index_col='run')
        bs.insert(0, 'data', bs.pop('tag').map(TAG_LAB))
        table(bs.style.format({c_: '{:.3f}' for c_ in ['relL2 of B̂ (median)', '|B̂−B| [µJy/px] (median)', 'disk variation [µJy/px] (median)']}
                              | {'Σ(B̂−B) [mJy] (median)': '{:+.2f}', 'mean B [µJy/px]': '{:.1f}'}, na_rep=''))
    md(33)
    PA, RUNS_PA, BEST = pa_data()
    st.caption(f'networks in the PA table: {", ".join(RUNS_PA)} | best unblurred network (median relL2): {BEST}')
    a, b = st.columns([1, 2])
    net = a.selectbox('network', RUNS_PA, index=RUNS_PA.index(BEST), key='pa_net')
    all_nets = b.checkbox('all networks in the PA plot', False, key='pa_all')
    st.caption(f'movie and number of frames from the controls of Section 1.6 above (test movie {movie})')
    try:
        plot(fig_seg, movie, net, c['n_frames'])
    except Exception as e:
        st.info(f'could not read this movie ({type(e).__name__}); its dataset file may still be uploading')
    plot(fig_dpa, movie, tuple(RUNS_PA) if all_nets else (net,))
    md(35)
    with st.spinner('computing the angle errors of all test frames'):
        PF = pa_frames_all()
    f_ = PF['true C, segmented (floor)']
    st.caption(f'{len(f_)} test frames; truth: n=0 present in {f_.has0_t.sum()}, n≥1 present in {f_.has1_t.sum()}, '
               f'DPA defined (both present, R̄₁ ≥ 2 M) in {f_.dpa_true.notna().sum()}.  Angles in degrees.')
    table(pd.DataFrame({k: pa_summary(v) for k, v in PF.items()}).T.round(2))
    md(37)
    plot(fig_dpa_hist)
    md(39)
    plot(fig_pa_params)


def page_task2():
    md(41)
    P2 = task2()
    st.caption(f'task-2 design: joint (one 5-output network per setting) | settings with test results: {len(P2)} of {len(SET2)}')
    table(status_grid([f'{base2(*k)}_rP' for k in SET2], lambda r: '_'.join(r.split('_')[:2]), lambda r: TAG_LAB['_'.join(r.split('_')[2:-1]) or 'none'],
                      [f'{a}_{s}' for a in ('pool', 'xattn') for s in ('I', 'IQU')], [TAG_LAB[t] for t in TAGS]))
    md(43)
    rows = {}
    for k, d in P2.items():
        row = {}
        for n in TGT:
            if n + '_pred' not in d: continue
            e = d[n + '_pred'] - d[n + '_true']
            if n == 'logP':
                row[(n, 'RMSE [min]')] = np.sqrt(((10 ** d.logP_pred - 10 ** d.logP_true) ** 2).mean()); row[(n, 'median |P̂/P−1|')] = t2_err(d, n).median()
            else:
                row[(n, 'RMSE')] = np.sqrt((e ** 2).mean())
            row[(n, 'R²')] = 1 - (e ** 2).sum() / ((d[n + '_true'] - d[n + '_true'].mean()) ** 2).sum()
            row[(n, '1σ cov.')] = (e.abs() < d[n + '_sig']).mean()
        rows[k] = row
    if rows:
        tab2 = pd.DataFrame(rows).T
        fmt = {f'{n} {c}': '{:.0%}' if c == '1σ cov.' else '{:.4f}' if c in ('R²', 'median |P̂/P−1|') else '{:.3g}' for n, c in tab2.columns}
        tab2.columns = [f'{n} {c}' for n, c in tab2.columns]
        table(tab2.style.format(fmt))
    else:
        st.info('no task-2 test results yet')
    md(45, ('Untick settings / pick parameters in a live kernel.', 'Untick settings / pick parameters below.'))
    keys = []
    for t in TAGS:
        cols = st.columns([1.3] + [1] * 4)
        cols[0].markdown(f'**{TAG_LAB[t]}**')
        for col, k in zip(cols[1:], [k for k in KEYS2 if ('_'.join(k.split('_')[2:]) or 'none') == t]):
            if col.checkbox(k, True, key=f't2_{k}', disabled=k not in P2): keys.append(k)
    params = st.multiselect('parameters', list(XPAR), default=list(XPAR), format_func=xlab, key='t2_p')
    keys = tuple(k for k in keys if k in P2)
    if not keys: st.info('no task-2 test results for the chosen settings')
    elif params: plot(fig_t2_grid, keys, tuple(params))
    st.markdown('**Predicted against true.** Every test movie, per target (columns) and data version (rows), for one architecture and '
                'input; dotted = perfect prediction, bars = the predicted uncertainty σ.')
    a, b = st.columns(2)
    arch = a.selectbox('architecture', ('pool', 'xattn'), key='t2s_a'); stokes = b.selectbox('input', ('I', 'IQU'), key='t2s_s')
    if any(base2(arch, stokes, t) in P2 for t in TAGS):
        plot(fig_t2_scatter, arch, stokes)
        st.markdown('**Distributions.** Top: what the network predicts over the test movies, per data version, on the true '
                    'distribution (grey). Middle: the 1σ it reports; the dotted line of the same colour is the RMSE it actually '
                    'makes, so a σ histogram centred well left of its dotted line means the network is overconfident. Bottom: '
                    'the error divided by σ, against a unit normal (dashed); a calibrated σ puts 68 % of the movies inside ±1.')
        plot(fig_t2_dists, arch, stokes)


def page_blur():
    md(47)
    st.caption(f'blurred runs with test results: {len(RB)} of {len([r for r in T1 if parse1(r)[2] != "none"])}')
    table(style_scores(tabO, SC1))
    md(49)
    plot(fig_31)
    md(51)
    plot(fig_32)
    md(53)
    pairs = tuple((f'{run1(o, s)} → {TAG_LAB[tag]}', run1(o, s), run1(o, s, tag)) for o in OPTS for s in ('I', 'IQU') for tag in TAGS[1:]
                  if run1(o, s) in T and run1(o, s, tag) in T)
    if pairs:
        dt = delta_table(pairs).copy()
        dt['|ΔF| med, unblurred [mJy]'] = [T[a].dF.abs().median() for _, a, _ in pairs]; dt['|ΔF| med, blurred [mJy]'] = [T[b].dF.abs().median() for _, _, b in pairs]
        table(dt.rename(columns={'MAE ref [µJy/px]': 'MAE unblurred', 'MAE [µJy/px]': 'MAE blurred'})
              .style.format(DELTA_FMT | {'MAE unblurred': '{:.4f}', 'MAE blurred': '{:.4f}', 'Δ [%]': '{:+.1f}',
                                         'Δ summed per frame [mJy]': '{:+.2f}', '|ΔF| med, unblurred [mJy]': '{:.2f}', '|ΔF| med, blurred [mJy]': '{:.2f}'}))
    else:
        st.info('no method has both an unblurred and a blurred result yet')
    for tag in TAGS[1:]:
        rr = tuple(r for r in T if parse1(r)[2] == tag)
        if len(rr) > 1: plot(fig_delta_matrix, rr, f'MAE(row) − MAE(column) [µJy/px], {TAG_LAB[tag]}  (* = 95 % bootstrap interval excludes 0)')
    md(55)
    p = st.selectbox('x axis', list(XPAR), format_func=xlab, key='s3')
    if RB: plot(fig_survive, p)
    else: st.info('no blurred results yet')
    md(57)
    rows = []
    for o in OPTS:
        for tag in TAGS:
            rI, rQ = run1(o, 'I', tag), run1(o, 'IQU', tag)
            if rI not in T or rQ not in T: continue
            x, y = T[rI].relL2.to_numpy(), T[rQ].relL2.to_numpy(); dt = delta_table((('', rI, rQ),)).iloc[0]
            rows.append({'method': METHOD[o], 'data': TAG_LAB[tag], 'IQU better on': (y < x).mean(), 'median relL2(IQU)/relL2(I)': np.median(y / x),
                         'relL2 median, I': np.median(x), 'relL2 median, IQU': np.median(y), 'ΔMAE [µJy/px]': dt['Δ [µJy/px]'],
                         '95% interval': f"[{dt['Δ 95% lo']:+.4f}, {dt['Δ 95% hi']:+.4f}]{dt['significant']}"})
    if rows:
        table(pd.DataFrame(rows).style.format({'IQU better on': '{:.0%}', 'median relL2(IQU)/relL2(I)': '{:.2f}', 'relL2 median, I': '{:.3f}',
                                               'relL2 median, IQU': '{:.3f}', 'ΔMAE [µJy/px]': '{:+.4f}'}))
    else:
        st.info('no I / IQU pairs yet')
    md(59)
    c = controls('p3', 'eht_n0')
    try:
        plot(fig_movie, c['movie'], c['tag'], picked(c['tag'], c), c['n_frames'], c['stretch'])
    except Exception as e:
        st.info(f'could not read the arrays of this movie ({type(e).__name__}: {e}); some files may still be uploading')
    md(61)
    a, b = st.columns(2)
    method = a.selectbox('method', OPTS, index=OPTS.index(5), format_func=METHOD.get, key='lc3_m')
    stokes = b.selectbox('input', ('I', 'IQU'), key='lc3_s')
    miss = [f'{run1(method, stokes, t)}: {status(run1(method, stokes, t))}' for t in TAGS if run1(method, stokes, t) not in T]
    if miss: st.caption(' | '.join(miss))
    plot(fig_lc_blur, c['movie'], method, stokes)


# ======================================================================================= Part 4: v3 against v2
V2 = 'ml/v2'                                                   # v2 test results of the runs on both datasets (stage_v3_ml.py)
MK4 = {1: 'o', 2: 's', 4: '^', 5: 'D'}
MK5 = {'pool': 'o', 'xattn': 's'}
SC4 = ['relL2 median', 'relL2 p90', 'relL2 only n≥1', 'flux err median', 'frames relL2<0.05', 'MAE [µJy/px]', '|ΔF| median [mJy]']
BAD = {'frames relL2<0.05': lambda x: 1 - x, 'R²': lambda x: 1 - x}     # scores where higher is better: compare the shortfall

def load_t1_v2(r):
    t = read_csv(f'{V2}/results/{r}/test_frames.csv')
    t['flux_err'] = np.abs(np.log(t.flux_pred.clip(1e-12) / t.flux_true.clip(1e-12)))
    if exists(f'{V2}/nb_cache/pix_{r}.csv'):
        px = read_csv(f'{V2}/nb_cache/pix_{r}.csv'); assert (px.g.to_numpy() == t.g.to_numpy()).all()
        t['mae'], t['zero'], t['dF'] = px.mae.to_numpy() * 1e6, px.zero.to_numpy() * 1e6, px.dF.to_numpy() * 1e3
    else: t['mae'] = t['zero'] = t['dF'] = np.nan
    return t

def scores2(d):
    row = {}
    for n in TGT:
        e = d[n + '_pred'] - d[n + '_true']
        row[(n, 'RMSE')] = np.sqrt(((10 ** d.logP_pred - 10 ** d.logP_true) ** 2).mean()) if n == 'logP' else np.sqrt((e ** 2).mean())
        row[(n, 'R²')] = 1 - (e ** 2).sum() / ((d[n + '_true'] - d[n + '_true'].mean()) ** 2).sum()
    return row

@lru_cache(None)
def tables_v3v2():
    R4 = [r for r in T1 if r in T and exists(f'{V2}/results/{r}/test_frames.csv')]
    with ThreadPoolExecutor(8) as ex:
        S2 = dict(zip(R4, ex.map(lambda r: scores1(load_t1_v2(r)), R4)))
    tab4 = pd.DataFrame({r: {(sc, v): (S2[r] if v == 'v2' else scores1(T[r]))[sc] for sc in SC4 for v in ('v2', 'v3')} for r in R4}).T
    tab4.columns = pd.MultiIndex.from_tuples(tab4.columns)
    P2 = task2()
    K4 = [k for k in SET2 if base2(*k) in P2 and exists(f'{V2}/results_params/{base2(*k)}_rP/pred_test.csv')]
    tab5 = pd.DataFrame({base2(*k): {c + (v,): x for v, d in (('v2', load_t2(*k, rp=f'{V2}/results_params')), ('v3', P2[base2(*k)]))
                                     for c, x in scores2(d).items()} for k in K4}).T
    if len(tab5):
        tab5.columns = pd.MultiIndex.from_tuples(tab5.columns); tab5 = tab5[[(n, m, v) for n in TGT for m in ('RMSE', 'R²') for v in ('v2', 'v3')]]
    return tab4, K4, tab5

def style_vs(tab, fmt):
    # colour each v3 cell by log2(error v3 / error v2), capped at a factor 2 either way
    def css(df):
        out = pd.DataFrame('', index=df.index, columns=df.columns)
        for c in df.columns:
            if c[-1] != 'v3': continue
            bad = BAD.get(c[-2], lambda x: x)
            q = np.log2(bad(df[c].astype(float)) / bad(df[c[:-1] + ('v2',)].astype(float)))
            for i, x in q.items():
                if np.isfinite(x): out.loc[i, c] = f'background-color: {mcolors.to_hex(plt.cm.RdYlGn_r(0.5 + 0.5 * np.clip(x, -1, 1)))}; color: black'
        return out
    return tab.style.apply(css, axis=None).format({c: fmt(c) for c in tab.columns}, na_rep='')

def log_ticks(a_):
    import matplotlib.ticker as mticker
    for x_ in (a_.xaxis, a_.yaxis):
        x_.set_major_locator(mticker.LogLocator(subs=(1, 2, 5))); x_.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'{v:g}'))
        x_.set_minor_formatter(mticker.NullFormatter())

def _diag(a_, v):
    v = v[np.isfinite(v)]
    if len(v):
        lo, hi = v.min() / 1.2, v.max() * 1.2; a_.plot([lo, hi], [lo, hi], c=INK, ls=':', lw=.8); a_.set_xlim(lo, hi); a_.set_ylim(lo, hi)

def fig_v3v2_t1():
    tab4 = tables_v3v2()[0]
    fig, ax = plt.subplots(1, len(SC4), figsize=(3.3 * len(SC4), 3.6))
    for a_, sc in zip(ax, SC4):
        for r in tab4.index:
            o, s, tag = parse1(r); c = TCOL[tag]
            a_.scatter(tab4.loc[r, (sc, 'v2')], tab4.loc[r, (sc, 'v3')], marker=MK4[o], s=36, edgecolors=c, facecolors=c if s == 'I' else 'none', lw=1.2)
        _diag(a_, tab4[[(sc, 'v2'), (sc, 'v3')]].to_numpy(float))
        if sc != 'frames relL2<0.05': a_.set_xscale('log'); a_.set_yscale('log'); log_ticks(a_)
        a_.set_title(sc, fontsize=9); a_.set_xlabel('v2', fontsize=8); a_.set_ylabel('v3', fontsize=8); a_.grid(alpha=.3, which='both'); a_.tick_params(labelsize=7)
    h = [Line2D([], [], ls='', marker=MK4[o], c='0.3', label=METHOD[o]) for o in OPTS] + \
        [Line2D([], [], ls='', marker='o', mfc=TCOL[t], mec=TCOL[t], label=TAG_LAB[t]) for t in TAGS] + [Line2D([], [], ls='', marker='o', mfc='none', mec='0.3', label='input IQU (open)')]
    fig.legend(handles=h, loc='upper center', ncol=len(h), fontsize=8, frameon=False)
    plt.tight_layout(rect=(0, 0, 1, 0.9)); return fig

def fig_v3v2_t2():
    _, K4, tab5 = tables_v3v2()
    fig, ax = plt.subplots(1, len(TGT), figsize=(3.4 * len(TGT), 3.6))
    for a_, n in zip(ax, TGT):
        for k in K4:
            arch, s, tag = k; c = TCOL[tag]; b = base2(*k)
            a_.scatter(tab5.loc[b, (n, 'RMSE', 'v2')], tab5.loc[b, (n, 'RMSE', 'v3')], marker=MK5[arch], s=40, edgecolors=c, facecolors=c if s == 'I' else 'none', lw=1.2)
        _diag(a_, tab5[[(n, 'RMSE', 'v2'), (n, 'RMSE', 'v3')]].to_numpy(float))
        a_.set_xscale('log'); a_.set_yscale('log'); log_ticks(a_); a_.grid(alpha=.3, which='both'); a_.tick_params(labelsize=7)
        a_.set_title({'inc': 'inc [deg]', 'a': 'spin a', 'th_spot': 'θ_spot [deg]', 'r_spot': 'r_spot [M]', 'logP': 'P [min]'}[n] + ': RMSE', fontsize=9)
        a_.set_xlabel('v2', fontsize=8); a_.set_ylabel('v3', fontsize=8)
    h = [Line2D([], [], ls='', marker=MK5[a], c='0.3', label=a) for a in MK5] + \
        [Line2D([], [], ls='', marker='o', mfc=TCOL[t], mec=TCOL[t], label=TAG_LAB[t]) for t in TAGS] + [Line2D([], [], ls='', marker='o', mfc='none', mec='0.3', label='input IQU (open)')]
    fig.legend(handles=h, loc='upper center', ncol=len(h), fontsize=8, frameon=False)
    plt.tight_layout(rect=(0, 0, 1, 0.9)); return fig


def page_v3v2():
    md('p4_1')
    with st.spinner('loading the v2 test results'):
        tab4, K4, tab5 = tables_v3v2()
    if not len(tab4):
        st.info('no v2 results online'); return
    st.caption(f'{len(tab4)} task-1 runs on both datasets')
    table(style_vs(tab4, lambda c: FMT1.get(c[0], '{:.3f}')))
    ratio = pd.DataFrame({sc: BAD.get(sc, lambda x: x)(tab4[(sc, 'v3')].astype(float)) / BAD.get(sc, lambda x: x)(tab4[(sc, 'v2')].astype(float)) for sc in SC4})
    ratio['data'] = [TAG_LAB[parse1(r)[2]] for r in ratio.index]
    st.caption('median over runs of error v3 / error v2 (for frames relL2<0.05: of 1 − share)')
    table(ratio.groupby('data', sort=False).median().style.format('×{:.2f}'))
    plot(fig_v3v2_t1)
    md('p4_2')
    if not len(K4):
        st.info('no v2 task-2 results online'); return
    st.caption(f'{len(K4)} task-2 settings on both datasets')
    table(style_vs(tab5, lambda c: '{:.4f}' if c[1] == 'R²' else '{:.3g}'))
    plot(fig_v3v2_t2)


# ======================================================================================= Part 5: hot spot or disk only
DET = 'ml/detect'                     # null_test.py: every task-1 network run on the disk-only movie B of each test movie
DET_BASE = {'lc_rms': 'light-curve rms / mean', 'excess_max': 'max excess over the median image'}

@lru_cache(None)
def det_runs():
    return tuple(r for r in T1 if exists(f'{DET}/{r}.csv'))

@lru_cache(None)
def det_score(run, level='movie'):
    """predicted spot share, columns A, B (+ row = movie row, has_n0): per movie Σ_t F̂_C / Σ_t F_in over the window,
    per frame F̂_C / F_in"""
    d = read_csv(f'{DET}/{run}.csv')
    if level == 'movie':
        g = d.groupby(['id', 'input']); s = (g.F_pred.sum() / g.F_in.sum()).unstack(); s['has_n0'] = True
    else:
        d['share'] = d.F_pred / d.F_in; s = d.pivot_table(index=['id', 'k'], columns='input', values='share').reset_index()
        s['has_n0'] = fra.has_n0.to_numpy()[mov.off.to_numpy()[[row_of_id[int(i)] for i in s.id]] + s.k.to_numpy()]
        s = s.set_index('id')
    s['row'] = [row_of_id[int(i)] for i in s.index]
    return s

@lru_cache(None)
def det_base(tag, stat):
    b = read_csv(f'{DET}/baseline_{tag}.csv'); return b.pivot(index='id', columns='input', values=stat)

def det_src(src, level='movie'):
    """'opt2_I_eht_n0' or 'base:<stat>:<tag>' (movies only) -> (A scores, B scores), same movie / frame order"""
    s = det_base(*src.split(':')[2:0:-1]) if src.startswith('base:') else det_score(src, level)
    return s.A.to_numpy(float), s.B.to_numpy(float)

def det_auc(a, b):
    r = pd.Series(np.r_[a, b]).rank().to_numpy()[:len(a)]
    return (r.sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))

def det_found(a, b, fa):
    """share of spot movies above the threshold that lets through a fraction fa of the disk-only movies"""
    thr = np.quantile(b, 1 - fa); return (a > thr).mean(), thr

def det_roc(a, b):
    x = np.r_[a, b]; y = np.r_[np.ones(len(a)), np.zeros(len(b))][np.argsort(-x, kind='mergesort')]
    return np.r_[0, np.cumsum(1 - y) / len(b)], np.r_[0, np.cumsum(y) / len(a)]

def det_table(stokes, level='movie'):
    rows = {}
    for tag in TAGS:
        for o in OPTS:
            r = run1(o, stokes, tag)
            if r not in det_runs(): continue
            s = det_score(r, level); a, b = det_src(r, level); thr = det_found(a, b, .01)[1]
            rows[(TAG_LAB[tag], METHOD[o])] = {'AUC': det_auc(a, b), 'found, 1 % false alarms': det_found(a, b, .01)[0],
                                               'found, 5 % false alarms': det_found(a, b, .05)[0]} | (
                {'found, 1 %: n≥1-only frames': (s.A[~s.has_n0] > thr).mean()} if level == 'frame' else {}) | {
                                               'spot share predicted, with spot (median)': np.median(a),
                                               'spot share predicted, disk only (median)': np.median(b),
                                               'spot share predicted, disk only (99th pct)': np.quantile(b, .99)}
        for k, lab in DET_BASE.items():
            if level == 'movie' and exists(f'{DET}/baseline_{tag}.csv'):
                a, b = det_src(f'base:{k}:{tag}')
                rows[(TAG_LAB[tag], f'no network: {lab}')] = {'AUC': det_auc(a, b), 'found, 1 % false alarms': det_found(a, b, .01)[0],
                                                              'found, 5 % false alarms': det_found(a, b, .05)[0]}
    t = pd.DataFrame(rows).T; t.index.names = ['data', 'detector']; return t

def _hist_ab(a_, a, b, lab, log=True):
    lo = max(min(np.quantile(a, .005), np.quantile(b, .005)), 1e-6) if log else min(a.min(), b.min())
    hi = max(a.max(), b.max())
    bins = np.geomspace(lo, hi * 1.01, 40) if log else np.linspace(lo, hi, 40)
    a_.hist(np.clip(b, lo, None), bins, color=GREY, alpha=.45, lw=0, label='disk only (B)')
    a_.hist(np.clip(a, lo, None), bins, color=SPOT, alpha=.55, lw=0, label='disk + spot (A)')
    a_.hist(np.clip(b, lo, None), bins, histtype='step', color=GREY, lw=1.2)
    a_.hist(np.clip(a, lo, None), bins, histtype='step', color=SPOT, lw=1.2)
    f1, thr = det_found(a, b, .01)
    a_.axvline(thr, c=INK, ls='--', lw=1)
    if log: a_.set_xscale('log')
    a_.set_yticks([]); a_.spines['left'].set_visible(False)
    a_.set_title(f'{lab}\nAUC {det_auc(a, b):.3f}, {100 * f1:.0f} % found at 1 % false alarms', fontsize=9)

def fig_det_hist(tag, stokes, level='movie'):
    """one panel per detector: its score on the 496 spot movies (orange) and on the same movies without the spot (grey);
    dashed: the threshold that lets 1 % of the disk-only movies through"""
    srcs = [(run1(o, stokes, tag), METHOD[o]) for o in OPTS if run1(o, stokes, tag) in det_runs()]
    if level == 'movie': srcs += [(f'base:{k}:{tag}', f'no network: {lab}') for k, lab in DET_BASE.items()]
    fig, ax = plt.subplots(2, 3 if level == 'movie' else 2, figsize=(13.5 if level == 'movie' else 9.6, 6.4))
    for a_, (s, lab) in zip(ax.flat, srcs):
        a, b = det_src(s, level); _hist_ab(a_, a, b, lab)
        a_.set_xlabel('predicted spot share of the total flux' if not s.startswith('base:') else lab, fontsize=8)
    for a_ in ax.flat[len(srcs):]: a_.axis('off')
    h, l = ax[0, 0].get_legend_handles_labels()
    unit = 'movies' if level == 'movie' else 'frames'
    fig.legend(h + [Line2D([], [], c=INK, ls='--', lw=1)], [f'{l[0]}, {unit}', f'{l[1]}, {unit}', '1 % false-alarm threshold'], loc='upper center', ncol=3, fontsize=8)
    plt.tight_layout(rect=(0, 0, 1, .94), h_pad=2); return fig

def fig_det_roc(stokes, level='movie'):
    """one panel per data version: share of spot movies found against the share of disk-only movies flagged (log x)"""
    tags = [t for t in TAGS if any(run1(o, stokes, t) in det_runs() for o in OPTS)]
    fig, ax = plt.subplots(1, len(tags), figsize=(3.6 * len(tags), 3.7), sharey=True, squeeze=False); ax = ax[0]
    for a_, t in zip(ax, tags):
        for o in OPTS:
            r = run1(o, stokes, t)
            if r in det_runs(): a_.plot(*det_roc(*det_src(r, level)), c=MCOL[o], lw=1.8, label=METHOD[o], drawstyle='steps-post')
        for (k, lab), ls in zip(DET_BASE.items(), ('--', ':')):
            if level == 'movie' and exists(f'{DET}/baseline_{t}.csv'): a_.plot(*det_roc(*det_src(f'base:{k}:{t}')), c=GREY, ls=ls, lw=1.4, label=lab, drawstyle='steps-post')
        a_.plot([1e-3, 1], [1e-3, 1], c=INK, ls=':', lw=.8)
        a_.set_xscale('log'); a_.set_xlim(1.5e-3 if level == 'movie' else 1e-4, 1); a_.set_ylim(0, 1.02); a_.grid(alpha=.5)
        a_.set_title(TAG_LAB[t], fontsize=10); a_.set_xlabel(f'disk-only {level}s flagged', fontsize=8)
        a_.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{100 * v:g} %'))
        a_.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{100 * v:.0f} %'))
    ax[0].set_ylabel(f'{level}s with spot found', fontsize=8)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=len(l), fontsize=8); plt.tight_layout(rect=(0, 0, 1, .88)); return fig

def fig_det_vs(o, stokes, params, level='movie', fa=.01, ncol=5):
    """per parameter: share of spot movies found (solid) and share of disk-only movies flagged (dotted) at the threshold
    with fa false alarms overall, one line per data version"""
    params = list(params); nr = -(-len(params) // ncol)
    fig, ax = plt.subplots(nr, ncol, figsize=(3.4 * ncol, 2.75 * nr + .8), squeeze=False, sharey=True)
    for t in TAGS:
        r = run1(o, stokes, t)
        if r not in det_runs(): continue
        s = det_score(r, level); thr = np.quantile(s.B, 1 - fa)
        for a_, p in zip(ax.flat, params):
            x = xval(p, s.row)
            a_.plot(*binned_agg(x, 100 * (s.A.to_numpy() > thr), 'mean', nb=6, min_n=15), c=TCOL[t], marker='o', ms=3.5, lw=1.8, label=TAG_LAB[t])
            a_.plot(*binned_agg(x, 100 * (s.B.to_numpy() > thr), 'mean', nb=6, min_n=15), c=TCOL[t], ls=':', lw=1.4)
    for a_, p in zip(ax.flat, params):
        a_.set_xlabel(xlab(p), fontsize=8); a_.set_ylim(-3, 103); a_.grid(alpha=.5)
    for a_ in ax.flat[len(params):]: a_.axis('off')
    for a_ in ax[:, 0]: a_.set_ylabel(f'% of {level}s', fontsize=8)
    h, l = ax.flat[0].get_legend_handles_labels()
    h += [Line2D([], [], c=MUTED, lw=1.8), Line2D([], [], c=MUTED, ls=':', lw=1.4)]; l += [f'{level}s with spot found', f'disk-only {level}s flagged']
    fig.legend(h, l, loc='upper center', ncol=len(l), fontsize=8)
    plt.tight_layout(rect=(0, 0, 1, 1 - .8 / (2.75 * nr + .8))); return fig

@lru_cache(None)
def det_ex():
    """example movies of the null test: id -> (first row in the ex arrays, T)"""
    ids = read_csv(f'{DET}/ex_movies.csv').id.astype(int).tolist(); Ts = [int(mov['T'][row_of_id[i]]) for i in ids]
    return dict(zip(ids, zip(np.r_[0, np.cumsum(Ts)[:-1]].astype(int).tolist(), Ts)))

def fig_det_example(movie_id, run, n_frames=7):
    """rows: the movie with the spot (A) and the network's spot; the same movie without the spot (B) and the network's spot.
    Network rows share one colour scale in Jy/px (the brightest true spot pixel), so a faint false spot looks faint."""
    o, s, tag = parse1(run); m, Tm, off, i0 = frames_of(movie_id); e0, _ = det_ex()[movie_id]
    A_, C_, PA = (x.astype(float) for x in npy_rows_multi((f'ml/test_arrays/{tag}/A.npy', f'ml/test_arrays/{tag}/C.npy',
                                                           f'ml/results/{run}/test_pred.npy'), i0, i0 + Tm))
    B_ = npy_rows(f'{DET}/ex/{tag}_B.npy', e0, e0 + Tm).astype(float); PB = npy_rows(f'{DET}/ex/{run}_CB.npy', e0, e0 + Tm).astype(float)
    d = read_csv(f'{DET}/{run}.csv'); d = d[d.id == movie_id]; dA, dB = d[d.input == 'A'], d[d.input == 'B']
    sA = MOV[tag].scale[m]; sB = float(dB.F_in.sum() / B_.sum((1, 2)).sum())          # Jy/px of the two movies' normalisation
    vC = float(C_.max()) * sA
    js = np.unique(np.linspace(0, Tm - 1, n_frames).round().astype(int))
    fig, ax = plt.subplots(4, len(js), figsize=(1.85 * len(js), 7.9), squeeze=False)
    for c, j in enumerate(js):
        ax[0, c].imshow(soft(A_[j, 0], A_[j, 0].max()).T, origin='lower', cmap='afmhot', vmin=0, vmax=1)
        ax[1, c].imshow(soft(PA[j] * sA, vC).T, origin='lower', cmap='afmhot', vmin=0, vmax=1)
        ax[2, c].imshow(soft(B_[j], B_[j].max()).T, origin='lower', cmap='afmhot', vmin=0, vmax=1)
        ax[3, c].imshow(soft(PB[j] * sB, vC).T, origin='lower', cmap='afmhot', vmin=0, vmax=1)
        for k, F in ((1, dA.F_pred.iloc[j]), (3, dB.F_pred.iloc[j])):
            ax[k, c].text(3, 123, f'{1e3 * F:.0f} mJy' if abs(F) >= 1e-3 else f'{1e3 * F:.1f} mJy', color='white', fontsize=7, va='top')
        ax[0, c].set_title(f'{fra.t_min.iloc[off + j]:.0f} min', fontsize=8, loc='center')
    for k, lab in enumerate(['disk + spot (A)', 'network: spot', 'disk only (B)', 'network: spot']): ax[k, 0].set_ylabel(lab, fontsize=8, color=INK)
    for a_ in ax.flat: a_.set_xticks([]); a_.set_yticks([]); [sp.set_visible(False) for sp in a_.spines.values()]
    fig.suptitle(f'{METHOD[o]}, input {s}, {TAG_LAB[tag]}: test movie {movie_id}, log R {mov.logR[m]:+.2f}, '
                 f'true spot flux up to {1e3 * fra.FC.iloc[off:off + Tm].max():.0f} mJy', fontsize=9.5, x=.01, ha='left')
    plt.tight_layout(); return fig


def page_detect():
    st.markdown('## Hot spot or disk only')
    st.markdown(
        'Every test movie exists twice: the disk with the hot spot (A), and the same disk, frames and turbulence without it (B). '
        'Every task-1 network was run on both. The score is the spot share the network predicts: its spot flux divided by '
        'the observed flux, per frame or summed over the movie. A threshold on the score is set so that 1 % (or 5 %) of the '
        'disk-only movies or frames are flagged, and the table gives the share of the real ones found at that setting. '
        'AUC is the chance that a random case with a spot scores higher than a random one without.\n\n'
        'Per movie, two detectors without a network set the bar: the rms of the light curve, and the largest excess of any '
        'frame over the median image of the movie (a moving bright patch).')
    if not det_runs():
        st.info('the null-test results are not online yet'); return
    a, b = st.columns([1, 2])
    stokes = a.radio('input', ('I', 'IQU'), horizontal=True, key='dt_s')
    level = b.radio('decide per', ('movie', 'frame'), horizontal=True, key='dt_l',
                    format_func={'movie': 'movie (all window frames)', 'frame': 'single frame'}.get)
    tab = det_table(stokes, level)
    pct = {c: '{:.1%}' for c in tab.columns if c.startswith('found')}
    table(tab.style.format(pct | {'AUC': '{:.4f}'} | {c: '{:.4f}' for c in tab.columns if c.startswith('spot share')}, na_rep=''))
    if level == 'frame':
        st.caption('Frame level: the late frames hold only lensed (n ≥ 1) light, often a few percent of the spot\'s peak; '
                   '"n≥1-only frames" is the share of those found at the 1 % threshold. The two detectors without a network '
                   'work on whole movies and are left out here.')
    st.markdown('### The two score distributions')
    tag = st.selectbox('data', TAGS, format_func=TAG_LAB.get, key='dt_t')
    plot(fig_det_hist, tag, stokes, level)
    st.markdown('### Found against flagged, every data version')
    plot(fig_det_roc, stokes, level)
    st.markdown('### Where detection fails')
    st.caption(f'Threshold at 1 % false alarms over all disk-only {level}s. Per parameter bin, solid lines show the share of '
               f'{level}s with a spot that are found; dotted lines show the share of disk-only {level}s flagged (1 % on average).')
    a, b = st.columns([1, 3])
    o = a.selectbox('method', OPTS, index=OPTS.index(2), format_func=METHOD.get, key='dt_o')
    params = b.multiselect('parameters', list(XPAR), default=['logR', 'share', 'inc', 'a', 'r_spot', 'th_spot', 'diam', 'sigma', 'FB0', 'P_min'],
                           format_func=xlab, key='dt_p')
    if params: plot(fig_det_vs, o, stokes, tuple(params), level)
    st.markdown('### One movie with and without the spot')
    st.caption('The network rows share one colour scale, set by the brightest true spot pixel, so a faint false spot looks faint. '
               'The number in each panel is the spot flux predicted in that frame. The examples span the range of log R, '
               'the spot-to-disk flux ratio.')
    ex = list(det_ex())
    a, b = st.columns([2, 1])
    mid = a.select_slider('example movie (by log R)', options=ex, value=ex[len(ex) // 2], format_func=MOVIE_LAB.get, key='dt_m')
    runs = [r for r in det_runs() if parse1(r)[2] == tag and parse1(r)[1] == stokes]
    run = b.selectbox('network', runs, index=next((i for i, r in enumerate(runs) if parse1(r)[0] == o), 0), key='dt_r')
    try:
        plot(fig_det_example, mid, run)
    except Exception as e:
        st.info(f'could not read this example ({type(e).__name__}); its files may still be uploading')


def page_reading():
    md('reading')


PAGES = {'ML · overview and runs': page_overview, 'ML 1 · primary/secondary images & DPA': page_seg, 'ML 1 · task 1 scores (relL2)': page_scores,
         'ML 1 · task 1 movies, angles and parameters': page_movies, 'ML 2 · task 2 parameters': page_task2, 'ML 3 · blurred movies': page_blur,
         'ML 4 · v3 against v2': page_v3v2, 'ML 5 · hot spot or disk only': page_detect,
         'ML · reading of the results': page_reading}
