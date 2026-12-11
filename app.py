"""Streamlit viewer for the ipole_abc dataset v3 (port of viewer.ipynb in ipole_abc_dataset_v3) and its ML results (ml.py).

Data: a private Hugging Face dataset repo (HF_REPO, read with HF_TOKEN) with dataset/ and ml/ as staged in hf_stage_v3/.
For local testing set ABC_DATA_DIR to a folder with the same layout instead (e.g. hf_stage_v3/).
"""
import ast, io
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from scipy.ndimage import gaussian_filter
import streamlit as st
from huggingface_hub.errors import EntryNotFoundError
from store import fetch

st.set_page_config(page_title='ipole_abc movies v3', layout='wide')

FOV = 32.0                                         # M
EXT = [-FOV / 2, FOV / 2, -FOV / 2, FOV / 2]
PIX = FOV / 128                                    # M per pixel
BEAMS = {'none': 0, 'BHEx': 6.0 / 5.19, 'ngEHT': 8 / 3, 'EHT': 4.0}    # FWHM [M] (BHEx: 6 uas)

# varied parameters: key, label, lo, hi of the prior, slider stops
PARAMS = {
    'black hole / viewer': [('a', 'spin a', -0.99, 0.99, 'lin'), ('inc', 'inc [deg]', 120, 179, 'lin')],
    'disk': [('ne5', 'ne5 [cm^-3]', 1e5, 1e7, 'log'), ('th5', 'Theta_e5', 5, 30, 'log'), ('b5', 'B5 [G]', 3, 30, 'log'),
             ('ne_slope', 'ne slope', -1.5, -1, 'lin')],
    'field': [('w_t', 'w_t', 0, 0.1, 'lin'), ('f_v', 'f_v', 0.5, 1, 'lin')],
    'hot spot': [('r_spot', 'r_spot [M]', 3, 7, 'lin'), ('th_spot', 'th_spot [deg]', 60, 120, 'lin'),
                 ('diam', 'diam [M]', 2, 4, 'lin'), ('K', 'K (x Kepler)', 0.1, 1.2, 'lin'), ('f_n', 'f_n', 1, 50, 'log'),
                 ('f_T', 'f_T', 1, 50, 'log'), ('f_B', 'f_B', 1, 50, 'log'), ('n_on', 'n_on', 8, 12, 'int')],
    'timeline': [('n_pre', 'n_pre', 1, 3, 'int'), ('nf', 'nf', 10, 20, 'int'), ('cadence_min', 'cadence [min]', 1, 44, 'log')],
    'disk noise (GRF)': [('lam', 'lam', 1, 10, 'log'), ('tau', 'tau', 0.5, 2, 'log'), ('r12', 'r12', 0.03, 0.2, 'log'),
                         ('pitch', 'pitch [deg]', 10, 40, 'lin'), ('w_pat', 'w_pat', 0.01, 0.2, 'log'),
                         ('sigma', 'sigma', 0.1, 0.5, 'lin')],
}
COLUMNS = [['black hole / viewer', 'disk', 'field'], ['hot spot'], ['disk noise (GRF)', 'timeline']]
RESULTS = {'derived': [('r_isco', 'r_ISCO [M]'), ('P_min', 'period [min]'), ('b_slope', 'B slope'),
                       ('spot_cut_frac', 'spot cut frac')],
           'flux (230 GHz)': [('FA_mean', '&lt;F_A&gt; [Jy]'), ('FC_mean', '&lt;F_C&gt; [Jy]'), ('share', 'share'),
                              ('FB0', 'smooth F_B [Jy]'), ('R', 'R = &lt;F_C&gt;/F_B')]}
ALL = [k for rows in PARAMS.values() for k, *_ in rows] + [k for rows in RESULTS.values() for k, _ in rows]
DEFAULT = ['a', 'inc', 'ne5', 'th5', 'b5', 'ne_slope', 'r_spot', 'th_spot', 'diam', 'K', 'f_n', 'f_T', 'f_B', 'FA_mean', 'share']
LOG = {k for rows in PARAMS.values() for k, _, _, _, kind in rows if kind == 'log'} | {'P_min', 'FC_mean', 'share', 'FB0', 'R'}
DISCRETE = {'n_pre', 'n_on', 'nf'}
SAFE = (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.BitAnd, ast.BitOr,
        ast.UnaryOp, ast.USub, ast.Not, ast.Compare, ast.cmpop, ast.Name, ast.Load, ast.Constant)


@st.cache_data
def load_params():
    return pd.concat([pd.read_csv(fetch(f'dataset{d}/dataset_params.csv'), low_memory=False).drop(columns=['cmd'])
                      for d in ('', '/disk')], ignore_index=True)


@st.cache_data(max_entries=8)
def load_movie(has_spot, mid):
    with np.load(fetch(f"dataset{'' if has_spot else '/disk'}/samples/{mid}.npz")) as d:
        return {k: d[k] for k in ('A', 'B', 'C', 'FA', 'FB', 'FC', 't_min', 'n0_on')}


def stops(lo, hi, kind):
    if kind == 'int':
        return np.arange(lo, hi + 1)
    if kind == 'log':
        return np.geomspace(lo, hi, 101)
    step = 10.0**np.floor(np.log10((hi - lo) / 100))
    return np.linspace(lo, hi, round((hi - lo) / step) + 1)


def params_html(r):
    table = {g: [(k, lab) for k, lab, *_ in rows] for g, rows in PARAMS.items()} | RESULTS
    cols = []
    for g, rows in table.items():
        tr = ''.join(f'<tr><td style="padding:0 8px 0 0">{lab}</td><td style="text-align:right"><b>{float(r[k]):.4g}</b></td></tr>'
                     for k, lab in rows)
        cols.append(f'<div style="margin-right:28px"><div style="font-weight:bold;border-bottom:1px solid #999">{g}</div>'
                    f'<table style="font-size:12px">{tr}</table></div>')
    return '<div style="display:flex;flex-wrap:wrap;align-items:flex-start">' + ''.join(cols) + '</div>'


def blurred(M, beam):
    if not BEAMS[beam]:
        return M
    sig = BEAMS[beam] / (2 * np.sqrt(2 * np.log(2))) / PIX
    return gaussian_filter(M, sigma=(0, sig, sig), mode='constant', truncate=4.0)


@st.cache_data(max_entries=64)
def movie_png(has_spot, mid, scale, stokes, log, beam, panel=1.25):
    d = load_movie(has_spot, mid)
    rows = [('A', d['A'], d['FA']), ('B', d['B'], d['FB']), ('C', d['C'], d['FC'])] if has_spot else [('A = B', d['B'], d['FB'])]
    rows = [(name, blurred(M[:, stokes], beam), F) for name, M, F in rows]
    t, on, nf = d['t_min'], d['n0_on'], len(d['t_min'])
    if stokes == 0:
        cmap = 'afmhot'
        vmax_all = max(M.max() for _, M, _ in rows)
        def norm(img):
            v = vmax_all if scale == 'shared' else img.max()
            return LogNorm(v * 1e-3, v, clip=True) if log else Normalize(0, v)
    else:                                          # Q, U: signed, symmetric diverging scale
        cmap = 'RdBu_r'
        vmax_all = max(abs(M).max() for _, M, _ in rows)
        def norm(img):
            v = vmax_all if scale == 'shared' else abs(img).max()
            return Normalize(-v, v)
    fig, ax = plt.subplots(len(rows), nf, figsize=(panel * nf, panel * len(rows) + 0.4), squeeze=False,
                           gridspec_kw=dict(wspace=0.03, hspace=0.03))
    for i, (name, M, F) in enumerate(rows):
        nrm = norm(M)
        for k in range(nf):
            a = ax[i, k]
            a.imshow(M[k].T, origin='lower', extent=EXT, cmap=cmap, norm=nrm, interpolation='nearest')
            a.set_xticks([]); a.set_yticks([])
            if stokes == 0:
                a.text(0.03, 0.03, f'{F[k]:.2f}', color='w', fontsize=7, transform=a.transAxes)
            if i == 0:
                a.set_title(f'{k}: {t[k]:.0f} min', fontsize=8, color='red' if on[k] else 'k')
        ax[i, 0].set_ylabel(name, fontsize=12, rotation=0, labelpad=12 + 8 * (len(name) > 1), va='center')
    fig.suptitle(f'{"spot" if has_spot else "disk-only"} movie {mid}   Stokes {"IQU"[stokes]}   '
                 f'({scale} scale{", log" if log and stokes == 0 else ""})   blur: {beam}', fontsize=11, y=1.0 if has_spot else 1.15)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    return buf.getvalue()


@st.cache_data(max_entries=16)
def corner_png(has_spot, cols, bins, panel=1.15):
    df = load_params()
    df = df[df.in_10k & (df.has_spot == has_spot)]
    n = len(cols)
    X = {c: np.log10(df[c].astype(float)) if c in LOG else df[c].astype(float) for c in cols}
    lab = {c: f'log10 {c}' if c in LOG else c for c in cols}
    E = {c: np.arange(X[c].min() - 0.5, X[c].max() + 1.5) if c in DISCRETE else np.histogram_bin_edges(X[c], bins)
         for c in cols}
    fig, ax = plt.subplots(n, n, figsize=(panel * n, panel * n), squeeze=False, gridspec_kw=dict(wspace=0.06, hspace=0.06))
    for i, ci in enumerate(cols):
        for j, cj in enumerate(cols):
            a = ax[i, j]
            if j > i:
                a.axis('off'); continue
            if i == j:
                a.hist(X[ci], E[ci], color='C0', alpha=0.75)
                a.set_yticks([])
            else:
                a.hist2d(X[cj], X[ci], [E[cj], E[ci]], cmap='inferno')   # black = empty bin
                a.set_ylim(E[ci][0], E[ci][-1])
            a.set_xlim(E[cj][0], E[cj][-1])
            a.tick_params(labelsize=6)
            if i < n - 1: a.set_xticklabels([])
            else: a.set_xlabel(lab[cj], fontsize=8)
            if j > 0 or i == 0: a.set_yticklabels([])
            else: a.set_ylabel(lab[ci], fontsize=8)
    fig.suptitle(f'{len(df)} movies', fontsize=12, y=0.92)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    return buf.getvalue()


def safe_query(d, q):
    """d.query(q) for columns, numbers and comparisons only: the box is open to app users and a full pandas query can run code"""
    for n in ast.walk(ast.parse(q, mode='eval')):
        if not isinstance(n, SAFE) or (isinstance(n, ast.Name) and n.id not in d):
            raise ValueError('use only columns, numbers and comparisons')
    return d.query(q)


def matching(df, spot, picked, ranges, q):
    m = df.in_10k.copy() if picked else pd.Series(True, df.index)
    if spot != 'any':
        m &= df.has_spot == (spot == 'with')
    for k, (lo, hi) in ranges.items():
        m &= df[k].between(lo, hi)
    return safe_query(df[m], q.strip()) if q.strip() else df[m]


def reset():
    for k in [k for k in st.session_state if k.startswith('rng_')]:
        del st.session_state[k]
    st.session_state.spot, st.session_state.query = 'any', ''


def viewer():
    st.markdown(
        '**A** = noisy disk + spot, **B** = noisy disk, **C** = spot; disk-only movies have one row (A = B). Frame titles: time in '
        'minutes; a **red** title marks the n=0 window. Number in a panel = Stokes I flux [Jy] of the unblurred image. Images: '
        '128 x 128 px over 32 M (1 M = 5.19 uas), x to the right, y up. Blur: circular Gaussian beam, FWHM 6 uas = 1.16 M (BHEx), 8/3 M (ngEHT) or 4 M (EHT).')
    df = load_params()
    c1, c2 = st.columns([1, 2])
    spot = c1.radio('hot spot', ['any', 'with', 'without'], horizontal=True, key='spot')
    picked = c2.checkbox('only the selected 5k + 5k (in_10k)', value=True, key='picked')
    q = st.text_input('query', key='query', placeholder='-0.99 < a < -0.9 and lam > 3',
                      help='Exact bounds or columns without a slider, e.g. id == 1234, spot_cut_frac > 0.1, share > 0.3')
    ranges = {}
    with st.expander('parameter constraints (a hot spot slider away from its full range drops the disk-only movies)'):
        for col, groups in zip(st.columns(3), COLUMNS):
            for g in groups:
                col.markdown(f'**{g}**')
                for k, lab, lo, hi, kind in PARAMS[g]:
                    v = stops(lo, hi, kind).tolist()
                    r = col.select_slider(lab, v, (v[0], v[-1]), format_func=lambda x: f'{x:.4g}', key=f'rng_{k}')
                    if r != (v[0], v[-1]):
                        ranges[k] = r
    c1, c2, c3, c4, c5 = st.columns(5)
    stokes = 'IQU'.index(c1.radio('Stokes', ['I', 'Q', 'U'], horizontal=True))
    scale = c2.radio('scale', ['shared', 'per row'], horizontal=True)
    log = c3.checkbox('log (3 decades)', disabled=stokes != 0)
    beam = c4.radio('blur', list(BEAMS), horizontal=True)
    c5.button('reset constraints', on_click=reset)

    try:
        sel = matching(df, spot, picked, ranges, q)
    except Exception as e:
        st.error(f'bad query: {e}'); return
    if not len(sel):
        st.warning('no movie matches'); return
    key = (spot, picked, q, tuple(sorted(ranges.items())))
    if st.session_state.get('filters') != key:
        st.session_state.filters, st.session_state.movie = key, 0
    i = st.slider('movie', 0, len(sel) - 1, key='movie') if len(sel) > 1 else 0
    r = sel.iloc[i]
    has_spot, mid = bool(r.has_spot), int(r.id)
    st.caption(f'{len(sel)} movies match; showing {i}: {"spot" if has_spot else "disk-only"} movie {mid}')
    st.html(params_html(r))
    with st.spinner(f'loading movie {mid}'):
        try:
            png = movie_png(has_spot, mid, scale, stokes, log, beam)
        except (FileNotFoundError, EntryNotFoundError):
            st.info(f'movie {mid} is not online'); return
    st.image(png, width='stretch')


def distributions():
    st.markdown('Selected 5k movies of one set. Diagonal: histogram of each parameter; below it: 2-D histograms of every pair '
                '(inferno: black = no movies, yellow = most). Log-uniform parameters and the flux ratios are shown as log10. '
                'Parameters that do not vary in the set are left out.')
    with st.form('corner'):
        has_spot = st.radio('movies', ['spot', 'disk-only'], horizontal=True) == 'spot'
        cols = st.multiselect('parameters', ALL, default=DEFAULT)
        bins = st.slider('bins', 10, 60, 30, step=5)
        go = st.form_submit_button('plot', type='primary')
    if go or 'corner_cols' in st.session_state:
        if go:
            st.session_state.corner_cols, st.session_state.corner_bins, st.session_state.corner_spot = cols, bins, has_spot
        df = load_params()
        d = df[df.in_10k & (df.has_spot == st.session_state.corner_spot)]
        cols = [c for c in ALL if c in st.session_state.corner_cols and d[c].nunique() > 1]
        if len(cols) < 2:
            st.warning('select at least 2 parameters'); return
        with st.spinner('plotting'):
            png = corner_png(st.session_state.corner_spot, tuple(cols), st.session_state.corner_bins)
            st.image(png, width=int.from_bytes(png[16:20], 'big') // 2)      # 200 dpi shown at the 100-dpi size


st.title('ipole_abc ADAF hot-spot movies (v3)')
st.caption('Sgr A*, 230 GHz, Kerr; A = noisy disk + hot spot, B = noisy disk, C = hot spot only; plus disk-only movies.')
ML_PAGES = ['ML · overview and runs', 'ML 1 · primary/secondary images & DPA', 'ML 1 · task 1 scores (relL2)', 'ML 1 · task 1 movies, angles and parameters',
            'ML 2 · task 2 parameters', 'ML 3 · blurred movies', 'ML 4 · hot spot or disk only',
            'ML · reading of the results']   # = ml.PAGES (ml is imported on first visit)
page = st.sidebar.radio('page', ['Movie viewer', 'Parameter distributions'] + ML_PAGES)
if page == 'Movie viewer':
    viewer()
elif page == 'Parameter distributions':
    distributions()
else:
    with st.spinner('loading the ML results (first visit only)'):
        import ml
    ml.PAGES[page]()
