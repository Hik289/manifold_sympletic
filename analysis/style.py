"""Shared plotting style for all data figures (Times/STIX, exact print widths, one palette)."""
import matplotlib as mpl

COL = 3.25      # ICML column width (in)
FULL = 6.75     # ICML text width (in)

OURS = 'ours'
NAME = {
    'ours': r'SymplecticAdam (ours)',
    'rsgd_e': 'Riemannian SGD (Euclidean)',
    'rsgd_l': 'Riemannian SGD (left-inv.)',
    'lieadam': 'Lie-algebra Adam',
    'tri': 'Triangular factors',
    'expo': 'Exponential coord.',
    'cayley': 'Cayley coord.',
    'penalty': 'Adam + penalty',
    'adam': 'Unconstrained Adam',
    'ours_noprec': 'no Lyapunov preconditioner',
    'ours_scalar': 'one second moment',
    'ours_geo': 'geodesic step',
    'ours_cayley': 'Cayley step',
    'ours_nomom': 'no momentum',
    'ours_elem': 'entrywise second moment',
}
SHORT = {
    'ours': 'SymplecticAdam', 'rsgd_e': 'RSGD-E', 'rsgd_l': 'RSGD-L', 'lieadam': 'LieAdam', 'tri': 'Triangular',
    'expo': 'Exp. coord.', 'cayley': 'Cayley coord.', 'penalty': 'Adam + penalty', 'adam': 'Adam',
}
# One hue family per kind of method: gray for the unconstrained methods, warm colors for the parametrizations,
# cool colors for the Riemannian methods, green for SymplecticAdam (thick line, drawn on top).
COLOR = {
    'adam': '#8f8f8f', 'penalty': '#b8a07e',
    'cayley': '#e3a21a', 'expo': '#ec7c30', 'tri': '#d64550',
    'rsgd_l': '#8fbbe8', 'lieadam': '#8a6fd1', 'rsgd_e': '#2c64b5',
    'ours': '#138a3d',
    'ours_noprec': '#6fc27f', 'ours_scalar': '#a8dcb8', 'ours_geo': '#4fae74', 'ours_cayley': '#c9ead3',
    'ours_nomom': '#2e6b45', 'ours_elem': '#b9e2c6',
}
MARK = {'ours': 'o', 'rsgd_e': 's', 'rsgd_l': 'v', 'lieadam': 'D', 'tri': '^', 'expo': 'P', 'cayley': 'X',
        'penalty': '<', 'adam': '>'}
ORDER = ['adam', 'penalty', 'cayley', 'expo', 'tri', 'rsgd_l', 'lieadam', 'rsgd_e', 'ours']


def line(m, **kw):
    """Line style of a method: thin family-colored lines for the other methods, a thick green line on top for ours."""
    if m == 'ours':
        d = dict(color=COLOR[m], lw=1.9, marker='o', ms=3.2, mec='white', mew=0.45, zorder=10)
    elif m == 'ours_noprec':
        d = dict(color=COLOR[m], lw=1.25, ls=(0, (3.2, 1.4)), marker='o', ms=2.7, mfc='white', mew=0.8, zorder=8)
    else:
        d = dict(color=COLOR[m], lw=0.95, marker=MARK.get(m, 'o'), ms=2.6, mec='white', mew=0.3, zorder=3)
    d.update(kw)
    return d


def setup():
    mpl.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5,
        'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7,
        'axes.linewidth': 0.6, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
        'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
        'axes.spines.top': False, 'axes.spines.right': False,
        'lines.linewidth': 1.2, 'legend.frameon': False,
        'savefig.bbox': 'tight', 'savefig.pad_inches': 0.01, 'pdf.fonttype': 42,
        'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': '#ebebeb', 'grid.linewidth': 0.55,
    })


def save(fig, stem, width, dpi=250, tol=0.002):
    """Save `stem`.pdf/.png so that the cropped figure is exactly `width` inches wide.

    The PDF is included at this width in the paper, so every font prints at its nominal size.  The canvas is
    widened or narrowed until the tight bounding box (plus the pad) has the requested width; axes stretch,
    text keeps its size."""
    pad = mpl.rcParams['savefig.pad_inches']
    target = width - 2 * pad
    for _ in range(12):
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        if abs(bb.width - target) < tol:
            break
        w, h = fig.get_size_inches()
        fig.set_size_inches(w + (target - bb.width), h)
    fig.savefig(stem + '.pdf')
    fig.savefig(stem + '.png', dpi=dpi)


def panel_label(ax, s):
    """Panel title: the tag '(a)' in bold, the rest in the regular weight."""
    import re
    m = re.match(r'^\(([a-z])\)\s*(.*)$', s)
    if m:
        s = r'$\mathbf{(' + m.group(1) + r')}$  ' + m.group(2)
    ax.set_title(s, loc='left', pad=4, fontsize=8.2, color='#1c1c1c')
