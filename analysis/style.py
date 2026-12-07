"""Shared plotting style for all data figures (Times/STIX, exact print widths, one palette)."""
import matplotlib as mpl

COL = 3.25      # ICML column width (in)
FULL = 6.75     # ICML text width (in)

OURS = 'ours'
NAME = {
    'ours': r'DarbouxAdam (ours)',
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
    'ours': 'DarbouxAdam', 'rsgd_e': 'RSGD-E', 'rsgd_l': 'RSGD-L', 'lieadam': 'LieAdam', 'tri': 'Triangular',
    'expo': 'Exp. coord.', 'cayley': 'Cayley coord.', 'penalty': 'Penalty', 'adam': 'Adam',
}
COLOR = {
    'ours': '#0b8a3c', 'rsgd_e': '#2f6fd0', 'rsgd_l': '#7fa7e6', 'lieadam': '#8e5ab5', 'tri': '#e09f3e',
    'expo': '#c0392b', 'cayley': '#d96b8a', 'penalty': '#9c6b4e', 'adam': '#7a7a7a',
    'ours_noprec': '#7fc99a', 'ours_scalar': '#a8dcb8', 'ours_geo': '#4fae74', 'ours_cayley': '#c9ead3',
    'ours_nomom': '#2e6b45', 'ours_elem': '#b9e2c6',
}
MARK = {'ours': 'o', 'rsgd_e': 's', 'rsgd_l': 'v', 'lieadam': 'D', 'tri': '^', 'expo': 'P', 'cayley': 'X',
        'penalty': '<', 'adam': '>'}
ORDER = ['adam', 'penalty', 'cayley', 'expo', 'tri', 'rsgd_l', 'lieadam', 'rsgd_e', 'ours']


def setup():
    mpl.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
        'axes.linewidth': 0.6, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
        'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
        'axes.spines.top': False, 'axes.spines.right': False,
        'lines.linewidth': 1.2, 'legend.frameon': False,
        'savefig.bbox': 'tight', 'savefig.pad_inches': 0.01, 'pdf.fonttype': 42,
        'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5,
    })


def panel_label(ax, s):
    ax.set_title(s, loc='left', fontweight='bold', pad=3)
