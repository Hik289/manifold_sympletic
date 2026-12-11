"""Figure 1: one step of the optimizer on a symplectic weight, drawn as matrix tiles.

Top row: the four computations of a step.  Bottom row: the state carried between steps (the output covariance and
the moments of Hamiltonians).  Every tile shows the entries of one small instance with n = 2, so the tiles are
4 x 4 matrices split into position and momentum blocks: dark cells are large positive entries, medium cells large
negative entries and light cells small entries.  Symmetric matrices therefore look symmetric, J shows its two
identity blocks, the rotation part has equal diagonal blocks and the squeeze part opposite ones.  Math is set by
LaTeX in the fonts of the paper (newtx); titles are Arial.  The figure contains no result data.

Writes figures/main_figure.pdf (paper) and figures/main_figure.png (README).
"""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import ArrowStyle, Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from scipy.linalg import eigh, expm

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'figures')
FONT_DIR = '/System/Library/Fonts/Supplemental'
for _name in ('Arial.ttf', 'Arial Bold.ttf', 'Arial Italic.ttf'):
    if os.path.exists(os.path.join(FONT_DIR, _name)):
        font_manager.fontManager.addfont(os.path.join(FONT_DIR, _name))

INK, MUTED, SOFT = '#1f2933', '#6b7785', '#9aa5b1'
FLOW = '#41536b'             # computation arrows


class Hue:
    """title: panel title; edge: panel border; dark/mid/light: tile cells (large positive, large negative, small);
    bg: panel fill; line: border of the white cards."""

    def __init__(self, title, edge, dark, mid, light, bg, line):
        self.title, self.edge, self.dark, self.mid, self.light, self.bg, self.line = \
            title, edge, dark, mid, light, bg, line


BLUE = Hue('#1d4f9c', '#4a7fd6', '#3d7ad8', '#9cbff0', '#e1ecfb', '#f7faff', '#cfe0f7')
ORANGE = Hue('#a0520c', '#e48a32', '#ec9141', '#f6c896', '#fdebd6', '#fffaf4', '#f5dcc0')
GREEN = Hue('#166b45', '#3a9e6f', '#3aa673', '#9bd5b5', '#ddf1e6', '#f6fcf8', '#c9e7d6')
PURPLE = Hue('#4f2f9a', '#8461d8', '#8a63db', '#c8b4f2', '#eee6fd', '#fbf9ff', '#ddd1f7')
GREY = Hue('#3a4450', '#7d8896', '#5d6977', '#b3bcc7', '#e9edf1', '#f8f9fa', '#dde2e7')

W, H = 6.75, 2.10           # inches: drawn at its printed size, so every font prints at its nominal size
TS = 0.205                  # side of a tile
OPW = 0.075                 # width of an operator slot
TITLE, SUB, LABEL, OP, FORM, SMALL, LEG = 7.1, 6.3, 7.3, 7.4, 7.2, 5.8, 6.4
K, P = r'\mathfrak k', r'\mathfrak p'

mpl.rcParams.update({
    'font.family': 'Arial', 'font.size': 7, 'pdf.fonttype': 42, 'text.color': INK,
    'text.latex.preamble': r'\usepackage{amsmath}\usepackage{newtxtext}\usepackage{newtxmath}',
})


# ---------------------------------------------------------------------------------------------- small instance
def instance():
    """The matrices of one step for n = 2, with inputs in squeezed coordinates (large positions, small momenta)."""
    rng = np.random.default_rng(11)
    n = 2
    Z, I = np.zeros((n, n)), np.eye(n)
    J = np.block([[Z, I], [-I, Z]])

    def sym(A):
        return (A + A.T) / 2

    S = expm(0.55 * J @ sym(rng.normal(size=(2 * n, 2 * n))))
    d = np.array([1.7, 1.2, 0.6, 0.45])
    A = rng.normal(size=(2 * n, 2 * n))
    Cin = np.diag(d) @ (A @ A.T / (2 * n) + 0.6 * np.eye(2 * n)) @ np.diag(d)
    X = rng.multivariate_normal(np.zeros(2 * n), Cin, size=3)
    Y = X @ expm(0.4 * J @ sym(rng.normal(size=(2 * n, 2 * n)))).T
    G = (X @ S.T - Y).T @ X / len(X)
    F = sym(J.T @ G @ S.T)
    C0 = S @ Cin @ S.T
    C = C0 + 0.05 * np.trace(C0) / (2 * n) * np.eye(2 * n)
    lam, O = eigh(C)
    Ht = O @ ((O.T @ (2 * F) @ O) / (lam[:, None] + lam[None, :])) @ O.T
    Hk, Hp = (Ht - J @ Ht @ J) / 2, (Ht + J @ Ht @ J) / 2
    Mprev = 0.7 * Ht + 0.6 * np.std(Ht) * sym(rng.normal(size=(2 * n, 2 * n)))
    M = 0.9 * Mprev + 0.1 * Ht
    U = Hk / np.sqrt(np.mean(Hk ** 2)) + Hp / np.sqrt(np.mean(Hp ** 2))
    E = expm(-0.12 * J @ U)
    return dict(S=S, ST=S.T, J=J, JT=J.T, G=G, F=F, C=C, Cin=Cin, H=Ht, Hk=Hk, Hp=Hp, Mprev=Mprev, M=M, E=E,
                S1=E @ S)


def levels(M, small=0.4, floor=0.12):
    """0: small entry, 1: large negative, 2: large positive."""
    a = np.abs(M)
    t = max(np.quantile(a, small), floor * a.max())
    return np.where(a <= t, 0, np.where(M > 0, 2, 1))


FLOOR = {'E': 0.3, 'J': 0.5, 'JT': 0.5}     # the flow is close to the identity: show only its large entries


# ---------------------------------------------------------------------------------------------- drawing kit
class Canvas:
    def __init__(self):
        self.fig = plt.figure(figsize=(W, H))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, H)
        self.ax.axis('off')
        self.r = self.fig.canvas.get_renderer()

    def text(self, x, y, s, size, color=INK, ha='center', va='center', weight='normal', z=8, tex=False, **kw):
        return self.ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, zorder=z,
                            usetex=tex, **kw)

    def math(self, x, y, s, size, color=INK, ha='center', va='center', z=8, **kw):
        return self.text(x, y, s, size, color, ha, va, z=z, tex=True, **kw)

    def width(self, t):
        return t.get_window_extent(renderer=self.r).width / self.fig.dpi

    def rbox(self, x, y, w, h, face, edge, lw=0.6, r=0.04, z=2, ls='-'):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', facecolor=face,
                                         edgecolor=edge, linewidth=lw, zorder=z, linestyle=ls))

    def arrow(self, p, q, color, lw=0.9, ms=6.0, z=7):
        style = ArrowStyle('-|>', head_length=0.62, head_width=0.3)
        self.ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, linewidth=lw, color=color,
                                          shrinkA=0, shrinkB=0, zorder=z, capstyle='butt', joinstyle='miter'))

    def tile(self, x, y, codes, hue, w=TS, h=TS, blocks=True):
        m, k = codes.shape
        cw, ch = w / k, h / m
        cols = (hue.light, hue.mid, hue.dark)
        for i in range(m):
            for j in range(k):
                self.ax.add_patch(Rectangle((x + j * cw, y + (m - 1 - i) * ch), cw, ch, facecolor=cols[codes[i, j]],
                                            edgecolor='white', linewidth=0.45, zorder=4))
        if blocks and m == 4:       # position and momentum blocks
            self.ax.plot([x, x + w], [y + h / 2, y + h / 2], color='white', lw=1.2, zorder=5, solid_capstyle='butt')
        if blocks and k == 4:
            self.ax.plot([x + w / 2, x + w / 2], [y, y + h], color='white', lw=1.2, zorder=5, solid_capstyle='butt')
        self.ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=hue.edge, linewidth=0.5, zorder=6))


def panel(cv, x, y, w, h, hue, title, sub=None, num=None):
    cv.rbox(x, y, w, h, hue.bg, hue.edge, lw=0.8, r=0.05, z=1)
    tx, ty = x + 0.07, y + h - 0.115
    if num is not None:
        rad = 0.052
        cv.ax.add_patch(Circle((tx + rad, ty + 0.002), rad, facecolor=hue.edge, edgecolor='none', zorder=8))
        cv.text(tx + rad, ty + 0.002, str(num), 5.6, 'white', weight='bold', z=9)
        tx += 2 * rad + 0.045
    t = cv.text(tx, ty, title, TITLE, hue.title, ha='left', weight='bold')
    if sub:
        cv.text(tx + cv.width(t) + 0.05, ty, sub, SUB, MUTED, ha='left')


def card(cv, x, y, w, h, hue):
    cv.rbox(x, y, w, h, 'white', hue.line, lw=0.6, r=0.03, z=2)


def op_width(cv, t, it):
    """Slot of an operator (x, =, +) or, with a third entry, of a coefficient, which gets more room."""
    if len(it) > 2:
        return max(it[2], cv.width(t) + 0.068)
    return max(OPW, cv.width(t) + 0.05)


def items_width(cv, items):
    w = 0.0
    for it in items:
        if it[0] == 'M':
            w += TS
        elif it[0] == 'op':
            t = cv.math(0, -5, it[1], OP)
            w += op_width(cv, t, it)
            t.remove()
        else:
            w += it[2]
    return w


def tile_row(cv, x0, cy, items, mats):
    """Draw a tile equation from x0 with tile centres at height cy.  Items:
    ('M', key, hue, label, caption) a 2n x 2n tile; ('op', tex) an operator or coefficient;
    ('arr', hue, length, label) an arrow.  Returns the centres of the tiles and arrows, keyed by key or label."""
    x, centres = x0, {}
    for it in items:
        if it[0] == 'M':
            _, key, hue, label, caption = it
            cv.tile(x, cy - TS / 2, levels(mats[key], floor=FLOOR.get(key, 0.12)), hue)
            centres.setdefault(key, x + TS / 2)
            if label:
                cv.math(x + TS / 2, cy + TS / 2 + 0.075, label, LABEL)
            if caption:
                cv.text(x + TS / 2, cy - TS / 2 - 0.06, caption, SMALL, MUTED)
            x += TS
        elif it[0] == 'op':
            t = cv.math(0, cy, it[1], OP)
            w = op_width(cv, t, it)
            t.set_x(x + w / 2)
            x += w
        else:
            _, hue, length, lab = it
            cv.arrow((x + 0.035, cy), (x + length - 0.035, cy), hue, lw=0.85, ms=5.6)
            if lab:
                cv.math(x + length / 2, cy + 0.075, lab, SMALL + 0.9, MUTED)
            centres['arrow'] = x + length / 2
            x += length
    return centres


def formula(cv, x, w, y, h, hue, s, size=FORM):
    card(cv, x, y, w, h, hue)
    t = cv.math(x + w / 2, y + h / 2, s, size)
    if cv.width(t) > w - 0.08:
        print('formula too wide:', s, round(cv.width(t), 3), '>', round(w - 0.08, 3))


# ---------------------------------------------------------------------------------------------- figure
def make():
    cv = Canvas()
    ax = cv.ax
    mats = instance()

    # ------------------------------------------------------------------ geometry
    xl, xr = 0.1, W - 0.1                  # panel extent; the loop runs outside it
    bot_y, bot_h = 0.265, 0.665            # bottom row: the state
    top_y = bot_y + bot_h + 0.16           # top row: the step
    top_h = H - 0.035 - top_y
    gap = 0.155                            # between the top panels (room for the arrows)
    widths = [1.55, 1.245, 1.80, 0]
    widths[3] = xr - xl - sum(widths[:3]) - 3 * gap
    xs = [xl + sum(widths[:i]) + i * gap for i in range(4)]
    row_y = top_y + top_h - 0.425         # tile centres, top row
    f_y, f_h = top_y + 0.065, 0.24         # formula cards, top row

    steps = [
        (ORANGE, 'Force',
         [('M', 'JT', GREY, r'$J^{\top}$', None), ('op', r'$\times$'), ('M', 'G', ORANGE, r'$G_t$', None),
          ('op', r'$\times$'), ('M', 'ST', BLUE, r'$S_t^{\top}$', None), ('arr', FLOW, 0.33, r'$\mathrm{sym}$'),
          ('M', 'F', ORANGE, r'$F_t$', None)],
         r'$F_t=\mathrm{sym}(J^{\top}G_tS_t^{\top})$'),
        (GREEN, 'Lyapunov whitening',
         [('M', 'F', ORANGE, r'$F_t$', None), ('arr', FLOW, 0.46, r'$C_t$'),
          ('M', 'H', PURPLE, r'$\widetilde H_t$', None)],
         r'$\widetilde H_tC_t+C_t\widetilde H_t=2F_t$'),
        (PURPLE, 'Cartan split',
         [('M', 'H', PURPLE, r'$\widetilde H_t$', None), ('op', r'$=$', 0.1),
          ('M', 'Hk', PURPLE, r'$\widetilde H_{t,%s}$' % K, 'rotation'), ('op', r'$+$', 0.15),
          ('M', 'Hp', PURPLE, r'$\widetilde H_{t,%s}$' % P, 'squeeze')],
         r'$U_t=\widehat M_{t,%s}\big/\!\sqrt{\hat v^{%s}_t}+\widehat M_{t,%s}\big/\!\sqrt{\hat v^{%s}_t}$' % (K, K, P, P)),
        (BLUE, 'Canonical update',
         [('M', 'E', BLUE, r'$e^{-\eta_tJU_t}$', None), ('op', r'$\times$'), ('M', 'S', BLUE, r'$S_t$', None),
          ('op', r'$=$'), ('M', 'S1', BLUE, r'$S_{t+1}$', None)],
         r'$S_{t+1}^{\top}JS_{t+1}=J$'),
    ]
    for i, (hue, title, items, form) in enumerate(steps):
        panel(cv, xs[i], top_y, widths[i], top_h, hue, title, num=i + 1)
        rw = items_width(cv, items)
        if rw > widths[i] - 0.14:
            print('tile row too wide in', title, round(rw, 3), '>', round(widths[i] - 0.14, 3))
        tile_row(cv, xs[i] + (widths[i] - rw) / 2, row_y, items, mats)
        formula(cv, xs[i] + 0.06, widths[i] - 0.12, f_y, f_h, hue, form)
    for i in range(3):
        cv.arrow((xs[i] + widths[i] + 0.012, row_y), (xs[i + 1] - 0.012, row_y), FLOW, lw=1.1, ms=6.8)

    # ------------------------------------------------------------------ bottom row: the state
    bx = [xl, xs[2]]
    bw = [xs[1] + widths[1] - xl, xr - xs[2]]
    brow_y = bot_y + 0.262                 # tile centres, bottom row
    bottom = [
        (GREEN, 'Output covariance', None,
         [('M', 'S', BLUE, r'$S_t$', None), ('op', r'$\times$'), ('M', 'Cin', GREEN, r'$\bar C_{\rm in}$', None),
          ('op', r'$\times$'), ('M', 'ST', BLUE, r'$S_t^{\top}$', None), ('op', r'$=$'),
          ('M', 'C', GREEN, r'$C_t$', None)],
         r'$\bar C_{\rm in}\leftarrow\beta_c\bar C_{\rm in}+(1-\beta_c)\,\mathbb{E}_t[xx^{\top}]$', 'C', 0.235),
        (PURPLE, 'Moments of Hamiltonians', None,
         [('M', 'M', PURPLE, r'$M_t$', None), ('op', r'$=$'), ('op', r'$\beta_1$', 0.05),
          ('M', 'Mprev', PURPLE, r'$M_{t-1}$', None), ('op', r'$+$'), ('op', r'$(1-\beta_1)$', 0.05),
          ('M', 'H', PURPLE, r'$\widetilde H_t$', None)],
         r'$\begin{aligned}v^{%s}_t&=\beta_2v^{%s}_{t-1}+(1-\beta_2)\|\widetilde H_{t,%s}\|_F^2/n^2\\'
         r'v^{%s}_t&=\beta_2v^{%s}_{t-1}+(1-\beta_2)\|\widetilde H_{t,%s}\|_F^2/(n^2+n)\end{aligned}$'
         % (K, K, K, P, P, P), 'M', 0.39),
    ]
    up = []
    for j, (hue, title, side, items, form, key, bf_h) in enumerate(bottom):
        panel(cv, bx[j], bot_y, bw[j], bot_h, hue, title)
        rw = items_width(cv, items)
        x0 = bx[j] + bw[j] - 0.075 - rw          # tiles on the right, formula card on the left
        fx = bx[j] + 0.06
        fw = x0 - 0.075 - fx
        c = tile_row(cv, x0, brow_y, items, mats)
        up.append(c[key])
        formula(cv, fx, fw, brow_y - bf_h / 2 - 0.012, bf_h, hue, form)

    # state arrows: covariance -> Lyapunov whitening; moments -> Cartan split
    mid = (bot_y + bot_h + top_y) / 2
    up[1] = xs[2] + widths[2] / 2              # the moments enter the step that forms U_t
    for x, lab in ((up[0], r'$C_t$'), (up[1], r'$\widehat M_t,\,\hat v^{%s}_t,\,\hat v^{%s}_t$' % (K, P))):
        cv.arrow((x, bot_y + bot_h + 0.005), (x, top_y - 0.005), GREEN.edge, lw=1.1, ms=6.8)
        cv.math(x + 0.045, mid, lab, LABEL - 0.6, GREEN.title, ha='left')

    # ------------------------------------------------------------------ next iteration
    ly, x0, x1 = 0.178, 0.03, W - 0.03
    ax.plot([xs[3] + widths[3], x1, x1, x0, x0], [row_y, row_y, ly, ly, row_y], color=PURPLE.edge, lw=0.9,
            zorder=1, solid_joinstyle='round', solid_capstyle='butt')
    cv.arrow((x0, row_y), (xs[0] - 0.006, row_y), PURPLE.edge, lw=0.9, ms=6.2)
    t1 = cv.text(0, ly, 'Next iteration:', LEG, PURPLE.title, ha='left', z=9)
    t2 = cv.math(0, ly, r'$S_t\leftarrow S_{t+1}$', LEG + 0.6, PURPLE.title, ha='left', z=9)
    w1, w2 = cv.width(t1), cv.width(t2)
    xa = W / 2 - (w1 + 0.05 + w2) / 2
    t1.set_x(xa)
    t2.set_x(xa + w1 + 0.05)
    ax.add_patch(Rectangle((xa - 0.05, ly - 0.06), w1 + w2 + 0.15, 0.12, facecolor='white', edgecolor='none',
                           zorder=8))

    # ------------------------------------------------------------------ legend
    ly = 0.06
    sw = 0.07
    demo = np.array([[2, 0], [1, 2]])
    entries = [(BLUE, 'symplectic'), (ORANGE, 'gradient'), (GREEN, 'covariance'), (PURPLE, 'Hamiltonian')]
    parts = []
    for hue, name in entries:
        t = cv.text(0, ly, name, LEG, INK, ha='left')
        parts.append(('sw', hue, t, sw + 0.045 + cv.width(t)))
    for col, name in ((FLOW, 'computation'), (GREEN.edge, 'state')):
        t = cv.text(0, ly, name, LEG, INK, ha='left')
        parts.append(('ar', col, t, 0.2 + 0.045 + cv.width(t)))
    sep = 0.2
    x = W / 2 - (sum(p[3] for p in parts) + sep * (len(parts) - 1)) / 2
    for kind, hue, t, w in parts:
        if kind == 'sw':
            cv.tile(x, ly - sw / 2, demo, hue, w=sw, h=sw, blocks=False)
            t.set_x(x + sw + 0.045)
        else:
            cv.arrow((x, ly), (x + 0.2, ly), hue, lw=1.0, ms=6.0)
            t.set_x(x + 0.245)
        x += w + sep

    os.makedirs(OUT, exist_ok=True)
    cv.fig.savefig(os.path.join(OUT, 'main_figure.pdf'))
    png = os.path.join(OUT, 'main_figure.png')
    cv.fig.savefig(png, dpi=600, facecolor='white')
    from PIL import Image
    Image.open(png).convert('RGB').save(png, optimize=True)   # rewrite without text chunks
    plt.close(cv.fig)


if __name__ == '__main__':
    make()
