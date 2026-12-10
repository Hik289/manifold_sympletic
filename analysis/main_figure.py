"""Main figure: one step of the optimizer on the symplectic group, as a matrix-tile schematic.

Every tile is computed from a small instance with n = 3: a symplectic weight, the gradient of a least-squares loss,
the output covariance of squeezed data, the Lyapunov solve, the Cartan split and the canonical update.  A tile shows
the sign pattern of its matrix (dark: positive, mid: negative, light: small entries), so the symmetric matrices look
symmetric, the rotation part has equal diagonal blocks and the squeeze part has opposite ones.  The figure contains
no result data.  Writes figures/main_figure.pdf (paper) and figures/main_figure.png (README).
"""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import ArrowStyle, Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle
from scipy.linalg import eigh, expm

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'figures')
FONT_DIR = '/System/Library/Fonts/Supplemental'
for _name in ('Arial Narrow.ttf', 'Arial Narrow Bold.ttf', 'Arial Narrow Italic.ttf'):
    if os.path.exists(os.path.join(FONT_DIR, _name)):
        font_manager.fontManager.addfont(os.path.join(FONT_DIR, _name))

INK, MUTED, RULE = '#1d2633', '#5d6877', '#d5dbe3'


class Hue:
    """dark: borders, titles and positive entries; mid: negative entries; light: small entries; bg: panel fill;
    line: borders of the inner boxes."""

    def __init__(self, dark, mid, light, bg, line):
        self.dark, self.mid, self.light, self.bg, self.line = dark, mid, light, bg, line


BLUE = Hue('#1f6fd1', '#8cb9f0', '#dce9fc', '#f5f9ff', '#bfd5f4')
ORANGE = Hue('#cf6a14', '#f1ac6c', '#fde4cc', '#fffaf4', '#f2cba5')
GREEN = Hue('#1a8456', '#7bcaa3', '#d6efe3', '#f3fbf7', '#b5dfca')
PURPLE = Hue('#7148bd', '#b69de5', '#e9e1f8', '#faf7ff', '#d4c5f0')
GREY = Hue('#566170', '#aab3bf', '#e5e9ee', '#f7f8fa', '#d0d6de')

W, H = 7.0, 2.92            # drawing units
PRINT_W = 6.75              # printed width (ICML \textwidth); fonts print at their nominal size
TS, VW = 0.24, 0.056        # tile side, width of a vector tile
K, P = r'\mathfrak{k}', r'\mathfrak{p}'
FLOOR = {'E': 0.3}          # the flow is close to the identity: show only its large entries


# ---------------------------------------------------------------------------------------------- small instance
def instance():
    """Matrices of one step for n = 3 in squeezed coordinates (large positions, small momenta)."""
    rng = np.random.default_rng(5)
    n = 3
    Z, I = np.zeros((n, n)), np.eye(n)
    J = np.block([[Z, I], [-I, Z]])

    def sym(A):
        return (A + A.T) / 2

    S = expm(0.45 * J @ sym(rng.normal(size=(2 * n, 2 * n))))
    d = np.array([1.8, 1.4, 1.1, 0.55, 0.42, 0.33])
    A = rng.normal(size=(2 * n, 2 * n))
    Cin = np.diag(d) @ (A @ A.T / (2 * n) + 0.6 * np.eye(2 * n)) @ np.diag(d)
    X = rng.multivariate_normal(np.zeros(2 * n), Cin, size=2)
    Y = X @ expm(0.3 * J @ sym(rng.normal(size=(2 * n, 2 * n)))).T
    G = (X @ S.T - Y).T @ X / len(X)
    F = sym(J.T @ G @ S.T)
    C0 = S @ Cin @ S.T
    C = C0 + 0.05 * np.trace(C0) / (2 * n) * np.eye(2 * n)
    w, Q = eigh(C)
    Ht = Q @ ((Q.T @ (2 * F) @ Q) / (w[:, None] + w[None, :])) @ Q.T
    Hk, Hp = (Ht - J @ Ht @ J) / 2, (Ht + J @ Ht @ J) / 2
    U = Hk / np.sqrt(np.mean(Hk ** 2)) + Hp / np.sqrt(np.mean(Hp ** 2))
    E = expm(-0.12 * J @ U)
    x = X[0]
    return dict(S=S, ST=S.T, x=x[:, None], y=(S @ x)[:, None], G=G, F=F, C=C, Cin=Cin, H=Ht, Hk=Hk, Hp=Hp,
                E=E, S1=E @ S)


def code(M, small=0.42, floor=0.12):
    """0: small entry, 1: negative, 2: positive."""
    a = np.abs(M)
    t = max(np.quantile(a, small), floor * a.max())
    return np.where(a <= t, 0, np.where(M > 0, 2, 1))


# ---------------------------------------------------------------------------------------------- drawing kit
class Canvas:
    def __init__(self):
        mpl.rcParams.update({'font.family': 'Arial Narrow', 'font.size': 7, 'mathtext.fontset': 'stix',
                             'pdf.fonttype': 42, 'svg.fonttype': 'path', 'text.color': INK})
        self.fig = plt.figure(figsize=(PRINT_W, H * PRINT_W / W))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, H)
        self.ax.axis('off')
        self.r = self.fig.canvas.get_renderer()

    def text(self, x, y, s, size=7, color=INK, ha='center', va='center', weight='normal', z=8, **kw):
        return self.ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, zorder=z, **kw)

    def width(self, t):
        bb = t.get_window_extent(renderer=self.r)
        return bb.width / self.fig.dpi * W / PRINT_W

    def rbox(self, x, y, w, h, face, edge, lw=0.6, r=0.035, z=2, ls='-'):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', facecolor=face,
                                         edgecolor=edge, linewidth=lw, zorder=z, linestyle=ls))

    def arrow(self, p, q, color, lw=1.1, ms=7.0, z=7, head=True):
        style = ArrowStyle('-|>', head_length=0.55, head_width=0.3) if head else ArrowStyle('-')
        self.ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, linewidth=lw, color=color,
                                          shrinkA=0, shrinkB=0, zorder=z, capstyle='butt', joinstyle='miter'))

    def tile(self, x, y, codes, hue, w=None, h=TS):
        m, k = codes.shape
        w = TS if w is None else w
        cw, ch = w / k, h / m
        cols = (hue.light, hue.mid, hue.dark)
        for i in range(m):
            for j in range(k):
                self.ax.add_patch(Rectangle((x + j * cw, y + (m - 1 - i) * ch), cw, ch, facecolor=cols[codes[i, j]],
                                            edgecolor='white', linewidth=0.32, zorder=4))
        if m == 6:      # (q, p) block structure
            self.ax.plot([x, x + w], [y + h / 2, y + h / 2], color='white', lw=1.05, zorder=5, solid_capstyle='butt')
        if k == 6:
            self.ax.plot([x + w / 2, x + w / 2], [y, y + h], color='white', lw=1.05, zorder=5, solid_capstyle='butt')
        self.ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=hue.dark, linewidth=0.55, zorder=6))

    def check(self, cx, cy, r, color):
        self.ax.add_patch(Circle((cx, cy), r, facecolor=color, edgecolor='none', zorder=6))
        self.ax.add_line(Line2D([cx - 0.5 * r, cx - 0.12 * r, cx + 0.55 * r], [cy + 0.02 * r, cy - 0.38 * r, cy + 0.42 * r],
                                color='white', lw=0.75, zorder=7, solid_capstyle='round', solid_joinstyle='round'))


def panel(cv, x, y, w, h, hue, title, sub=None, num=None, tsize=7.8, ssize=6.2):
    cv.rbox(x, y, w, h, hue.bg, hue.dark, lw=0.85, r=0.05, z=1)
    base = y + h - 0.128
    tx = x + 0.07
    if num is not None:
        cv.ax.add_patch(Circle((tx + 0.043, base + 0.026), 0.043, facecolor=hue.dark, edgecolor='none', zorder=6))
        cv.text(tx + 0.043, base + 0.024, str(num), 6.0, 'white', weight='bold')
        tx += 0.108
    t = cv.text(tx, base, title, tsize, hue.dark, ha='left', va='baseline', weight='bold')
    if sub:
        x1 = tx + cv.width(t) + 0.028
        s = cv.text(x1, base, sub, ssize, hue.dark, ha='left', va='baseline')
        if x1 + cv.width(s) > x + w - 0.04:
            s.remove()


def eq_row(cv, cx, cy, items, mats):
    """Tile equation centred at (cx, cy).  Items: ('M', key, hue, label, caption), ('V', ...) for a vector,
    ('op', glyph), ('arr', label, hue, length)."""
    widths, made = [], []
    for it in items:
        if it[0] == 'M':
            widths.append(TS)
        elif it[0] == 'V':
            widths.append(VW)
        elif it[0] == 'op':
            t = cv.text(0, cy, it[1], 9.0, INK)
            made.append(t)
            widths.append(cv.width(t) + 0.07)
        elif it[0] == 'arr':
            widths.append(it[3])
    x = cx - sum(widths) / 2
    k = 0
    for it, w in zip(items, widths):
        if it[0] in ('M', 'V'):
            _, key, hue, label, cap = it
            cv.tile(x, cy - TS / 2, code(mats[key], floor=FLOOR.get(key, 0.12)), hue, w=w)
            if label:
                cv.text(x + w / 2, cy + TS / 2 + 0.072, label, 7.4, INK)
            if cap:
                cv.text(x + w / 2, cy - TS / 2 - 0.062, cap, 5.8, MUTED)
        elif it[0] == 'op':
            made[k].set_x(x + w / 2)
            k += 1
        else:
            _, label, hue, _ = it
            cv.arrow((x + 0.025, cy), (x + w - 0.025, cy), hue.dark, lw=0.9, ms=6.0)
            cv.text(x + w / 2, cy + 0.07, label, 6.2, hue.dark)
        x += w


def formula(cv, x, y, w, h, hue, lines, size=6.8, ys=None, face='white'):
    cv.rbox(x, y, w, h, face, hue.line, lw=0.6)
    n = len(lines)
    for i, s in enumerate(lines):
        yy = y + ys[i] if ys else y + h / 2 + 0.105 * (n - 1 - 2 * i)
        cv.text(x + w / 2, yy, s, size, INK)


# ---------------------------------------------------------------------------------------------- figure
def make():
    cv = Canvas()
    ax = cv.ax
    mats = instance()

    # ------------------------------------------------------------------ top row: one step
    x0, gap, y0, th = 0.07, 0.12, 1.46, 1.42
    pw = (W - 2 * x0 - 4 * gap) / 5
    xs = [x0 + i * (pw + gap) for i in range(5)]
    eq_y = 2.385
    tb_y, tb_h = 2.105, 0.56
    fb_y, fb_h = 1.53, 0.515
    steps = [
        (BLUE, 'Symplectic layer', '(weight)',
         [('M', 'S', BLUE, r'$S_t$', r'$2n\times2n$'), ('op', r'$\times$'),
          ('V', 'x', GREY, r'$x$', r'$(q,p)$'), ('op', r'$=$'), ('V', 'y', GREY, r'$S_tx$', 'output')],
         [r'$S_t^{\top}J\,S_t=J$', r'$\omega(S_tx,S_ty)=\omega(x,y)$']),
        (ORANGE, 'Force', '(as a Hamiltonian)',
         [('M', 'G', ORANGE, r'$G_t$', r'$\nabla_S\ell$'),
          ('arr', r'$\mathrm{sym}(J^{\top}\cdot\,S_t^{\top})$', ORANGE, 0.56),
          ('M', 'F', ORANGE, r'$F_t$', 'symmetric')],
         [r'$F_t=\mathrm{sym}(J^{\top}G_tS_t^{\top})$', r'$\mathrm{D}\ell(S_t)[JHS_t]=\langle F_t,H\rangle$']),
        (GREEN, 'Lyapunov solve', '(metric)',
         [('M', 'F', ORANGE, r'$F_t$', 'force'), ('arr', r'$\mathcal{L}_{C_t}^{-1}(2\,\cdot)$', GREEN, 0.56),
          ('M', 'H', PURPLE, r'$\widetilde H_t$', 'natural')],
         [r'$\widetilde H_tC_t+C_t\widetilde H_t=2F_t$', r'metric $\langle H,H\rangle_{C_t}=\mathrm{tr}(HC_tH)$']),
        (PURPLE, 'Moments', '(Cartan split)',
         [('M', 'H', PURPLE, r'$\widetilde H_t$', 'natural'), ('op', r'$=$'),
          ('M', 'Hk', PURPLE, r'$\widetilde H_{t,%s}$' % K, 'rotation'), ('op', r'$+$'),
          ('M', 'Hp', PURPLE, r'$\widetilde H_{t,%s}$' % P, 'squeeze')],
         [r'$M_t=\beta_1M_{t-1}+(1-\beta_1)\widetilde H_t$',
          r'$U_t=\dfrac{\widehat M_{t,%s}}{\sqrt{\hat v^{%s}_t}+\epsilon}+\dfrac{\widehat M_{t,%s}}{\sqrt{\hat v^{%s}_t}+\epsilon}$'
          % (K, K, P, P)]),
        (BLUE, 'Canonical update', '(exact)',
         [('M', 'E', BLUE, r'$e^{-\eta_tJU_t}$', r'flow of $U_t$'), ('op', r'$\times$'),
          ('M', 'S', BLUE, r'$S_t$', 'current'), ('op', r'$=$'), ('M', 'S1', BLUE, r'$S_{t+1}$', 'next')],
         [r'$S_{t+1}=e^{-\eta_tJU_t}S_t$', r'$S_{t+1}^{\top}JS_{t+1}=J$ for every $\eta_t$']),
    ]
    for i, (hue, title, sub, items, lines) in enumerate(steps):
        x = xs[i]
        panel(cv, x, y0, pw, th, hue, title, sub, num=i + 1)
        cv.rbox(x + 0.05, tb_y, pw - 0.1, tb_h, 'white', hue.line, lw=0.6)
        eq_row(cv, x + pw / 2, eq_y, items, mats)
        ys = [0.385, 0.155] if i == 3 else None
        formula(cv, x + 0.05, fb_y, pw - 0.1, fb_h, hue, lines, ys=ys)
    for i in range(4):
        cv.arrow((xs[i] + pw + 0.012, eq_y), (xs[i + 1] - 0.012, eq_y), BLUE.dark, lw=1.25, ms=7.5)

    # ------------------------------------------------------------------ bottom row
    by, bh = 0.36, 0.94
    bgap = 0.12
    w1, w3 = 1.86, 2.0
    b1 = x0
    b2 = b1 + w1 + bgap
    b3 = W - x0 - w3
    w2 = b3 - bgap - b2

    # A. why the metric matters: squeezed coordinates
    panel(cv, b1, by, w1, bh, ORANGE, 'Squeezed physics', '(masses, units)')
    cy = 0.815
    for cx, hue, labels in ((b1 + 0.43, ORANGE, True), (b1 + 1.45, GREEN, False)):
        ax.add_patch(FancyArrowPatch((cx - 0.35, cy), (cx + 0.35, cy), arrowstyle=ArrowStyle('-|>', head_length=0.5,
                     head_width=0.25), mutation_scale=4.5, lw=0.5, color=MUTED, zorder=3, shrinkA=0, shrinkB=0))
        ax.add_patch(FancyArrowPatch((cx, cy - 0.2), (cx, cy + 0.21), arrowstyle=ArrowStyle('-|>', head_length=0.5,
                     head_width=0.25), mutation_scale=4.5, lw=0.5, color=MUTED, zorder=3, shrinkA=0, shrinkB=0))
        if labels:
            cv.text(cx + 0.335, cy - 0.06, r'$q$', 6.8, MUTED)
            cv.text(cx - 0.05, cy + 0.185, r'$p$', 6.8, MUTED)
    # fixed metric: elongated level sets, gradient descent zig-zags
    cx = b1 + 0.43
    for k, a in enumerate((0.31, 0.215, 0.12)):
        ax.add_patch(Ellipse((cx, cy), 2 * a, 2 * a * 0.34, facecolor=ORANGE.light if k == 0 else 'none',
                             edgecolor=ORANGE.dark, lw=0.65, alpha=1.0, zorder=4))
    u, v, pts = -0.255, 0.058, []
    for _ in range(7):
        pts.append((cx + u, cy + v))
        u, v = 0.85 * u, -0.9 * v
    px, py = zip(*pts)
    ax.plot(px, py, color=INK, lw=0.55, zorder=6, marker='o', ms=1.5, mfc=INK, mec='none')
    ax.plot(cx, cy, marker='*', ms=4.2, color=INK, zorder=7, mec='white', mew=0.3)
    # Lyapunov metric: round level sets, straight path
    cx = b1 + 1.45
    for k, r in enumerate((0.165, 0.112, 0.06)):
        ax.add_patch(Circle((cx, cy), r, facecolor=GREEN.light if k == 0 else 'none', edgecolor=GREEN.dark,
                            lw=0.65, zorder=4))
    a0 = np.deg2rad(148)
    pts = [(cx + 0.165 * f * np.cos(a0), cy + 0.165 * f * np.sin(a0)) for f in (1.0, 0.38, 0.14, 0.05)]
    px, py = zip(*pts)
    ax.plot(px, py, color=GREEN.dark, lw=0.8, zorder=6, marker='o', ms=1.6, mfc=GREEN.dark, mec='none')
    ax.plot(cx, cy, marker='*', ms=4.2, color=INK, zorder=7, mec='white', mew=0.3)
    cv.arrow((b1 + 0.88, cy), (b1 + 1.22, cy), GREEN.dark, lw=1.0, ms=6.5)
    cv.text(b1 + 1.05, cy + 0.075, r'whiten by $C_t$', 5.8, GREEN.dark)
    cv.text(b1 + 0.43, 0.525, r'fixed metric: $\kappa(\Sigma)\geq r$', 6.2, ORANGE.dark)
    cv.text(b1 + 0.43, 0.43, r'zig-zags, slower as $r$ grows', 5.7, MUTED)
    cv.text(b1 + 1.45, 0.525, r'Lyapunov metric: $\kappa=1$', 6.2, GREEN.dark)
    cv.text(b1 + 1.45, 0.43, r'rate $1-\eta$ for every $r$', 5.7, MUTED)

    # B. input moments: the state of the method, carried without transport
    panel(cv, b2, by, w2, bh, GREEN, 'Input moments', '(state)')
    ry = 0.80
    xv = b2 + 0.12
    cv.tile(xv, ry - TS / 2, code(mats['x']), GREY, w=VW)
    cv.text(xv + VW / 2, ry + TS / 2 + 0.072, r'$x_t$', 7.4)
    cv.text(xv + VW / 2, ry - TS / 2 - 0.062, 'batch', 5.8, MUTED)
    xa = xv + VW
    xc = xa + 0.31
    cv.arrow((xa + 0.025, ry), (xc - 0.025, ry), GREEN.dark, lw=0.9, ms=6.0)
    cv.text((xa + xc) / 2, ry + 0.07, r'EMA $\beta_c$', 6.0, GREEN.dark)
    cv.tile(xc, ry - TS / 2, code(mats['Cin']), GREEN)
    cv.text(xc + TS / 2, ry + TS / 2 + 0.072, r'$\bar C_{\rm in}$', 7.4)
    cv.text(xc + TS / 2, ry - TS / 2 - 0.062, 'input moment', 5.8, MUTED)
    xd = xc + TS + 0.36
    cv.arrow((xc + TS + 0.025, ry), (xd - 0.025, ry), GREEN.dark, lw=0.9, ms=6.0)
    cv.text((xc + TS + xd) / 2, ry + 0.07, r'$S_t(\cdot)S_t^{\top}$', 6.2, GREEN.dark)
    cv.tile(xd, ry - TS / 2, code(mats['C']), GREEN)
    cap = cv.text(xd + TS / 2, ry - TS / 2 - 0.062, 'output covariance', 5.8, MUTED)
    xup = xd + TS / 2
    cv.arrow((xup, ry + TS / 2 + 0.012), (xup, y0 - 0.006), GREEN.dark, lw=1.2, ms=7.0)
    cv.text(xup + 0.045, (by + bh + y0) / 2, r'$C_t$', 7.2, GREEN.dark, ha='left')
    fx = max(xd + TS + 0.13, xd + TS / 2 + cv.width(cap) / 2 + 0.05)
    formula(cv, fx, 0.49, b2 + w2 - 0.06 - fx, 0.6, GREEN,
            [r'$\bar C_{\rm in}\leftarrow\beta_c\bar C_{\rm in}+(1-\beta_c)\,\mathbb{E}_t[xx^{\top}]$',
             r'$C^0_t=S_t\bar C_{\rm in}S_t^{\top}/(1-\beta_c^t)$',
             r'$C_t=C^0_t+\delta\,\mathrm{tr}(C^0_t)\,I/(2n)$'], size=6.5)
    cv.text(b2 + w2 / 2, 0.418, r'no transport between steps; one eigendecomposition per step, cost $O(n^3)$', 5.8, MUTED)

    # C. guarantees
    panel(cv, b3, by, w3, bh, PURPLE, 'Guarantees', '(proved)')
    rows = [('Exact', r'$S_t^{\top}JS_t=J$ at every step'),
            ('Invariant', r'inputs $Ax$ $\Rightarrow$ iterates $S_tA^{-1}$'),
            ('Squeeze', r'$|\Delta\log\sigma_i(S_t)|\leq\eta_t\Vert U_{t,%s}\Vert_2$' % P),
            ('Conditioning', r'local rate $1-\eta$ at every mass ratio'),
            ('Horizon', r'rollout error linear in the horizon')]
    r0, dr = 1.045, 0.135
    for i, (cat, stmt) in enumerate(rows):
        yy = r0 - i * dr
        cv.check(b3 + 0.105, yy, 0.036, PURPLE.dark)
        cv.text(b3 + 0.17, yy, cat, 6.1, PURPLE.dark, ha='left', weight='bold')
        cv.text(b3 + 0.70, yy, stmt, 6.4, INK, ha='left')
        if i < len(rows) - 1:
            ax.plot([b3 + 0.07, b3 + w3 - 0.07], [yy - dr / 2, yy - dr / 2], color=PURPLE.line, lw=0.45,
                    ls=(0, (1.2, 1.4)), zorder=3)

    # ------------------------------------------------------------------ feedback loop
    ly, xl, xr = 0.255, 0.025, W - 0.025
    ax.plot([xs[4] + pw, xr, xr, xl, xl], [eq_y, eq_y, ly, ly, eq_y], color=PURPLE.dark, lw=0.95, zorder=1,
            solid_joinstyle='round', solid_capstyle='butt')
    cv.arrow((xl, eq_y), (xs[0] - 0.004, eq_y), PURPLE.dark, lw=0.95, ms=6.5)
    cv.text(W / 2, ly, r'next iteration: $S_t\leftarrow S_{t+1}$', 6.6, PURPLE.dark,
            bbox=dict(facecolor='white', edgecolor='none', pad=1.2), z=9)

    # ------------------------------------------------------------------ legend
    ly = 0.098
    sw = 0.082
    demo = np.array([[2, 0], [1, 2]])
    entries = [(BLUE, 'symplectic matrix'), (ORANGE, 'gradient / force'), (GREEN, 'covariance (SPD)'),
               (PURPLE, 'Hamiltonian (symmetric)'), (GREY, 'state vector')]
    parts = []
    for hue, name in entries:
        t = cv.text(0, ly, name, 6.1, INK, ha='left')
        parts.append(('sw', hue, t, sw + 0.04 + cv.width(t)))
    for hue, name in ((BLUE, 'computation'), (GREEN, 'state')):
        t = cv.text(0, ly, name, 6.1, INK, ha='left')
        parts.append(('ar', hue, t, 0.2 + 0.04 + cv.width(t)))
    sep = 0.17
    x = W / 2 - (sum(p[3] for p in parts) + sep * (len(parts) - 1)) / 2
    for kind, hue, t, w in parts:
        if kind == 'sw':
            cv.tile(x, ly - sw / 2, demo, hue, w=sw, h=sw)
            t.set_x(x + sw + 0.04)
        else:
            cv.arrow((x, ly), (x + 0.2, ly), hue.dark, lw=1.1, ms=6.5)
            t.set_x(x + 0.24)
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
