"""Main figure: one step of the optimizer on the symplectic group, drawn from geometric primitives.

The figure uses the visual language of matrix-tile schematics: rounded panels, checkerboard tiles
coloured by the type of each matrix, formula boxes and a legend strip. It contains no result data.
Writes figures/main_figure.pdf (paper) and figures/main_figure.png (README, 600 dpi).
"""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Ellipse, Circle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'figures')
NARROW = '/System/Library/Fonts/Supplemental/Arial Narrow.ttf'
NARROW_B = '/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf'
for f in (NARROW, NARROW_B):
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)

# colours: weight (blue), gradient/force (orange), covariance (green), Hamiltonian (purple), structure (grey)
BLUE, BLUE_L, BLUE_BG = '#1f6fd1', '#a9cdf4', '#f6faff'
ORANGE, ORANGE_L, ORANGE_BG = '#d9731f', '#f8cfa3', '#fffaf3'
GREEN, GREEN_L, GREEN_BG = '#1f8a5b', '#a8dcc1', '#f4fbf7'
PURPLE, PURPLE_L, PURPLE_BG = '#7a4fc0', '#d4c2f2', '#faf7ff'
GREY, GREY_L = '#5b6573', '#d7dce3'
INK = '#1d2633'

W, H = 7.0, 2.92
PRINT_W = 6.75   # printed width (ICML \textwidth): drawing units are scaled by PRINT_W / W, fonts keep their size


def setup():
    mpl.rcParams.update({
        'font.family': 'Arial Narrow', 'font.size': 7, 'mathtext.fontset': 'stix',
        'pdf.fonttype': 42, 'svg.fonttype': 'path', 'text.color': INK,
    })


def make():
    setup()
    fig = plt.figure(figsize=(PRINT_W, H * PRINT_W / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis('off')

    def T(x, y, s, size=7, color=INK, ha='center', va='center', bold=False, **kw):
        return ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va,
                       fontweight='bold' if bold else 'normal', **kw)

    def panel(x, y, w, h, edge, title, sub):
        face = {BLUE: BLUE_BG, ORANGE: ORANGE_BG, GREEN: GREEN_BG, PURPLE: PURPLE_BG}[edge]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.06',
                                    facecolor=face, edgecolor=edge, linewidth=1.0, zorder=1))
        t = T(x + 0.07, y + h - 0.105, title, 8.6, edge, ha='left', bold=True)
        fig.canvas.draw()
        bb = t.get_window_extent().transformed(ax.transData.inverted())
        T(bb.x1 + 0.035, y + h - 0.105, sub, 6.6, edge, ha='left')

    def box(x, y, w, h, edge, lines, size=7.4, face='white', gap=0.165, ys=None):
        """Formula box; `ys` gives the centres of the lines relative to y when they differ in height."""
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.04',
                                    facecolor=face, edgecolor=edge, linewidth=0.6, alpha=0.95, zorder=2))
        y0 = y + h / 2 + gap * (len(lines) - 1) / 2
        for i, s in enumerate(lines):
            T(x + w / 2, y + ys[i] if ys else y0 - i * gap, s, size, INK, zorder=3)

    def tile(x, y, size, dark, light, kind='check', n=4, label=None, dim=None, lcolor=INK):
        """Matrix icon with lower-left corner (x, y); kind sets the pattern."""
        c = size / n
        rng = np.random.default_rng(abs(hash((kind, dark))) % 1000)
        for i in range(n):
            for j in range(n):
                if kind == 'check':
                    col = dark if (i + j) % 2 == 0 else light
                elif kind == 'sym':
                    v = [[0, 1, 2, 1], [1, 0, 1, 2], [2, 1, 0, 1], [1, 2, 1, 0]][i % 4][j % 4]
                    col = [dark, light, 'white'][v] if v < 2 else mpl.colors.to_hex(
                        0.5 * np.array(mpl.colors.to_rgb(dark)) + 0.5 * np.array(mpl.colors.to_rgb(light)))
                elif kind == 'J':
                    h2 = n // 2
                    on = (j == i + h2) or (i == j + h2)
                    col = GREY if on else 'white'
                elif kind == 'k':   # commutes with J: [[A, B], [-B, A]]
                    h2 = n // 2
                    col = dark if (i < h2) == (j < h2) else light
                elif kind == 'p':   # anticommutes with J: [[A, B], [B, -A]]
                    h2 = n // 2
                    col = light if (i < h2) == (j < h2) else dark
                elif kind == 'diag':
                    col = dark if i == j else 'white'
                else:
                    col = light
                ax.add_patch(Rectangle((x + j * c, y + (n - 1 - i) * c), c, c, facecolor=col,
                                       edgecolor='white', linewidth=0.45, zorder=3))
        ax.add_patch(Rectangle((x, y), size, size, fill=False, edgecolor=dark, linewidth=0.7, zorder=4))
        if label:
            T(x + size / 2, y + size + 0.085, label, 8.2, lcolor, zorder=4)
        if dim:
            T(x + size / 2, y - 0.075, dim, 6.4, GREY, zorder=4)

    def op(x, y, s, size=10):
        T(x, y, s, size, INK)

    def arrow(p, q, color=BLUE, lw=1.3, ms=8, style='-|>', ls='-', z=5, conn='arc3'):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, linewidth=lw, color=color,
                                     linestyle=ls, zorder=z, connectionstyle=conn, shrinkA=0, shrinkB=0))

    # ------------------------------------------------------------------ top row: one step
    top, th = 1.48, 1.38
    pw, gap = 1.25, 0.11
    xs = [0.11 + i * (pw + gap) for i in range(5)]   # room on the left for the feedback loop to enter
    s = 0.25   # tile size
    ty = top + 0.72
    by0, bh0 = top + 0.04, 0.54   # formula boxes of the top row
    K, P = '\U0001D528', '\U0001D52D'

    def row3(x, specs, ops):
        """Three tiles with two operators in between, centred in a panel starting at x."""
        wop = 0.13
        total = 3 * s + 2 * wop
        cx = x + (pw - total) / 2
        for k, sp in enumerate(specs):
            tile(cx, ty, s, *sp[:3], **sp[3])
            if k < 2:
                o = ops[k]
                if o == '->':
                    arrow((cx + s + 0.025, ty + s / 2), (cx + s + wop - 0.025, ty + s / 2), INK, 0.8, 6)
                else:
                    op(cx + s + wop / 2, ty + s / 2, o, 11 if o == r'$\cdot$' else 9)
            cx += s + wop

    # 1. symplectic layer
    panel(xs[0], top, pw, th, BLUE, 'Symplectic layer', '(weight)')
    row3(xs[0], [(BLUE, BLUE_L, 'check', dict(label=r'$S_t^{\top}$', dim=r'$2n\times2n$')),
                 (GREY, GREY_L, 'J', dict(label=r'$J$', dim='structure')),
                 (BLUE, BLUE_L, 'check', dict(label=r'$S_t$', dim=r'$2n\times2n$'))], [r'$\cdot$', r'$\cdot$'])
    box(xs[0] + 0.07, by0, pw - 0.14, bh0, BLUE,
        [r'$x=(q,p)\mapsto S_t\,x$', r'$S_t^{\top}JS_t=J$'], face=BLUE_BG, gap=0.2)

    # 2. force
    panel(xs[1], top, pw, th, ORANGE, 'Force', '(as a Hamiltonian)')
    row3(xs[1], [(ORANGE, ORANGE_L, 'check', dict(label=r'$G_t$', dim=r'$\nabla_S\ell$')),
                 (BLUE, BLUE_L, 'check', dict(label=r'$S_t^{\top}$')),
                 (ORANGE, ORANGE_L, 'sym', dict(label=r'$F_t$', dim='symmetric', lcolor=ORANGE))],
         [r'$\cdot$', '->'])
    box(xs[1] + 0.07, by0, pw - 0.14, bh0, ORANGE,
        [r'$F_t=\mathrm{sym}(J^{\top}G_tS_t^{\top})$',
         r'$\mathrm{D}\ell(S_t)[JHS_t]=\langle F_t,H\rangle$'], size=7.0, face=ORANGE_BG, gap=0.2)

    # 3. Lyapunov solve
    panel(xs[2], top, pw, th, GREEN, 'Lyapunov solve', '(metric)')
    row3(xs[2], [(GREEN, GREEN_L, 'sym', dict(label=r'$C_t$', dim='covariance', lcolor=GREEN)),
                 (ORANGE, ORANGE_L, 'sym', dict(label=r'$F_t$', lcolor=ORANGE)),
                 (PURPLE, PURPLE_L, 'sym', dict(label=r'$\widetilde H_t$', dim='natural', lcolor=PURPLE))],
         [',', '->'])
    box(xs[2] + 0.07, by0, pw - 0.14, bh0, GREEN,
        [r'$\widetilde H_tC_t+C_t\widetilde H_t=2F_t$', r'metric $\langle H,H\rangle_{C}=\mathrm{tr}(HCH)$'],
        size=7.0, face=GREEN_BG, gap=0.2)

    # 4. moments
    panel(xs[3], top, pw, th, PURPLE, 'Moments', '(rotation / squeeze)')
    row3(xs[3], [(PURPLE, PURPLE_L, 'sym', dict(label=r'$\widetilde H_t$', lcolor=PURPLE)),
                 (PURPLE, PURPLE_L, 'k', dict(label=r'$\widetilde H_{t,%s}$' % K, dim='rotation', lcolor=PURPLE)),
                 (PURPLE, PURPLE_L, 'p', dict(label=r'$\widetilde H_{t,%s}$' % P, dim='squeeze', lcolor=PURPLE))],
         [r'$=$', r'$+$'])
    box(xs[3] + 0.07, by0, pw - 0.14, bh0, PURPLE,
        [r'$M_t=\beta_1M_{t-1}+(1-\beta_1)\widetilde H_t$',
         r'$U_t=\dfrac{\widehat M_{t,%s}}{\sqrt{\hat v^{%s}_t}+\epsilon}+\dfrac{\widehat M_{t,%s}}{\sqrt{\hat v^{%s}_t}+\epsilon}$'
         % (K, K, P, P)], size=6.8, face=PURPLE_BG, ys=[bh0 - 0.105, 0.195])

    # 5. canonical update
    panel(xs[4], top, pw, th, BLUE, 'Canonical update', '(exact)')
    row3(xs[4], [(BLUE, BLUE_L, 'diag', dict(label=r'$e^{-\eta_t JU_t}$', dim=r'flow of $U_t$')),
                 (BLUE, BLUE_L, 'check', dict(label=r'$S_t$')),
                 (BLUE, BLUE_L, 'check', dict(label=r'$S_{t+1}$'))], [r'$\cdot$', r'$=$'])
    box(xs[4] + 0.07, by0, pw - 0.14, bh0, BLUE,
        [r'$S_{t+1}=e^{-\eta_tJU_t}S_t$', r'$S_{t+1}^{\top}JS_{t+1}=J$ for every $\eta_t$'],
        size=7.0, face=BLUE_BG, gap=0.2)

    for i in range(4):
        arrow((xs[i] + pw + 0.01, top + th / 2), (xs[i + 1] - 0.01, top + th / 2), BLUE, 1.4, 8)

    # ------------------------------------------------------------------ bottom row
    by, bh = 0.38, 0.95
    # A. intuition: squeezed coordinates and the metric of the method
    ax_w = 1.72
    panel(0.05, by, ax_w, bh, ORANGE, 'Squeezed physics', '(masses, units)')
    cx, cy = 0.50, by + 0.38
    ax.plot([cx - 0.36, cx + 0.36], [cy, cy], color=GREY, lw=0.6, zorder=2)
    ax.plot([cx, cx], [cy - 0.20, cy + 0.17], color=GREY, lw=0.6, zorder=2)
    T(cx + 0.36, cy + 0.07, '$q$', 7, GREY)
    T(cx + 0.07, cy + 0.17, '$p$', 7, GREY)
    ax.add_patch(Ellipse((cx, cy), 0.62, 0.15, facecolor=ORANGE_L, edgecolor=ORANGE, lw=0.8, alpha=0.9, zorder=3))
    T(cx, by + 0.09, r'data: $\kappa(\Sigma)\geq r$', 6.4, ORANGE)
    arrow((cx + 0.47, cy), (cx + 0.72, cy), GREEN, 1.0, 6)
    ax.add_patch(Circle((cx + 0.94, cy), 0.15, facecolor=GREEN_L, edgecolor=GREEN, lw=0.8, zorder=3))
    T(cx + 0.94, by + 0.09, r'metric: $\kappa=1$', 6.4, GREEN)
    T(0.05 + ax_w / 2, by + bh - 0.24, 'the Lyapunov metric undoes the squeeze', 6.4, INK)

    # B. input moments -> covariance (state branch)
    bx = 0.05 + ax_w + gap
    bw = 2.55
    panel(bx, by, bw, bh, GREEN, 'Input moments', '(state, no transport)')
    tile(bx + 0.12, by + 0.25, 0.24, GREEN, GREEN_L, 'sym', label=r'$\bar C_{\rm in}$', lcolor=GREEN)
    box(bx + 0.48, by + 0.20, bw - 0.56, 0.50, GREEN,
        [r'$\bar C_{\rm in}\leftarrow\beta_c\bar C_{\rm in}+(1-\beta_c)\,\mathbb{E}_t[xx^{\top}]$',
         r'$C^0_t=S_t\bar C_{\rm in}S_t^{\top}/(1-\beta_c^t)$',
         r'$C_t=C^0_t+\delta\,\mathrm{tr}(C^0_t)\,I/(2n)$'],
        size=7.0, face=GREEN_BG, gap=0.145)
    T(bx + bw / 2 + 0.2, by + 0.10, r'one eigendecomposition per step, cost $O(n^3)$', 6.4, GREY)
    xa = xs[2] + pw / 2
    arrow((xa, by + bh + 0.005), (xa, top - 0.005), GREEN, 1.2, 7)
    T(xa + 0.05, (by + bh + top) / 2, r'$C_t$', 7, GREEN, ha='left')

    # C. guarantees
    cxp = bx + bw + gap
    cw = 6.95 - cxp
    panel(cxp, by, cw, bh, PURPLE, 'Guarantees', '(proved)')
    g = [r'$S_t^{\top}JS_t=J$ at every step',
         r'inputs $Ax$ $\Rightarrow$ iterates $S_tA^{-1}$',
         r'$|\Delta\log\sigma_i(S_t)|\leq\eta_t\Vert U_{t,%s}\Vert_2$' % P,
         r'local rate $1-\eta$ at every mass ratio',
         r'rollout error linear in the horizon']
    for i, sline in enumerate(g):
        yy = by + bh - 0.29 - i * 0.135
        ax.add_patch(Circle((cxp + 0.10, yy), 0.022, color=PURPLE, zorder=3))
        T(cxp + 0.16, yy, sline, 6.6, INK, ha='left')

    # feedback loop: next iteration
    loop_y, xr, xl = 0.275, W - 0.025, 0.025
    ax.plot([xs[4] + pw, xr, xr, xl, xl], [top + th / 2, top + th / 2, loop_y, loop_y, top + th / 2 - 0.25],
            color=PURPLE, lw=1.0, zorder=1, solid_joinstyle='round')
    arrow((xl, top + th / 2 - 0.25), (xs[0] - 0.003, top + th / 2 - 0.25), PURPLE, 1.0, 7)
    T(3.5, loop_y, r'  next iteration: $S_t\leftarrow S_{t+1}$  ', 6.8, PURPLE,
      bbox=dict(facecolor='white', edgecolor='none', pad=0.6), zorder=6)

    # ------------------------------------------------------------------ legend strip
    ly = 0.10
    items = [(BLUE, BLUE_L, 'symplectic matrix'), (ORANGE, ORANGE_L, 'gradient / force'),
             (GREEN, GREEN_L, 'covariance (SPD)'), (PURPLE, PURPLE_L, 'Hamiltonian (symmetric)')]
    lx = 0.30
    for dark, light, name in items:
        ax.add_patch(FancyBboxPatch((lx, ly - 0.045), 0.09, 0.09, boxstyle='round,pad=0,rounding_size=0.015',
                                    facecolor=light, edgecolor=dark, linewidth=0.7))
        T(lx + 0.13, ly, name, 7, INK, ha='left')
        lx += 1.12
    lx += 0.12   # the last label is the longest
    arrow((lx - 0.08, ly), (lx + 0.17, ly), BLUE, 1.2, 7)
    T(lx + 0.21, ly, 'computation', 7, INK, ha='left')
    arrow((lx + 0.85, ly), (lx + 1.10, ly), GREEN, 1.2, 7)
    T(lx + 1.14, ly, 'state', 7, INK, ha='left')

    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, 'main_figure.pdf'))
    png = os.path.join(OUT, 'main_figure.png')
    fig.savefig(png, dpi=600, facecolor='white')
    from PIL import Image
    im = Image.open(png).convert('RGB')
    im.save(png, optimize=True)   # rewrite without text chunks
    plt.close(fig)


if __name__ == '__main__':
    make()
