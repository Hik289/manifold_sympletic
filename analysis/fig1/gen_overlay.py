"""Overlay selectable LaTeX text on the generated artwork (wisp_art.png) -> main_figure.pdf
Each label has a nominal size and a maximal width (px); a first pass measures the labels, a second pass
shrinks the ones that are too wide."""
import json, os, re, shutil, subprocess
W, H = 2098, 749
WIDTH_PT = 487.8225                  # ICML \textwidth
s = WIDTH_PT / W
colors = {'force': 'D9480F', 'green': '0F6B32', 'purple': '6A1BB0', 'blue': '1240BF', 'loop': '7A1FD1',
          'gray': '5A5A5A', 'legend': '333333'}
nodes = []   # x_px, y_px, anchor, size_pt, color, text, maxw_px

def N(x, y, text, anchor='base', size=8, color=None, maxw=None):
    nodes.append([x, y, anchor, size, color, text, maxw])

# panel titles
for x, t, c, mw in [(323.5, 'Force', 'force', 500), (861.5, 'Lyapunov preconditioning', 'green', 410),
                    (1350.5, 'Cartan split', 'purple', 420), (1838.5, 'Canonical update', 'blue', 420)]:
    N(x, 54, r'\sffamily\bfseries ' + t, 'base', 8.2, c, mw)
N(62, 455, r'\sffamily\bfseries Output covariance', 'base west', 8.2, 'green')
N(1086, 455, r'\sffamily\bfseries Moments of Hamiltonians', 'base west', 8.2, 'purple')
# labels above the tiles
for x, t in [(108, r'J^\top'), (244.5, r'G_t'), (384, r'S_t^\top'), (554, r'F_t'),
             (739, r'F_t'), (988, r'\widetilde H_t'),
             (1192, r'\widetilde H_t'), (1356, r'\widetilde H_{t,\kk}'), (1510.5, r'\widetilde H_{t,\pp}'),
             (1708.5, r'e^{-\eta_tJU_t}'), (1861, r'S_t'), (2007, r'S_{t+1}')]:
    N(x, 111, f'${t}$', 'base', 8.5)
for x, t, mw in [(573.5, r'S_t', None), (698.5, r'\bar C_{\mathrm{in}}', None), (819, r'S_t^\top', None),
                 (957, r'C_t', None), (1613, r'M_t', None), (1781, r'\beta_1M_{t-1}', 150),
                 (1963, r'(1-\beta_1)\widetilde H_t', 172)]:
    N(x, 502, f'${t}$', 'base', 8.2, None, mw)
# labels on the two arrows inside the panels
N(469, 158, r'$\sym$', 'base', 8)
N(865, 158, r'$C_t$', 'base', 8.5)
# operators between tiles, centred on the math axis
for x, y, t in [(176.5, 173.5, r'\times'), (314, 173.5, r'\times'), (1274, 167.5, '='), (1433.5, 167.5, '+'),
                (1785, 171.5, r'\times'), (1935.5, 171.5, '='),
                (636.5, 554, r'\times'), (758.5, 554, r'\times'), (888, 554, '='), (1700, 554.5, '='), (1879.5, 554.5, '+')]:
    N(x, y, rf'$\vcenter{{\hbox{{${t}$}}}}$', 'base', 9.5)
# Cartan captions
N(1356, 236, r'\sffamily rotation', 'base', 7, 'gray')
N(1510.5, 236, r'\sffamily squeeze', 'base', 7, 'gray')
# formula cards
cards = json.load(open('layout.json'))['cards']
def cc(k):
    x0, y0, x1, y1 = cards[k]; return (x0 + x1) / 2, (y0 + y1) / 2, 0.86 * (x1 - x0)
x, y, mw = cc('force'); N(x, y, r'$F_t=\sym(J^\top G_tS_t^\top)$', 'center', 9.4, None, mw)
x, y, mw = cc('lyap'); N(x, y, r'$\widetilde H_tC_t+C_t\widetilde H_t=2F_t$', 'center', 9.4, None, mw)
x, y, mw = cc('cartan'); N(x, y + 1, r'$\displaystyle U_t=\frac{M_{t,\kk}}{\sqrt{v^\kk_t}}+\frac{M_{t,\pp}}{\sqrt{v^\pp_t}}$', 'center', 8.5, None, mw)
x, y, mw = cc('canon'); N(x, y, r'$S_{t+1}^\top JS_{t+1}=J$', 'center', 9.4, None, mw)
x, y, mw = cc('outcov'); N(x, y + 2, r'$\bar C_{\mathrm{in}}\xleftarrow{\;\beta_c\;}\E[xx^\top]$', 'center', 9.4, None, mw)
x, y, mw = cc('moments'); N(x, y + 1, r'\setlength\jot{0pt}$\begin{aligned}v^\kk&\xleftarrow{\;\beta_2\;}\fnorm{\widetilde H_{t,\kk}}^2\\[-1pt]v^\pp&\xleftarrow{\;\beta_2\;}\fnorm{\widetilde H_{t,\pp}}^2\end{aligned}$', 'center', 9.4, None, mw)
# state labels next to the two green arrows
N(713, 394, r'$C_t$', 'west', 8.5)
N(1467, 397, r'$M_t,\ v^\kk_t,\ v^\pp_t$', 'west', 8.2)
# loop label
N(1042, 657.5, r'\sffamily\bfseries Next iteration:\ \ \mdseries$S_t\leftarrow S_{t+1}$', 'mid', 8.5, 'loop', 440)
# legend
for x, t in [(351, 'symplectic'), (623, 'gradient'), (867, 'covariance'), (1138, 'Hamiltonian'),
             (1449, 'computation'), (1751, 'state')]:
    N(x, 712, r'\sffamily ' + t, 'mid west', 7.5, 'legend')

PRE = r"""\RequirePackage{fix-cm}
\documentclass{standalone}
\usepackage{times}
\usepackage[scaled=0.92]{helvet}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{tikz}
\usepackage{xcolor}
\newcommand{\kk}{\mathfrak{k}}
\newcommand{\pp}{\mathfrak{p}}
\newcommand{\E}{\mathbb{E}}
\newcommand{\fnorm}[1]{\lVert #1\rVert_F}
\DeclareMathOperator{\sym}{sym}
""" + ''.join(f'\\definecolor{{c{k}}}{{HTML}}{{{v}}}\n' for k, v in colors.items())

def fontcmd(sz):
    return rf'\fontsize{{{sz:.2f}}}{{{sz * 1.2:.2f}}}\selectfont '

def build(measure):
    body = [r'\begin{document}']
    if measure:
        body.append(r'\newsavebox\mb')
        for i, (x, y, a, sz, c, t, mw) in enumerate(nodes):
            body.append(rf'\sbox\mb{{{fontcmd(sz)}{t}}}\typeout{{NODEW {i} \the\wd\mb}}')
    body += [r'\begin{tikzpicture}[x=1pt,y=1pt]',
             rf'\node[inner sep=0pt,anchor=south west] at (0,0) {{\includegraphics[width={WIDTH_PT}pt]{{wisp_art.png}}}};',
             rf'\useasboundingbox (0,0) rectangle ({WIDTH_PT:.4f},{H * s:.4f});']
    for (x, y, a, sz, c, t, mw) in nodes:
        col = f'text=c{c},' if c else ''
        body.append(rf'\node[{col}inner sep=0pt,outer sep=0pt,anchor={a}] at ({x * s:.3f},{(H - y) * s:.3f}) {{{fontcmd(sz)}{t}}};')
    body += [r'\end{tikzpicture}', r'\end{document}']
    open('main_figure.tex', 'w').write(PRE + '\n'.join(body) + '\n')
    r = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'main_figure.tex'], capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:]); raise SystemExit(1)
    return r.stdout

out = build(True)
widths = {int(m.group(1)): float(m.group(2)) for m in re.finditer(r'NODEW (\d+) ([\d.]+)pt', out)}
for i, n in enumerate(nodes):
    wpx = widths[i] / s
    if n[6] and wpx > n[6]:
        new = n[3] * n[6] / wpx
        print(f'shrink {n[5][:50]!r}: {wpx:.0f}px > {n[6]:.0f}px, {n[3]} -> {new:.2f}pt')
        n[3] = new
build(False)
json.dump({i: widths[i] / s for i in widths}, open('widths.json', 'w'))
print('ok')

# copy to figures/ (and a PNG for the README when PyMuPDF is installed)
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'figures')
os.makedirs(FIG, exist_ok=True)
shutil.copy('main_figure.pdf', os.path.join(FIG, 'main_figure.pdf'))
try:
    import fitz
    fitz.open('main_figure.pdf')[0].get_pixmap(dpi=200).save(os.path.join(FIG, 'main_figure.png'))
except ImportError:
    pass
