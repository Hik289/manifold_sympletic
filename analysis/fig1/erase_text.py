import json, numpy as np
from PIL import Image

raw = np.array(Image.open('wisp_raw.png').convert('RGB')).astype(float)
im = raw.copy()
H, W, _ = im.shape

# flip the two state arrows so that they point up (state flows from the bottom row into the step)
for xa in (697, 1451):
    cols = slice(xa - 16, xa + 17)
    im[371:418, cols] = im[371:418, cols][::-1].copy()

def rowfill(x0, y0, x1, y1, k=8):
    """each row is interpolated between the background just left and right of the box"""
    from scipy.ndimage import median_filter
    L = np.median(im[y0:y1, x0 - k:x0], 1); R = np.median(im[y0:y1, x1:x1 + k], 1)
    L = median_filter(L, size=(5, 1), mode='nearest'); R = median_filter(R, size=(5, 1), mode='nearest')
    t = np.linspace(0, 1, x1 - x0)[None, :, None]
    im[y0:y1, x0:x1] = L[:, None, :] * (1 - t) + R[:, None, :] * t

def colfill(x0, y0, x1, y1, k=3):
    """each column is interpolated between the background just above and below the box"""
    T = np.median(im[y0 - k:y0, x0:x1], 0); B = np.median(im[y1:y1 + k, x0:x1], 0)
    t = np.linspace(0, 1, y1 - y0)[:, None, None]
    im[y0:y1, x0:x1] = T[None] * (1 - t) + B[None] * t

def flat(x0, y0, x1, y1, color=(254, 254, 254)):
    im[y0:y1, x0:x1] = np.array(color, float)

def sampled(x0, y0, x1, y1, sx0, sy0, sx1, sy1):
    im[y0:y1, x0:x1] = np.median(raw[sy0:sy1, sx0:sx1].reshape(-1, 3), 0)

def card_bbox(color, box, tol=2):
    x0, y0, x1, y1 = box
    m = (np.abs(raw[y0:y1, x0:x1] - np.array(color)).max(2) <= tol)
    rows = np.nonzero(m.sum(1) > 0.5 * m.sum(1).max())[0]; cols = np.nonzero(m.sum(0) > 0.5 * m.sum(0).max())[0]
    return (x0 + cols.min(), y0 + rows.min(), x0 + cols.max() + 1, y0 + rows.max() + 1)

def fill_card(x0, y0, x1, y1, r=13, inset=2):
    c = np.median(raw[y0 + 20:y1 - 20, x0 + 20:x1 - 20].reshape(-1, 3), 0)
    im[y0 + r:y1 - r, x0 + inset:x1 - inset] = c
    im[y0 + inset:y1 - inset, x0 + r:x1 - r] = c

# panel titles: row-wise interpolation keeps the band tint and any horizontal line
for b in [(266, 18, 381, 66), (647, 18, 1079, 66), (1244, 17, 1467, 66), (1692, 17, 2012, 66),
          (60, 425, 366, 470), (1080, 425, 1512, 470)]:
    rowfill(*b)
# labels above the tiles, the Cartan captions and the labels above the two arrows: flat inner-box colour
for b, smp in [((58, 74, 595, 122), (160, 228, 600, 245)), ((650, 74, 1075, 122), (660, 228, 1070, 245)),
               ((1130, 72, 1572, 121), (1140, 214, 1290, 245)), ((1627, 74, 2055, 122), (1640, 226, 2040, 245)),
               ((1300, 213, 1566, 247), (1140, 214, 1290, 245)), ((432, 124, 507, 165), (160, 228, 600, 245)),
               ((790, 120, 935, 166), (660, 228, 1070, 245)),
               ((525, 469, 1000, 513), (520, 600, 1000, 606)), ((1545, 469, 2045, 512), (1545, 600, 2040, 606))]:
    sampled(*b, *smp)
# operators between tiles
for b in [(156, 130, 198, 217), (292, 130, 337, 217), (1238, 128, 1310, 209), (1402, 128, 1466, 209),
          (1758, 128, 1813, 216), (1910, 128, 1962, 216),
          (615, 518, 659, 592), (739, 518, 779, 592), (860, 518, 917, 592),
          (1657, 517, 1744, 594), (1831, 517, 1929, 594)]:
    colfill(*b)
# formula cards
cards = {
    'force': card_bbox((254, 245, 236), (48, 240, 600, 352)),
    'lyap': card_bbox((240, 250, 243), (645, 240, 1080, 352)),
    'cartan': card_bbox((248, 240, 254), (1125, 240, 1575, 352)),
    'canon': card_bbox((237, 246, 254), (1622, 240, 2058, 352)),
    'outcov': card_bbox((241, 251, 244), (55, 480, 515, 600)),
    'moments': card_bbox((248, 240, 253), (1070, 475, 1540, 602)),
}
for k, b in cards.items():
    print(k, b)
    fill_card(*b)
# arrow labels, loop label, legend words (white ground)
for b in [(714, 373, 766, 417), (1466, 373, 1562, 417), (795, 634, 1289, 681)]:
    flat(*b)
ocr = json.load(open('ocr_raw.json'))
legend = {}
for d in ocr:
    if d['text'] in ('symplectic', 'gradient', 'covariance', 'Hamiltonian', 'computation', 'state'):
        flat(int(d['x0']) - 6, int(d['y0']) - 5, int(d['x1']) + 6, int(d['y1']) + 5)
        legend[d['text']] = [d['x0'], d['y0'], d['x1'], d['y1']]
Image.fromarray(im.clip(0, 255).round().astype(np.uint8)).save('wisp_art.png')
json.dump({'cards': {k: [int(v) for v in b] for k, b in cards.items()}, 'legend': legend}, open('layout.json', 'w'), indent=1)
