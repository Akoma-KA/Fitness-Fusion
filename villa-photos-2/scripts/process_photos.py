"""Retouche des 18 photos : lumière, ciel, couleurs, eau turquoise, lampes allumées. Rien n'est ajouté ni retiré."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../lyla-villa-montage/scripts"))
import numpy as np, cv2
from PIL import Image
from retouch_listing import listing

UP = "/root/.claude/uploads/164dbbcf-d142-5fe7-9f91-fd4f47a4d8f8/"
IDS = "539b3502 89ee10b3 4bda34ab bdca77db e51d317f 81b76307 4d322479 219c449d ac1d149e e57d1c9d c2976ebb 413e34a1 8a308a11 fb5c2aa6 60fce0d4 7b75eaed e13456b0 c010df37".split()
OUT = os.path.join(os.path.dirname(__file__), "../photos-retouchees")
EXT = {13, 14, 17, 18}
# eau : (zone x0,y0,x1,y1)
WATER = {14: (520, 930, 1010, 1100), 17: (200, 840, 1060, 1440), 18: (560, 920, 980, 1080)}
WATER_EXTRA = {17: [[(955, 982), (1050, 978), (985, 1100)]]}
# lampes éteintes : (x, y, rx, ry, type) type 'shade' (abat-jour) ou 'panel' (plafonnier)
LAMPS = {1: [(189, 878, 28, 24, 'shade'), (628, 812, 16, 20, 'shade')],
         2: [(205, 1320, 66, 66, 'shade'), (130, 945, 26, 20, 'shade')],
         4: [(606, 811, 17, 18, 'shade')],
         5: [(658, 800, 15, 25, 'shade'), (1105, 828, 25, 22, 'shade')],
         6: [(630, 105, 55, 40, 'panel')],
         9: [(603, 190, 62, 36, 'panel'), (484, 862, 18, 20, 'shade'), (848, 868, 18, 18, 'shade')],
         10: [(630, 150, 62, 40, 'panel')]}

def hsv_of(img):
    h = cv2.cvtColor(img, cv2.COLOR_RGB2HSV_FULL).astype(np.float32)
    return h[..., 0] * 360 / 256, h[..., 1] / 255, h[..., 2] / 255

def comps(mask, min_area):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(mask.shape, np.uint8)
    for i in range(1, n):
        if st[i, 4] >= min_area: keep[lab == i] = 1
    return keep

def soft(m, s): return cv2.GaussianBlur(m.astype(np.float32), (0, 0), s)

def sky_mask(src):
    H, S, V = hsv_of(src); h, w = H.shape
    m = (H > 195) & (H < 235) & (S > .28) & (V > .45)
    m[int(h * .62):] = 0
    return soft(comps(m, h * w * .004), 2.2)

def water_mask(src, box, hull=False, extra=()):
    H, S, V = hsv_of(src); h, w = H.shape
    x0, y0, x1, y1 = box
    m = (H > 105) & (H < 200) & (S > .05) & (V > .12)
    z = np.zeros_like(m); z[y0:y1, x0:x1] = 1
    m &= z.astype(bool)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    m = comps(m, 400)
    # bassin plein : on remplit les trous (reflets / fond clair peu saturés) pour qu'aucune plaque ne reste
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    full = np.zeros_like(m)
    for c in cs:
        if hull: cv2.fillConvexPoly(full, cv2.convexHull(c), 1)   # bassin convexe : plaques de bord incluses
        else: cv2.drawContours(full, [c], -1, 1, cv2.FILLED)
    for poly in extra: cv2.fillPoly(full, [np.array(poly, np.int32)], 1)
    full = cv2.dilate(full, np.ones((5, 5), np.uint8))
    return soft(full, 1.6)

def apply_water(a, m):
    hsv = cv2.cvtColor((a * 255).astype(np.uint8), cv2.COLOR_RGB2HSV_FULL).astype(np.float32)
    S = hsv[..., 1] / 255; V = hsv[..., 2] / 255
    # lissage de la chrominance dans le bassin (évite l'effet blocs)
    S = cv2.GaussianBlur(S, (0, 0), 2.0)
    S2 = np.clip(S * 1.45 + .12, .36, .80); V2 = np.clip(V ** .80 * 1.08, 0, 1)
    hsv[..., 0] = hsv[..., 0] * (1 - m) + (183 * 256 / 360) * m
    hsv[..., 1] = (S * (1 - m) + S2 * m) * 255; hsv[..., 2] = (V * (1 - m) + V2 * m) * 255
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB_FULL).astype(np.float32) / 255

def apply_sky(a, m):
    hsv = cv2.cvtColor((a * 255).astype(np.uint8), cv2.COLOR_RGB2HSV_FULL).astype(np.float32)
    V = hsv[..., 2] / 255; S = hsv[..., 1] / 255
    V2 = np.clip(V ** .80 * 1.03, 0, 1); S2 = np.clip(S * 1.06, 0, 1)
    hsv[..., 2] = (V * (1 - m) + V2 * m) * 255; hsv[..., 1] = (S * (1 - m) + S2 * m) * 255
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB_FULL).astype(np.float32) / 255

def apply_lamps(a, lamps):
    h, w, _ = a.shape; yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    warm = np.array([1.0, .86, .62], np.float32)
    for x, y, rx, ry, kind in lamps:
        d = ((xx - x) / rx) ** 2 + ((yy - y) / ry) ** 2
        core = soft(np.clip(1.15 - d, 0, 1), 2.0)[..., None]
        halo = np.exp(-d / 7.0)[..., None]
        if kind == 'shade':
            a = a * (1 - .62 * core) + warm * (.95 * .62) * core + warm * .16 * halo * (1 - core)
        else:
            a = a * (1 - .85 * core) + np.array([1, .96, .86], np.float32) * .85 * core + warm * .10 * halo * (1 - core)
    return np.clip(a, 0, 1)

def main():
    only = [int(x) for x in sys.argv[1:]] or range(1, 19)
    for i in only:
        src = Image.open(UP + IDS[i - 1] + "-image.jpg").convert("RGB")
        arr = np.asarray(src)
        sm = sky_mask(arr) if i in EXT else None
        wm = water_mask(arr, WATER[i], hull=(i == 17), extra=WATER_EXTRA.get(i, ())) if i in WATER else None
        out = listing(src, "ext" if i in EXT else "int", "bright")
        a = np.asarray(out, np.float32) / 255
        if sm is not None: a = apply_sky(a, sm[..., None][..., 0])
        if wm is not None: a = apply_water(a, wm)
        if i in LAMPS: a = apply_lamps(a, LAMPS[i])
        Image.fromarray((a * 255 + .5).astype(np.uint8)).save(f"{OUT}/{i:02d}.jpg", quality=97, subsampling=0)
        print(i, "ok", "sky" if sm is not None else "", "water" if wm is not None else "", flush=True)
main()
