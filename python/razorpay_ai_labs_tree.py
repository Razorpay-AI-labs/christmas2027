import sys, subprocess
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from multiprocessing import Pool

W, H, FPS, DUR = 1920, 1080, 30, 12
NF = FPS * DUR
SPLIT, TOP, BOT = 1040, 56, 50
CELL_W, CELL_H = 5, 10
WC, HC = SPLIT // CELL_W, 86             # cell grid of the tree region
import os

def find_font(name):                      # DejaVu Sans Mono, free: dejavu-fonts.github.io
    for d in ("/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/dejavu/",
              "/usr/share/fonts/TTF/", "/Library/Fonts/", "/System/Library/Fonts/Supplemental/",
              os.path.expanduser("~/.fonts/"), os.path.expanduser("~/Library/Fonts/"),
              "C:/Windows/Fonts/", os.path.dirname(os.path.abspath(__file__)) + "/"):
        if os.path.exists(d + name):
            return d + name
    sys.exit(f"Missing font {name}: download DejaVu Sans Mono and put it next to this script.")

F_REG, F_BOLD = find_font("DejaVuSansMono.ttf"), find_font("DejaVuSansMono-Bold.ttf")

_acc = []
def add(P, N, col, born, emi=0., spec=0., ao=1., kind=0, ph=0.):
    n = len(P)
    f = lambda v, d=None: np.broadcast_to(
        np.asarray(v, float), (n,) if d is None else (n, d)).copy()
    _acc.append((np.asarray(P, float), np.asarray(N, float), f(col, 3),
                 f(born), f(emi), f(spec), f(ao), f(kind), f(ph)))

# >>> scene
import numpy as np

rng = np.random.default_rng(2027)
TIERS = [(.06, .50, .34), (.22, .42, .32), (.38, .34, .30),
         (.54, .27, .28), (.69, .20, .26), (.83, .12, .22)]
L = np.array([-.4, .6, .7])           # the sun
L /= np.linalg.norm(L)

def hull(y):                          # tree radius at height y
    r = np.zeros_like(y)
    for y0, R, h in TIERS:
        k = (y >= y0) & (y <= y0 + h)
        w = R * (1 - (y - y0) / h)
        r = np.where(k, np.maximum(r, w), r)
    return np.maximum(r, .03)

def unit(v):                          # normalise rows
    return v / np.linalg.norm(v, axis=1, keepdims=True)

# --- 1. trunk and snow ----------------------------------
BARK = np.array([(110, 72, 40), (84, 52, 28)])
a = rng.uniform(0, 2 * np.pi, 900)
y = rng.uniform(-.19, .1, 900)
add(np.c_[.07 * np.cos(a), y, .07 * np.sin(a)],
    np.c_[np.cos(a), 0 * a, np.sin(a)],
    BARK[rng.integers(0, 2, 900)], born=rng.uniform(0, .5, 900))

a = rng.uniform(0, 2 * np.pi, 3000)
r = .58 * np.sqrt(rng.random(3000))
add(np.c_[r * np.cos(a), -.18 + 0 * a, r * np.sin(a)],
    np.tile([0, 1, 0], (3000, 1)), (196, 210, 232),
    ao=1.1, born=rng.uniform(.1, 1, 3000))

# --- 2. tiers: layered boughs with scalloped hems -------
GREENS = np.array([(24, 112, 54), (40, 152, 72), (66, 192, 92),
                   (124, 216, 92)], float)
for k, (y0, R, h) in enumerate(TIERS):
    n = int(46000 * R * h)
    t = rng.random(n) ** 1.4              # denser at the hem
    a = rng.uniform(0, 2 * np.pi, n)
    sc = .5 + .5 * np.cos(9 * a + k)      # scalloped hem
    y = y0 + t * h - .05 * sc * np.exp(-16 * t)
    fr = np.where(rng.random(n) < .75, rng.uniform(.9, 1, n),
                  rng.uniform(.25, .9, n))
    r = R * (1 - t) * (1 + .1 * sc * np.exp(-10 * t)) * fr
    nrm = unit(np.c_[np.cos(a), R / h + 0 * a, np.sin(a)]
               + rng.normal(0, .3, (n, 3)))
    col = GREENS[rng.integers(0, 4, n)]
    snow = (t < .06) & (fr > .9) & (rng.random(n) < .1)
    col[snow] = (230, 242, 235)           # snow-dusted tips
    ao = .35 + .65 * fr ** 1.5        # deep needles are dark
    ao *= .4 + .9 * (1 - t) ** 1.5    # bright hems, dark under
    add(np.c_[r * np.cos(a), y, r * np.sin(a)], nrm, col, ao=ao,
        born=.2 + .38 * k + rng.uniform(0, .5, n))

# --- 3. baubles: shiny spheres on every tier ------------
BALLS = np.array([(205, 30, 45), (236, 182, 52),
                  (40, 100, 225)], float)

def ball(c, rad, n=320):              # n points on a sphere
    v = unit(rng.normal(size=(n, 3)))
    return c + rad * v, v

for k, (y0, R, h) in enumerate(TIERS):
    for j in range(7 - k):
        a = 2 * np.pi * j / (7 - k) + 1.1 * k
        tt = .14 + .2 * rng.random()
        rr = R * (1 - tt) * 1.03
        c = np.array([rr * np.cos(a), y0 + tt * h - .04,
                      rr * np.sin(a)])
        P, v = ball(c, .058 - .003 * k)
        add(P, v, BALLS[(j + k) % 3], spec=.3, emi=.5,
            born=2.6 + rng.random())

# --- 4. gifts: boxes with ribbons and bows --------------
def box(cx, cz, s, h, body, rib, born, n=2600):
    p = np.array([s, h, h, h, h]) / (s + 4 * h)
    f = rng.choice(5, n, p=p)            # top + four sides
    u, v = rng.uniform(-s, s, (2, n)); w = rng.uniform(0, h, n)
    P = np.c_[cx + np.where(f == 1, s, np.where(f == 2, -s, u)),
              -.17 + np.where(f == 0, h, w),
              cz + np.where(f == 3, s, np.where(f == 4, -s, v))]
    N = np.array([(0, 1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1),
                  (0, 0, -1)])[f]
    on = (abs(P[:, 0] - cx) < .018) | (abs(P[:, 2] - cz) < .018)
    add(P, N, np.where(on[:, None], rib, body), spec=.15,
        born=born + rng.random(n) * .6)
    q = unit(rng.normal(size=(300, 3)))   # the bow: two loops
    sg = rng.choice([-1, 1], 300)
    B = np.c_[cx + sg * .04 + .034 * q[:, 0],
              -.17 + h + .03 + .03 * q[:, 1],
              cz + .014 * q[:, 2]]
    add(B, q, rib, born + .8, spec=.3)

for i, (d, s, h, body, rib) in enumerate([
        (60, .12, .17, (205, 36, 52), (250, 205, 80)),
        (165, .11, .15, (30, 150, 100), (246, 230, 180)),
        (255, .10, .13, (236, 186, 60), (214, 44, 66)),
        (335, .09, .12, (60, 120, 215), (255, 255, 255))]):
    d = np.radians(d)
    box(.52 * np.cos(d), .52 * np.sin(d), s, h, body, rib,
        2.8 + .1 * i)

# --- 5. the star: view-space, so it always faces us -----
STAR_T = 3.8
STAR_A = rng.uniform(0, 2 * np.pi, 900)
STAR_F = np.abs(np.cos(2.5 * (STAR_A - np.pi / 2))) ** 1.3
STAR_R = (.045 + .06 * STAR_F) * np.sqrt(rng.random(900))
STAR_C = np.array([(236, 178, 40), (255, 222, 120)], float)
STAR_K = rng.integers(0, 2, 900)

def star(t):                       # a glowing five-point star
    g = min(1, (t - STAR_T) / .4) ** .5
    w = .35 * np.sin(2 * t)           # it sways as it hangs
    x = STAR_R * np.cos(STAR_A) * g
    y = STAR_R * np.sin(STAR_A) * g
    P = np.c_[x * np.cos(w), 1.11 + y, x * np.sin(w)]
    return P, np.tile([0, 0, 1.], (900, 1)), STAR_C[STAR_K]

# --- 6. light, project, z-buffer -------------------------
def shade(N, th, spec, ao):           # lighting per point
    c, s = np.cos(th), np.sin(th)
    n = np.c_[N[:, 0] * c + N[:, 2] * s, N[:, 1],
              -N[:, 0] * s + N[:, 2] * c]
    dif = np.clip(n @ L, 0, 1)
    refl = np.clip(2 * dif * n[:, 2] - L[2], 0, 1)
    return (.2 + .8 * dif) * ao, refl ** 40 * spec

def project(P, th, scale=500, tilt=.08):
    c, s = np.cos(th), np.sin(th)
    x = P[:, 0] * c + P[:, 2] * s
    z = -P[:, 0] * s + P[:, 2] * c
    k = 1 / (1 - .35 * z)             # light perspective
    y = (P[:, 1] - .5) * np.cos(tilt) - z * np.sin(tilt)
    return 520 + x * k * scale, 420 - y * k * scale, z

# --- 7. the greeting ------------------------------------
MSG = "* MERRY CHRISTMAS & HAPPY NEW YEAR 2027 *"

def typed(t, t0=4.6, cps=16):
    return MSG[: int(np.clip((t - t0) * cps, 0, len(MSG)))]

SUB = "from Razorpay AI Labs"

def sub_typed(t, t0=7.6, cps=20):
    return SUB[: int(np.clip((t - t0) * cps, 0, len(SUB)))]
# <<< scene

POS, NRM, COL, BORN, EMI, SPEC, AO, KIND, PH = [
    np.concatenate([a[i] for a in _acc]) for i in range(9)]
RJ = np.random.default_rng(5).random(len(POS))
NS = len(POS)

# ------------------------------------------------------------------ code panel
_src = open(__file__).read().split("\n")
_a = next(i for i, l in enumerate(_src) if l.startswith("# >>> scene")) + 1
_b = next(i for i, l in enumerate(_src) if l.startswith("# <<< scene"))
CODE = _src[_a:_b]
assert max(len(l) for l in CODE) <= 66, max(len(l) for l in CODE)

import re
KW = {"def", "for", "in", "import", "return", "if", "as", "not"}
LH = 28
C_FONT = ImageFont.truetype(F_REG, 20)
CW = C_FONT.getlength("M")
COL_CODE = {"kw": (255, 123, 114), "str": (165, 214, 255), "num": (121, 192, 255),
            "com": (110, 124, 140), "fn": (210, 168, 255), "txt": (201, 209, 217),
            "sec": (126, 231, 135)}
PANEL = (14, 19, 28)

def tokens(line):
    if line.strip().startswith("# ---"):
        return [(line, "sec")]
    out = []
    pat = re.compile(r'(#.*$)|("[^"]*")|(\b\d[\d.]*\b)|([A-Za-z_]\w*)|(\s+|.)')
    for m in pat.finditer(line):
        s = m.group(0)
        if m.group(1): k = "com"
        elif m.group(2): k = "str"
        elif m.group(3): k = "num"
        elif m.group(4):
            if s in KW: k = "kw"
            elif line[m.end():m.end() + 1] == "(": k = "fn"
            else: k = "txt"
        else: k = "txt"
        out.append((s, k))
    return out

def build_code_img():
    img = Image.new("RGB", (880, LH * len(CODE) + 600), PANEL)
    d = ImageDraw.Draw(img)
    for i, line in enumerate(CODE):
        y = 20 + i * LH
        d.text((24, y), str(i + 1).rjust(3), font=C_FONT, fill=(70, 82, 98))
        x = 80
        for s, k in tokens(line):
            d.text((x, y), s, font=C_FONT, fill=COL_CODE[k])
            x += CW * len(s)
    return np.array(img)

CODE_IMG = build_code_img()

def line_of(marker, plus=0):
    for i, l in enumerate(CODE):
        if marker in l: return i + plus
    raise KeyError(marker)

KEYS = [(0, 0), (0.3, line_of("# --- 1.")), (1.2, line_of("# --- 2.", 6)),
        (2.5, line_of("# --- 3.", 3)), (3.1, line_of("# --- 4.", 2)),
        (3.8, line_of("# --- 5.")), (4.4, line_of("# --- 6.")),
        (4.6, line_of("# --- 7.", 1)), (7.6, line_of("SUB = ")),
        (12.0, len(CODE) - 4)]
KT = [k[0] for k in KEYS]; KL = [k[1] for k in KEYS]

# ------------------------------------------------------------------ static layers
RIGHT = np.zeros((H, 880, 3), np.uint8); RIGHT[:] = PANEL
_im = Image.fromarray(RIGHT); _d = ImageDraw.Draw(_im)
F_UI = ImageFont.truetype(F_REG, 19); F_UIB = ImageFont.truetype(F_BOLD, 19)
_d.rectangle([0, 0, 880, TOP - 1], fill=(18, 24, 36))
_d.line([(0, TOP), (880, TOP)], fill=(34, 44, 62))
for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
    _d.ellipse([22 + i * 26, 20, 36 + i * 26, 34], fill=c)
_d.rectangle([140, 12, 470, TOP], fill=PANEL)
_d.text((160, 18), "razorpay_ai_labs_tree.py", font=F_UI, fill=(201, 209, 217))
_d.text((780, 18), "Python", font=F_UI, fill=(110, 124, 140))
_d.rectangle([0, H - BOT, 880, H], fill=(18, 24, 36))
_d.ellipse([24, H - 31, 36, H - 19], fill=(39, 201, 63))
_d.text((48, H - 36), "running  \u2014  30 fps", font=F_UI, fill=(150, 162, 178))
_d.text((640, H - 36), "python 3.12  utf-8", font=F_UI, fill=(110, 124, 140))
RIGHT = np.array(_im)

LEFT = np.zeros((H, SPLIT, 3), np.uint8)
_im = Image.fromarray(LEFT); _d = ImageDraw.Draw(_im)
_d.rectangle([0, 0, SPLIT, TOP - 1], fill=(18, 24, 36))
_d.line([(0, TOP), (SPLIT, TOP)], fill=(34, 44, 62))
_d.rounded_rectangle([20, 11, 236, 45], radius=8, fill=(7, 38, 84))
_d.text((38, 17), "RAZORPAY AI LABS", font=F_UIB, fill=(255, 255, 255))
_d.line([(SPLIT - 1, 0), (SPLIT - 1, H)], fill=(34, 44, 62), width=2)
LEFT = np.array(_im)

yy, xx = np.mgrid[0:H - TOP, 0:SPLIT].astype(np.float32)
VIG = (1 - 0.42 * np.clip(np.sqrt(((xx - 520) / 560) ** 2 + ((yy - 500) / 620) ** 2) - 0.45, 0, 1) ** 1.2)[..., None]
SCAN = np.where((np.arange(H - TOP) % 3) == 0, 0.9, 1.0).astype(np.float32)[:, None, None]

# glyph atlas: 0 blank, 1..9 ramp, 10 full block
RAMP = " .:-=+*#%@"
_f = ImageFont.truetype(F_BOLD, 9)
ATLAS = np.zeros((11, CELL_H, CELL_W), np.float32)
for i in range(1, 10):
    g = Image.new("L", (CELL_W, CELL_H), 0)
    ImageDraw.Draw(g).text((CELL_W / 2, CELL_H / 2), RAMP[i], font=_f, fill=255, anchor="mm")
    ATLAS[i] = np.array(g, np.float32) / 255
ATLAS[10] = 1.0

F_G = ImageFont.truetype(F_BOLD, 38)
F_G2 = ImageFont.truetype(F_BOLD, 28)

# snowfall
NFL = 170
FX = np.random.default_rng(3).uniform(0, SPLIT, NFL)
FY = np.random.default_rng(4).uniform(0, 860, NFL)
FV = np.random.default_rng(5).uniform(40, 110, NFL)
FP = np.random.default_rng(6).uniform(0, 6.28, NFL)

def smooth_line(t):
    return float(np.interp(t, KT, KL))

# ------------------------------------------------------------------ frame
def tree_cells(t):
    th = np.radians(30 * t)                    # 360 degrees in 12 s
    idx = np.nonzero(BORN <= t)[0]
    P, N, C, B = POS[idx], NRM[idx], COL[idx], BORN[idx]
    E, S, A, K, Ph, R = EMI[idx], SPEC[idx], AO[idx], KIND[idx], PH[idx], RJ[idx]
    ROT = np.ones(len(idx))
    if t >= STAR_T:
        p, n, c = star(t); m = len(p)
        P = np.r_[P, p]; N = np.r_[N, n]; C = np.r_[C, c]; B = np.r_[B, np.full(m, STAR_T)]
        E = np.r_[E, np.full(m, .55)]; S = np.r_[S, np.zeros(m)]; A = np.r_[A, np.ones(m)]
        K = np.r_[K, np.full(m, 2)]; Ph = np.r_[Ph, np.zeros(m)]
        R = np.r_[R, np.full(m, .5)]; ROT = np.r_[ROT, np.zeros(m)]
    TH = th * ROT
    px, py, z = project(P, TH)
    lit, spec = shade(N, TH, S, A)
    tw = np.where(K == 1, .55 + .45 * np.sin(t * 5 + Ph), 1.0)
    tw = np.where(K == 2, .88 + .12 * np.sin(t * 6), tw)
    fog = .62 + .38 * np.clip(z + .5, 0, 1)
    fog = 1 - (1 - fog) * (1 - E)
    rgb = C * ((lit * (1 - E) + E * tw) * fog)[:, None] + 200 * spec[:, None]
    age = t - B
    fl = np.clip(1 - age / .3, 0, 1)[:, None] * .75
    rgb = rgb * (1 - fl) + 255 * fl
    rgb = np.clip(rgb * 1.32, 0, 255)
    lum = rgb.max(1) / 255
    lev = np.clip(np.rint(1 + 8.99 * lum ** .7 + 1.1 * (R - .5)), 3, 10).astype(int)
    lev = np.where(E > .5, 10, np.minimum(lev, 9))
    col = np.floor(px / CELL_W).astype(int); row = np.floor(py / CELL_H).astype(int)
    ok = (col >= 0) & (col < WC) & (row >= 0) & (row < HC)
    order = np.argsort(z[ok]); ii = np.nonzero(ok)[0][order]
    buf = np.full(HC * WC, -1, int)
    buf[(row[ii] * WC + col[ii])] = ii
    return buf.reshape(HC, WC), lev, rgb, len(P)

def frame(i):
    t = i / FPS
    ch = np.zeros((HC, WC), int); rc = np.zeros((HC, WC, 3), np.float32)
    # snow behind
    fx = (FX + 20 * np.sin(t * .8 + FP)) % SPLIT
    fy = (FY + FV * t) % 860
    fc = (fx // CELL_W).astype(int); fr = (fy // CELL_H).astype(int)
    back = np.arange(NFL) < 100
    far = np.arange(NFL) % 2 == 0
    fl_ch = np.where(far, 2, 6)
    fl_rgb = np.where(far[:, None], (85, 100, 125), (190, 205, 230)).astype(np.float32)
    ch[fr[back], fc[back]] = fl_ch[back]; rc[fr[back], fc[back]] = fl_rgb[back]
    # tree
    buf, lev, rgb, npts = tree_cells(t)
    m = buf >= 0
    ch[m] = lev[buf[m]]; rc[m] = rgb[buf[m]]
    # snow in front
    fr_ = ~back
    e = ch[fr[fr_], fc[fr_]] == 0
    ch[fr[fr_][e], fc[fr_][e]] = fl_ch[fr_][e]; rc[fr[fr_][e], fc[fr_][e]] = fl_rgb[fr_][e]
    # compose glyphs
    g = ATLAS[ch][..., None] * rc[:, :, None, None, :]
    reg = g.transpose(0, 2, 1, 3, 4).reshape(HC * CELL_H, WC * CELL_W, 3)
    left = LEFT.astype(np.float32)
    left[TOP:TOP + reg.shape[0]] = reg
    # text (before bloom)
    pil = Image.fromarray(np.clip(left, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(pil)
    d.text((290, 18), f"rotation {(30 * t) % 360:5.1f}\u00b0", font=F_UI, fill=(150, 162, 178))
    d.text((560, 18), f"particles {npts:,}", font=F_UI, fill=(150, 162, 178))
    txt = typed(t)
    if txt:
        x0 = 520 - F_G.getlength(MSG) / 2
        d.text((x0, 932), txt, font=F_G, fill=(255, 84, 100))
        if len(txt) < len(MSG) or int(t * 2) % 2 == 0:
            cx = x0 + F_G.getlength(txt)
            d.rectangle([cx + 2, 937, cx + 20, 975], fill=(255, 84, 100))
    txt2 = sub_typed(t)
    if txt2:
        d.text((520 - F_G2.getlength(SUB) / 2, 996), txt2, font=F_G2, fill=(51, 149, 255))
    left = np.array(pil, np.float32)
    # bloom + scanlines + vignette on the tree panel
    body = left[TOP:]
    small = cv2.resize(body, (SPLIT // 4, (H - TOP) // 4), interpolation=cv2.INTER_AREA)
    br = np.clip(small - 70, 0, None)
    bl = cv2.GaussianBlur(br, (0, 0), 2.5) * .9 + cv2.GaussianBlur(br, (0, 0), 8) * 1.1
    bl = cv2.resize(bl, (SPLIT, H - TOP), interpolation=cv2.INTER_LINEAR)
    body = (body + bl) * SCAN * VIG
    left[TOP:] = body
    # code panel
    al = smooth_line(t)
    off = int(max(0, al * LH - 430))
    ch_h = H - TOP - BOT
    crop = CODE_IMG[off:off + ch_h].astype(np.float32)
    by = int(20 + al * LH - off)
    seg = crop[by - 2:by + LH - 2]
    crop[by - 2:by + LH - 2] = seg * .65 + np.array([45, 70, 110], np.float32) * .35
    right = RIGHT.copy(); right[TOP:TOP + ch_h] = np.clip(crop, 0, 255).astype(np.uint8)
    out = np.empty((H, W, 3), np.uint8)
    out[:, :SPLIT] = np.clip(left, 0, 255).astype(np.uint8)
    out[:, SPLIT:] = right
    return out

def work(i):
    return frame(i).tobytes()

if __name__ == "__main__":
    usage = ("usage:\n  python razorpay_ai_labs_tree.py still <seconds> out.png\n"
             "  python razorpay_ai_labs_tree.py render out.mp4 [music.mp3]")
    if len(sys.argv) < 3: sys.exit(usage)
    mode = sys.argv[1]
    if mode == "still" and len(sys.argv) == 4:
        Image.fromarray(frame(int(float(sys.argv[2]) * FPS))).save(sys.argv[3])
    elif mode == "render":
        out = sys.argv[2]
        music = sys.argv[3] if len(sys.argv) > 3 else None
        tmp = out if not music else out + ".silent.mp4"
        ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
             "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", tmp],
            stdin=subprocess.PIPE)
        with Pool(os.cpu_count() or 2) as p:
            for b in p.imap(work, range(NF), chunksize=6):
                ff.stdin.write(b)
        ff.stdin.close(); ff.wait()
        if music:                          # trim to the video, fade in 0.4s and out 2s
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-i", music,
                "-filter_complex", f"[1:a]atrim=0:{DUR},afade=t=in:d=0.4,"
                                   f"afade=t=out:st={DUR - 2}:d=2[a]",
                "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-shortest", out], check=True)
            os.remove(tmp)
    else:
        sys.exit(usage)
