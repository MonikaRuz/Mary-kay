import numpy as np, math, sys, subprocess, glob, os
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from multiprocessing import Pool

W, H, FPS = 1920, 1080, 30
HERE = os.path.dirname(os.path.abspath(__file__))
FONT_SCRIPT = HERE + "/fonts/GreatVibes.ttf"
FONT_SERIF = HERE + "/fonts/Playfair.ttf"

# ---------------- timeline ----------------
INTRO = 5.0
DUR = [9.0, 6.5, 7.5, 10.0, 7.5, 9.0, 8.0, 6.5, 8.5, 8.0, 8.5, 8.5, 9.0, 9.0]
TR = 1.4          # transition length (overlap of two cards)
OUTRO = 11.5
starts = []
t = INTRO - TR
for d in DUR:
    starts.append(t)
    t += d - TR
OUTRO_START = t
TOTAL = OUTRO_START + OUTRO + 0.6
NFRAMES = int(round(TOTAL * FPS))
LOGO_T = OUTRO_START + 5.4
ROT = [-2.2, 1.8, -1.5, 2.0, -1.8, 1.5, -2.0, 2.2, -1.6, 1.9, -2.1, 1.6, -1.7, 2.0]
# transition into card i (index i), and the final one (index 14 = into outro)
KINDS = ["zoom", "flip", "slide", "swirl", "drop", "zoom", "flip", "slide", "swirl", "drop", "zoom", "flip", "slide", "swirl", "finale", "finale"]
TSTART = [starts[0]] + [starts[i] for i in range(1, 14)] + [OUTRO_START, LOGO_T - 0.3]

GOLD = (0.83, 0.60, 0.27)
CHAMP = (0.96, 0.82, 0.58)
ROSE = (0.88, 0.38, 0.55)
BLUSH = (1.0, 0.72, 0.80)
WHITE = (1.0, 1.0, 1.0)


def clamp(x):
    return min(max(x, 0.0), 1.0)


def smooth(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def ease_in(x):
    x = clamp(x)
    return x ** 3


def ease_back(x):
    x = clamp(x)
    c = 1.9
    return 1 + (c + 1) * (x - 1) ** 3 + c * (x - 1) ** 2


# ---------------- sprites ----------------
def gauss_a(r, sharp=1.0):
    s = max(2, int(r * 3))
    y, x = np.mgrid[-s:s + 1, -s:s + 1].astype(np.float32)
    return np.exp(-((x * x + y * y) / (r * r)) * 1.6 * sharp)


def star_a(r):
    s = int(r * 1.1) + 2
    y, x = np.mgrid[-s:s + 1, -s:s + 1].astype(np.float32)
    ax, ay = np.abs(x) / r, np.abs(y) / r
    a = np.exp(-(ax * 14) ** 2 / 4) * np.clip(1 - ay, 0, 1) ** 2 + np.exp(-(ay * 14) ** 2 / 4) * np.clip(1 - ax, 0, 1) ** 2
    a += 0.8 * np.exp(-((ax ** 2 + ay ** 2) * 30))
    return np.clip(a, 0, 1)


def ring_rgba(r, width, col, alpha):
    s = int(r + 6)
    y, x = np.mgrid[-s:s + 1, -s:s + 1].astype(np.float32)
    d = np.abs(np.sqrt(x * x + y * y) - r)
    a = np.clip(1 - (d - width / 2), 0, 1) * alpha
    return np.ones(a.shape + (3,), np.float32) * np.array(col, np.float32), a


def blend(frame, rgb, a, cx, cy):
    h, w = a.shape[:2]
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    sx0, sy0 = max(0, -x0), max(0, -y0)
    x0c, y0c, x1c, y1c = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if x1c <= x0c or y1c <= y0c:
        return
    aa = a[sy0:sy0 + (y1c - y0c), sx0:sx0 + (x1c - x0c)]
    if aa.ndim == 2:
        aa = aa[..., None]
    if isinstance(rgb, np.ndarray) and rgb.ndim == 3:
        rr = rgb[sy0:sy0 + (y1c - y0c), sx0:sx0 + (x1c - x0c)]
    else:
        rr = np.array(rgb, np.float32)
    reg = frame[y0c:y1c, x0c:x1c]
    frame[y0c:y1c, x0c:x1c] = reg + (rr - reg) * aa


def add(frame, a, col, cx, cy, k):
    h, w = a.shape[:2]
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    sx0, sy0 = max(0, -x0), max(0, -y0)
    x0c, y0c, x1c, y1c = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if x1c <= x0c or y1c <= y0c:
        return
    aa = a[sy0:sy0 + (y1c - y0c), sx0:sx0 + (x1c - x0c)][..., None]
    frame[y0c:y1c, x0c:x1c] += aa * np.array(col, np.float32) * k


def text_layer(text, font, top, bot, pad=50, track=0):
    tmp = Image.new("L", (10, 10))
    bbox = ImageDraw.Draw(tmp).textbbox((0, 0), text, font=font)
    tw = sum(font.getlength(ch) for ch in text) + track * (len(text) - 1)
    w, h = int(tw) + 2 * pad, bbox[3] - bbox[1] + 2 * pad
    mask = Image.new("L", (w, h), 0)
    dm = ImageDraw.Draw(mask)
    xx_ = pad
    for ch in text:
        dm.text((xx_, pad - bbox[1]), ch, font=font, fill=255)
        xx_ += font.getlength(ch) + track
    m = np.array(mask, np.float32) / 255
    yy = np.linspace(0, 1, h)[:, None, None]
    xx = np.linspace(0, 1, w)[None, :, None]
    top, bot = np.array(top, np.float32), np.array(bot, np.float32)
    rgb = top * (1 - yy) + bot * yy + 0.06 * np.sin(xx * 12 + yy * 6)
    rgb = np.clip(rgb * np.ones((h, w, 3), np.float32), 0, 1)
    glow = np.array(mask.filter(ImageFilter.GaussianBlur(16)), np.float32) / 255
    sh = np.array(mask.filter(ImageFilter.GaussianBlur(4)), np.float32) / 255
    return dict(rgb=rgb, m=m, glow=glow, sh=sh)


# ---------------- assets ----------------
def build_assets():
    A = {}
    rng = np.random.default_rng(11)
    # blobs for the background (rendered at 1/4 resolution)
    A["blobs"] = [
        dict(col=(1.0, 0.80, 0.86), r=0.55, x=0.15, y=0.25, ax=0.10, ay=0.08, f=0.05, ph=0.0),
        dict(col=(1.0, 0.86, 0.78), r=0.50, x=0.85, y=0.80, ax=0.08, ay=0.10, f=0.04, ph=1.5),
        dict(col=(0.98, 0.70, 0.80), r=0.45, x=0.80, y=0.15, ax=0.09, ay=0.07, f=0.06, ph=3.0),
        dict(col=(0.97, 0.86, 0.96), r=0.50, x=0.20, y=0.90, ax=0.10, ay=0.06, f=0.05, ph=4.2),
        dict(col=(1.0, 0.92, 0.90), r=0.40, x=0.50, y=0.50, ax=0.12, ay=0.08, f=0.03, ph=2.2),
    ]
    sw, sh = W // 4, H // 4
    y, x = np.mgrid[0:sh, 0:sw].astype(np.float32)
    A["sx"], A["sy"] = x / sw, y / sh
    base_tl = np.array([1.0, 0.95, 0.96], np.float32)
    base_br = np.array([0.97, 0.80, 0.86], np.float32)
    g = ((A["sx"] + A["sy"]) / 2)[..., None]
    A["sbase"] = base_tl * (1 - g) + base_br * g

    # thin golden rings drifting in background
    A["rings"] = []
    for r, x0, y0, w_ in [(330, 250, 820, 2.2), (220, 1700, 260, 2.0), (140, 1580, 900, 1.6), (90, 330, 170, 1.4), (480, 1850, 1000, 1.8)]:
        rgb, a = ring_rgba(r, w_, GOLD, 0.35)
        A["rings"].append(dict(rgb=rgb, a=a, x=x0, y=y0, ph=rng.uniform(0, 6.28)))
    # sparkle stars & glitter
    A["star"] = {r: star_a(r) for r in (8, 12, 18, 26, 40, 60)}
    A["dot"] = {r: gauss_a(r) for r in (1.2, 1.8, 2.6, 3.6, 5)}
    A["glow_big"] = gauss_a(60)
    A["twinkles"] = [dict(x=rng.uniform(60, W - 60), y=rng.uniform(60, H - 60), r=[12, 18, 26][rng.integers(3)],
                          ph=rng.uniform(0, 6.28), f=rng.uniform(0.5, 1.2),
                          col=[GOLD, CHAMP, WHITE][rng.integers(3)]) for _ in range(26)]
    A["glitter"] = []
    for _ in range(170):
        k = [1.2, 1.8, 2.6, 3.6, 5][rng.integers(5)]
        A["glitter"].append(dict(k=k, x=rng.uniform(0, W), y=rng.uniform(0, H + 40), v=20 + 10 * k + rng.uniform(0, 20),
                                 amp=rng.uniform(8, 30), f=rng.uniform(0.2, 0.6), ph=rng.uniform(0, 6.28),
                                 col=[GOLD, WHITE, WHITE, CHAMP, ROSE][rng.integers(5)], a=rng.uniform(0.45, 0.9)))
    # hanging ornaments (thin line + star / bauble) on both edges
    A["hang"] = []
    for x0, L, kind in [(120, 230, "star"), (230, 380, "ball"), (340, 170, "star"), (1580, 200, "ball"), (1690, 340, "star"), (1800, 250, "ball")]:
        A["hang"].append(dict(x=x0, L=L, kind=kind, ph=rng.uniform(0, 6.28)))
    A["ball_rgb"], A["ball_a"] = ball_sprite(26)

    # vignette
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    v = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    A["vig"] = np.clip(v - 0.75, 0, 1)[..., None] * 0.35
    A["vigcol"] = np.array([0.93, 0.62, 0.72], np.float32)

    # cards
    A["cards"] = []
    for f in sorted(glob.glob(HERE + "/cut/card*.png")):
        im = Image.open(f).convert("RGBA")
        s = 820 / max(im.size)
        im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
        arr = np.array(im, np.float32) / 255
        arr[..., :3] = np.clip(1.10 * arr[..., :3] ** 0.82, 0, 1)
        pad = 50
        big = np.zeros((arr.shape[0] + 2 * pad, arr.shape[1] + 2 * pad, 4), np.float32)
        big[pad:-pad, pad:-pad] = arr
        A["cards"].append(Image.fromarray((big * 255).astype(np.uint8), "RGBA"))

    # particles for each transition
    A["parts"] = []
    for i, kind in enumerate(KINDS):
        r = np.random.default_rng(100 + i)
        n = 150 if kind != "finale" else 260
        P = dict(ang=r.uniform(0, 6.283, n), spd=r.uniform(250, 1100, n), size=r.choice([8, 12, 18, 26], n),
                 isstar=r.random(n) < 0.45, col=r.integers(0, 4, n), life=r.uniform(0.6, 1.0, n),
                 x=r.uniform(-100, W + 100, n), y=r.uniform(0, H, n), del_=r.uniform(0, 0.35, n),
                 rad=r.uniform(380, 560, n), sp=r.uniform(-1, 1, n))
        A["parts"].append(P)

    # titles in fonts close to the Mary Kay lockup
    def oswald(size):
        f = ImageFont.truetype(HERE + "/fonts/Oswald.ttf", size); f.set_variation_by_name("Medium"); return f
    def mont(size):
        f = ImageFont.truetype(HERE + "/fonts/Montserrat.ttf", size); f.set_variation_by_name("Medium"); return f
    INK = (0.14, 0.12, 0.13)
    RS = (0.78, 0.26, 0.45)
    A["t1"] = text_layer("PŘÁNÍ PRO MARY KAY", oswald(158), INK, INK, track=4)
    A["t2"] = text_layer("DO ROKU 2027", mont(54), RS, RS, track=22)
    A["o1"] = text_layer("VESELÉ VÁNOCE", oswald(150), INK, INK, track=4)
    A["o2"] = text_layer("A ÚSPĚŠNÝ ROK 2027", mont(50), RS, RS, track=18)
    lg = Image.open(HERE + "/logo/logo_hi.png").convert("RGBA")
    lg = lg.crop(lg.getbbox())
    lw = 980
    lg = lg.resize((lw, int(lg.height * lw / lg.width)), Image.LANCZOS)
    pad = 50
    big = Image.new("RGBA", (lg.width + 2 * pad, lg.height + 2 * pad), (0, 0, 0, 0))
    big.paste(lg, (pad, pad))
    arr = np.asarray(big, np.float32) / 255
    am = Image.fromarray((arr[..., 3] * 255).astype(np.uint8))
    A["logo"] = dict(rgb=arr[..., :3].copy(), m=arr[..., 3].copy(),
                     glow=np.asarray(am.filter(ImageFilter.GaussianBlur(18)), np.float32) / 255,
                     sh=np.asarray(am.filter(ImageFilter.GaussianBlur(5)), np.float32) / 255)
    return A


def ball_sprite(r):
    s = r + 4
    y, x = np.mgrid[-s:s + 1, -s:s + 1].astype(np.float32)
    d = np.sqrt(x * x + y * y)
    a = np.clip(r - d + 0.5, 0, 1)
    hl = np.exp(-(((x + r * 0.35) ** 2 + (y + r * 0.35) ** 2) / (r * r * 0.08)))
    shade = 0.75 + 0.25 * (1 - (x + y) / (2 * r))
    rgb = np.array(ROSE, np.float32) * shade[..., None]
    rgb = rgb * (1 - hl[..., None]) + hl[..., None]
    return np.clip(rgb, 0, 1), a


A = None


def init():
    global A
    A = build_assets()


# ---------------- background ----------------
def background(t):
    sm = A["sbase"].copy()
    for b in A["blobs"]:
        cx = b["x"] + b["ax"] * math.sin(t * b["f"] * 6.28 + b["ph"])
        cy = b["y"] + b["ay"] * math.cos(t * b["f"] * 5.0 + b["ph"])
        d2 = ((A["sx"] - cx) * 16 / 9) ** 2 + (A["sy"] - cy) ** 2
        a = np.exp(-d2 / (b["r"] ** 2) * 2.2)[..., None] * 0.75
        sm = sm * (1 - a) + np.array(b["col"], np.float32) * a
    fr = np.asarray(Image.fromarray((np.clip(sm, 0, 1) * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR), np.float32) / 255
    fr = fr * (1 - A["vig"]) + A["vigcol"] * A["vig"]
    for r in A["rings"]:
        blend(fr, r["rgb"], r["a"], r["x"] + 25 * math.sin(t * 0.15 + r["ph"]), r["y"] + 18 * math.cos(t * 0.12 + r["ph"]))
    # hanging ornaments
    for h in A["hang"]:
        sway = 4 * math.sin(t * 0.8 + h["ph"])
        x_end = h["x"] + sway
        n = h["L"]
        xs = np.linspace(h["x"], x_end, n).astype(int)
        ys = np.arange(n)
        fr[ys, xs] = fr[ys, xs] * 0.45 + np.array(GOLD, np.float32) * 0.55
        if h["kind"] == "star":
            st = A["star"][40]
            blend(fr, GOLD, st * 0.95, x_end, n + 10)
            blend(fr, WHITE, A["star"][18] * (0.5 + 0.5 * math.sin(t * 2 + h["ph"])), x_end, n + 10)
        else:
            blend(fr, A["ball_rgb"], A["ball_a"], x_end, n + 26)
    for s in A["twinkles"]:
        v = 0.5 + 0.5 * math.sin(t * s["f"] * 2.5 + s["ph"])
        blend(fr, s["col"], A["star"][s["r"]] * (v ** 2) * 0.9, s["x"], s["y"])
    return fr


def glitter(fr, t):
    for g in A["glitter"]:
        y = (g["y"] + g["v"] * t) % (H + 40) - 20
        x = g["x"] + g["amp"] * math.sin(t * g["f"] * 2 + g["ph"])
        tw = 0.6 + 0.4 * math.sin(t * 3 + g["ph"] * 3)
        blend(fr, g["col"], A["dot"][g["k"]] * g["a"] * tw, x, y)


# ---------------- cards ----------------
def draw_card(fr, idx, scale=1.0, sx=1.0, rot=0.0, dx=0.0, dy=0.0, alpha=1.0, blur=0.0, shade=0.0):
    if alpha <= 0.002 or scale <= 0.01 or sx <= 0.01:
        return
    img = A["cards"][idx]
    w, h = img.size
    im = img.resize((max(2, int(w * scale * sx)), max(2, int(h * scale))), Image.BICUBIC)
    if abs(rot) > 0.01:
        im = im.rotate(rot, resample=Image.BICUBIC, expand=True)
    if blur > 0.3:
        im = im.filter(ImageFilter.GaussianBlur(blur))
    arr = np.asarray(im, np.float32) / 255
    a = arr[..., 3]
    rgb = arr[..., :3] * (1 - shade)
    cx, cy = W / 2 + dx, H / 2 + 25 + dy
    shd = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(20)), np.float32) / 255
    blend(fr, (0.55, 0.22, 0.32), shd * 0.38 * alpha, cx + 16, cy + 26)
    blend(fr, rgb, a * alpha, cx, cy)


def card_state(i, t):
    """returns kwargs for card i at time t, or None"""
    st, d = starts[i], DUR[i]
    lt = t - st
    if lt < 0 or lt > d:
        return None
    base = dict(rot=ROT[i] + 0.5 * math.sin(lt * 0.9), dy=5 * math.sin(lt * 1.1), scale=1.0 + 0.03 * (lt / d))
    # incoming
    if lt < TR:
        p = lt / TR
        k = KINDS[i]
        upd = enter(k, p, base)
        if upd is None:
            return None
        base.update(upd)
    # outgoing
    if lt > d - TR:
        p = (lt - (d - TR)) / TR
        k = KINDS[i + 1]
        upd = leave(k, p, base)
        if upd is None:
            return None
        base.update(upd)
    return base


def enter(k, p, b):
    if k == "zoom":
        q = (p - 0.25) / 0.75
        if q <= 0: return None
        return dict(scale=b["scale"] * (0.55 + 0.45 * ease_back(q)), alpha=smooth(q / 0.5), blur=6 * (1 - smooth(q)))
    if k == "flip":
        if p < 0.5: return None
        q = (p - 0.5) / 0.5
        return dict(sx=max(0.02, math.sin(q * math.pi / 2)), shade=0.35 * (1 - q), dy=b["dy"] - 30 * math.sin(q * math.pi))
    if k == "slide":
        q = (p - 0.15) / 0.85
        if q <= 0: return None
        e = ease_out(q)
        return dict(dx=1500 * (1 - e), rot=b["rot"] + 14 * (1 - e), blur=8 * (1 - smooth(q * 1.3)))
    if k == "swirl":
        q = (p - 0.45) / 0.55
        if q <= 0: return None
        e = ease_back(q)
        return dict(scale=b["scale"] * max(0.02, e), rot=b["rot"] + 200 * (1 - ease_out(q)), alpha=smooth(q / 0.3))
    if k == "drop":
        q = (p - 0.2) / 0.8
        if q <= 0: return None
        e = ease_back(q)
        return dict(dy=-1250 * (1 - e), rot=b["rot"] - 10 * (1 - e))
    return {}


def leave(k, p, b):
    if k == "zoom":
        q = p / 0.55
        if q >= 1: return None
        return dict(scale=b["scale"] * (1 + 0.6 * ease_in(q)), alpha=1 - smooth(q), blur=10 * smooth(q))
    if k == "flip":
        if p >= 0.5: return None
        q = p / 0.5
        return dict(sx=max(0.02, math.cos(q * math.pi / 2)), shade=0.35 * q, dy=b["dy"] - 30 * math.sin(q * math.pi))
    if k == "slide":
        q = p / 0.75
        if q >= 1: return None
        e = ease_in(q)
        return dict(dx=-1600 * e, rot=b["rot"] - 16 * e, blur=8 * smooth(q * 1.5))
    if k == "swirl":
        q = p / 0.55
        if q >= 1: return None
        return dict(scale=b["scale"] * (1 - ease_in(q)), rot=b["rot"] - 200 * ease_in(q), alpha=1 - smooth((q - 0.6) / 0.4))
    if k == "drop":
        q = p / 0.7
        if q >= 1: return None
        e = ease_in(q)
        return dict(dy=1300 * e, rot=b["rot"] + 18 * e)
    if k == "finale":
        q = p / 0.7
        if q >= 1: return None
        return dict(scale=b["scale"] * (1 - 0.25 * ease_in(q)), alpha=1 - smooth(q), blur=8 * smooth(q))
    return {}


# ---------------- transition overlays ----------------
COLS = [GOLD, CHAMP, WHITE, ROSE]


def overlay(fr, i, p):
    k = KINDS[i]
    P = A["parts"][i]
    cx, cy = W / 2, H / 2 + 25
    n = len(P["ang"])
    if k in ("flip", "zoom", "finale"):
        # radial burst of sparkles + soft flash
        tm = 0.5 if k == "flip" else 0.35
        fl = math.exp(-((p - tm) / 0.12) ** 2)
        add(fr, A["glow_big"], (1, 0.97, 0.95), cx, cy, 0) if False else None
        if fl > 0.01:
            g = gauss_a(260 if k != "finale" else 420)
            blend(fr, (1.0, 0.97, 0.97), g * 0.85 * fl, cx, cy)
        q = (p - tm + 0.05) / 0.9
        if q > 0:
            for j in range(n):
                lq = (q - P["del_"][j] * 0.3) / P["life"][j]
                if lq <= 0 or lq >= 1:
                    continue
                dist = P["spd"][j] * (1 - (1 - lq) ** 2) * (1.4 if k == "finale" else 0.9)
                x = cx + math.cos(P["ang"][j]) * dist
                y = cy + math.sin(P["ang"][j]) * dist * 0.75 + 120 * lq * lq
                a = (1 - lq) ** 1.2
                spr = A["star"][int(P["size"][j])] if P["isstar"][j] else A["dot"][5]
                blend(fr, COLS[P["col"][j]], spr * a, x, y)
    elif k == "slide":
        # glitter streak sweeping right -> left
        for j in range(n):
            ph = p * 1.3 - P["del_"][j]
            if ph <= 0 or ph >= 1:
                continue
            x = W + 150 - (W + 300) * ease_out(ph) * (0.8 + 0.4 * P["life"][j])
            y = cy + (P["y"][j] - H / 2) * 0.55 + 40 * math.sin(ph * 6 + P["sp"][j] * 3)
            a = math.sin(ph * math.pi)
            spr = A["star"][int(P["size"][j])] if P["isstar"][j] else A["dot"][5]
            blend(fr, COLS[P["col"][j]], spr * a, x, y)
            if P["isstar"][j]:
                for tr in range(1, 4):
                    blend(fr, COLS[P["col"][j]], A["dot"][1.8] * a * (0.6 - 0.15 * tr), x + tr * 22, y)
    elif k == "swirl":
        # spiral ring of sparkles
        for j in range(n):
            ph = p * 1.2 - P["del_"][j] * 0.5
            if ph <= 0 or ph >= 1:
                continue
            ang = P["ang"][j] + ph * 5 * (1 if P["sp"][j] > 0 else -1)
            rad = P["rad"][j] * (0.3 + 0.9 * math.sin(ph * math.pi))
            x, y = cx + math.cos(ang) * rad * 1.25, cy + math.sin(ang) * rad * 0.85
            a = math.sin(ph * math.pi)
            spr = A["star"][int(P["size"][j])] if P["isstar"][j] else A["dot"][5]
            blend(fr, COLS[P["col"][j]], spr * a, x, y)
    elif k == "drop":
        # falling sparkle shower from the top
        for j in range(n):
            ph = p * 1.25 - P["del_"][j]
            if ph <= 0 or ph >= 1:
                continue
            x = P["x"][j] * 0.6 + W * 0.2 + 30 * math.sin(ph * 8 + P["sp"][j] * 4)
            y = -60 + (H + 120) * ph * (0.7 + 0.5 * P["life"][j])
            a = math.sin(ph * math.pi)
            spr = A["star"][int(P["size"][j])] if P["isstar"][j] else A["dot"][5]
            blend(fr, COLS[P["col"][j]], spr * a, x, y)


def draw_title(fr, T, cx, cy, alpha, scale=1.0, reveal=1.0):
    rgb, m, glow, sh = T["rgb"], T["m"], T["glow"], T["sh"]
    if scale != 1.0:
        def rs(a):
            if a.ndim == 3:
                return np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((int(a.shape[1] * scale), int(a.shape[0] * scale)), Image.BICUBIC), np.float32) / 255
            return np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((int(a.shape[1] * scale), int(a.shape[0] * scale)), Image.BICUBIC), np.float32) / 255
        rgb, m, glow, sh = rs(rgb), rs(m), rs(glow), rs(sh)
    if reveal < 1.0:  # soft left-to-right wipe
        w = m.shape[1]
        xs = np.linspace(0, 1, w)[None, :]
        wipe = np.clip((reveal * 1.3 - xs) / 0.3, 0, 1)
        m, glow, sh = m * wipe, glow * wipe, sh * wipe
    blend(fr, WHITE, glow * 0.9 * alpha, cx, cy)
    blend(fr, (0.55, 0.2, 0.32), sh * 0.25 * alpha, cx + 3, cy + 5)
    blend(fr, rgb, m * alpha, cx, cy)


def ornament_line(fr, cx, cy, half, alpha):
    if alpha <= 0 or half < 2:
        return
    col = np.array(GOLD, np.float32)
    xs = np.arange(int(cx - half), int(cx + half))
    xs = xs[np.abs(xs - cx) > 26]
    fade = (1 - np.abs(xs - cx) / half)[:, None] * alpha
    for yy in (int(cy), int(cy) + 1):
        fr[yy, xs] = fr[yy, xs] * (1 - fade) + col * fade
    blend(fr, GOLD, A["star"][18] * alpha, cx, cy)


def make_frame(fi):
    t = fi / FPS
    fr = background(t)
    glitter(fr, t)

    # intro
    if t < INTRO + 0.2:
        a_out = 1 - smooth((t - (INTRO - 1.4)) / 0.9)
        rv = smooth((t - 0.3) / 1.8)
        if a_out > 0:
            draw_title(fr, A["t1"], W / 2, H / 2 - 55, a_out, 0.96 + 0.04 * ease_out(t / 3), reveal=rv)
            a2 = smooth((t - 1.6) / 1.0) * a_out
            ornament_line(fr, W / 2, H / 2 + 70, 280 * ease_out((t - 1.4) / 1.4), a2)
            draw_title(fr, A["t2"], W / 2, H / 2 + 135, a2)
        # sparkle running along the title while it is written
        if 0.3 < t < 2.4:
            x = W / 2 - 700 + 1400 * smooth((t - 0.3) / 1.8)
            blend(fr, CHAMP, A["star"][60] * math.sin(math.pi * (t - 0.3) / 2.1), x, H / 2 - 50)
            blend(fr, WHITE, A["star"][26], x, H / 2 - 50)

    # cards
    for i in range(14):
        s = card_state(i, t)
        if s is not None:
            draw_card(fr, i, **s)
    # transition overlays (on top of cards)
    for i, ts in enumerate(TSTART[:15]):
        if ts <= t <= ts + TR * 1.25:
            overlay(fr, i, (t - ts) / TR)

    # outro: Christmas greeting, then Mary Kay lockup
    if t >= OUTRO_START + 0.4:
        lt = t - OUTRO_START - 0.4
        fo = 1 - smooth((t - (LOGO_T - 0.9)) / 0.7)
        if fo > 0:
            draw_title(fr, A["o1"], W / 2, H / 2 - 50, smooth(lt / 0.6) * fo, 0.96 + 0.04 * ease_out(lt / 3), reveal=smooth(lt / 1.6))
            a2 = smooth((lt - 1.2) / 1.0) * fo
            ornament_line(fr, W / 2, H / 2 + 70, 250 * ease_out((lt - 1.0) / 1.4), a2)
            draw_title(fr, A["o2"], W / 2, H / 2 + 132, a2)
    if t >= LOGO_T:
        lt = t - LOGO_T
        draw_title(fr, A["logo"], W / 2, H / 2 + 10, smooth(lt / 0.9), 0.9 + 0.1 * ease_out(lt / 1.4) + 0.006 * lt)
    for i in (14, 15):
        ts = TSTART[i]
        if ts <= t <= ts + TR * 1.25 and i == 15:
            overlay(fr, i, (t - ts) / TR)

    g = smooth(t / 0.6)
    end = smooth((t - (TOTAL - 1.4)) / 1.4)
    fr = fr * g + (1 - g) * 1.0  # fade in from white
    fr = fr * (1 - end) + np.array([0.99, 0.90, 0.93], np.float32) * end  # fade out to blush
    return (np.clip(fr, 0, 1) * 255).astype(np.uint8).tobytes()


if __name__ == "__main__":
    out = sys.argv[1]
    only = sys.argv[2] if len(sys.argv) > 2 else None
    if only:
        init()
        for s in only.split(","):
            Image.frombytes("RGB", (W, H), make_frame(int(float(s) * FPS))).save(f"{out}_{s}.png")
        print("TOTAL", TOTAL, "starts", [round(x, 2) for x in TSTART])
        sys.exit()
    print("TOTAL", TOTAL, "frames", NFRAMES, flush=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "19",
                           "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    with Pool(4, initializer=init) as p:
        for i, b in enumerate(p.imap(make_frame, range(NFRAMES), chunksize=4)):
            ff.stdin.write(b)
            if i % 300 == 0:
                print(i, flush=True)
    ff.stdin.close()
    ff.wait()
