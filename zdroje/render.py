import numpy as np, math, sys, subprocess, glob, os
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from multiprocessing import Pool

W, H, FPS = 1920, 1080, 30
HERE = os.path.dirname(os.path.abspath(__file__))
FONT_SCRIPT = HERE + "/fonts/GreatVibes.ttf"
FONT_SERIF = HERE + "/fonts/Playfair.ttf"

# ---------------- timeline ----------------
INTRO = 5.5
DUR = [8.5, 6, 7, 9.5, 7, 8.5, 7.5, 6, 8, 7.5, 8, 8, 8.5, 8.5]
XF = 0.8          # crossfade overlap
OUTRO = 7.0
starts = []
t = INTRO - XF
for d in DUR:
    starts.append(t)
    t += d - XF
OUTRO_START = t
TOTAL = OUTRO_START + OUTRO
NFRAMES = int(round(TOTAL * FPS))
ROT = [-2.2, 1.8, -1.5, 2.0, -1.8, 1.5, -2.0, 2.2, -1.6, 1.9, -2.1, 1.6, -1.7, 2.0]


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


# ---------------- assets ----------------
def gauss_sprite(r, color, sharp=1.0):
    s = int(r * 3)
    y, x = np.mgrid[-s:s + 1, -s:s + 1].astype(np.float32)
    d = np.sqrt(x * x + y * y) / r
    a = np.exp(-(d ** 2) * 1.6 * sharp)
    return a[..., None] * np.array(color, np.float32)[None, None, :]


def bokeh_sprite(r, color):
    s = int(r * 1.3)
    y, x = np.mgrid[-s:s + 1, -s:s + 1].astype(np.float32)
    d = np.sqrt(x * x + y * y)
    a = np.clip((r - d) / 3.0, 0, 1) * (0.55 + 0.45 * (d / r) ** 2)  # disc with brighter rim
    a = np.array(Image.fromarray((a * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2))) / 255.0
    return a[..., None].astype(np.float32) * np.array(color, np.float32)[None, None, :]


def gold_text(text, font, fill_top=(255, 244, 214), fill_bot=(232, 178, 98), glow=(255, 150, 190), pad=60):
    tmp = Image.new("L", (10, 10))
    bbox = ImageDraw.Draw(tmp).textbbox((0, 0), text, font=font)
    w, h = bbox[2] - bbox[0] + 2 * pad, bbox[3] - bbox[1] + 2 * pad
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=255)
    m = np.array(mask, np.float32) / 255
    yy = np.linspace(0, 1, h)[:, None, None]
    top, bot = np.array(fill_top, np.float32) / 255, np.array(fill_bot, np.float32) / 255
    grad = top * (1 - yy) + bot * yy
    grad = grad + 0.12 * np.sin(yy * 9)  # metallic banding
    rgb = np.clip(grad, 0, 1) * np.ones((h, w, 3), np.float32)
    g = np.array(mask.filter(ImageFilter.GaussianBlur(18)), np.float32) / 255
    glow_rgb = g[..., None] * np.array(glow, np.float32)[None, None] / 255 * 0.55
    return rgb, m, glow_rgb


def build_assets():
    A = {}
    # background: warm rose radial gradient
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((x - W / 2) / (W * 0.62)) ** 2 + ((y - H * 0.55) / (H * 0.75)) ** 2)
    d = np.clip(d, 0, 1.3)
    c_center = np.array([196, 84, 112], np.float32) / 255   # warm rose
    c_mid = np.array([128, 32, 62], np.float32) / 255       # raspberry
    c_edge = np.array([48, 8, 24], np.float32) / 255        # deep burgundy
    t1 = np.clip(d / 0.7, 0, 1)[..., None]
    t2 = np.clip((d - 0.7) / 0.6, 0, 1)[..., None]
    bg = c_center * (1 - t1) + c_mid * t1
    bg = bg * (1 - t2) + c_edge * t2
    # warm golden glow from bottom
    gb = np.exp(-(((x - W / 2) / (W * 0.45)) ** 2 + ((y - H * 1.05) / (H * 0.35)) ** 2))[..., None]
    bg = bg + gb * np.array([0.35, 0.18, 0.05], np.float32)
    # subtle grain
    rng = np.random.default_rng(1)
    bg = bg + (rng.standard_normal((H, W, 1)).astype(np.float32) * 0.008)
    A["bg"] = np.clip(bg, 0, 1).astype(np.float32)

    rng = np.random.default_rng(7)
    golds = [(1.0, 0.80, 0.50), (1.0, 0.72, 0.42), (1.0, 0.62, 0.75), (1.0, 0.86, 0.70)]
    A["bokeh"] = []
    for i in range(34):
        r = rng.uniform(18, 70)
        col = golds[rng.integers(len(golds))]
        A["bokeh"].append(dict(spr=bokeh_sprite(r, col), x=rng.uniform(0, W), y=rng.uniform(0, H),
                               vx=rng.uniform(-6, 6), vy=rng.uniform(-14, -4),
                               a=rng.uniform(0.10, 0.28), ph=rng.uniform(0, 6.28), f=rng.uniform(0.3, 0.9)))
    A["snow_spr"] = [gauss_sprite(r, (1, 0.97, 0.97)) for r in (1.2, 1.8, 2.5, 3.4, 4.5)]
    A["snow"] = []
    for i in range(190):
        k = int(rng.integers(0, 5))
        A["snow"].append(dict(k=k, x=rng.uniform(0, W), y=rng.uniform(0, H + 40), v=25 + 18 * k + rng.uniform(0, 20),
                              amp=rng.uniform(8, 30), f=rng.uniform(0.2, 0.6), ph=rng.uniform(0, 6.28),
                              a=rng.uniform(0.35, 0.85), front=rng.random() < 0.25))
    A["sparkle_spr"] = gauss_sprite(3.0, (1.0, 0.92, 0.7), sharp=1.0)
    A["sparkle"] = [dict(x=rng.uniform(0, W), y=rng.uniform(0, H), ph=rng.uniform(0, 6.28), f=rng.uniform(0.4, 1.2))
                    for _ in range(45)]

    # garland of lights across the top
    bulbs = []
    for strand, (sag, y0, off) in enumerate([(85, 18, 0), (60, 8, 35)]):
        n = 30
        for i in range(n):
            u = (i + 0.5 + off / 70) / n
            bx = -40 + u * (W + 80)
            by = y0 + sag * 4 * u * (1 - u)
            col = [(1.0, 0.78, 0.45), (1.0, 0.55, 0.72), (1.0, 0.88, 0.65)][(i + strand) % 3]
            bulbs.append(dict(x=bx, y=by, col=col, ph=rng.uniform(0, 6.28), f=rng.uniform(0.6, 1.4)))
    A["bulbs"] = bulbs
    A["bulb_glow"] = gauss_sprite(16, (1, 1, 1))
    A["bulb_core"] = gauss_sprite(3.2, (1, 1, 1), sharp=1.2)
    wire = Image.new("L", (W, H), 0)
    dw = ImageDraw.Draw(wire)
    for sag, y0 in [(85, 18), (60, 8)]:
        pts = [(-40 + u * (W + 80), y0 + sag * 4 * u * (1 - u) - 4) for u in np.linspace(0, 1, 200)]
        dw.line(pts, fill=150, width=2)
    A["wire"] = np.array(wire.filter(ImageFilter.GaussianBlur(0.8)), np.float32)[..., None] / 255

    # vignette
    v = np.sqrt(((x - W / 2) / (W / 2)) ** 2 + ((y - H / 2) / (H / 2)) ** 2)
    A["vig"] = (1 - 0.38 * np.clip(v - 0.55, 0, 1) ** 1.5)[..., None].astype(np.float32)

    # cards
    A["cards"] = []
    for f in sorted(glob.glob(HERE + "/cut/card*.png")):
        im = Image.open(f).convert("RGBA")
        target = 830
        s = target / max(im.size)
        im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
        arr = np.array(im, np.float32) / 255
        rgb = arr[..., :3]
        # gentle exposure lift so the handwriting reads well
        rgb = np.clip(1.06 * rgb ** 0.88, 0, 1)
        arr[..., :3] = rgb
        pad = 60
        big = np.zeros((arr.shape[0] + 2 * pad, arr.shape[1] + 2 * pad, 4), np.float32)
        big[pad:-pad, pad:-pad] = arr
        A["cards"].append(Image.fromarray((big * 255).astype(np.uint8), "RGBA"))

    # titles
    f_script = ImageFont.truetype(FONT_SCRIPT, 175)
    f_serif = ImageFont.truetype(FONT_SERIF, 74)
    f_serif.set_variation_by_name("Regular")
    A["t1"] = gold_text("Přání pro Mary Kay", f_script)
    A["t2"] = gold_text("do roku 2027", f_serif)
    f_script2 = ImageFont.truetype(FONT_SCRIPT, 150)
    f_serif2 = ImageFont.truetype(FONT_SERIF, 60)
    f_serif2.set_variation_by_name("Regular")
    A["o1"] = gold_text("Veselé Vánoce", f_script2)
    A["o2"] = gold_text("a úspěšný rok 2027", f_serif2)
    return A


A = None


def init():
    global A
    A = build_assets()


def add_sprite(frame, spr, cx, cy, alpha):
    h, w = spr.shape[:2]
    x0, y0 = int(cx - w // 2), int(cy - h // 2)
    x1, y1 = x0 + w, y0 + h
    sx0, sy0 = max(0, -x0), max(0, -y0)
    x0c, y0c, x1c, y1c = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1c <= x0c or y1c <= y0c:
        return
    frame[y0c:y1c, x0c:x1c] += spr[sy0:sy0 + (y1c - y0c), sx0:sx0 + (x1c - x0c)] * alpha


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
    rr = rgb[sy0:sy0 + (y1c - y0c), sx0:sx0 + (x1c - x0c)]
    reg = frame[y0c:y1c, x0c:x1c]
    frame[y0c:y1c, x0c:x1c] = reg * (1 - aa) + rr * aa


def draw_title(frame, T, cx, cy, alpha, scale=1.0):
    rgb, m, glow = T
    if scale != 1.0:
        h, w = m.shape
        nw, nh = int(w * scale), int(h * scale)
        rgb = np.array(Image.fromarray((rgb * 255).astype(np.uint8)).resize((nw, nh), Image.BICUBIC), np.float32) / 255
        m = np.array(Image.fromarray((m * 255).astype(np.uint8)).resize((nw, nh), Image.BICUBIC), np.float32) / 255
        glow = np.array(Image.fromarray((glow * 255).astype(np.uint8)).resize((nw, nh), Image.BICUBIC), np.float32) / 255
    add_sprite(frame, glow, cx, cy, alpha)
    # drop shadow
    blend(frame, np.zeros_like(rgb), m * 0.35 * alpha, cx + 3, cy + 5)
    blend(frame, rgb, m * alpha, cx, cy)


def ornament_line(frame, cx, cy, half, alpha):
    # thin gold line with diamond in the middle
    if alpha <= 0:
        return
    col = np.array([1.0, 0.82, 0.55], np.float32)
    x0, x1 = int(cx - half), int(cx + half)
    for x in (range(x0, int(cx - 24)), range(int(cx + 24), x1)):
        xs = np.array(list(x))
        if len(xs) == 0:
            continue
        fade = 1 - np.abs(xs - cx) / half
        frame[int(cy), xs] = frame[int(cy), xs] * (1 - alpha * fade[:, None]) + col * alpha * fade[:, None]
    for dy in range(-7, 8):
        hw = 7 - abs(dy)
        xs = np.arange(int(cx - hw), int(cx + hw) + 1)
        frame[int(cy + dy), xs] = frame[int(cy + dy), xs] * (1 - alpha) + col * alpha


def render_card(frame, idx, lt, dur):
    img = A["cards"][idx]
    enter = ease_out(lt / 1.0)
    ex = smooth((lt - (dur - XF)) / XF)
    alpha = smooth(lt / 0.8) * (1 - ex)
    if alpha <= 0.001:
        return
    hold = lt / dur
    scale = (0.86 + 0.14 * enter) * (1 + 0.035 * hold) * (1 + 0.04 * ex)
    rot = ROT[idx] + (1 - enter) * (5 if ROT[idx] > 0 else -5) + 0.4 * math.sin(lt * 0.9)
    dy = (1 - enter) * 70 - ex * 25 + 4 * math.sin(lt * 1.1)
    w, h = img.size
    im = img.resize((int(w * scale), int(h * scale)), Image.BICUBIC).rotate(rot, resample=Image.BICUBIC, expand=True)
    arr = np.asarray(im, np.float32) / 255
    a = arr[..., 3]
    cx, cy = W / 2, H / 2 + 35 + dy
    # soft shadow
    sh = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(18)), np.float32) / 255
    blend(frame, np.zeros(arr.shape[:2] + (3,), np.float32), sh * 0.55 * alpha, cx + 14, cy + 22)
    # warm golden halo so the card separates from the rose background
    hal = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(30)), np.float32) / 255
    add_sprite(frame, hal[..., None] * np.array([1.0, 0.85, 0.62], np.float32), cx, cy, 0.42 * alpha)
    blend(frame, arr[..., :3], a * alpha, cx, cy)


def make_frame(fi):
    t = fi / FPS
    fr = A["bg"].copy()
    # bokeh
    for b in A["bokeh"]:
        x = (b["x"] + b["vx"] * t) % (W + 200) - 100
        y = (b["y"] + b["vy"] * t) % (H + 200) - 100
        a = b["a"] * (0.65 + 0.35 * math.sin(t * b["f"] + b["ph"]))
        add_sprite(fr, b["spr"], x, y, a)
    # garland
    fr = fr * (1 - A["wire"] * 0.7) + A["wire"] * 0.7 * np.array([0.12, 0.05, 0.03], np.float32)
    for b in A["bulbs"]:
        tw = 0.55 + 0.45 * math.sin(t * b["f"] * 2.2 + b["ph"])
        col = np.array(b["col"], np.float32)
        add_sprite(fr, A["bulb_glow"] * col, b["x"], b["y"] + 6, 0.30 * tw)
        add_sprite(fr, A["bulb_core"] * col, b["x"], b["y"] + 6, 0.9 * (0.4 + 0.6 * tw))
    # background snow
    def snow(front):
        for s in A["snow"]:
            if s["front"] != front:
                continue
            y = (s["y"] + s["v"] * t) % (H + 40) - 20
            x = s["x"] + s["amp"] * math.sin(t * s["f"] * 2 + s["ph"])
            add_sprite(fr, A["snow_spr"][s["k"]], x, y, s["a"] * (0.55 if front else 1.0))
    snow(False)
    # sparkles
    for s in A["sparkle"]:
        v = math.sin(t * s["f"] * 2 + s["ph"])
        if v > 0.6:
            add_sprite(fr, A["sparkle_spr"], s["x"], s["y"], (v - 0.6) * 2.0)

    # intro title
    if t < INTRO + 0.5:
        a_in = smooth((t - 0.3) / 1.4)
        a_out = 1 - smooth((t - (INTRO - 1.0)) / 1.0)
        a = a_in * a_out
        if a > 0:
            sc = 0.94 + 0.06 * ease_out((t - 0.3) / 2.5) + 0.01 * t
            draw_title(fr, A["t1"], W / 2, H / 2 - 55, a, sc)
            a2 = smooth((t - 1.2) / 1.2) * a_out
            ornament_line(fr, W / 2, H / 2 + 75, 260 * smooth((t - 1.0) / 1.5), a2)
            draw_title(fr, A["t2"], W / 2, H / 2 + 145, a2)

    # cards
    for i, (st, d) in enumerate(zip(starts, DUR)):
        if st <= t <= st + d:
            render_card(fr, i, t - st, d)

    # outro
    if t >= OUTRO_START:
        lt = t - OUTRO_START
        a = smooth((lt - 0.2) / 1.4)
        draw_title(fr, A["o1"], W / 2, H / 2 - 45, a, 0.95 + 0.05 * ease_out(lt / 3))
        a2 = smooth((lt - 1.0) / 1.2)
        ornament_line(fr, W / 2, H / 2 + 70, 230 * smooth((lt - 0.8) / 1.5), a2)
        draw_title(fr, A["o2"], W / 2, H / 2 + 135, a2)

    snow(True)
    fr = fr * A["vig"]
    # global fade in/out
    g = smooth(t / 0.8) * (1 - smooth((t - (TOTAL - 1.5)) / 1.5))
    fr = fr * g
    return (np.clip(fr, 0, 1) * 255).astype(np.uint8).tobytes()


if __name__ == "__main__":
    out = sys.argv[1]
    only = sys.argv[2] if len(sys.argv) > 2 else None
    if only:  # preview single frames: comma separated seconds
        init()
        for s in only.split(","):
            fi = int(float(s) * FPS)
            Image.frombytes("RGB", (W, H), make_frame(fi)).save(f"{out}_{s}.png")
        print("TOTAL", TOTAL)
        sys.exit()
    print("TOTAL", TOTAL, "frames", NFRAMES, flush=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                           "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    with Pool(4, initializer=init) as p:
        for i, b in enumerate(p.imap(make_frame, range(NFRAMES), chunksize=6)):
            ff.stdin.write(b)
            if i % 300 == 0:
                print(i, flush=True)
    ff.stdin.close()
    ff.wait()
