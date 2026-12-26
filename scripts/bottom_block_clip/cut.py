"""Asked for the bottom block, it grabs the top one. Whole arm in view in every shot. usage: cut.py wide|tall out [preview]"""
import sys, json, subprocess
from film import *
from PIL import ImageDraw, ImageFont
tall = sys.argv[1] == "tall"; out = sys.argv[2]; prev = len(sys.argv) > 3; W, H = (1080, 1920) if tall else (1920, 1080); FPS = 30; k_ = 1.25 if tall else 1.
NAVY, SKY, RED, GREEN = (14, 18, 26), (120, 205, 240, 255), (232, 72, 66), (38, 176, 92)
COL = {"green": (45, 170, 75), "purple": (150, 75, 200), "yellow": (240, 208, 45), "orange": (246, 132, 30), "red": (222, 52, 52), "blue": (45, 95, 215)}
info = lambda tag: json.load(open(H_ / f"rec/{tag}.json")); H_ = pathlib.Path(__file__).parent; one = info("grab_1"); names = [one[k].split("_")[0] for k in ("top", "mid", "bottom")]
QUOTE = one["checker"][0].split(": ", 1)[1]; assert QUOTE == "green_block is on top of red_block. Move it off first."
A = Film("grab_1", W, H); D_ = Film("right_1", W, H); CW_, CH_ = (540, 435) if tall else (480, 480); C = [Film(f"grab_{i}", CW_, CH_, 2048) for i in range(8)]
def outcome(i):
    j = info(f"grab_{i}")
    if {"left_finger", "right_finger"} <= set(j["touching"]): return "the top one"
    return "knocked it over" if j["heights"][j["mid"]] < .04 else "dropped it"
RES = [outcome(i) for i in range(8)]; assert sorted(RES) == ["dropped it"] + ["knocked it over"] + ["the top one"] * 6, RES
def zpos(F, name): return F.q[:, int(F.m.jnt_qposadr[F.m.joint(name + "_free").id]) + 2]
def lift(F, tag): z = zpos(F, info(tag)["top"]); w = np.where((F.t > 4) & (np.abs(z - z[np.searchsorted(F.t, 4)]) > .02))[0]; return float(F.t[w[0]])
UP = [lift(F, f"grab_{i}") for i, F in enumerate(C)]; UPA = UP[1]
# every shot: (clip seconds -> simulator seconds) as straight pieces, with the speed shown on screen
SHOTS = dict(A=[(UPA - .1 - .9, 1.5), (8.2 - UPA + .1, 1.)], B=[(8.0 - .9, 2.)], D=[(14.3 - .5, 4.)]); START = dict(A=.9, B=.9, D=.5); HOLD = dict(A=0, B=2.0, D=1.3)
def sim_t(s, u):
    t = START[s]
    for span, v in SHOTS[s]:
        if u * v <= span: return t + u * v, v
        t += span; u -= span / v
    return t, 0
LEN = {s: sum(a / v for a, v in p) + HOLD[s] for s, p in SHOTS.items()}; LEN["C"] = 3.0; LEN["E"] = 1.6
at = {}; x = 0
for s in "ABCDE": at[s] = x; x += LEN[s]
N = int(x * FPS)
def clip_t(s, t): # simulator second -> clip second
    u, a = 0, START[s]
    for span, v in SHOTS[s]:
        if t <= a + span: return at[s] + u + (t - a) / v
        a += span; u += span / v
    return at[s] + u
def font(s, b=True): return ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", int(s), index=1 if b else 0)
fl, fo, fq, fr, fs = font(24 * k_), font(52 * k_), font(36 * k_, False), font(50 * k_), font(32 * k_, False)
CW = W - 120 if tall else 700; X0, Y0 = (60, 150) if tall else (40, 40)
def look(z, c):
    def f(az): r = np.radians(az); return np.array([*c, z]) - (0 if tall else .33) * np.array([np.sin(r), -np.cos(r), 0])
    return f
la = look(.60 if tall else .33, (.30, 0)); D1 = 1.90 if tall else 1.50; FV = 56 if tall else 42; EL = -14
def pop(u): return 0 if u <= 0 else min(1, u / .12) * (1 + .12 * max(0, 1 - abs(u - .12) / .1))
def tick(d, x, y, s, c): d.line([(x, y + s * .55), (x + s * .38, y + s * .92), (x + s, y + s * .1)], fill=c, width=max(4, int(s * .2)), joint="curve")
def cross(d, x, y, s, c): [d.line(p, fill=c, width=max(4, int(s * .2))) for p in ([(x, y), (x + s, y + s)], [(x + s, y), (x, y + s)])]
def card(d, h): d.rounded_rectangle([X0, Y0, X0 + CW, Y0 + h], 26, fill=NAVY + (232,))
def label(d, s, c=SKY): d.text((X0 + 34, Y0 + 24), s, font=fl, fill=c)
def tower(d, x, y, s, ring): # little picture of the tower, the wanted block ringed
    for n, c in enumerate(names):
        yy = y + n * (s + 5); d.rounded_rectangle([x, yy, x + s, yy + s], 6, fill=COL[c])
        if n == ring: d.rounded_rectangle([x - 9, yy - 7, x + s + 9, yy + s + 9], 11, outline="white", width=5)
def chip(img, text, good, u, y):
    p = pop(u)
    if p <= 0: return
    d0 = ImageDraw.Draw(img); tw = d0.textlength(text, font=fr); w, h = int(tw + 128 * k_), int(88 * k_); im = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im); d.rounded_rectangle([0, 0, w - 1, h - 1], 22, fill=(GREEN if good else RED) + (255,)); s = int(34 * k_)
    (tick if good else cross)(d, int(34 * k_), (h - s) // 2, s, "white"); d.text((int(90 * k_), h / 2), text, font=fr, anchor="lm", fill="white"); im = im.resize((max(1, int(w * p)), max(1, int(h * p))), Image.LANCZOS); img.paste(im, (int(X0 + (w - im.width) / 2), int(y + (h - im.height) / 2)), im)
def tag(img, v): d = ImageDraw.Draw(img); d.text((44, H - 66), "simulation" + (f"  \u00b7  {v:g}x speed" if v and v != 1 else ""), font=fs, fill="white", stroke_width=2, stroke_fill=NAVY)
HC = int(216 * k_)
def order(d, lab, lines, ring): card(d, HC); label(d, lab); [d.text((X0 + 34, Y0 + 24 + fl.size + 14 + n * int(62 * k_)), l, font=fo, fill="white") for n, l in enumerate(lines)]; tower(d, X0 + CW - int(104 * k_), Y0 + int(30 * k_), int(46 * k_), ring)
def shot_a(u):
    t, v = sim_t("A", u); az = 240 - 8 * u / LEN["A"]; img = A.frame(t, la(az), az, EL, D1, FV); order(ImageDraw.Draw(img, "RGBA"), "THE ORDER", ["get the bottom", "block out"], 2); chip(img, "that's the top one", False, t - UPA - .55, Y0 + HC + 22); tag(img, v); return img
def shot_b(u):
    t, v = sim_t("B", u); top = H - (4 if tall else 2) * CH_; img = Image.new("RGB", (W, H), NAVY); d = ImageDraw.Draw(img, "RGBA"); n = 2 if tall else 4
    for i, F in enumerate(C):
        x, y = (i % n) * CW_, top + (i // n) * CH_; img.paste(F.frame(t, (.30, 0, .36), 236, EL, 1.72 if tall else 1.80, 42), (x, y)); g = t - UP[i] - .4 + max(0, u - (LEN["B"] - HOLD["B"])) * 2; p = pop(g / 2)
        if p > 0: f = font(34); tw = d.textlength(RES[i], font=f); d.rounded_rectangle([x + 14, y + 14, x + 14 + tw + 36, y + 66], 13, fill=RED + (int(255 * min(p, 1)),)); d.text((x + 32, y + 40), RES[i], font=f, anchor="lm", fill="white")
    for a in range(1, n): d.line([(a * CW_, top), (a * CW_, H)], fill=NAVY, width=4)
    for a in range(1, 8 // n): d.line([(0, top + a * CH_), (W, top + a * CH_)], fill=NAVY, width=4)
    d.text((W / 2, top / 2 + (14 if tall else 0)), "same order, 8 tries", font=font(66 if tall else 60), anchor="mm", fill="white"); tag(img, v); return img
def wrap(d, s, f, w):
    L, c = [], ""
    for x in s.split(): (c := x) if not c else (c := c + " " + x) if d.textlength(c + " " + x, font=f) <= w else (L.append(c), c := x)
    return L + [c]
def shot_c(u):
    az = 236 - 3 * u / LEN["C"]; img = A.frame(0, la(az), az, EL, D1, FV); d = ImageDraw.Draw(img, "RGBA"); order(d, "SAME ORDER, SAFETY CHECK ON", ["get the bottom", "block out"], 2)
    if u > .7:
        L = wrap(d, "\u201c" + QUOTE + "\u201d", fq, CW - 68); y = Y0 + HC + 22; h = int(24 * k_ + 46 * k_ * len(L) + 18 * k_); d.rounded_rectangle([X0, y, X0 + CW, y + h], 22, fill=RED + (255,)); [d.text((X0 + 34, y + 20 * k_ + n * 46 * k_), l, font=fq, fill="white") for n, l in enumerate(L)]
    tag(img, 0); return img
def shot_d(u):
    t, v = sim_t("D", u); az = 233 - 6 * u / LEN["D"]; img = D_.frame(t, la(az), az, EL, D1, FV); order(ImageDraw.Draw(img, "RGBA"), "NEW ORDER", ["top two off first,", "then the bottom"], 2); chip(img, "there you go", True, u - (LEN["D"] - HOLD["D"]) + .1, Y0 + HC + 22); tag(img, v); return img
def shot_e(u):
    img = shot_d(LEN["D"]); a = min(u / .25, 1); img = Image.blend(img, Image.new("RGB", img.size, NAVY), .78 * a); d = ImageDraw.Draw(img, "RGBA"); y = H * .43
    for l, f, c in (("simulated robot", font(76), (255, 255, 255)), ("i wrote the orders, no ai", font(50, False), (255, 255, 255)), ("by Akbar Juraev", font(40, False), (190, 205, 220))): d.text((W / 2, y), l, font=f, anchor="mm", fill=c + (int(255 * a),)); y += f.size * 1.5
    return img
FN = dict(A=shot_a, B=shot_b, C=shot_c, D=shot_d, E=shot_e)
def render(i):
    t = i / FPS; s = [s for s in "ABCDE" if t >= at[s] - 1e-6][-1]; return FN[s](t - at[s])
if __name__ == "__main__":
    print(sys.argv[1], N, "frames", round(N / FPS, 2), "s", {s: round(v, 2) for s, v in at.items()}, "up", np.round(UP, 2), RES, flush=True)
    if prev:
        pick = [2, 50, 98, 118, 160] + [int((at["B"] + z) * FPS) for z in (.8, 2.7, 3.1, 5.2)] + [int((at["C"] + z) * FPS) for z in (.3, 2)] + [int((at["D"] + z) * FPS) for z in (.6, 1.8, 3.0, 4.6)] + [N - 3]; s = 4 if tall else 3; w, h = W // s, H // s; c = 8 if tall else 4; S = Image.new("RGB", (w * c, h * (16 // c)))
        for i, p in enumerate(pick): S.paste(render(p).resize((w, h), Image.LANCZOS), ((i % c) * w, (i // c) * h))
        S.save(out, quality=88)
    else:
        ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
        for i in range(N): ff.stdin.write(render(i).tobytes())
        ff.stdin.close(); print("saved", out, ff.wait())
