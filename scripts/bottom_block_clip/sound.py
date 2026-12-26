"""Sounds timed from the saved runs: motors, the hand hitting the tower, blocks landing, a wrong buzz per bad try, a bell when it gets it right. No music. usage: sound.py out.wav"""
import sys, wave; WAV = sys.argv[1]; sys.argv = ["cut.py", "wide", "x"]
import film
class NoDraw(film.Film): # same recordings, no pictures needed
    def __init__(self, tag, w, h, shadow=0): self.m = film.mujoco.MjModel.from_binary_path(str(film.H / f"rec/{tag}.mjb")); z = np.load(film.H / f"rec/{tag}.npz"); self.t, self.q, self.s = z["t"], z["q"], z["s"]
import numpy as np; film.Film = NoDraw
from cut import *
SR = 48000; rng = np.random.default_rng(5); T = N / FPS; L = np.zeros(int((T + 1.5) * SR)); tt = lambda s: np.arange(int(s * SR)) / SR
def band(x, lo, hi): X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR); return np.fft.irfft(X / (1 + (lo / np.maximum(f, 1)) ** 4) / (1 + (f / hi) ** 4), len(x))
def clack(f): t = tt(.18); return sum(a * np.sin(2 * np.pi * f * r * t + r) * np.exp(-t / d) for r, a, d in ((1, .6, .018), (1.73, .45, .012), (2.61, .3, .008), (.31, .7, .03))) + .5 * band(rng.normal(size=len(t)), 1200, 7000) * np.exp(-t / .004)
def thud(): t = tt(.3); return np.sin(2 * np.pi * 120 * t * (1 - .3 * t)) * np.exp(-t / .05) + .4 * band(rng.normal(size=len(t)), 200, 2500) * np.exp(-t / .012)
def bell(f): t = tt(1.2); return sum(a * np.sin(2 * np.pi * f * r * t) * np.exp(-t / d) for r, a, d in ((1, .6, .35), (2.0, .25, .2), (3.01, .12, .1))) * np.minimum(t / .003, 1)
def buzz(f, d=.2): t = tt(d + .08); return (np.sign(np.sin(2 * np.pi * f * t)) * .35 + np.sin(2 * np.pi * f * t) * .6) * np.minimum(t / .006, 1) * np.clip((d + .08 - t) / .06, 0, 1)
def pop_(f): t = tt(.09); return np.sin(2 * np.pi * (f + 900 * t) * t) * np.exp(-t / .025)
def put(x, at_, g): i = int(at_ * SR); n = min(len(x), len(L) - i); L[i:i + n] += g * x[:n]
sm = lambda x, n=7: np.convolve(x, np.ones(n) / n, "same")
def motor(F, s, g):
    n = int((LEN[s] - HOLD[s]) * SR); u = np.arange(0, n, 480) / SR; st = np.array([sim_t(s, x) for x in u]); arm = [int(F.m.jnt_qposadr[j]) for j in range(F.m.njnt) if F.m.joint(j).name.startswith("joint")][:7]
    fade = np.minimum(np.minimum(np.arange(n) / (.05 * SR), (n - np.arange(n)) / (.12 * SR)), 1); out = np.zeros(n); lo = sum(0 * u for _ in range(1))
    for j in range(7):
        v = np.abs(np.gradient(F.q[:, arm[j]], .01)); v[:2] = v[2]; sp = np.interp(np.arange(n) / SR, u, np.interp(st[:, 0], F.t, sm(v)) * np.sqrt(np.maximum(st[:, 1], 1))); ph = 2 * np.pi * np.cumsum(95 + 24 * j + 300 * np.minimum(sp, 1.8)) / SR; out += (np.sin(ph) + .5 * np.sin(2 * ph + 1) + .25 * np.sin(5.02 * ph)) * .021 * np.clip(sp / .5, 0, 1.4)
    i = int(at[s] * SR); L[i:i + n] += g * out * fade
def hit(F, tag_): z = F.q[:, int(F.m.jnt_qposadr[F.m.joint(info(tag_)["top"] + "_free").id]):][:, :3]; k = np.searchsorted(F.t, .9); w = np.where((F.t > .9) & (np.linalg.norm(z - z[k], axis=1) > .002))[0]; return float(F.t[w[0]])
def landings(F, tag_): # a block that was falling and stops
    r = []
    for b in {info(tag_)[k] for k in ("top", "mid", "bottom")}:
        v = np.gradient(zpos(F, b), F.t); d = np.where((v[:-3] < -.35) & (v[3:] > -.12))[0]
        r += [float(F.t[x + 3]) for x in d if x - 1 not in d]
    return sorted(r)
motor(A, "A", 1.); h = hit(A, "grab_1"); put(clack(520), clip_t("A", h), .5); put(thud(), clip_t("A", h), .35)
a, b = clip_t("A", h) + .1, clip_t("A", UPA) # the arm keeps pushing on the tower: a low strain under it
t = tt(b - a); put(band(np.sin(2 * np.pi * (72 + 5 * np.sin(2 * np.pi * 5 * t)) * t) + .5 * np.sin(2 * np.pi * 146 * t) + .25 * rng.normal(size=len(t)), 50, 420) * np.minimum(np.minimum(t / .2, (t[-1] - t) / .1), 1) * (.7 + .5 * t / t[-1]), a, .11)
put(pop_(420), b, .4); x = clip_t("A", UPA + .55); put(buzz(196), x, .26); put(buzz(147, .3), x + .22, .28)
for i, F in enumerate(C):
    motor(F, "B", .26); g = f"grab_{i}"; put(clack(480 + 40 * i), clip_t("B", hit(F, g)), .22); put(pop_(500 + 60 * i), clip_t("B", UP[i] + .45), .12)
    if RES[i] != "the top one": print("  table", i, RES[i], "blocks land at", np.round(landings(F, g), 2)); [put(clack(600 + 90 * k), clip_t("B", l), .5) for k, l in enumerate(landings(F, g)[:4]) if l < 8]
put(buzz(147, .32), at["B"] + LEN["B"] - HOLD["B"] + .25, .26)
put(buzz(247, .14), at["C"] + .7, .24); put(buzz(185, .26), at["C"] + .88, .26)
motor(D_, "D", .8); step = [t for t, s in info("right_1")["steps"]]
for k, e in enumerate((step[2], step[4], step[6])): put(clack(620 + 60 * k), clip_t("D", e - .55), .5); put(thud(), clip_t("D", e - .55), .3)
x = at["D"] + LEN["D"] - HOLD["D"] - .1; put(bell(1046), x, .3); put(bell(1397), x + .13, .3)
air = band(rng.normal(size=len(L)), 60, 900); L += .007 * air / air.std(); L = L[:int(T * SR)]; L = np.tanh(1.3 * L); k = int(.02 * SR); L[:k] *= np.linspace(0, 1, k); L[-8 * k:] *= np.linspace(1, 0, 8 * k); L *= .8 / np.abs(L).max()
w = wave.open(WAV, "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((L * 32767).astype("<i2").tobytes()); w.close()
print("length", round(T, 2), "| hit", round(clip_t("A", h), 2), "lift", round(clip_t("A", UPA), 2), "buzz", round(clip_t("A", UPA + .55), 2), "| loudness per part", {s: round(float(np.sqrt(np.mean(L[int(at[s] * SR):int((at[s] + LEN[s]) * SR)] ** 2))), 3) for s in "ABCDE"})
