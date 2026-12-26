"""Measure, from the drawn robot pixels, that the arm is never cut off or behind a card, and that each label comes after the thing it names."""
import sys; sys.argv = ["cut.py", sys.argv[1], "x"]
from cut import *
def box(F, t, look_, az, dist, fov, w, h, r):
    F.pose(t); F.m.vis.global_.fovy = fov; F.c.lookat[:] = look_; F.c.azimuth, F.c.elevation, F.c.distance = az, EL, dist; r.update_scene(F.d, F.c, F.o); s = r.render()
    rob = np.array([i for i in range(F.m.ngeom) if F.m.body(F.m.geom_bodyid[i]).name.startswith(("link", "hand", "left_f", "right_f"))]); ys, xs = np.where((s[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & np.isin(s[..., 0], rob)); return xs, ys
worst = {}
for s, F in (("A", A), ("C", A), ("D", D_)):
    w, h = W // 4, H // 4; r = mujoco.Renderer(F.m, h, w); r.enable_segmentation_rendering(); m_ = [9999] * 5
    for u in np.arange(0, LEN[s], .2 if s != "C" else .7):
        t = 0 if s == "C" else sim_t(s, u)[0]; az = {"A": 240 - 8 * u / LEN["A"], "C": 236 - 3 * u / LEN["C"], "D": 233 - 6 * u / LEN["D"]}[s]; xs, ys = box(F, t, la(az), az, D1, FV, w, h, r); xs, ys = xs * 4, ys * 4
        cb = Y0 + HC + 22 + int(150 * k_); inside = (xs < X0 + CW) & (ys < cb); gap = (ys - cb).min() if tall else (xs[ys < cb] - (X0 + CW)).min(initial=9999); m_ = [min(a, b) for a, b in zip(m_, (xs.min(), ys.min(), W - xs.max() - 4, H - ys.max() - 4, gap))]
    worst[s] = m_; r.close()
for i, F in enumerate(C):
    r = mujoco.Renderer(F.m, CH_ // 2, CW_ // 2); r.enable_segmentation_rendering(); m_ = [9999] * 4
    for t in np.arange(.9, 8.0, .35): xs, ys = box(F, t, (.30, 0, .36), 236, 1.72 if tall else 1.80, 42, 0, 0, r); m_ = [min(a, b) for a, b in zip(m_, (xs.min() * 2, ys.min() * 2, CW_ - xs.max() * 2 - 2, CH_ - ys.max() * 2 - 2))]
    worst[f"B{i}"] = m_; r.close()
bad = [k for k, v in worst.items() if min(v) <= 4]; print(sys.argv[1], "smallest gaps (left, top, right, bottom, card):", {k: [int(x) for x in v] for k, v in worst.items()}, "| cut off:", bad)
j = info("grab_2"); z = zpos(C[2], j["top"]); hi = int(z.argmax()); dn = np.where(z[hi:] < z[hi] - .03)[0]; print("table 2 drops the block at", round(float(C[2].t[hi + dn[0]]), 2), "s, label from", round(UP[2] + .4, 2), "| table 7 falls at", round(UP[7], 2), "label from", round(UP[7] + .4, 2))
