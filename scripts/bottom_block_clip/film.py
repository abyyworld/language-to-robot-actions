"""Play a recorded run back through a free camera, with cleaner light and a plainer table. The poses are untouched."""
import numpy as np, mujoco, pathlib; from PIL import Image
H = pathlib.Path(__file__).parent
class Film:
    def __init__(self, tag, w, h, shadow=8192):
        self.m = m = mujoco.MjModel.from_binary_path(str(H / f"rec/{tag}.mjb")); self.d = mujoco.MjData(m); z = np.load(H / f"rec/{tag}.npz"); self.t, self.q, self.s = z["t"], z["q"], z["s"]
        for name, c in (("table", (.66, .63, .59, 1)), ("floor", (.60, .63, .68, 1)), ("table_leg", (.30, .31, .34, 1))):
            i = m.mat(name).id; m.mat_rgba[i] = c; m.mat_texid[i] = -1; m.mat_reflectance[i] = 0; m.mat_specular[i] = .2
        for i in range(m.ntex): # plain studio background instead of the dark blue
            if m.tex_type[i] == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
                a, n, c = m.tex_adr[i], m.tex_height[i] * m.tex_width[i], m.tex_nchannel[i]; hh, ww = m.tex_height[i], m.tex_width[i]
                m.tex_data[a:a + n * c] = np.tile(np.array([150, 163, 180], np.uint8), n)[: n * c]
        m.vis.quality.shadowsize = shadow; m.vis.map.shadowclip = .7; m.vis.map.shadowscale = .7; m.vis.headlight.ambient[:] = .46; m.vis.headlight.diffuse[:] = .22; m.vis.headlight.specular[:] = .05
        k = [m.light(i).name for i in range(m.nlight)]
        for i, n in enumerate(k):
            m.light_castshadow[i] = n == "key"; m.light_diffuse[i] = .50 if n == "key" else .12; m.light_ambient[i] = 0
        m.vis.map.zfar = 30; m.vis.map.fogstart = 3.2; m.vis.map.fogend = 9; m.vis.rgba.fog[:] = (.59, .64, .71, 1); m.vis.rgba.haze[:] = (.59, .64, .71, 1)
        m.vis.global_.offwidth = w; m.vis.global_.offheight = h; m.vis.quality.offsamples = 8
        self.r = mujoco.Renderer(m, h, w); self.o = mujoco.MjvOption(); self.c = mujoco.MjvCamera(); self.lights = k
    def pose(self, t):
        t = float(np.clip(t, self.t[0], self.t[-1])); i = int(np.clip(np.searchsorted(self.t, t) - 1, 0, max(len(self.t) - 2, 0)))
        if len(self.t) < 3: self.d.qpos[:] = self.q[0]; mujoco.mj_forward(self.m, self.d); return
        a = (t - self.t[i]) / max(self.t[i + 1] - self.t[i], 1e-9)
        self.d.qpos[:] = self.q[i] * (1 - a) + self.q[i + 1] * a if a < 1 else self.q[i + 1]; mujoco.mj_forward(self.m, self.d)
    def frame(self, t, look, az, el, dist, fovy):
        self.pose(t); self.m.vis.global_.fovy = fovy; self.c.lookat[:] = look; self.c.azimuth, self.c.elevation, self.c.distance = az, el, dist
        self.r.update_scene(self.d, self.c, self.o); self.r.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1; return Image.fromarray(self.r.render())
