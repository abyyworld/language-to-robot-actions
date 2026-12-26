"""Tell the arm to get the bottom block out of a three block tower, and save every pose at 100 a second.
usage: rec.py SEED grab    checker off, the order as it is
       rec.py SEED right   the order after the checker's complaint: move the top two off first, then get the bottom one"""
import sys, json, pathlib, numpy as np, mujoco
from lang2act.executor import Executor
from lang2act.plan import Plan, pick, place_at
from lang2act.sim.world import TabletopWorld
from lang2act.tasks import make_task, _free_spot
from lang2act.verifier import Verifier
H = pathlib.Path(__file__).parent; (H / "rec").mkdir(exist_ok=True); seed, mode = int(sys.argv[1]), sys.argv[2]
task = make_task("unstack_all", seed); ref = task.reference.steps; top, mid = ref[0].object, ref[2].object; bottom = task.scene.get(mid).on
w = TabletopWorld(task.scene.to_sim_objects()); w.reset(); m, d = w.model, w.data; v = Verifier(w, "symbolic")
spot = _free_spot(task.scene, np.random.default_rng(1), taken=[np.array([ref[1].x, ref[1].y]), np.array([ref[3].x, ref[3].y])])
get = [pick(bottom), place_at(*spot)]; order = Plan(steps=get); right = Plan(steps=[*ref, *get]); says = [x.message for x in v.check(order)]; says_right = [x.message for x in v.check(right)]
w = TabletopWorld(task.scene.to_sim_objects()); w.reset(); m, d = w.model, w.data
T, Q, S, n = [0.], [d.qpos.copy()], [""], [0]; real = mujoco.mj_step
def step(mm, dd, *a):
    real(mm, dd, *a)
    if dd is d:
        n[0] += 1
        if n[0] % 5 == 0: T.append(n[0] * m.opt.timestep); Q.append(d.qpos.copy()); S.append(w.status)
mujoco.mj_step = step; r = Executor(w).run(order if mode == "grab" else right); stop = T[-1]
for _ in range(int(2 / m.opt.timestep)): mujoco.mj_step(m, d) # the arm keeps holding its last target, so we see what is in the hand
mujoco.mj_step = real; z = lambda o: float(d.body(o).xpos[2])
touch = sorted({m.body(int(m.geom_bodyid[g])).name for c in d.contact[:d.ncon] for a, g in ((c.geom1, c.geom2), (c.geom2, c.geom1)) if m.body(int(m.geom_bodyid[a])).name == (top if mode == "grab" else bottom)})
np.savez(H / f"rec/{mode}_{seed}.npz", t=T, q=Q, s=S); mujoco.mj_saveModel(m, str(H / f"rec/{mode}_{seed}.mjb"))
info = dict(seed=seed, mode=mode, bottom=bottom, mid=mid, top=top, checker=says, checker_right=says_right, completed=r.completed, error=r.error, stop=round(stop, 2), end=round(T[-1], 2), heights={o: round(z(o), 3) for o in (bottom, mid, top)}, touching=touch, steps=[(round(T[i], 2), S[i]) for i in range(1, len(S)) if S[i] != S[i - 1]])
json.dump(info, open(H / f"rec/{mode}_{seed}.json", "w"), indent=1); print(json.dumps(info)[:520])
