# Language to Robot Actions

Type what you want in plain English, a language model writes the steps for a simulated robot arm, and a checker tests them before the arm moves.

[![Animation. The order is "get the bottom block out" of a tower of three. With the checker off, the simulated arm comes back with the top block. Eight tries follow: six times it takes the top one, once it drops it, once it knocks everything over. With the checker on, the arm doesn't move and the checker says the green block is on top of the red one, move it off first. A new order moves the top two off first and then takes out the bottom one.](media/bottom_block.webp)](media/bottom_block.mp4)

Asked for the bottom block, with the checker off, the arm grabs the top one. With the checker on, it refuses to start and says why. Those are eight tries on eight tables, all shown. In one of the six where it took the top block, the rest of the tower fell too. The orders were written by hand, so no language model got this wrong. It is all simulated. [How to make the clip again](scripts/bottom_block_clip/README.md).

## Where it stands

**No language model results have been measured yet.** The connections to Claude and to local models are written, but the experiments have not been run. No number here says how good any language model is.

What has been measured, all in simulation:

- With correct plans, the arm succeeded in **300 of 300** episodes (95% CI 98.7% to 100%). So motion should not be what fails a plan.
- To test the checker and the statistics, a fake planner took the correct plan and added mistakes on purpose half the time. It succeeded **48%** of the time with the checker off and **81%** with it on. This shows the machinery works. It says nothing about language models.

Full tables: [results/report.md](results/report.md).

## How it works

1. A planner gets the instruction and a list of what is on the table. It answers with steps like `pick(red_block)` and `place_on(bowl)`.
2. The checker rejects steps that cannot work, such as a block that is not there or a spot the arm cannot reach, and says why. The planner gets up to two tries to fix it.
3. The accepted plan runs in the MuJoCo simulator with a Franka Panda arm, and every step is checked.
4. A test set of 30 kinds of instruction, 10 scenes each, compares settings on the same 300 episodes.

## Run it

Python 3.10 or newer. No API key is needed for any of this.

```bash
git clone https://github.com/abyyworld/language-to-robot-actions
cd language-to-robot-actions
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[anthropic,viz,dev]"
lang2act assets     # downloads the robot model, about 33 MB
pytest              # 100 tests
```

Try the simulator:

```bash
lang2act run --suite suites/smoke.yaml --planner oracle --out runs/smoke
lang2act demo --template bowl_then_stack --planner oracle --out demo.gif
lang2act compare runs/core_v1/noisy_0.5-none runs/core_v1/noisy_0.5-symbolic
```

`oracle` is the reference planner. The last line compares two of the saved runs.

The language model experiments need an Anthropic API key or a local model through Ollama. They have **not been tested**; the commands are in [docs/details.md](docs/details.md#running-the-experiments).

## What is real and what isn't

- **Everything is simulated.** No real robot has run this.
- **The robot does not see.** Object positions come straight from the simulator, not from a camera.
- **The fake planner reads the right answer**, so its numbers are only a test of the code.
- **The checker does not know your goal.** A plan that can run but moves the wrong block passes.
- **The "twin" checker** rehearses the plan in the very simulator that then runs it. A real robot would not get that, so treat it as a best case.
- Only three actions: pick, place on, place at. No pushing, pouring or tools.
- "Left of" and similar words have one fixed definition each.

More on the design, the statistics and the limits: [docs/details.md](docs/details.md).

## Credits and licence

Parts are copied from my earlier vla-evals (not public) and [Interactive-correction-for-manipulation](https://github.com/abyyworld/Interactive-correction-for-manipulation) projects; see [VENDORED.md](VENDORED.md). The Franka Panda model is fetched from MuJoCo Menagerie (Apache-2.0).

MIT licence, see [LICENSE](LICENSE).
