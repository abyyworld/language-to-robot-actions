# The clip on the front page

Every arm movement is recorded from the simulator. Sounds are made by a script from the recorded times. It needs macOS fonts and `ffmpeg`.

```bash
pip install -e ".[viz]" pillow numpy
lang2act assets
cd scripts/bottom_block_clip
for s in 0 1 2 3 4 5 6 7; do python rec.py $s grab; done   # checker off, the order as it is
python rec.py 1 right                                      # the corrected order
python fits.py wide                                        # is the whole robot in view?
python cut.py wide picture.mp4
python sound.py sound.wav
ffmpeg -i picture.mp4 -i sound.wav -c:v copy -c:a aac -shortest bottom_block.mp4
```

The tables are the project's `unstack_all` task, seeds 0 to 7. The corrected order was tried on seeds 1, 4 and 6 and worked on all three.
