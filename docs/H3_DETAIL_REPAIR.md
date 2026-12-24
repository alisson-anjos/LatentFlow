# Repairing melted detail (experimental)

Running the middle blocks of MiniMax-H3 Video on merged `1x4x4` tokens is faster, but small faces, hands and text come out
wrong. Comparing clips made with native and with merged tokens shows how:

| Size of the detail (px) | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| Energy left (1 = as sharp) | 0.95 | 0.93 | 0.94 | 0.96 | 0.96 | 0.98 | 0.99 |
| Correlation (1 = same place) | 0.19 | 0.29 | 0.43 | 0.60 | 0.75 | 0.85 | 0.91 |

(Moving areas, three scenes.) The picture is not blurred. Its small detail is drawn in the wrong place, while large shapes hold.

## Melted Detail Pairs

The node repeats this on real clips. Each size of detail is displaced by a smooth field whose strength is solved from the
measured correlations for still, slow and fast areas; the fields follow the motion of the clip. The sharp clip becomes the
target and the melted copy its guide. Both are written to `workspace/datasets/<folder>`, so you can watch the pairs and
delete bad ones: remove the clip, its `.txt` and its copy in `guide/`.

- **Scene size:** the size you generate at. The effect is measured in pixels.
- **Crop:** a random window at real scale. Training costs less and small faces stay small.
- **Strength:** 1 is the measured effect. A range covers weak and strong cases.
- **Crumbling:** tears edges, hair and letters into crumbs of about 5 px, in patches and mostly where things move.
- **Motion Streaks:** short lines about 6 px apart along fast motion, like a comb. A LoRA trained without them repaired
  displaced detail but left these lines in clips from the model.

The node displaces what is in the clip. It cannot invent an object that was never there, which the model sometimes does.

## Training

Template 53 trains a LoRA with the melted copy as guide latents. A guide adds as many tokens as the clip it guides, so
generating with one costs much more per step than text to video. Results on generated clips are still to be measured.

### Without a guide

`Start From Guide` on the Noise & Timestep Scheduler trains on the same pairs in another way: the noise is added to the melted
clip, and the target leads to the sharp one. No guide tokens are used. The LoRA is meant for the last steps of the same
sampling run that melted the detail, so it adds no second pass. Set `Max Timestep` to about 0.65-0.8 and `Min Timestep` to the
level where the repair starts. This mode has not been judged on generated clips yet.
