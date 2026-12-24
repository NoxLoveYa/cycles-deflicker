# cycles-deflicker

Takes the flicker out of a Blender Cycles animation: the grain that crawls and shimmers from frame to frame. It is for
people who render an animation to EXR frames and have a moving (or still) camera in a mostly still scene. It is one
Python script, runs in headless Blender on the graphics card, and needs nothing installed.

![One corner of a frame before and after: the ragged grain along the edge is gone](docs/before-after.png)

## What you need

- Blender 5.2 or newer. Tested on 5.3, Windows, RTX 5080 (Vulkan); nothing else has been tried.
- A graphics card with compute shaders. The working textures take about 1.3 GB at 2560×1440 and 2.8 GB at 3840×2160
  (worked out from their sizes; 4K has not been run).
- Frames as **Multi-Layer EXR** (*Output > Media Type*) with the Combined and Depth passes (*View Layer > Passes >
  Data > Depth*, Z in older versions, set before rendering), named with the frame number at the end: `0001.exr`,
  `shot_1001.exr`.
- A perspective camera. Orthographic and panoramic cameras are refused.
- **Animated seed on** (the clock button beside *Render > Sampling > Seed*), so that the grain differs between frames.
- Motion blur: not tested. The depth pass is not blurred, and the camera is read at the frame's own time, which is
  right for Blender's default shutter position (centred on the frame).

## Run it

Get `deflicker.py`, then give Blender the .blend that rendered the frames, the folder of the frames and a folder for
the results:

```
blender -b film.blend --python deflicker.py -- render smooth
```

If the folder holds more than one sequence, name one (`#` stands for the digits):

```
blender -b film.blend --python deflicker.py -- "render/shot_####.exr" smooth
```

The cameras are read from the .blend frame by frame, timeline camera markers, constraints and lens shift included, so
the number in a file name must be the scene frame it shows. The .blend is not saved and nothing in the folder of the
frames is changed. For another scene than the one saved as active add `-S SceneName` after the .blend
(`blender -b film.blend -S SceneName --python deflicker.py -- ...`); if the camera is driven by Python expressions add
`-y`.

The results have the same names as the frames: scene-linear, half float EXR, RGB and the frame's own alpha if it had
one. **All other passes are left out.** No view transform is applied, so make your video from them as you would from the
renders. Frames that are already in the output folder are left alone.

## Options

| Option | What it does |
|---|---|
| `--first N`, `--last N` | write only these frames (the frames around them are still used) |
| `--overwrite` | make results that are already there again |
| `--follow END` | run beside a render: wait for frames, up to frame `END` |
| `--redo` | for automatic render queues, with camera files only: **deletes** the `.json` of a damaged or black frame |
| `--soft`, `--span`, ... | the filter's settings; `--help` lists them, the script says what each does |

A damaged frame is reported, the frames that need it are left out, and the exit code is 1. Render it again and run the
same command. A missing number is reported too, but the frames beside it are written, from fewer neighbours: run with
`--overwrite` once the gap is filled. With `--follow` and camera files, a frame counts as rendered when its `.json` is
there. Start `--follow` with an empty render folder, so that frames of an earlier render are not taken for new ones, and
give `--first` if the frames arrive out of order.

**Without the .blend** (render queues, other machines), put a camera file beside every frame, `NNNN.json` for `NNNN.exr`:
`{"place": 4×4 camera-to-world matrix without scale, "lens": 4×4 projection matrix}`, both as lists of rows.

## What it does badly

- **It only knows the camera's movement.** Things that move on their own are at risk. On synthetic tests:
  - a bright speck about 2 pixels wide, moving or there for one frame only, is removed: **sparks, rain, snow and fine
    particles can disappear**;
  - a thing about 6 pixels wide that moves further than its own size each frame is partly removed;
  - things of 16 to 40 pixels stay, but their edges change (by 20 to 40 % of their contrast in places), and moving
    texture is softened, in places heavily.

  Compare the results with your renders wherever something moves. Reflections and things seen through glass do not move
  the way their surface does, so expect less from it there.
- It is not a denoiser for bad frames: it works with what the neighbouring frames agree on.
- It is not for finished video: it needs the depth pass and the cameras.
- Quick changes of light may soften a little.
- With several view layers only the first one with a Depth pass is used.
- The compositor's result is ignored: the view layer itself is filtered, without what the compositor does.
- Light above about 50 to 100 passes unfiltered. Negative values become 0.
- Alpha is passed through unfiltered, so the edges against a transparent background may still flicker.
- A render region cropped to its border, cropped EXR data windows and stereo (multi-view) frames are refused.

## How it works

1. Each frame is looked at with up to four frames on each side, moved to its camera by their depth and camera.
2. A frame that shows something else around a point counts little or not at all there.
3. The soft part of the picture follows a smooth curve over time, so changing light neither lags nor flattens.
4. The fine part (edges, texture, grain) is a mean of the frames that agree, so a dot in one frame does not count.
5. All of it is done in compute shaders.

## Measured

On one scene only:

- Change from frame to frame on lit keyboard keys: 7.59 without, 3.82 with (levels of 255). On the still desk pad:
  0.94 to 0.56.
- 0.16 s a frame at 2560×1440 on an RTX 5080, while other programs were using the card. That was with camera files;
  with a .blend, Blender also evaluates the scene for every frame.
- No measurable lag. In fast light the change between frames is 8 % below that of a cleaner reference render.

## Tests

```
blender -b --factory-startup --python-exit-code 1 --python test_deflicker.py
```

## Licence

MIT, see [LICENSE](LICENSE).
