# cycles-deflicker

Takes the flicker out of a Blender Cycles animation: the grain that crawls and shimmers from frame to frame. It is for
people who render an animation to EXR frames and have a moving (or still) camera in a mostly still scene. It is one
Python script, runs in headless Blender on the graphics card, and needs nothing installed.

![One corner of a frame before and after: the ragged grain along the edge is gone](docs/before-after.png)

## What you need

- Blender 5.2 or newer. Tested on 5.3, Windows, on an RTX 5080 and an RTX 5070 Ti laptop (Vulkan); nothing else has been
  tried.
- A graphics card with compute shaders. The working textures take about 1.3 GB at 2560×1440 and 2.8 GB at 3840×2160
  (worked out from their sizes; 4K has not been run). The Vector pass adds about 0.3 GB at 2560×1440.
- Frames as **Multi-Layer EXR** (*Output > Media Type*) with the Combined and Depth passes (*View Layer > Passes >
  Data > Depth*, Z in older versions, set before rendering), named with the frame number at the end: `0001.exr`,
  `shot_1001.exr`.
- A perspective camera. Orthographic and panoramic cameras are refused.
- **Animated seed on** (the clock button beside *Render > Sampling > Seed*), so that the grain differs between frames.
- Motion blur: not tested. The depth pass is not blurred, and the camera is read at the frame's own time, which is
  right for Blender's default shutter position (centred on the frame).
- Optional, for things that move on their own: the Vector and Emission passes, see below.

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
| `--passes FOLDER` | take the Vector and Emission passes from the files of the same names in `FOLDER` |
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
`{"place": 4×4 camera-to-world matrix without scale, "lens": 4×4 projection matrix}`, both as lists of rows. If the film
cuts between cameras and you use the Vector pass, add `"name"`, the camera's name: without it a cut is taken for a
movement, and the frames beside it can get worse.

## Things that move on their own

From Combined and Depth alone the filter only knows the camera's movement. Two more passes help, each on its own; set
them before rendering:

- **Vector** (*View Layer > Passes > Data > Vector*, with motion blur off): what moves on its own is followed from frame
  to frame, up to where it is hidden or leaves the picture.
- **Emission** (*Passes > Light > Emission*): pixels that only show their own light (screens, lamps) stay as rendered.

Without them only the camera is followed. If the frames are already rendered, take the passes from a second, cheap
render:

1. Same .blend and view layer: turn the two passes on, keep Depth and Multi-Layer EXR, motion blur off, denoising off,
   4 samples.
2. Render the animation into another folder, `passes`, with the same file names.
3. `blender -b film.blend --python deflicker.py -- render smooth --passes passes`. If `smooth` already holds results
   from an earlier run, add `--overwrite`: otherwise they are left alone.

One sample also works, but does less well on thin things. A passes file whose depth clearly shows something else than
its frame (another camera or view layer, frames far off) is refused; one that is only a frame or so off can get through.

## What it does badly

- **Without the Vector pass, things that move on their own are at risk.** On synthetic tests:
  - a bright speck about 2 pixels wide, moving or there for one frame only, is removed: **sparks, rain, snow and fine
    particles can disappear**;
  - a thing about 6 pixels wide that moves further than its own size each frame is partly removed;
  - things of 16 to 40 pixels stay, but their edges change (by 20 to 40 % of their contrast in places), and moving
    texture is softened, in places heavily.

- **With the Vector pass** a moving thing keeps about half of its own grain, and most of it along its edges, because
  following it is never exact. Its edges can still be a little further off than in the render itself. A dot one pixel
  or two wide, in one frame only, is still removed.
- The Vector pass describes surfaces only. Reflections, things seen through glass, and shadows or light moving over
  still things are not followed.
- Things whose number of points changes from frame to frame (fluids, growing meshes) get no vectors from Blender and
  are not followed.
- What the Emission pass keeps as rendered also keeps any grain it has, an out-of-focus lamp for one.
- Compare the results with your renders wherever something moves.
- It is not a denoiser for bad frames: it works with what the neighbouring frames agree on.
- It is not for finished video: it needs the depth pass and the cameras.
- Quick changes of light may soften a little. Around a sudden light a thin line can still show at a moving edge, more
  without `--passes`.
- Without the Vector pass, fast changing light can leave single spots clearly off, where something moves past what
  lights up, for one.
- A sharp change of light (about twice as bright or more) is protected from removal, so **a wide flash in one frame
  can stay**, wanted or not. It may come out softened (all of a picture going from 0.01 to 0.02 for one frame comes out
  at 0.0146), and it can disappear where the frames beside it cannot see the same surface: at a camera cut, where
  something has just moved out of the way, or behind dense detail such as grass or a fence. Next to such a change the
  dark keeps more of its grain, and something wider than 3 pixels that is in one frame only can stay.
- Some specks near a sharp change of light can stay too: one right beside it (within about 3 pixels), a faint one (0.05
  on black, say) within about 20 pixels, two within about 3 pixels of each other, or, without the Vector pass, one
  between two moving things.
- When the camera moves, something in front that the Depth pass misses (a wire far thinner than a pixel, say) can be
  taken for a change of light, and specks near it can stay.
- The light is compared at each pixel and 16 pixels to each side, whatever the size of the picture, so another
  resolution can come out a little differently.
- With several view layers only the first one with a Depth pass is used.
- The compositor's result is ignored: the view layer itself is filtered, without what the compositor does.
- Light above about 50 to 100 passes unfiltered. Negative values become 0.
- Alpha is passed through unfiltered, so the edges against a transparent background may still flicker.
- A render region cropped to its border, cropped EXR data windows and stereo (multi-view) frames are refused.

## How it works

1. Each frame is looked at with up to four frames on each side, moved to its camera by their depth and camera; where
   something moves on its own, by the Vector pass, step by step.
2. A frame that shows something else around a point, or is lit clearly unlike it, counts little or not at all there.
3. The soft part of the picture follows a smooth curve over time, which keeps pace with light that changes gradually.
4. The fine part (edges, texture, grain) is a mean of the frames that agree, so a dot in one frame does not count.
5. All of it is done in compute shaders.

## Measured

On one scene only:

- Change from frame to frame on lit keyboard keys: 7.59 without, 3.85 with (levels of 255). On the still desk pad:
  0.94 to 0.56.
- Where a key lights up suddenly, the largest error against the raw frame (levels of 255) is 27.6 with the two passes
  and 69.7 without them. Version 0.2.0: 158.9 and 158.6.
- 0.13 s a frame at 2560×1440 on an RTX 5070 Ti laptop with nothing else running on the card, 0.37 s with the two
  passes (median of nine runs). That was with camera files; with a .blend, Blender also evaluates the scene for every
  frame.
- No measurable lag. In fast light the change between frames is 8 % below that of a cleaner reference render.

Things that move on their own, on a test scene rendered with 6 samples and denoised: mean error against a 512-sample
render, in levels of 255.

| Part of the picture | render | filtered without the two passes | with them |
|---|---|---|---|
| faces of a sliding, turning cube | 1.4 | 3.1 | 1.4 |
| its edges | 2.6 | 6.2 | 2.9 |
| thin swinging rod | 4.9 | 20.9 | 4.7 |
| falling particles | 9.3 | 25.9 | 8.8 |
| scrolling screen | 0.7 | 7.9 | 0.7 |
| edge of the screen | 2.2 | 6.2 | 2.6 |
| beside moving things | 1.24 | 1.38 | 1.31 |
| still parts | 1.1 | 0.9 | 0.9 |

## Tests

```
blender -b --factory-startup --python-exit-code 1 --python test_deflicker.py
```

## Licence

MIT, see [LICENSE](LICENSE).
