"""Self-check of deflicker.py on small synthetic frames. Needs a graphics card.

blender -b --factory-startup --python-exit-code 1 --python test_deflicker.py
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace

import bpy
import numpy as np
import OpenImageIO as oiio
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import deflicker

W, H, FRAMES = 160, 96, 16
LENS = [[2.0, 0, 0, 0], [0, 3.3333, 0, 0], [0, 0, -1.0002, -.008], [0, 0, -1, 0]]
rng = np.random.default_rng(1)


def clean(n):
    """A slowly brightening left half, a right half that jumps at frame 9, a sharp dark bar."""
    a = np.empty((H, W), np.float32)
    a[:, :W // 2] = .10 + .012 * n
    a[:, W // 2:] = .10 if n < 9 else .60
    a[40:44] *= .2
    return a


def save(path, a, depth=True, alpha=None, move=None, emission=None, layer="V"):
    """A grey MultiLayer-style EXR. depth: True (3 everywhere) or an array. move: (pixels right, pixels down) a frame of
    every pixel, two arrays, or four for a movement that changes: to where it was (right, down) and to where it will be.
    Written as Blender's Vector pass."""
    channels = {"Combined.R": a, "Combined.G": a, "Combined.B": a}
    if alpha is not None:
        channels["Combined.A"] = alpha
    if depth is not False:
        channels["Depth.Z"] = np.full_like(a, 3.0) if depth is True else depth
    if move is not None:
        was_right, was_down, right, down = move if len(move) == 4 else (-move[0], -move[1], *move)
        # X, Y: before minus here, Z, W: here minus next; both with y up
        channels.update({"Vector.X": was_right, "Vector.Y": -was_down, "Vector.Z": -right, "Vector.W": down})
    if emission is not None:
        channels.update({"Emission." + c: emission for c in "RGB"})
    channels = {"%s.%s" % (layer, k): v for k, v in channels.items()}
    spec = oiio.ImageSpec(a.shape[1], a.shape[0], len(channels), "half")
    spec.channelnames = tuple(channels)
    f = oiio.ImageOutput.create(path)
    assert f.open(path, spec), f.geterror()
    f.write_image(np.ascontiguousarray(np.stack(list(channels.values()), -1).astype(np.float32)))
    f.close()


def make(folder, n, name="%04d", camera=True, picture=None, **how):
    a = picture
    if a is None:
        a = clean(n % 100) + rng.normal(0, .006, (H, W)).astype(np.float32)
        if n == 7:
            a[20:22, 20:22] = 2.0                                          # a dot in one frame only
    os.makedirs(folder, exist_ok=True)
    save(os.path.join(folder, name % n + ".exr"), a, **how)
    if camera:
        sign(folder, n, name)


def sign(folder, n, name="%04d", lens=LENS, place=None, camera=None):
    data = {"place": (np.eye(4) if place is None else place).tolist(), "lens": np.asarray(lens).tolist()}
    if camera:
        data["name"] = camera
    with open(os.path.join(folder, name % n + ".json"), "w") as f:
        json.dump(data, f)


def save_parts(path, *parts):
    """A small multi-part EXR: per part (view layer, {"view": name, "depth": False, or a field of the image spec})."""
    specs = []
    for i, (layer, extra) in enumerate(parts):
        extra = dict(extra)
        names = [".Combined.R", ".Combined.G", ".Combined.B"] + [".Depth.Z"] * extra.pop("depth", True)
        spec = oiio.ImageSpec(W, H, len(names), "half")
        spec.channelnames = [layer + c for c in names]
        spec.attribute("name", "part%d" % i)
        for key, value in extra.items():
            if key == "view":
                spec.attribute(key, value)
            else:
                setattr(spec, key, value)
        specs.append(spec)
    f = oiio.ImageOutput.create(path)
    assert f.open(path, tuple(specs)), f.geterror()
    for i, spec in enumerate(specs):
        if i:
            assert f.open(path, spec, "AppendSubimage"), f.geterror()
        assert f.write_image(np.full((spec.height, spec.width, spec.nchannels), .3, np.float32)), f.geterror()
    f.close()


class Clock:
    """deflicker's time, moved on by its own naps only; `then` maps seconds to what happens at that time."""

    def __init__(self, then=()):
        self.start = self.now = 1000.0
        self.then = dict(then)

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds
        assert self.now - self.start < 1000, "waiting for ever"
        for when in [w for w in self.then if self.now - self.start >= w]:
            self.then.pop(when)()


def core(mask, r=2):
    """The pixels of a mask that are at least r inside it."""
    for _ in range(r):
        o = mask.copy()
        o[1:] &= mask[:-1]
        o[:-1] &= mask[1:]
        o[:, 1:] &= mask[:, :-1]
        o[:, :-1] &= mask[:, 1:]
        mask = o
    return mask


def film(folder, numbers, **how):
    for n in numbers:
        make(folder, n, **how)
    return folder


def result(out, n, name="%04d"):
    return oiio.ImageBuf(os.path.join(out, name % n + ".exr")).get_pixels("float")


def exrs(numbers, name="%04d"):
    return [name % n + ".exr" for n in numbers]


def snapshot(folder):
    return {f: (os.path.getsize(os.path.join(folder, f)), os.stat(os.path.join(folder, f)).st_mtime_ns)
            for f in os.listdir(folder)}


def run(*args):
    """-> (exit code, what was printed)"""
    said = io.StringIO()
    code = 0
    with contextlib.redirect_stdout(said):
        try:
            deflicker.main([str(a) for a in args])
        except SystemExit as e:
            code = e.code
    print(said.getvalue(), end="")
    return code, said.getvalue()


def refused(part, *args):
    try:
        run(*args)
    except deflicker.Problem as e:
        assert part in str(e), "wrong message: %s" % e
        return
    raise AssertionError("not refused: %s" % part)


@contextlib.contextmanager
def replaced(module, name, value):
    before = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, before)


def picture_quality(root):
    src, out = film(os.path.join(root, "src"), range(FRAMES)), os.path.join(root, "out")
    before = snapshot(src)
    assert run(src, out)[0] == 0
    assert sorted(os.listdir(out)) == exrs(range(FRAMES)), "all frames that are there are the film"
    for n in (6, 7, 8, 9, 10):
        got, want = result(out, n)[..., 0], clean(n)
        for x0, x1 in ((4, 70), (90, 156)):
            off = float((got[4:36, x0:x1] - want[4:36, x0:x1]).mean())
            assert abs(off) < .004, "frame %d columns %d: off by %.4f (lag or bleed)" % (n, x0, off)
        assert np.abs(got - want)[4:36, 4:70].std() < .004, "grain left"
        assert abs(got[41, 30] - want[41, 30]) < .012, "the bar lost its edge"
    assert result(out, 7)[20:22, 20:22].max() < .25, "the dot is still there"
    assert snapshot(src) == before, "the input folder was touched"


def existing_results(root):
    src, out = os.path.join(root, "src"), os.path.join(root, "again")
    os.makedirs(out)
    with open(os.path.join(out, "0003.exr"), "w") as f:
        f.write("mine")
    code, said = run(src, out, "--first", 2, "--last", 4)
    assert code == 0 and "1 already there" in said and sorted(os.listdir(out)) == exrs((2, 3, 4))
    assert os.path.getsize(os.path.join(out, "0003.exr")) == 4, "an existing result was overwritten"
    assert run(src, out, "--first", 3, "--last", 3, "--overwrite")[0] == 0
    assert result(out, 3).shape == (H, W, 3)


def refusals(root):
    src = os.path.join(root, "src")
    before = snapshot(src)
    refused("output folder", src, src)
    refused("output folder", src, os.path.join(src, "sub"))
    refused("output folder", os.path.join(src, "*.exr"), src + os.sep)
    assert snapshot(src) == before
    out = os.path.join(root, "never")
    refused("no such folder", os.path.join(root, "nothing"), out)
    empty = os.path.join(root, "empty")
    os.makedirs(empty)
    refused("no frames", empty, out)
    refused("no cameras", film(os.path.join(root, "bare"), [1], camera=False), out)
    refused("Depth", film(os.path.join(root, "flat"), [1, 2], depth=False), out)
    ortho = film(os.path.join(root, "ortho"), [1])
    sign(ortho, 1, lens=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    refused("orthographic", ortho, out)
    sizes = film(os.path.join(root, "sizes"), [1, 2])
    make(sizes, 3, picture=np.full((H, W + 16), .2, np.float32))
    refused("size changes", sizes, out)
    two = film(os.path.join(root, "two"), [1], name="a_%04d")
    film(two, [1], name="b_%04d")
    refused("more than one sequence", two, out)
    assert run(os.path.join(two, "a_####.exr"), os.path.join(root, "one"))[0] == 0
    assert os.listdir(os.path.join(root, "one")) == ["a_0001.exr"]

    def full(*_args, **_kwargs):
        raise RuntimeError("GPUTexture.__new__: failed to create texture")

    with replaced(deflicker, "texture", full):
        refused("graphics card memory", src, out)

    def no_card():
        raise SystemError("GPU functions for drawing are not available")

    with replaced(deflicker, "gpu", SimpleNamespace(init=no_card)):
        refused("no graphics card", src, out)


def numbering(root):
    """First frame 1001, a prefix, a gap."""
    name = "shot_%04d"
    src = film(os.path.join(root, "numbers"), [*range(1001, 1006), *range(1008, 1013)], name=name)
    out = os.path.join(root, "numbers_out")
    code, said = run(os.path.join(src, "shot_####.exr"), out)
    assert code == 0 and "gap: frames 1006-1007" in said, said
    assert sorted(os.listdir(out)) == exrs([*range(1001, 1006), *range(1008, 1013)], name)
    off = float((result(out, 1005, name)[4:36, 4:70, 0] - clean(5)[4:36, 4:70]).mean())
    assert abs(off) < .006, "beside the gap: off by %.4f" % off


def alpha_and_black(root):
    """The frame's own alpha comes through; a black frame is a picture like any other."""
    alpha = np.tile(np.linspace(0, 1, W, dtype=np.float32), (H, 1))
    src = os.path.join(root, "alpha")
    for n in range(3):
        make(src, n, alpha=alpha * (1 - .1 * n), picture=np.zeros((H, W), np.float32) if n == 0 else None)
    out = os.path.join(root, "alpha_out")
    assert run(src, out)[0] == 0 and sorted(os.listdir(out)) == exrs(range(3))
    for n in range(3):
        got = result(out, n)
        assert got.shape == (H, W, 4) and np.abs(got[..., 3] - alpha * (1 - .1 * n)).max() < .001, "alpha changed"


def moving_object(root):
    """Something large that moves on its own stays: its edges change somewhat, it is not smeared along its path."""
    src = os.path.join(root, "moving")
    pictures = []
    for n in range(9):
        a = (.15 + rng.normal(0, .006, (H, W))).astype(np.float32)
        a[30:70, 10 + 12 * n:40 + 12 * n] = .7
        pictures.append(a)
        make(src, n, picture=a)
    out = os.path.join(root, "moving_out")
    assert run(src, out, "--first", 4, "--last", 4)[0] == 0
    off = np.abs(result(out, 4)[..., 0] - pictures[4])        # the object is .55 brighter than what is behind it
    assert off[30:70, 58:88].mean() < .06 and off.max() < .2, "a moving object changed: %.3f" % off.max()


def mover(n, noise, size=(40, 30), at=(30, 8), speed=(12, 0)):
    """A textured thing in front of a grainy background, `speed` pixels a frame: (picture, clean, depth, move, mask)."""
    want = np.full((H, W), .15, np.float32)
    x, y = at[0] + speed[0] * n, at[1] + speed[1] * n
    mask = np.zeros((H, W), bool)
    mask[max(y, 0):y + size[0], max(x, 0):x + size[1]] = True
    yy, xx = np.mgrid[:H, :W]
    want[mask] = np.where(((xx - x) // 5 + (yy - y) // 5) % 2 == 0, .75, .45)[mask]
    move = tuple(np.where(mask, np.float32(v), np.float32(0)) for v in speed)
    return (want + noise.normal(0, .006, (H, W))).astype(np.float32), want, np.where(mask, 2.0, 3.0), move, mask


def filtered(root, name, frames, n=4, step=1):
    """Frames (keywords of save, picture included) through the filter, or every step-th of them; frame n of the result."""
    src, out = os.path.join(root, name), os.path.join(root, name + "_out")
    for i in range(0, len(frames), step):
        make(src, i, **frames[i])
    assert run(src, out, "--first", n, "--last", n)[0] == 0
    return result(out, n)[..., 0]


def moving_with_vectors(root):
    """With the Vector pass a moving thing keeps its texture and edges, and still loses grain."""
    noise = np.random.default_rng(2)
    made = [mover(n, noise, speed=(9, 1)) for n in range(9)]
    frames = [dict(picture=a, depth=d, move=v) for a, _, d, v, _ in made]
    got = filtered(root, "vectors", frames)
    picture, want, _, _, mask = made[4]
    off = np.abs(got - want)
    assert off.max() < .05, "a moving thing changed: %.3f" % off.max()
    assert off[mask].mean() < .7 * np.abs(picture - want)[mask].mean(), "a moving thing kept its grain"
    without = filtered(root, "vectorless", [dict(picture=a, depth=d) for a, _, d, _, _ in made])
    assert np.abs(without - want)[mask].mean() > 2 * off[mask].mean(), "the vectors make no difference"


def lit_scene(light, glow=.03, step=3):
    """A nearly dark picture with a dim edge and a moving thing; from the first frame with light on, a bright area
    with a soft glow around it, which then moves down without vectors. light: its brightness in each of 9 frames.
    -> (frames, clean)."""
    noise = np.random.default_rng(14)
    frames, wants = [], []
    for n, lit in enumerate(light):
        want = np.full((H, W), .004, np.float32)
        want[:, 70:] = .012
        if lit:
            top = 30 + step * max(n - 4, 0)
            want += glow * lit
            want[top:top + 30, 50:110] = lit
        mask = np.zeros((H, W), bool)
        mask[60:80, 10 + 4 * n:30 + 4 * n] = True
        want[mask] = .03 + .03 * lit
        move = (np.where(mask, np.float32(4), np.float32(0)), np.zeros((H, W), np.float32))
        picture = want + noise.normal(0, 1, (H, W)) * (.0004 + .01 * want)
        frames.append(dict(picture=picture.astype(np.float32), depth=np.where(mask, 2.0, 3.0), move=move))
        wants.append(want)
    return frames, wants


def sudden_light(root):
    """A light that comes on from one frame to the next leaves nothing of itself in the frame before, the first lit
    frame is not made of the frames around it (also not at an edge that has moved on in the next one), and a flash of
    one frame stays. With every second frame missing the first lit frame is not made of the dark one before it either."""
    frames, wants = lit_scene((0, 0, 0, 0, .5, .6, .7, .7, .7))
    for n, most in ((3, .006), (4, .07)):
        off = np.abs(filtered(root, "sudden%d" % n, frames, n) - wants[n]).max()
        assert off < most, "frame %d has the light of the frames around it: %.4f" % (n, off)
    frames, wants = lit_scene((0, 0, 0, 0, .1, .1, .1, .1, .1))
    off = np.abs(filtered(root, "sudden_gaps", frames, step=2) - wants[4])[:56].max()     # above the moving thing
    assert off < .02, "with frames missing, the first lit frame has the dark of the one before: %.4f" % off
    frames, wants = lit_scene((0, 0, 0, 0, .6, .6, .6, .6, .6), glow=0, step=6)
    off = np.abs(filtered(root, "sudden_edge", frames) - wants[4])[31:35, 54:106].max()     # dark again in the next one
    assert off < .3, "a moved edge was taken for a wrong frame: %.4f" % off
    frames, wants = lit_scene((0, 0, 0, 0, .6, 0, 0, 0, 0))
    off = np.abs(filtered(root, "sudden_flash", frames) - wants[4]).max()
    assert off < .15, "a flash of one frame was taken out: %.4f" % off


def dark_before_light(root):
    """Black stays black before a faint light comes on: two frames before it too, at the start of the film, with uneven
    gaps, with the next two frames missing, and in the first frame after a cut, where the frames before are there but
    have not seen this place (also with the next frame missing)."""
    black, lit = np.zeros((H, W), np.float32), np.full((H, W), .02, np.float32)
    elsewhere = np.eye(4)
    elsewhere[0, 3] = 6                                                    # far outside what the other frames see
    for name, first, numbers, look, cut in (
            ("two_before", 4, range(9), (2, 3), 0), ("at_start", 1, range(9), (0,), 0),
            ("uneven", 4, (0, 1, 3, 4, 6, 7, 8), (3,), 0), ("two_missing", 7, (0, 1, 2, 3, 4, 7, 8), (4,), 0),
            ("after_cut", 5, range(9), (4,), 4),
            ("after_cut_gap", 6, (0, 1, 2, 3, 4, 6, 7, 8), (4,), 4)):
        src = os.path.join(root, name)
        for n in numbers:
            make(src, n, picture=lit if n >= first else black, camera=False)
            sign(src, n, place=elsewhere if n < cut else None)
        for n in look:
            out = os.path.join(root, "%s_%d" % (name, n))
            assert run(src, out, "--first", n, "--last", n)[0] == 0
            have = result(out, n).max()
            assert have < 1e-4, "%s: the light shows %d frames early: %g" % (name, first - n, have)


def tiny_pictures(root):
    """A picture smaller than the blur around a pixel, down to one pixel, is filtered like any other: no light early,
    and the light is there when it comes on."""
    for size in (1, 5):
        src, out = os.path.join(root, "tiny%d" % size), os.path.join(root, "tiny%d_out" % size)
        for n in range(9):
            make(src, n, picture=np.full((size, size), .02 if n >= 4 else 0, np.float32))
        assert run(src, out, "--first", 2, "--last", 4)[0] == 0
        early, on = result(out, 2)[..., 0], result(out, 4)[..., 0]
        assert early.max() < 1e-4, "%dx%d: the light shows 2 frames early: %g" % (size, size, early.max())
        assert np.abs(on - .02).max() < .003, "%dx%d: the first lit frame is %g" % (size, size, on.min())


def pan_into_light(root):
    """Where the camera pans a still bright strip into the picture, the light does not change: beside it, what is in one
    frame only still goes."""
    noise = np.random.default_rng(17)
    src, out = os.path.join(root, "pan"), os.path.join(root, "pan_out")
    x = np.arange(W)
    for n in range(9):
        want = np.full((H, W), .004, np.float32)
        in_4 = x + 12 * (n - 4)                             # the column of frame 4 that column x of frame n shows
        want[:, (in_4 >= 150) & (in_4 < 180)] = .5          # 12 pixels a frame: enters at the right edge in frame 4
        a = want + noise.normal(0, 1, (H, W)).astype(np.float32) * (.0004 + .01 * want)
        if n == 4:
            a[44:50, 133:139] += .5
        place = np.eye(4)
        place[0, 3] = 12 * n * 3.0 * 2 / (LENS[0][0] * W)   # depth 3
        make(src, n, picture=a, camera=False)
        sign(src, n, place=place)
    assert run(src, out, "--first", 4, "--last", 4)[0] == 0
    off = np.abs(result(out, 4)[44:50, 133:139, 0] - .004).max()
    assert off < .02, "the pan was taken for a change of light: %.4f of the patch is left" % off

    # nor does it where the pan takes a still bright strip behind a post in front, which hides it in the frame before
    src, out = os.path.join(root, "post"), os.path.join(root, "post_out")
    for n in range(9):
        j = n - 4
        post = (x + 40 * j >= 40) & (x + 40 * j < 50)       # half as far as the wall behind it: twice as fast
        want = np.full((H, W), .004, np.float32)
        want[:, (x + 20 * j >= 60) & (x + 20 * j < 70)] = .5
        want[:, post] = .004
        a = want + noise.normal(0, 1, (H, W)).astype(np.float32) * (.0004 + .01 * want)
        if n == 4:
            a[44:50, 84:90] += .5
        right = np.tile(np.where(post, np.float32(-40), np.float32(-20)), (H, 1))
        place = np.eye(4)
        place[0, 3] = 20 * j * 3.0 * 2 / (LENS[0][0] * W)
        make(src, n, picture=a, depth=np.tile(np.where(post, 1.5, 3.0), (H, 1)), move=(right, right * 0), camera=False)
        sign(src, n, place=place)
    assert run(src, out, "--first", 4, "--last", 4)[0] == 0
    off = np.abs(result(out, 4)[44:50, 84:90, 0] - .004).max()
    assert off < .02, "something passing behind a post was taken for a change of light: %.4f is left" % off

    # nor does a thin bright wire in front, which gives its colour to pixels whose other neighbours are the wall
    src, out = os.path.join(root, "wire"), os.path.join(root, "wire_out")
    for n in range(9):
        j = n - 4
        cover = np.clip(1 - np.abs(x - (60 - 41.25 * j)), 0, 1)    # one pixel wide, antialiased; the wall goes half as far
        want = np.tile(.004 + .496 * cover, (H, 1))
        a = want + noise.normal(0, 1, (H, W)).astype(np.float32) * (.0004 + .01 * want)
        if n == 4:
            a[44:50, 96:102] += .5
        place = np.eye(4)
        place[0, 3] = 20.625 * j * 3.0 * 2 / (LENS[0][0] * W)
        make(src, n, picture=a.astype(np.float32), depth=np.tile(np.where(cover >= .5, 1.5, 3.0), (H, 1)), camera=False)
        sign(src, n, place=place)
    assert run(src, out, "--first", 4, "--last", 4)[0] == 0
    off = np.abs(result(out, 4)[44:50, 96:102, 0] - .004).max()
    assert off < .02, "a wire passing by was taken for a change of light: %.4f of the patch is left" % off


def specks(root):
    """A small speck that moves survives with vectors; a dot in one frame only still goes."""
    noise = np.random.default_rng(3)
    frames = []
    for n in range(9):
        a, _, d, v, _ = mover(n, noise, size=(2, 2), at=(20, 10), speed=(13, 7))
        if n == 4:
            a[70:72, 30:32] = 2.0
        frames.append(dict(picture=a, depth=d, move=v))
    got = filtered(root, "specks", frames)
    assert got[38:40, 72:74].min() > .4, "the moving speck is gone: %.2f" % got[38:40, 72:74].min()
    assert got[70:72, 30:32].max() < .25, "the dot is still there"

    frames = []
    for n in range(9):                                       # the same on a moving thing, which keeps much of itself
        a, want, d, v, _ = mover(n, noise, speed=(9, 0))
        if n == 4:
            a[44:46, 80:82] = 2.0
            clean_there = want[44:46, 80:82]
        frames.append(dict(picture=a, depth=d, move=v))
    got = filtered(root, "specks_on", frames)
    off = np.abs(got[44:46, 80:82] - clean_there).max()
    assert off < .08, "the dot on the moving thing is still there: %.2f" % off


def lost_trail(root):
    """Something passes in front: the frames where a moving thing is hidden leave no trace of what hides it."""
    noise = np.random.default_rng(4)
    frames, wants = [], []
    for n in range(9):
        a, want, d, (right, down), _ = mover(n, noise, speed=(9, 0))
        bar = np.zeros((H, W), bool)
        bar[:, 104:112] = True                                       # stands still, nearer than the thing
        a[bar], want[bar], d[bar], right[bar] = .05, .05, 1.0, 0
        frames.append(dict(picture=a, depth=d, move=(right, down)))
        wants.append(want)
    for n in (3, 4, 5):
        off = np.abs(filtered(root, "lost%d" % n, frames, n) - wants[n])
        assert off.max() < .09 and off.mean() < .006, "frame %d, a trace of the thing in front: %.3f" % (n, off.max())
    # a thin post of middle brightness: the frames where it covers the thing look nearly right, and must still not count
    noise, frames = np.random.default_rng(4), []
    for n in range(9):
        a, want, d, (right, down), mask = mover(n, noise, speed=(9, 0))
        post = np.zeros((H, W), bool)
        post[:, 98:102] = True
        a[post], want[post], d[post], right[post] = .5, .5, 1.0, 0
        frames.append(dict(picture=a, depth=d, move=(right, down)))
        if n == 4:
            off_at = core(mask & ~post, 1), want
    there, want = off_at
    off = np.abs(filtered(root, "lost_post", frames) - want)[there]
    assert off.max() < .033 and off.mean() < .006, "hidden frames still count: %.3f, %.4f" % (off.max(), off.mean())


def other_things(root):
    """What is where the moving thing would be in another frame, but is something else, does not count: not at the same
    depth on another way (its vector does not point back), nor at another depth with the same vector."""
    for name, brighter, depth, speed in (("crossing", .1, 2.0, (9, 4)), ("deeper", -.12, 2.6, (9, 0))):
        noise, frames = np.random.default_rng(8), []
        for n in range(9):
            a, want, d, v, mask = mover(n, noise, speed=(9, 0))
            if n in (0, 1, 2, 6, 7, 8):
                a[mask] += brighter
                d[mask] = depth
                v = tuple(np.where(mask, np.float32(s), np.float32(0)) for s in speed)
            frames.append(dict(picture=a, depth=d, move=v))
            if n == 4:
                there, truth = core(mask), want
        off = np.abs(filtered(root, name, frames) - truth)[there].mean()
        assert off < .0075, "%s: another thing was taken for this one: %.4f" % (name, off)


def trail_end(root):
    """Where the vectors stop (a frame without them), the frames further on do not count with their content in place."""
    noise, frames = np.random.default_rng(9), []
    for n in range(9):
        a, want, d, v, mask = mover(n, noise, speed=(3, 0))
        frames.append(dict(picture=a, depth=d, move=None if n in (2, 6) else v))
        if n == 4:
            there, truth = core(mask), want
    off = np.abs(filtered(root, "trail_end", frames) - truth)[there].max()
    assert off < .028, "frames past the end of the trail count: %.3f" % off


def inexact_vectors(root):
    """Following is never exact (turning, bending): the frame keeps much of itself, so that half a pixel does not blur
    or shift it."""
    noise, frames = np.random.default_rng(13), []
    yy, xx = np.mgrid[:H, :W]
    for n in range(9):
        x = int(round(30 + 9.5 * n))                        # 9.5 pixels a frame, the vectors say 9
        mask = np.zeros((H, W), bool)
        mask[20:60, x:x + 40] = True
        a = np.full((H, W), .15, np.float32)
        a[mask] = np.where(((xx - x) // 3 + yy // 3) % 2 == 0, .62, .55)[mask]
        move = (np.where(mask, np.float32(9), np.float32(0)), np.zeros((H, W), np.float32))
        frames.append(dict(picture=(a + noise.normal(0, .006, (H, W))).astype(np.float32),
                           depth=np.where(mask, 2.0, 3.0), move=move))
        if n == 4:
            there, truth = core(mask, 3), a
    off = np.abs(filtered(root, "inexact", frames) - truth)[there].mean()
    assert off < .017, "the filtered picture was trusted too much: %.4f" % off


def still_edge(root):
    """A still edge out of focus under a sliding camera: its vectors are a mix of front and back, not a movement."""
    noise = np.random.default_rng(10)
    x = np.arange(W)
    for n in range(9):
        front = np.tile(np.clip((96 - 4 * n + 2.5 - x) / 5, 0, 1), (H, 1))          # 4 pixels a frame, the back 2
        a = (.3 + .3 * front + noise.normal(0, .006, (H, W))).astype(np.float32)
        depth = np.where(noise.random((H, W)) < front, 2.0, 4.0)
        mix = np.where((front > 0) & (front < 1), noise.uniform(.25, .75, (H, W)), front)
        right = (-4 * mix - 2 * (1 - mix)).astype(np.float32)
        place = np.eye(4)
        place[0, 3] = .05 * n
        for name, move in (("edge", (right, right * 0)), ("edge_bare", None)):
            src = os.path.join(root, name)
            make(src, n, picture=a, depth=depth, move=move, camera=False)
            sign(src, n, place=place)
    got = []
    for name in ("edge", "edge_bare"):
        out = os.path.join(root, name + "_out")
        assert run(os.path.join(root, name), out, "--first", 4, "--last", 4)[0] == 0
        got.append(result(out, 4))
    off = np.abs(got[0] - got[1]).max()
    assert off < .001, "a still edge was taken for a moving thing: %.3f" % off


def lens_shift(root):
    """The vectors leave out what a change of lens shift does; it is added back from the cameras."""
    noise = np.random.default_rng(12)
    src = os.path.join(root, "lens_shift")
    for n in range(9):
        lens = np.array(LENS)
        lens[0, 2], lens[1, 2] = .04 * (n - 4), -.03 * (n - 4)
        shift = (-3.2, -1.44)                                                   # pixels a frame, right and down
        a, want, d, _, mask = mover(n, noise, speed=(9, 1))
        wall = textured_wall(np.eye(4), lens)
        a = np.where(mask, a, wall + noise.normal(0, .012, (H, W))).astype(np.float32)
        move = tuple(np.where(mask, np.float32(speed - by), np.float32(0)) for speed, by in zip((9, 1), shift))
        make(src, n, picture=a, depth=d, move=move, camera=False)
        sign(src, n, lens=lens)
        if n == 4:
            there, truth = core(mask), np.where(mask, want, wall)
    out = os.path.join(root, "lens_shift_out")
    assert run(src, out, "--first", 4, "--last", 4)[0] == 0
    off = np.abs(result(out, 4)[..., 0] - truth)[there]
    assert off.mean() < .008 and off.max() < .04, "the lens shift was not followed: %.4f" % off.mean()


def pauses(root):
    """A small thing that rests for a while has a frame with no movement at all: that is a Vector pass, not none."""
    noise = np.random.default_rng(11)

    def pos(n):
        k = n if n <= 3 else 3 if n <= 5 else n - 2
        return 20 + 13 * k, 10 + 7 * k

    frames = []
    for n in range(9):
        x, y = pos(n)
        a = (.15 + noise.normal(0, .006, (H, W))).astype(np.float32)
        d, move = np.full((H, W), 3.0), np.zeros((4, H, W), np.float32)
        a[y:y + 2, x:x + 2], d[y:y + 2, x:x + 2] = .75, 2.0
        for k, other in ((0, n - 1), (2, n + 1)):
            move[k, y:y + 2, x:x + 2], move[k + 1, y:y + 2, x:x + 2] = pos(other)[0] - x, pos(other)[1] - y
        frames.append(dict(picture=a, depth=d, move=move))
    src, out = os.path.join(root, "pauses"), os.path.join(root, "pauses_out")
    for n, frame in enumerate(frames):
        make(src, n, **frame)
    code, said = run(src, out, "--first", 3, "--last", 5)
    assert code == 0 and "using the Vector pass" in said, said
    assert "empty" not in said and "missing" not in said and "not used" not in said, "warned about a pause: " + said
    for n in (3, 4, 5):
        x, y = pos(n)
        low = result(out, n)[y:y + 2, x:x + 2, 0].min()
        assert low > .6, "frame %d: the resting thing is gone: %.2f" % (n, low)


def motion_blur(root):
    """With motion blur Blender writes all zeros: under a moving camera that is no Vector pass, and it is said."""
    noise = np.random.default_rng(14)
    zero = np.zeros((H, W), np.float32)
    for n in range(9):
        place = np.eye(4)
        place[0, 3] = .05 * n
        a = textured_wall(place, np.array(LENS)) + noise.normal(0, .012, (H, W)).astype(np.float32)
        for name, move in (("blurred", (zero, zero)), ("sharp_bare", None)):
            make(os.path.join(root, name), n, picture=a, move=move, camera=False)
            sign(os.path.join(root, name), n, place=place)
    got = {}
    for name in ("blurred", "sharp_bare"):
        out = os.path.join(root, name + "_out")
        code, said = run(os.path.join(root, name), out, "--first", 4, "--last", 4)
        assert code == 0 and "using the Vector pass" not in said, said
        assert ("Vector pass empty on all frames: was motion blur on?" in said) == (name == "blurred"), said
        got[name] = result(out, 4)
    assert np.abs(got["blurred"] - got["sharp_bare"]).max() < 2e-4, "all zero vectors were followed"


def vector_reports(root):
    """Where the Vector pass is not used, the end says so; its program is only built when needed."""
    noise = np.random.default_rng(3)
    made = [mover(n, noise, size=(5, 5), at=(20, 10), speed=(13, 7)) for n in range(9)]
    gaps, whole, step = (os.path.join(root, "r_" + k) for k in ("gaps", "whole", "step"))
    for n, (a, _, d, v, _) in enumerate(made):
        make(gaps, n, picture=a, depth=d, move=None if n in (3, 5) else v)
        make(whole, n, picture=a, depth=d, move=v)
        make(step, 2 * n, picture=a, depth=d, move=v)
    said = run(gaps, os.path.join(root, "r_gaps_out"), "--first", 4, "--last", 4)[1]
    assert "Vector pass missing on frames 3, 5" in said and "using the Vector pass" not in said, said
    said = run(step, os.path.join(root, "r_step_out"), "--first", 8, "--last", 8)[1]
    assert "Vector pass not used on frames 8:" in said, said
    with replaced(deflicker, "follow_source", lambda: "void main() { nothing }"):
        assert run(os.path.join(root, "src"), os.path.join(root, "r_bare_out"))[0] == 0, "built without being needed"
        refused("run without the Vector pass", whole, os.path.join(root, "r_refused"))
    assert "about 2.8 GB" in str(deflicker.out_of_memory(3840, 2160, False, "full"))
    assert "about 3.4 GB" in str(deflicker.out_of_memory(3840, 2160, True, "full"))


def passes_elsewhere(root):
    """Passes that show something else than their frames are refused; noise in the depth of blurred things is not."""
    noise = np.random.default_rng(15)
    hair = lambda: np.where(noise.random((H, W)) < .5, 2.0, 4.0)          # front or back, by chance in every pixel
    z = np.full((H, W), 3.0)
    assert not deflicker.shows_else(z, z) and not deflicker.shows_else(hair(), hair())
    thin = lambda: np.where(noise.random((H, W)) < .015, 3.0, 1e10)       # a few hairs against the sky
    assert not deflicker.shows_else(thin(), thin())
    assert deflicker.shows_else(z, z * 1.1) and deflicker.shows_else(hair(), hair() * 1.5)
    part = z.copy()
    part[:, :16] = 5.0                                                   # one thing elsewhere, a twelfth of the picture
    assert deflicker.shows_else(z, part)
    src = film(os.path.join(root, "else"), range(3))
    move = (np.ones((H, W), np.float32), np.zeros((H, W), np.float32))
    for name, words, how in (
            ("camera", "0000.exr does not show what its frame shows", dict(depth=np.full((H, W), 4.0))),
            ("layer", "holds view layer W, its frame V", dict(layer="W"))):
        passes = film(os.path.join(root, "else_" + name), range(3), camera=False, move=move, **how)
        refused(words, src, os.path.join(root, "else_never"), "--passes", passes)


def passes_needed(root):
    """--passes asks only for the files of the frames that are used."""
    src = film(os.path.join(root, "needed"), range(9))
    passes = film(os.path.join(root, "needed_passes"), range(5), camera=False,
                  move=(np.ones((H, W), np.float32), np.zeros((H, W), np.float32)))
    assert run(src, os.path.join(root, "needed_out"), "--first", 0, "--last", 0, "--passes", passes)[0] == 0
    refused("frames 5", src, os.path.join(root, "needed_never"), "--first", 1, "--last", 1, "--passes", passes)
    os.remove(os.path.join(src, "0005.json"))                                    # not rendered, as far as it goes
    code, said = run(src, os.path.join(root, "needed_half"), "--first", 1, "--last", 1, "--passes", passes)
    assert code == 0 and "taken as not rendered: 5" in said, said


def follow_passes(root):
    """--follow with camera files: a passes file still being written is waited for, and missing ones are named."""
    move = (np.ones((H, W), np.float32), np.zeros((H, W), np.float32))
    src = film(os.path.join(root, "fp"), range(1, 8))
    passes = film(os.path.join(root, "fp_passes"), range(1, 8), camera=False, move=move)
    path = os.path.join(passes, "0005.exr")
    with open(path, "rb") as f:
        good = f.read()

    def put(size):
        with open(path, "wb") as f:
            f.write(good[:size])

    def follow_it(tag, clock, folder=passes):
        with replaced(deflicker, "time", clock):
            return run(src, os.path.join(root, tag), "--follow", 7, "--passes", folder)

    put(600)
    code, said = follow_it("fp_late", Clock({3: lambda: put(None)}))
    assert code == 0 and sorted(os.listdir(os.path.join(root, "fp_late"))) == exrs(range(1, 8)), said
    put(600)
    clock = Clock()
    code, said = follow_it("fp_broken", clock)
    assert code == 1 and "damaged frame 5" in said and clock.now - clock.start >= deflicker.PATIENCE, said
    later = os.path.join(root, "fp_later")
    code, said = follow_it("fp_waited", Clock({90: lambda: film(later, range(1, 5), camera=False, move=move),
                                              180: lambda: film(later, range(5, 8), camera=False, move=move)}), later)
    assert code == 0, said
    assert "waiting for the passes of frames 1-7 in %s" % later in said, said
    assert "waiting for the passes of frames 5 in %s (for frame 1)" % later in said, said


def two_cameras(root):
    """A cut between two cameras on one set: each wrote its vectors for its own movement, which must not lead over."""
    noise = np.random.default_rng(16)
    src = os.path.join(root, "cameras2")
    move = (np.full((H, W), -.02 * 2 / 3 * W / 2, np.float32), np.zeros((H, W), np.float32))
    truth = []
    for n in range(10):
        place = np.eye(4)
        place[0, 3] = .02 * n + (.9 if n >= 5 else 0)
        truth.append(textured_wall(place, np.array(LENS)))
        make(src, n, picture=truth[n] + noise.normal(0, .012, (H, W)).astype(np.float32), move=move, camera=False)
        sign(src, n, place=place, camera="B" if n >= 5 else "A")
    out = os.path.join(root, "cameras2_out")
    assert run(src, out, "--first", 3, "--last", 6)[0] == 0
    for n in (3, 4, 5, 6):
        off = float(np.abs(result(out, n)[..., 0] - truth[n])[16:-16, 30:-30].mean())
        assert off < .006, "frame %d, the other camera shows through: %.4f" % (n, off)


def camera_cut(root):
    """Vectors that lead into another shot bring nothing of it along."""
    noise = np.random.default_rng(5)
    made = [mover(n, noise, speed=(6, 0)) if n < 4 else mover(n, noise, at=(90, 40), speed=(-6, 2)) for n in range(9)]
    for i in range(4):
        made[i][0][...] += .3                                        # the first shot is brighter
    frames = [dict(picture=a, depth=d, move=v) for a, _, d, v, _ in made]
    for n in (4, 5):
        off = np.abs(filtered(root, "cut%d" % n, frames, n) - made[n][1])
        assert off.max() < .09 and off.mean() < .006, "frame %d, the other shot shows through: %.3f" % (n, off.max())


def passes_folder(root):
    """--passes reads the vectors from files of their own, to the same result; vectors that are all zero change
    nothing."""
    noise = np.random.default_rng(6)
    made = [mover(n, noise, speed=(9, 1)) for n in range(9)]
    both, bare, passes, still = (os.path.join(root, "p_" + k) for k in ("both", "bare", "passes", "still"))
    for n, (a, _, d, v, _) in enumerate(made):
        make(both, n, picture=a, depth=d, move=v)
        make(bare, n, picture=a, depth=d)
        make(passes, n, picture=a, depth=d, move=v, camera=False)
        make(still, n, picture=a, depth=d, move=(v[0] * 0, v[1] * 0))
    got = {}
    for key, src, extra in (("both", both, []), ("bare", bare, []), ("given", bare, ["--passes", passes]),
                            ("still", still, [])):
        out = os.path.join(root, "p_out_" + key)
        assert run(src, out, "--first", 4, "--last", 4, *extra)[0] == 0
        got[key] = result(out, 4)
    assert np.abs(got["given"] - got["both"]).max() < 2e-4, "--passes differs from the passes in the frames"
    assert np.abs(got["still"] - got["bare"]).max() < 2e-4, "empty vectors changed the result"
    assert np.abs(got["both"] - got["bare"]).max() > .1
    never = os.path.join(root, "p_never")
    refused("--passes folder", bare, passes, "--passes", passes)
    refused("no such folder", bare, never, "--passes", os.path.join(root, "nothing"))
    os.remove(os.path.join(passes, "0006.exr"))
    refused("frames 6", bare, never, "--passes", passes)
    make(passes, 6, picture=made[6][0], camera=False)                # no Vector, no Emission
    refused("neither", bare, never, "--passes", passes)
    with open(os.path.join(passes, "0006.exr"), "r+b") as f:
        f.truncate(100)
    code, said = run(bare, os.path.join(root, "p_broken"), "--passes", passes, "--redo")
    assert code == 1 and "damaged frame 6" in said and os.path.exists(os.path.join(bare, "0006.json")), \
        "a damaged passes file must not have its frame rendered again"


def own_light(root):
    """A screen that shows a new picture every frame stays as rendered where the Emission pass is all there is."""
    noise = np.random.default_rng(7)
    frames = []
    for n in range(9):
        a = (.15 + noise.normal(0, .006, (H, W))).astype(np.float32)
        glow = np.zeros((H, W), np.float32)
        glow[20:60, 40:100] = .5 + .04 * noise.integers(-1, 2, (40, 60))        # changes by less than grain does
        a[20:60, 40:100] = glow[20:60, 40:100]
        frames.append(dict(picture=a, emission=glow))
    got = filtered(root, "screen", frames)
    assert np.abs(got - frames[4]["picture"])[20:60, 40:100].max() < .002, "the screen was filtered"
    assert np.abs(got - .15)[70:, :].std() < .004, "grain left beside the screen"


def vector_convention(root):
    """The sign, order, unit and orientation of the Vector pass of this Blender, from a render."""
    scene = bpy.context.scene                                  # the last test: it may clear it
    for o in list(scene.collection.all_objects):
        bpy.data.objects.remove(o)
    scene.render.engine = "CYCLES"
    scene.cycles.samples, scene.cycles.use_denoising = 1, False
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 128, 72, 100
    scene.render.pixel_aspect_x = 1.0
    scene.view_layers[0].use_pass_z = scene.view_layers[0].use_pass_vector = True
    camera = bpy.data.objects.new("v_camera", bpy.data.cameras.new("v_camera"))
    camera.data.lens = camera.data.sensor_width = 36                  # a focal length of 128 pixels
    mesh = bpy.data.meshes.new("v_square")
    mesh.from_pydata([(-1, -1, -5), (1, -1, -5), (1, 1, -5), (-1, 1, -5)], [], [(0, 1, 2, 3)])
    square = bpy.data.objects.new("v_square", mesh)
    for o in (camera, square):
        scene.collection.objects.link(o)
    scene.camera = camera
    for frame, at in ((1, (-.125, -.0625, 0)), (2, (0, 0, 0)), (3, (.25, .125, 0))):     # right and up
        square.location = at
        square.keyframe_insert("location", frame=frame)
    if hasattr(scene.render.image_settings, "media_type"):
        scene.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
    scene.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
    scene.frame_set(2)
    scene.render.filepath = os.path.join(root, "vector.exr")
    bpy.ops.render.render(write_still=True)
    got = deflicker.vectors(deflicker.read_layers(scene.render.filepath)[0])
    want = (-3.2, 1.6, 6.4, -3.2)                        # where it was and where it will be, x right, y down
    assert np.abs(got[36, 64] - want).max() < .01, "the Vector pass reads %s, not %s" % (got[36, 64], want)
    assert np.abs(got[4, 4]).max() == 0

    # an animated lens shift moves the picture, and is not in the Vector pass
    for frame, (x, y) in ((1, (-.03, .02)), (2, (0, 0)), (3, (.05, -.01))):
        camera.data.shift_x, camera.data.shift_y = x, y
        camera.data.keyframe_insert("shift_x", frame=frame)
        camera.data.keyframe_insert("shift_y", frame=frame)
    cams = [deflicker.scene_camera(scene, n, 128, 72) for n in (1, 2, 3)]

    def seen(cam):                                       # where a point that stands still is, in pixels, y down
        clip = cam["lens"] @ np.linalg.inv(cam["place"]) @ np.array((.3, .2, -5, 1.0))
        return np.array((clip[0] / clip[3] + 1, 1 - clip[1] / clip[3])) * (64, 36)

    for other in (cams[0], cams[2]):
        moved = seen(other) - seen(cams[1])
        by = deflicker.shift_step(cams[1], other, 128, 72)
        assert np.abs(moved).min() > .5 and np.abs(moved - by).max() < .01, "the shift moves %s, not %s" % (moved, by)
    scene.frame_set(2)
    scene.render.filepath = os.path.join(root, "vector_shift.exr")
    bpy.ops.render.render(write_still=True)
    got = deflicker.vectors(deflicker.read_layers(scene.render.filepath)[0])
    assert np.abs(got[36, 64] - want).max() < .01, "the Vector pass now has the lens shift in it: %s" % got[36, 64]


def follow(root):
    """--follow waits for a frame that comes later."""
    src = film(os.path.join(root, "follow"), range(FRAMES))
    os.remove(os.path.join(src, "0012.json"))
    waits = []

    def nap(_seconds):
        waits.append(1)
        assert len(waits) < 100, "waiting for ever"
        sign(src, 12)

    out = os.path.join(root, "followed")
    with replaced(deflicker, "time", SimpleNamespace(sleep=nap, time=deflicker.time.time)):
        assert run(src, out, "--follow", FRAMES - 1)[0] == 0
    assert waits and len(os.listdir(out)) == FRAMES


def damaged_frame(root):
    """Reported, the frames that need it left out, the input untouched; with --redo its .json goes."""
    src = film(os.path.join(root, "damaged"), range(FRAMES))
    with open(os.path.join(src, "0013.exr"), "r+b") as f:
        f.truncate(600)
    before = snapshot(src)
    for i, extra in enumerate(([], ["--follow", FRAMES - 1])):           # following: not waited for, the run ends
        out = os.path.join(root, "broken%d" % i)
        code, said = run(src, out, *extra)
        assert code == 1 and "damaged frame 13" in said
        assert sorted(os.listdir(out)) == exrs(range(9))
        assert snapshot(src) == before, "the input folder was touched"
    with replaced(deflicker, "AGAIN", 0):
        assert run(src, os.path.join(root, "redone"), "--redo")[0] == 1
    assert not os.path.exists(os.path.join(src, "0013.json"))
    assert sorted(f for f in before if f != "0013.json") == sorted(os.listdir(src))


def textured_wall(place, lens, depth=3.0):
    """A wall facing the cameras, `depth` away, as the camera (place, lens) sees it."""
    y, x = np.mgrid[0:H, 0:W]
    u = ((x + .5) / W * 2 - 1 + lens[0, 2]) * depth / lens[0, 0] + place[0, 3]
    v = (1 - (y + .5) / H * 2 + lens[1, 2]) * depth / lens[1, 1] + place[1, 3]
    return (.3 + .08 * np.sin(19 * u + 9 * v) + .06 * np.sin(-11 * u + 27 * v)
            + .05 * np.sin(31 * u - 15 * v)).astype(np.float32)


def moving_camera(root):
    """A textured wall, a camera that slides sideways while its lens shift changes: with the right cameras the grain
    goes, with wrong ones it does not."""
    shot = 8

    def camera(n):
        place, lens = np.eye(4), np.array(LENS)
        place[0, 3] = .05 * n                          # about 3 pixels a frame
        lens[0, 2], lens[1, 2] = .03 * n, -.02 * n     # lens shift, about 2 more
        return place, lens

    def wall(n):
        return textured_wall(*camera(n))

    src = os.path.join(root, "slide")
    for n in range(2 * shot + 1):
        make(src, n, picture=wall(n) + rng.normal(0, .012, (H, W)).astype(np.float32), camera=False)

    def error(tag, cameras):
        for n in range(2 * shot + 1):
            place, lens = cameras(n)
            with open(os.path.join(src, "%04d.json" % n), "w") as f:
                json.dump({"place": place.tolist(), "lens": lens.tolist()}, f)
        out = os.path.join(root, "slide_" + tag)
        assert run(src, out, "--first", shot, "--last", shot)[0] == 0
        return float(np.abs(result(out, shot)[..., 0] - wall(shot))[24:-24, 40:-40].mean())

    noise = float(np.abs(result(src, shot)[..., 0] - wall(shot))[24:-24, 40:-40].mean())
    right = error("right", camera)
    wrong = {"standing": error("standing", lambda n: camera(shot)),
             "no shift": error("noshift", lambda n: (camera(n)[0], np.array(LENS))),
             "backwards": error("backwards", lambda n: camera(2 * shot - n))}
    print("error against the clean wall: noisy %.5f, right cameras %.5f, wrong %s" %
          (noise, right, ", ".join("%s %.5f" % kv for kv in wrong.items())))
    assert right < .55 * noise, "the moving camera was not followed"
    assert min(wrong.values()) > 2 * noise, "wrong cameras went unnoticed: this test proves nothing"


def scene_cameras(root):
    """The camera of the .blend against Blender's own projection: shift, markers, scale, pixel aspect."""
    scene = bpy.context.scene
    r = scene.render
    r.resolution_x, r.resolution_y, r.resolution_percentage, r.pixel_aspect_x = 640, 360, 50, 1.5
    first = scene.camera
    first.location, first.rotation_euler, first.scale = (1, -6, 2), (1.35, 0, .2), (2, 2, 2)
    first.data.shift_x, first.data.shift_y = .15, -.08
    first.keyframe_insert("location", frame=1)
    first.location.x = 3
    first.keyframe_insert("location", frame=20)
    second = bpy.data.objects.new("second", bpy.data.cameras.new("second"))
    second.data.lens, second.data.sensor_fit = 24, "VERTICAL"
    second.location, second.rotation_euler = (-2, -5, 1), (1.45, 0, -.3)
    scene.collection.objects.link(second)
    for camera, frame in ((first, 1), (second, 10)):
        scene.timeline_markers.new(camera.name, frame=frame).camera = camera
    for n in (1, 5, 10, 15, 3):
        cam = deflicker.scene_camera(scene, n, 320, 180)
        assert scene.camera == (first if n < 10 else second) and cam["name"] == scene.camera.name
        for point in ((0, 0, 0), (1.5, 2, -1), (-2, 1, 1.5)):
            clip = cam["lens"] @ np.linalg.inv(cam["place"]) @ np.array((*point, 1.0))
            got = clip[:2] / clip[3] * .5 + .5
            want = world_to_camera_view(scene, scene.camera, Vector(point))
            assert np.abs(got - want[:2]).max() < 1e-4, "frame %d: %s, Blender has %s" % (n, got, want[:2])
    second.data.type = "ORTHO"
    try:
        deflicker.scene_camera(scene, 12, 320, 180)
        raise AssertionError("an orthographic camera was taken")
    except deflicker.Problem as e:
        assert "only perspective" in str(e)
    second.data.type = "PERSP"
    scene.timeline_markers.clear()
    scene.camera = None
    try:
        deflicker.scene_camera(scene, 2, 320, 180)
        raise AssertionError("no camera was accepted")
    except deflicker.Problem as e:
        assert "no active camera" in str(e)
    scene.camera = first


def open_blend(root):
    """With a .blend open the cameras come from it, no .json needed; --redo is refused. Changes the open file."""
    blend = os.path.join(root, "scene.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    before = os.stat(blend).st_mtime_ns
    src, out = film(os.path.join(root, "nojson"), range(1, 6), camera=False), os.path.join(root, "nojson_out")
    refused("--redo", src, out, "--redo")
    code, said = run(src, out)
    assert code == 0 and "of the .blend" in said and sorted(os.listdir(out)) == exrs(range(1, 6))
    assert os.stat(blend).st_mtime_ns == before, "the .blend was saved"


def same_folder_other_way(root):
    """The frames' folder reached by a path that resolving does not lead back (a share, a mapped drive)."""
    src = film(os.path.join(root, "same"), range(3))
    before = snapshot(src)
    link = os.path.join(root, "link")
    if sys.platform == "win32":
        import _winapi
        _winapi.CreateJunction(src, link)
    else:
        os.symlink(src, link)
    with replaced(deflicker.os.path, "realpath", os.path.abspath):
        refused("output folder", src, link, "--overwrite")
        refused("output folder", src, os.path.join(link, "sub", "deeper"))
    os.rmdir(link) if sys.platform == "win32" else os.remove(link)
    share = "\\\\localhost\\%s$%s" % (src[0], src[2:])
    if sys.platform == "win32" and os.path.isdir(share):
        refused("output folder", src, share, "--overwrite")
    else:
        print("note: no administrative share here, that case is not run")
    # a result that is one of the frames under another name
    out = os.path.join(root, "linked")
    os.makedirs(out)
    os.link(os.path.join(src, "0001.exr"), os.path.join(out, "0001.exr"))
    refused("one of the frames", src, out, "--overwrite")
    assert snapshot(src) == before, "the input folder was touched"


def bright_light(root):
    """Very bright light keeps its value; a one-frame firefly still goes."""
    values = [.18, 50, 100, 1000, 20000]
    step = W // len(values)
    src, out = os.path.join(root, "bright"), os.path.join(root, "bright_out")
    for n in range(5):
        a = np.zeros((H, W), np.float32)
        for i, v in enumerate(values):
            a[:, i * step:(i + 1) * step] = v
        if n == 2:
            a[20:22, 4:6] = 5000
        make(src, n, picture=a)
    assert run(src, out)[0] == 0
    got = result(out, 2)[..., 0]
    for i, v in enumerate(values):
        have = float(got[48, i * step + step // 2])
        near = .025 if v < 100 else .005        # up to 100 the half float steps of the filter still show
        assert abs(have / v - 1) < near, "light of %g came out as %g" % (v, have)
    assert got[20:22, 4:6].max() < .25, "the firefly is still there"

    src, out = os.path.join(root, "beside"), os.path.join(root, "beside_out")
    fireflies = {"17 pixels from the light": (slice(20, 22), slice(4, 6), 5),
                 "5 pixels from the light": (slice(36, 38), slice(27, 29), 5),
                 "3 pixels from a still bright trim": (slice(20, 22), slice(48, 50), .5)}
    for n in range(5):                                           # on black, with a light switching on
        a = np.zeros((H, W), np.float32)
        a[:, 51:53] = .8                                         # the trim, in every frame
        if n >= 2:
            a[12:32, 22:34] = .5
        if n == 2:
            for rows, columns, value in fireflies.values():
                a[rows, columns] = value
        make(src, n, picture=a)
    assert run(src, out, "--first", 2, "--last", 2)[0] == 0
    for where, (rows, columns, _) in fireflies.items():
        have = result(out, 2)[rows, columns].max()
        assert have < .05, "a light switching on keeps the firefly %s: %g" % (where, have)

    # but the corner of a lit square moving down is no dot, though it is in one frame only where something covers it in
    # the next one: the light changes all around it
    src, out = os.path.join(root, "corner"), os.path.join(root, "corner_out")
    for n, value in enumerate((0, .5, .6, .7, .7)):
        a = np.full((H, W), .004, np.float32)
        if value:
            a[27 + 3 * n:57 + 3 * n, 50:110] = value
        if n == 3:
            a[60:80, 34:54] = .05                                # the dark thing that covers it
        make(src, n, picture=a)
    assert run(src, out, "--first", 2, "--last", 2)[0] == 0
    off = np.abs(result(out, 2)[60:63, 50:54, 0] - .6).max()
    assert off < .2, "the corner of a moving light was taken for a dot: %g off" % off


def unsupported_frames(root):
    """Stereo, cropped, negative numbers, an old Blender: said, not quietly half done."""
    out = os.path.join(root, "never")
    for name, words, parts in (
            ("views", "stereo", [("V", {"view": "left"}), ("V", {"view": "right"})]),
            ("view", "stereo", [("V", {"view": "left"})]),
            ("twice", "stereo", [("V", {}), ("V", {})]),
            ("shifted", "cropped", [("V", {"x": 8, "full_width": W + 8})]),
            ("partial", "cropped", [("V", {"full_height": H + 8})])):
        src = os.path.join(root, name)
        os.makedirs(src)
        save_parts(os.path.join(src, "0001.exr"), *parts)
        sign(src, 1)
        refused(words, src, out)
    refused("negative frame numbers", film(os.path.join(root, "negative"), [5], name="-%04d"), out)
    with replaced(deflicker, "gpu", SimpleNamespace()):
        refused("needs Blender 5.2", os.path.join(root, "src"), out)
    scene = bpy.context.scene
    scene.render.use_multiview = True
    try:
        deflicker.check_scene(scene, W, H)
        raise AssertionError("a stereo .blend was accepted")
    except deflicker.Problem as e:
        assert "stereo" in str(e)
    finally:
        scene.render.use_multiview = False


def other_layers(root):
    """A compositor result and further view layers are named, once."""
    src, out = os.path.join(root, "layers"), os.path.join(root, "layers_out")
    os.makedirs(src)
    for n in range(3):
        save_parts(os.path.join(src, "%04d.exr" % n), ("Composite", {"depth": False}), ("V", {}), ("W", {}))
        sign(src, n)
    code, said = run(src, out)
    assert code == 0 and said.count("ignored:") == 1, said
    assert "using view layer V; ignored: Composite, W" in said, said


def camera_files(root):
    """Only `place` and `lens` are read; --redo never deletes a .json for being wrong, nor after one failed read."""
    src = film(os.path.join(root, "cameras"), range(3))
    path = os.path.join(src, "0001.json")
    with open(path, "w") as f:
        json.dump({"place": np.eye(4).tolist(), "lens": LENS, "name": "Camera"}, f)
    assert run(src, os.path.join(root, "extra"))[0] == 0
    for i, (content, words) in enumerate((('{"seed": 1}', "has no 'place'"), ('{"place": 1, "lens": 2}', "4x4"),
                                          ('{"place": ', "Expecting value"))):
        with open(path, "w") as f:
            f.write(content)
        code, said = run(src, os.path.join(root, "wrong%d" % i), "--redo")
        assert code == 1 and "damaged frame 1" in said and words in said, said
        assert os.path.exists(path), "--redo deleted a camera file that was only wrong"
    sign(src, 1)
    real, fail = deflicker.read_layers, [1]

    def flaky(p):
        if p.endswith("0001.exr") and fail:
            fail.pop()
            raise OSError("the network name is no longer available")
        return real(p)

    clock = Clock()
    with replaced(deflicker, "read_layers", flaky), replaced(deflicker, "time", clock):
        assert run(src, os.path.join(root, "flaky"), "--redo")[0] == 0
    assert clock.now - clock.start == deflicker.AGAIN and os.path.exists(path)


def impossible_settings(root):
    src, out = os.path.join(root, "src"), os.path.join(root, "settings")
    for bad in (["--soft", 0], ["--soft=-1"], ["--soft", "nan"], ["--span", 0], ["--span", "inf"], ["--ridge=-1"],
                *[["--%s0" % n, 0, "--%s1" % n, 0] for n in ("fine", "move", "like", "limit")]):
        with contextlib.redirect_stderr(io.StringIO()):
            assert run(src, out, *bad)[0] == 2, "accepted: %s" % bad
    assert not os.path.exists(out)
    # one of each pair at 0 is fine, also on black, where the other part is all there is
    black = os.path.join(root, "black")
    for n in range(5):
        make(black, n, picture=np.zeros((H, W), np.float32))
    out = os.path.join(root, "black_out")
    assert run(black, out, "--fine0", 0, "--move0", 0, "--like0", 0, "--limit0", 0)[0] == 0
    assert (result(out, 2) == 0).all(), "black did not stay black"


def writing_fails(root):
    """Nothing half written stays behind, and two runs have temporary files of their own."""
    target = os.path.join(root, "write", "0001.exr")
    os.makedirs(target)                     # a folder in the way: nothing can replace it
    temporary = []

    def replace(a, b, real=os.replace):
        temporary.append(a)
        real(a, b)

    with replaced(deflicker.os, "replace", replace):
        try:
            deflicker.write(target, np.zeros((8, 8, 3), np.float32), [])
            raise AssertionError("written over a folder")
        except deflicker.Problem as e:
            assert "cannot replace" in str(e) and "open in another program" in str(e), e
    assert os.listdir(os.path.dirname(target)) == ["0001.exr"], "a temporary file stayed behind"
    assert str(os.getpid()) in os.path.basename(temporary[0])


def names_and_depth(root):
    """A folder with # in its name, a number far from the others, pixels without depth."""
    src = film(os.path.join(root, "shot#3"), range(3))
    assert run(src, os.path.join(root, "hash_out"))[0] == 0
    assert sorted(os.listdir(os.path.join(root, "hash_out"))) == exrs(range(3))
    far = film(os.path.join(root, "far"), [1, 2, 10 ** 12])      # listing every missing number would not end
    code, said = run(far, os.path.join(root, "far_out"), "--first", 1, "--last", 1)
    assert code == 0 and "frames 3-999999999999 are not there" in said, said
    z = np.full((H, W), 3.0, np.float32)
    z[:, 40], z[:, 41] = 0, -1
    path = os.path.join(root, "depth.exr")
    save(path, np.full((H, W), .3, np.float32), depth=z)
    got = deflicker.load(path, False, False)[0][0, 39:43, 3]
    assert got.tolist() == [3, deflicker.FAR_DEPTH, deflicker.FAR_DEPTH, 3], got


def follow_blend(root):
    """--follow with a .blend (open_blend has one open): placeholders and files still being written are waited for."""
    def follow_it(src, tag, clock):
        out = os.path.join(root, tag)
        with replaced(deflicker, "time", clock):
            code, said = run(src, out, "--follow", 7)
        assert code == 0 and sorted(os.listdir(out)) == exrs(range(1, 8)), said

    src = film(os.path.join(root, "holder"), range(1, 5), camera=False)
    open(os.path.join(src, "0005.exr"), "w").close()                  # empty for 90 s, then rendered
    follow_it(src, "holder_out", Clock({90: lambda: film(src, range(5, 8), camera=False)}))

    def whole_and_half(tag):
        src = film(os.path.join(root, tag), range(1, 8), camera=False)
        path = os.path.join(src, "0005.exr")
        with open(path, "rb") as f:
            good = f.read()

        def put(size):
            with open(path, "wb") as f:
                f.write(good[:size])

        put(600)
        return src, put

    src, put = whole_and_half("race")                                 # finished right after the failed read
    real, first = deflicker.read_layers, [1]

    def read(p):
        try:
            return real(p)
        finally:
            if p.endswith("0005.exr") and first:
                first.clear()
                put(None)

    with replaced(deflicker, "read_layers", read):
        follow_it(src, "race_out", Clock())
    src, put = whole_and_half("slow")                                 # grows now and then, for more than 60 s
    follow_it(src, "slow_out", Clock({50: lambda: put(800), 100: lambda: put(None)}))


def blocked_driver(root):
    """A camera driven by Python that Blender may not run stands still: said once. Opens another .blend."""
    blend = os.path.join(root, "driver.blend")
    driver = bpy.context.scene.camera.driver_add("location", 0).driver
    driver.type, driver.expression = "SCRIPTED", "[frame * 2.0 for _ in range(1)][0]"
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    bpy.ops.wm.open_mainfile(filepath=blend, use_scripts=False)
    src = film(os.path.join(root, "driven"), range(1, 4), camera=False)
    code, said = run(src, os.path.join(root, "driven_out"))
    assert code == 0 and said.count("run again with -y") == 1, said


def main():
    root = tempfile.mkdtemp(prefix="deflicker_test_")
    try:
        for check in (picture_quality, existing_results, refusals, same_folder_other_way, numbering, alpha_and_black,
                      bright_light, sudden_light, dark_before_light, tiny_pictures, pan_into_light, moving_object,
                      moving_camera, moving_with_vectors, specks, lost_trail,
                      other_things,
                      trail_end, inexact_vectors, still_edge, lens_shift, pauses, motion_blur, camera_cut, two_cameras,
                      vector_reports, passes_folder, passes_elsewhere, passes_needed, own_light, follow, follow_passes,
                      damaged_frame, camera_files, impossible_settings, unsupported_frames, other_layers, writing_fails,
                      names_and_depth, scene_cameras,
                      open_blend, follow_blend, blocked_driver, vector_convention):   # the last four change the scene
            check(root)
            print("PASS %s" % check.__name__, flush=True)
        print("all tests passed")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
