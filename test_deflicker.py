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


def save(path, a, depth=True, alpha=None):
    """A grey MultiLayer-style EXR; depth: True for 3 everywhere, or an array."""
    channels = {"V.Combined.R": a, "V.Combined.G": a, "V.Combined.B": a}
    if alpha is not None:
        channels["V.Combined.A"] = alpha
    if depth is not False:
        channels["V.Depth.Z"] = np.full_like(a, 3.0) if depth is True else depth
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


def sign(folder, n, name="%04d", lens=LENS):
    with open(os.path.join(folder, name % n + ".json"), "w") as f:
        json.dump({"place": np.eye(4).tolist(), "lens": lens}, f)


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


def moving_camera(root):
    """A textured wall, a camera that slides sideways while its lens shift changes: with the right cameras the grain
    goes, with wrong ones it does not."""
    depth, shot = 3.0, 8
    y, x = np.mgrid[0:H, 0:W]
    ndc_x, ndc_y = (x + .5) / W * 2 - 1, (y + .5) / H * 2 - 1

    def camera(n):
        place, lens = np.eye(4), np.array(LENS)
        place[0, 3] = .05 * n                          # about 3 pixels a frame
        lens[0, 2], lens[1, 2] = .03 * n, -.02 * n     # lens shift, about 2 more
        return place, lens

    def wall(n):
        place, lens = camera(n)
        u = (ndc_x + lens[0, 2]) * depth / lens[0, 0] + place[0, 3]
        v = (-ndc_y + lens[1, 2]) * depth / lens[1, 1]
        return (.3 + .08 * np.sin(19 * u + 9 * v) + .06 * np.sin(-11 * u + 27 * v)
                + .05 * np.sin(31 * u - 15 * v)).astype(np.float32)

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
        assert scene.camera == (first if n < 10 else second)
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
                      bright_light, moving_object, moving_camera, follow, damaged_frame, camera_files,
                      impossible_settings, unsupported_frames, other_layers, writing_fails, names_and_depth,
                      scene_cameras, open_blend, follow_blend, blocked_driver):   # the last three open .blend files
            check(root)
            print("PASS %s" % check.__name__, flush=True)
        print("all tests passed")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
