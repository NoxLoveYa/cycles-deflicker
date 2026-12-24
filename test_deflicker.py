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


def save(path, a, depth=True, alpha=None, move=None, emission=None):
    """A grey MultiLayer-style EXR. depth: True (3 everywhere) or an array. move: (pixels right, pixels down) a frame of
    every pixel, two arrays, written as Blender's Vector pass."""
    channels = {"V.Combined.R": a, "V.Combined.G": a, "V.Combined.B": a}
    if alpha is not None:
        channels["V.Combined.A"] = alpha
    if depth is not False:
        channels["V.Depth.Z"] = np.full_like(a, 3.0) if depth is True else depth
    if move is not None:
        right, down = move                     # X, Y: before minus here, Z, W: here minus next; both with y up
        channels.update({"V.Vector.X": -right, "V.Vector.Y": down, "V.Vector.Z": -right, "V.Vector.W": down})
    if emission is not None:
        channels.update({"V.Emission." + c: emission for c in "RGB"})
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


def filtered(root, name, frames, n=4):
    """Frames (keywords of save, picture included) through the filter; frame n of the result."""
    src, out = os.path.join(root, name), os.path.join(root, name + "_out")
    for i, frame in enumerate(frames):
        make(src, i, **frame)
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
    assert run(src, os.path.join(root, "redone"), "--redo")[0] == 1
    assert not os.path.exists(os.path.join(src, "0013.json"))
    assert sorted(f for f in before if f != "0013.json") == sorted(os.listdir(src))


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


def main():
    root = tempfile.mkdtemp(prefix="deflicker_test_")
    try:
        for check in (picture_quality, existing_results, refusals, numbering, alpha_and_black, moving_object,
                      moving_with_vectors, specks, lost_trail, camera_cut, passes_folder, own_light, follow,
                      damaged_frame, scene_cameras, open_blend, vector_convention):
            check(root)
            print("PASS %s" % check.__name__, flush=True)
        print("all tests passed")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
