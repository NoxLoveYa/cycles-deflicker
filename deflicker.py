"""cycles-deflicker: takes the flicker out of a Blender Cycles animation, on the graphics card.

    blender -b film.blend --python deflicker.py -- <folder or pattern of frames> <output folder>

The frames are MultiLayer EXR files with the Combined and Depth passes, their names ending in the frame number. The
cameras are read from the open .blend. Without a .blend, every NNNN.exr needs a NNNN.json beside it with its camera:
{"place": 4x4 camera to world (no scale), "lens": 4x4 projection matrix}, both as lists of rows.
Add --help after the -- for the options.

Every frame is looked at together with the frames around it, each reprojected by depth and camera, in squeezed light
x/(1+max). Its soft part (a small blur) follows a robust curve over time, so changing light neither lags nor flattens;
what is left (edges, texture, grain) is a robust mean, so a scratch or dot in one frame does not count.
"""
import argparse
import fnmatch
import json
import os
import re
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import bpy
import gpu
import numpy as np
import OpenImageIO as oiio
from mathutils import Matrix

__version__ = "0.1.0"

SETTINGS = {
    "fine0": .04,     # how far (squeezed light) a pixel may lie from the middle of the frames, its soft part taken off
    "fine1": .40,     # ... and per unit of brightness
    "move0": .02,    # how much the pattern around a point may differ before the frame shows something else there
    "move1": .13,     # ... per unit of brightness
    "ridge": 1.0,     # holds the bend of the curve over time down (large: nearly a straight line)
    "relit": 1.0,     # 0..1: how far detail follows a change of light
    "soft": 2.5,      # radius (sigma, pixels) of the blur that splits soft part and detail
    "like0": .025,     # how far the soft part of another frame may be from this one before it counts less
    "like1": .22,     # ... per unit of brightness
    "limit0": .015,   # the most the curve corrects the soft part of a frame (about the size of its grain)
    "limit1": .10,    # ... per unit of brightness
    "span": 2.8,      # how many frames away a frame still counts for much (large: all count alike)
}
REACH = 4             # frames to each side
BAND = 360            # rows of one dispatch of the heavy pass: short, so that other programs on the card stay smooth
GRAIN = 1.0           # blur (sigma, pixels) that takes grain off a difference before patterns are compared
NEAR = 3                # radius (pixels) over which the nearest depth is used to reproject
FAR_DEPTH = 1e6       # depth is cut off here (the sky has a depth of 1e10)
READERS, WRITERS = 3, 2       # threads for reading ahead and writing
PATIENCE = 60         # with --follow: seconds an unreadable file must stay unchanged before it is given up

WARP = """
void main() {
  ivec2 size = textureSize(cur, 0), p = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(p, size))) return;
  float d = texelFetch(cur, p, 0).a;
  // the nearest depth around: at blurred edges the depth of single pixels jumps between front and back, and would
  // fetch every one of them from somewhere else
  for (int j = -grow; j <= grow; j++)
    for (int i = -grow; i <= grow; i++)
      d = min(d, texelFetch(cur, clamp(p + ivec2(i, j), ivec2(0), size - 1), 0).a);
  vec2 wh = vec2(size), ndc = (vec2(p) + 0.5) / wh * 2.0 - 1.0;
  vec4 q = M * vec4((ndc.x + lens.z) * d / lens.x, (-ndc.y + lens.w) * d / lens.y, -d, 1.0);
  vec2 at = vec2(q.x / q.w + 1.0, 1.0 - q.y / q.w) * 0.5 * wh - 0.5;
  float inside = float(q.w > 0.0 && all(greaterThanEqual(at, vec2(-0.01))) && all(lessThanEqual(at, wh - 0.99)));
  at = clamp(at, vec2(-2), wh + 1.0);
  ivec2 p0 = ivec2(floor(at));
  vec2 t = at - vec2(p0);
  vec2 w[4];
  w[0] = (((2.0 - t) * t - 1.0) * t) / 2.0;
  w[1] = ((3.0 * t - 5.0) * t * t + 2.0) / 2.0;
  w[2] = (((4.0 - 3.0 * t) * t + 1.0) * t) / 2.0;
  w[3] = ((t - 1.0) * t * t) / 2.0;
  vec3 sum = vec3(0);                        // Catmull-Rom, which keeps the picture sharp
  for (int j = 0; j < 4; j++)
    for (int i = 0; i < 4; i++)
      sum += texelFetch(src, clamp(p0 + ivec2(i - 1, j - 1), ivec2(0), size - 1), 0).rgb * (w[i].x * w[j].y);
  imageStore(dst, ivec3(p, layer), vec4(sum, inside));
}
"""

# A Gaussian in one direction. kind 0: of the colour of a layer. kind 1: of how much the band of a difference (`one`,
# a little blurred, minus the difference of the soft parts) is off: a pattern that moved, not grain and not a change of
# light. kind 2: of what the turn before left in `one`. kind 4: of the difference of a layer from the middle frame, with
# its sign.
BLUR = """
vec3 differs(ivec2 q) {
  return texelFetch(colour, ivec3(q, layer), 0).rgb - texelFetch(colour, ivec3(q, middle), 0).rgb;
}
float top(vec3 v) { v = abs(v); return max(v.r, max(v.g, v.b)); }
void main() {
  ivec2 size = imageSize(dst).xy, p = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(p, size))) return;
  int r = int(ceil(3.0 * sigma));
  vec4 sum = vec4(0);
  float all_w = 0.0;
  for (int i = -r; i <= r; i++) {
    ivec2 q = abs(p + axis * i);                       // mirrored borders
    q = min(q, 2 * (size - 1) - q);
    float g = exp(-0.5 * float(i * i) / (sigma * sigma));
    vec4 v;
    if (kind == 0) v = texelFetch(colour, ivec3(q, layer), 0);
    else if (kind == 1) v = vec4(top(texelFetch(one, q, 0).rgb
                                     - texelFetch(low, ivec3(q, layer), 0).rgb + texelFetch(low, ivec3(q, middle), 0).rgb));
    else if (kind == 2) v = texelFetch(one, q, 0);
    else v = vec4(differs(q), 0);
    sum += v * g;
    all_w += g;
  }
  STORE(sum / all_w);
}
"""

COMBINE = """
#define N (2 * REACH + 1)
#define BIG 1000.0
vec3 median(inout vec3 a[N], int n) {          // per channel; unused places hold BIG
  for (int i = 0; i < N - 1; i++)
    for (int j = 0; j < N - 1 - i; j++) {
      vec3 lo = min(a[j], a[j + 1]);
      a[j + 1] = max(a[j], a[j + 1]);
      a[j] = lo;
    }
  return 0.5 * (a[(n - 1) / 2] + a[n / 2]);
}
float top(vec3 v) { return max(v.r, max(v.g, v.b)); }
float bi(float r) { float u = max(0.0, 1.0 - r * r); return u * u; }      // biweight

void main() {
  ivec2 size = imageSize(dst), p = ivec2(gl_GlobalInvocationID.xy) + ivec2(0, row);
  if (any(greaterThanEqual(p, size))) return;
  vec3 c[N], m[N], s[N];       // detail, soft part and scratch space of every frame
  float g[N], seen[N];         // how far a frame shows the same thing here; whether it sees the point at all
  for (int k = 0; k < N; k++) {
    g[k] = 0.0;
    seen[k] = 0.0;
    c[k] = vec3(0);
    m[k] = vec3(0);
    if ((present & (1 << k)) == 0) continue;
    vec4 w = texelFetch(colour, ivec3(p, k), 0);
    c[k] = w.rgb;
    m[k] = texelFetch(low, ivec3(p, k), 0).rgb;
    g[k] = w.a;
    seen[k] = w.a;
  }
  float b = top(m[REACH]);
  float fine_s = pa.x + pa.y * b, move_s = pb.x + pb.y * b;
  for (int k = 0; k < N; k++) {
    if (k == REACH || g[k] == 0.0) continue;
    float v = texelFetch(moving, ivec3(p, k), 0).r / move_s;
    g[k] *= exp(-v * v * v * v);
  }
  g[REACH] = 1.0;
  // the frames before and after show the same, but neither shows what this one does: this one is wrong, not the scene
  float wrong = 0.0;
  if ((present & (5 << (REACH - 1))) == (5 << (REACH - 1))) {
    float v = texelFetch(moving, ivec3(p, REACH), 0).r / move_s;
    wrong = exp(-v * v * v * v) * (1.0 - max(g[REACH - 1], g[REACH + 1])) * seen[REACH - 1] * seen[REACH + 1];
    if (wrong > 0.0) {
      for (int k = 0; k < N; k++) g[k] = mix(g[k], seen[k], wrong);
      g[REACH] = 1.0 - wrong;
    }
  }

  // frames lit unlike this one count less: where light changes fast, the window closes by itself
  float like_s = pc.x + pc.y * b, lim_s = pc.z + pc.w * b;
  for (int k = 0; k < N; k++) {
    if (k == REACH || g[k] == 0.0) continue;
    float v = top(abs(m[k] - m[REACH])) / like_s;
    g[k] *= mix(exp(-v * v), 1.0, wrong);
  }

  // the soft part: a curve over time through all frames, each by its weight (no hard choices: they would show as
  // patches). The curve may correct by about as much as grain does; further off, the light really changed
  float S0 = 0.0, S1 = 0.0, S2 = 0.0, S3 = 0.0, S4 = 0.0;
  vec3 T0 = vec3(0), T1 = vec3(0), T2 = vec3(0);
  for (int k = 0; k < N; k++) {
    float t = float(k - REACH), w = g[k] * exp(-t * t / (span * span));
    S0 += w; S1 += w * t; S2 += w * t * t; S3 += w * t * t * t; S4 += w * t * t * t * t;
    T0 += w * m[k]; T1 += w * t * m[k]; T2 += w * t * t * m[k];
  }
  float d1 = S2 + 0.05, d2 = S4 + pb.z * 4.0;               // the slope held a little, the bend by `ridge`
  float C00 = d1 * d2 - S3 * S3, C01 = S2 * S3 - S1 * d2, C02 = S1 * S3 - d1 * S2;
  vec3 a = (C00 * T0 + C01 * T1 + C02 * T2) / max(S0 * C00 + S1 * C01 + S2 * C02, 1e-12);
  if (S0 < 1e-4) a = m[REACH];
  vec3 move = a - m[REACH];
  float v = top(abs(move)) / lim_s;
  a = m[REACH] + move * mix(1.0 / (1.0 + v * v), 1.0, wrong);

  // the detail: the mean of those near the middle one of the frames that show the same thing
  int nv = 0;
  for (int k = 0; k < N; k++) s[k] = vec3(BIG);
  for (int k = 0; k < N; k++) {
    if (g[k] == 0.0) continue;
    vec3 gain = clamp((a + 0.02) / (m[k] + 0.02), 0.6, 1.6);
    c[k] = (c[k] - m[k]) * mix(vec3(1), gain, pb.w);
    if (g[k] > 0.5) s[nv++] = c[k];
  }
  vec3 fine = median(s, nv);
  float count = 0.0;
  for (int it = 0; it < 2; it++) {
    vec3 sum = vec3(0);
    float all_w = 0.0;
    for (int k = 0; k < N; k++) {
      if (g[k] == 0.0) continue;
      float t = float(k - REACH);
      float w = g[k] * bi(top(abs(c[k] - fine)) / fine_s) * exp(-t * t / (4.0 * span * span));
      sum += w * c[k];
      all_w += w;
    }
    count = all_w;
    if (all_w > 1e-3) fine = sum / all_w;
  }
  vec3 result = a + fine;

  // nothing agrees (something moves on its own): the frame itself, but without a dot that stands alone
  float others = 0.0;
  for (int k = 0; k < N; k++)
    if (k != REACH) others += g[k];
  float alone = max(clamp(2.0 - count, 0.0, 1.0), clamp(1.5 - others, 0.0, 1.0));
  if (alone > 0.0) {
    vec3 lo = vec3(BIG), hi = vec3(-BIG), own = texelFetch(colour, ivec3(p, REACH), 0).rgb;
    for (int j = -1; j <= 1; j++)
      for (int i = -1; i <= 1; i++) {
        if (i == 0 && j == 0) continue;
        vec3 v = texelFetch(colour, ivec3(clamp(p + ivec2(i, j), ivec2(0), size - 1), REACH), 0).rgb;
        lo = min(lo, v);
        hi = max(hi, v);
      }
    result = mix(result, clamp(own, lo, hi), alone);
  }
  result = max(result, vec3(0));
  result /= 1.0 - min(top(result), 0.9999);
  imageStore(dst, p, vec4(result, count));
}
"""


class Problem(Exception):
    """Something the user can put right: shown without a traceback."""


def shader(source, samplers=(), images=(), constants=()):
    info = gpu.types.GPUShaderCreateInfo()
    for i, (kind, name) in enumerate(samplers):
        info.sampler(i, kind, name)
    for i, (fmt, kind, name) in enumerate(images):
        info.image(i, fmt, kind, name, qualifiers={"WRITE"})
    for kind, name in constants:
        info.push_constant(kind, name)
    info.local_group_size(8, 8)
    info.compute_source(source)
    return gpu.shader.create_from_info(info)


def texture(size, fmt, layers=0, data=None):
    more = {"layers": layers} if layers else {}
    if data is not None:
        more["data"] = data
    return gpu.types.GPUTexture(size, format=fmt, **more)


def out_of_memory(w, h, error):
    # 196 bytes a pixel of working textures and 16 for each frame held
    need = w * h * (196 + 16 * (2 * REACH + 1)) / 1e9
    return Problem("not enough graphics card memory: %dx%d frames need about %.1f GB free (%s)" % (w, h, need, error))


class Card:
    """The textures and programs for one picture size. Layer REACH of the arrays is the frame being filtered."""

    def __init__(self, w, h):
        self.size = (w, h)
        limit = gpu.capabilities.max_texture_size_get()
        if max(w, h) > limit:
            raise Problem("%dx%d frames are larger than the %d pixels this graphics card takes" % (w, h, limit))
        try:
            self.build_shaders()
        except Exception as e:
            raise Problem("the compute shaders do not build with this graphics card and Blender: %s" % e) from e
        n = 2 * REACH + 1
        tex = lambda fmt, layers=0, size=(w, h): texture(size, fmt, layers)
        try:
            self.colour, self.low, self.moving = tex("RGBA16F", n), tex("RGBA16F", n), tex("R16F", n)
            self.tmp = {"RGBA16F": tex("RGBA16F"), "R16F": tex("R16F")}
            self.band = tex("RGBA16F")
            self.out = tex("RGBA32F")
            self.no_array, self.no_image = tex("RGBA16F", n, (1, 1)), tex("RGBA16F", size=(1, 1))  # for unused inputs
            self.tick = tex("RGBA32F", size=(8, 8))
        except Exception as e:
            raise out_of_memory(w, h, e) from e

    def build_shaders(self):
        arr, two = "FLOAT_2D_ARRAY", "FLOAT_2D"
        define = "#define REACH %d\n" % REACH
        self.warp = shader(WARP, [(two, "cur"), (two, "src")], [("RGBA16F", arr, "dst")],
                           [("MAT4", "M"), ("VEC4", "lens"), ("INT", "layer"), ("INT", "grow")])
        inputs = [(arr, "colour"), (arr, "low"), (two, "one")]
        turns = [("IVEC2", "axis"), ("FLOAT", "sigma"), ("INT", "layer"), ("INT", "kind"), ("INT", "middle")]
        formats = ("RGBA16F", "R16F")
        self.across = {f: shader("#define STORE(v) imageStore(dst, p, v)\n" + BLUR, inputs, [(f, two, "dst")], turns)
                       for f in formats}
        self.down = {f: shader("#define STORE(v) imageStore(dst, ivec3(p, layer), v)\n" + BLUR, inputs,
                               [(f, arr, "dst")], turns) for f in formats}
        self.combine = shader(define + COMBINE, [(arr, "colour"), (arr, "low"), (arr, "moving")], [("RGBA32F", two, "dst")],
                              [("VEC2", "pa"), ("VEC4", "pb"), ("VEC4", "pc"), ("FLOAT", "span"), ("INT", "present"), ("INT", "row")])
        self.tickle = shader("void main() { imageStore(dst, ivec2(gl_GlobalInvocationID.xy), vec4(0)); }", [],
                             [("RGBA32F", two, "dst")])

    def upload(self, pixels):
        buf = gpu.types.Buffer("FLOAT", pixels.size, pixels.reshape(-1))
        try:
            return texture(self.size, "RGBA32F", data=buf)
        except Exception as e:
            raise out_of_memory(*self.size, e) from e

    def wait(self):
        """Lets the card finish what it has, so that other programs come in between."""
        self.tickle.bind()
        self.tickle.image("dst", self.tick)
        gpu.compute.dispatch(self.tickle, 1, 1, 1)
        self.tick.read()

    def run(self, sh, rows=None):
        w, h = self.size
        gpu.compute.dispatch(sh, (w + 7) // 8, ((rows or h) + 7) // 8, 1)

    def turn(self, target, kind, axis, sigma, layer, one=None, colour=False, low=False, to_layer=False, other=REACH):
        """One direction of a Gaussian (see BLUR) into a plain texture, or into a layer of an array."""
        fmt = "R16F" if target in (self.moving, self.tmp["R16F"]) else "RGBA16F"
        sh = (self.down if to_layer else self.across)[fmt]
        sh.bind()
        sh.uniform_sampler("colour", self.colour if colour else self.no_array)
        sh.uniform_sampler("low", self.low if low else self.no_array)
        sh.uniform_sampler("one", one or self.no_image)
        sh.image("dst", target)
        sh.uniform_int("axis", axis)
        sh.uniform_float("sigma", sigma)
        sh.uniform_int("layer", layer)
        sh.uniform_int("kind", kind)
        sh.uniform_int("middle", other)
        self.run(sh)

    def soft_part(self, layer, sigma):
        tmp = self.tmp["RGBA16F"]
        self.turn(tmp, 0, (1, 0), sigma, layer, colour=True)
        self.turn(self.low, 2, (0, 1), sigma, layer, one=tmp, to_layer=True)

    def pattern_change(self, layer, other, sigma, into):
        """How much the patterns of two layers differ, into a layer of `moving`. Needs the soft parts of both."""
        tmp, one = self.tmp["RGBA16F"], self.tmp["R16F"]
        self.turn(tmp, 4, (1, 0), GRAIN, layer, colour=True, other=other)
        self.turn(self.band, 2, (0, 1), GRAIN, layer, one=tmp)
        self.turn(one, 1, (1, 0), sigma, layer, one=self.band, low=True, other=other)
        self.turn(self.moving, 2, (0, 1), sigma, into, one=one, to_layer=True)

    def warp_all(self, frames):
        """Every frame as seen from the camera of the middle one, into the layers of colour (alpha: it is seen)."""
        cur, cam = frames[0]
        lens = cam["lens"]
        for off, (src, other) in frames.items():
            m = other["lens"] @ np.linalg.inv(other["place"]) @ cam["place"]
            sh = self.warp
            sh.bind()
            sh.uniform_sampler("cur", cur)
            sh.uniform_sampler("src", src)
            sh.image("dst", self.colour)
            sh.uniform_float("M", Matrix([[float(v) for v in row] for row in m]))
            sh.uniform_float("lens", (float(lens[0, 0]), float(lens[1, 1]), float(lens[0, 2]), float(lens[1, 2])))
            sh.uniform_int("layer", off + REACH)
            sh.uniform_int("grow", NEAR)
            self.run(sh)
        self.wait()

    def filter(self, frames, p):
        """frames: offset -REACH..REACH -> (texture, camera). Gives the filtered middle frame as (h, w, 3) float32."""
        h = self.size[1]
        present = sum(1 << (off + REACH) for off in frames)
        self.warp_all(frames)
        for off in frames:
            self.soft_part(off + REACH, p["soft"])
        self.wait()
        for off in frames:
            if off:
                self.pattern_change(off + REACH, REACH, p["soft"], off + REACH)
        if -1 in frames and 1 in frames:           # the two around the middle one, against each other
            self.pattern_change(REACH + 1, REACH - 1, p["soft"], REACH)
        self.wait()
        for row in range(0, h, BAND):
            sh = self.combine
            sh.bind()
            sh.uniform_sampler("colour", self.colour)
            sh.uniform_sampler("low", self.low)
            sh.uniform_sampler("moving", self.moving)
            sh.image("dst", self.out)
            sh.uniform_float("pa", (p["fine0"], p["fine1"]))
            sh.uniform_float("pb", (p["move0"], p["move1"], p["ridge"], p["relit"]))
            sh.uniform_float("pc", (p["like0"], p["like1"], p["limit0"], p["limit1"]))
            sh.uniform_float("span", p["span"])
            sh.uniform_int("present", present)
            sh.uniform_int("row", row)
            self.run(sh, min(BAND, h - row))
            self.wait()
        return np.array(self.out.read(), np.float32)[..., :3]


def start_gpu():
    try:
        gpu.init()
    except Exception as e:          # an old Blender has no gpu.init; a machine without a usable card raises in it
        raise Problem("no graphics card with compute shaders that this Blender can use: %s" % e) from e


def scan(source):
    """{frame number: path} of the .exr files of a folder, or of a pattern (# for the digits, or * and ?)."""
    folder, name = os.path.split(source)
    if not any(c in name for c in "#*?"):
        folder, name = source, "*"
    folder = folder or "."
    if not os.path.isdir(folder):
        return {}
    if "#" in name:
        pattern = re.sub(r"(\\#)+", lambda _: r"(?P<number>\d+)", re.escape(name), count=1)
        pattern = pattern.replace(r"\*", ".*").replace(r"\?", ".")
    else:
        pattern = r".*?(?P<number>\d+)\.exr"
    frames, sequences, twice = {}, {}, None
    for file in sorted(os.listdir(folder)):
        found = re.fullmatch(pattern, file, re.IGNORECASE)
        if not found or not file.lower().endswith(".exr") or ("#" not in name and not fnmatch.fnmatch(file, name)):
            continue
        n = int(found["number"])
        sequences[file[:found.start("number")], file[found.end("number"):]] = file
        if n in frames:
            twice = n, os.path.basename(frames[n]), file
        frames[n] = os.path.join(folder, file)
    if len(sequences) > 1:
        raise Problem("more than one sequence in %s (%s): name one with a pattern, such as shot_####.exr" %
                      (folder, ", ".join(sorted(sequences.values()))))
    if twice:
        raise Problem("two files for frame %d in %s: %s and %s" % (twice[0], folder, *twice[1:]))
    return frames


def sidecar(path):
    return os.path.splitext(path)[0] + ".json"


def stamp(path):
    """Changes when the frame or its camera file is written again."""
    return tuple((os.stat(p).st_mtime_ns, os.stat(p).st_size) for p in (path, sidecar(path)) if os.path.exists(p))


def inside(path, folder):
    path, folder = (os.path.normcase(os.path.realpath(p)) for p in (path, folder))
    return path == folder or path.startswith(os.path.join(folder, ""))


def ranges(numbers):
    """[1, 2, 3, 7] -> "1-3, 7"."""
    runs = []
    for n in sorted(numbers):
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    return ", ".join(str(a) if a == b else "%d-%d" % (a, b) for a, b in runs) or "none"


def say(text):
    print("deflicker: " + text, flush=True)


def read_camera(path):
    """{"place": camera to world, "lens": projection}, both 4x4."""
    with open(path) as f:
        camera = {k: np.array(v, np.float64) for k, v in json.load(f).items()}
    if any(camera[k].shape != (4, 4) for k in ("place", "lens")):
        raise ValueError("%s: place and lens must be 4x4" % path)
    if camera["lens"][3, 3] != 0:
        raise Problem("%s: only perspective cameras are supported, not orthographic ones" % path)
    return camera


def scene_camera(scene, n, w, h):
    """The camera of frame n as the renderer used it, for a frame of w x h pixels."""
    scene.frame_set(n)                      # also switches to the camera of the timeline marker
    if scene.camera is None or scene.camera.type != "CAMERA":
        raise Problem("the scene %r has no active camera at frame %d" % (scene.name, n))
    depsgraph = bpy.context.evaluated_depsgraph_get()
    camera = scene.camera.evaluated_get(depsgraph)
    if camera.data.type != "PERSP":
        raise Problem("camera %r (frame %d) is %s: only perspective cameras are supported" %
                      (camera.name, n, camera.data.type))
    r = scene.render
    lens = camera.calc_matrix_camera(depsgraph, x=w, y=h, scale_x=r.pixel_aspect_x, scale_y=r.pixel_aspect_y)
    # without the object's scale, which Cycles leaves out too
    return {"place": np.array(camera.matrix_world.normalized()), "lens": np.array(lens)}


def check_scene(scene, w, h):
    r = scene.render
    if r.use_border and r.use_crop_to_border:
        raise Problem("the .blend crops to a render region, which is not supported")
    wide, high = r.resolution_x * r.resolution_percentage // 100, r.resolution_y * r.resolution_percentage // 100
    if abs(w * high - h * wide) > max(wide, high):
        say("warning: the frames are %dx%d but the .blend renders %dx%d: is this the .blend that rendered them?" %
            (w, h, wide, high))


def read_layers(path):
    """Channels of the first view layer with colour and depth ("Combined.R", "Depth.Z") -> (h, w) float32, and the
    header entries to copy into the result."""
    f = oiio.ImageInput.open(path)
    if not f:
        raise OSError(oiio.geterror())
    layers, header, part = {}, [], 0
    try:
        while f.seek_subimage(part, 0):
            spec = f.spec()
            names = [name.rsplit(".", 2) for name in spec.channelnames]         # view layer, pass, channel
            if any(len(k) > 1 and k[-2] in ("Combined", "Depth") for k in names):
                px = f.read_image(part, 0, 0, spec.nchannels, "float")
                if px is None or f.has_error:
                    raise OSError(f.geterror())
                header = header or [(a.name, a.type, a.value) for a in spec.extra_attribs
                                    if a.name in ("chromaticities", "colorInteropID", "PixelAspectRatio")]
                for i, k in enumerate(names):
                    layer = layers.setdefault(k[0] if len(k) > 2 else "", {})
                    layer[".".join(k[-2:])] = px[..., i]
            part += 1
    finally:
        f.close()
    colour = [c for c in layers.values() if all("Combined." + x in c for x in "RGB")]
    if not colour:
        raise Problem("%s has no Combined pass: render to OpenEXR MultiLayer (Output > File Format)" % path)
    both = [c for c in colour if "Depth.Z" in c]
    if not both:
        raise Problem("%s has no Depth pass: turn on View Layer > Passes > Data > Z and render the frames again" % path)
    return both[0], header


def load(path, with_camera, redo):
    """What the card needs of a frame: (h, w, 4) squeezed light and depth; then its alpha (or None), its camera (None
    if it comes from the .blend) and header entries. Raises for a damaged frame."""
    found, header = read_layers(path)
    camera = read_camera(sidecar(path)) if with_camera else None
    z = found["Depth.Z"]
    out = np.empty((*z.shape, 4), np.float32)
    for i, c in enumerate("RGB"):
        out[..., i] = found["Combined." + c]
    light = out[..., :3]
    if not np.isfinite(light).all() or np.isnan(z).any():
        raise ValueError("it has pixels that are infinite or not a number")
    if redo and light.max() <= 1e-4:
        raise ValueError("it is black")
    np.maximum(light, 0, out=light)
    light /= 1 + np.maximum(np.maximum(out[..., 0:1], out[..., 1:2]), out[..., 2:3])
    np.minimum(z, FAR_DEPTH, out=out[..., 3])
    alpha = found["Combined.A"].copy() if "Combined.A" in found else None
    return out, alpha, camera, header


def write(path, a, header):
    spec = oiio.ImageSpec(a.shape[1], a.shape[0], a.shape[2], "half")
    spec.attribute("compression", "piz")
    for name, kind, value in header:
        spec.attribute(name, kind, value)
    tmp = path + ".part"
    f = oiio.ImageOutput.create(path)
    if not f or not f.open(tmp, spec):
        raise Problem("cannot write %s: %s" % (path, f.geterror() if f else oiio.geterror()))
    ok = f.write_image(np.ascontiguousarray(a))
    error = f.geterror()
    if not (f.close() and ok):
        os.remove(tmp)
        raise Problem("cannot write %s: %s" % (path, error))
    os.replace(tmp, path)                                             # a file that is there is whole


def arguments(argv):
    p = argparse.ArgumentParser(
        prog="blender -b [film.blend] --python deflicker.py --", allow_abbrev=False,
        description="Takes the flicker out of a Cycles animation. Exit code 1: something is damaged or was left out.")
    p.add_argument("frames", help="folder of the EXR frames, or a pattern such as render/shot_####.exr")
    p.add_argument("output", help="folder for the results, which get the names of the frames")
    p.add_argument("--first", type=int, help="first frame to write (default: the first there is)")
    p.add_argument("--last", type=int, help="last frame to write (default: the last there is)")
    p.add_argument("--overwrite", action="store_true", help="make results that are already there again")
    p.add_argument("--follow", type=int, metavar="END",
                   help="run beside a render: wait for frames that are not there yet, up to frame END")
    p.add_argument("--redo", action="store_true",
                   help="for render queues, camera .json only: DELETE the .json of a damaged or black frame")
    tune = p.add_argument_group("filter settings (see SETTINGS in the script)")
    for name, value in SETTINGS.items():
        tune.add_argument("--" + name, type=float, default=value, metavar="X", help="default %g" % value)
    return p.parse_args(argv)


def main(argv):
    """Returns when everything asked for is written. Raises Problem, or SystemExit(1) if frames are left out."""
    a = arguments(argv)
    follow = a.follow is not None
    from_scene = bool(bpy.data.filepath)
    pattern = any(c in os.path.basename(a.frames) for c in "#*?")
    folder = (os.path.dirname(a.frames) if pattern else a.frames) or "."
    if from_scene and a.redo:
        raise Problem("--redo works only with camera .json files: run without a .blend")
    if not follow and not os.path.isdir(folder):
        raise Problem("no such folder: %s" % folder)
    if inside(a.output, folder):
        raise Problem("the output folder must not be the folder of the frames, or inside it")

    def find():
        """The frames that are there: with camera files, one is there when its .json is."""
        files = scan(a.frames)
        return files if from_scene else {n: p for n, p in files.items() if os.path.exists(sidecar(p))}

    paths = find()
    if follow:
        told = 0.0
        while not paths and a.first is None:
            if time.time() - told > 60:
                say("waiting for the first frame in %s" % a.frames)
                told = time.time()
            time.sleep(3)
            paths = find()
        start, end = min([*paths, *([] if a.first is None else [a.first])]), a.follow
        wanted = range(start if a.first is None else a.first, (end if a.last is None else min(a.last, end)) + 1)
    else:
        files = scan(a.frames)
        if not files:
            raise Problem("no frames found in %s (looking for .exr files whose names end in a number)" % a.frames)
        if not paths:
            raise Problem("no cameras: open the .blend (blender -b film.blend --python deflicker.py -- ...), "
                          "or put a camera .json beside every frame")
        if len(paths) < len(files):
            say("frames without a camera .json, taken as not rendered: %s" % ranges(set(files) - set(paths)))
        start, end = min(paths), max(paths)
        gaps = set(range(start, end + 1)) - set(paths)
        if gaps:
            say("gap: frames %s are not there. The frames beside a gap are made from fewer neighbours; once it is "
                "rendered, run again with --overwrite" % ranges(gaps))
        wanted = [n for n in sorted(paths)
                  if (a.first is None or n >= a.first) and (a.last is None or n <= a.last)]
    if not len(wanted):
        raise Problem("no frames to write between --first and --last")
    film = range(start, end + 1) if follow else set(paths)

    def need(n):
        return [m for m in range(n - REACH, n + REACH + 1) if m in film]

    def done(n):
        return not a.overwrite and n in paths and os.path.exists(os.path.join(a.output, os.path.basename(paths[n])))

    todo = [n for n in wanted if not done(n)]
    skipped = len(wanted) - len(todo)
    scene = bpy.context.scene
    say("%s: %d frames to do in %d..%d, %d already there and left alone%s, cameras from %s" % (
        __version__, len(todo), wanted[0], wanted[-1], skipped, " (--overwrite makes them again)" if skipped else "",
        "scene %r of the .blend" % scene.name if from_scene else "the .json files"))
    if from_scene:
        outside = [n for n in wanted if not scene.frame_start <= n <= scene.frame_end]
        if outside and not follow:
            say("note: frames %s are outside the scene's frame range. The number in a file name must be the scene "
                "frame it shows" % ranges(outside))
    start_gpu()
    try:
        os.makedirs(a.output, exist_ok=True)
    except OSError as e:
        raise Problem("cannot make the output folder: %s" % e) from e

    settings = {k: getattr(a, k) for k in SETTINGS}
    card, textures, loading = None, {}, {}
    damaged, left, written, times = {}, [], 0, []       # damaged: frame -> (stamp of the files, when first unreadable)

    def unchanged(m):
        return m in damaged and damaged[m][0] == stamp(paths[m])

    def hopeless(m):
        """Not worth waiting for. A camera .json says its frame is finished; without it, the file may be in writing."""
        return m in paths and unchanged(m) and (not from_scene or time.time() - damaged[m][1] >= PATIENCE)

    with ThreadPoolExecutor(READERS) as readers, ThreadPoolExecutor(WRITERS) as writers:
        writing = []
        clock = time.time()
        for i, n in enumerate(todo):
            waited, told = 0.0, 0.0
            for held in (textures, loading):
                for m in [m for m in held if m < n - REACH]:
                    del held[m]
            while True:
                if follow:
                    paths = find()
                if done(n):
                    break
                # read ahead: the neighbours of this frame and of the next two
                for m in sorted({m for k in todo[i:i + 3] for m in need(k)}):
                    if m in paths and m not in textures and m not in loading and not unchanged(m):
                        loading[m] = paths[m], readers.submit(load, paths[m], not from_scene, a.redo)
                missing = []
                for m in need(n):
                    if m in textures:
                        continue
                    if m not in loading:
                        missing.append(m)
                        continue
                    path, reading = loading.pop(m)
                    try:
                        pixels, alpha, camera, header = reading.result()
                    except (Problem, MemoryError):
                        raise
                    except Exception as e:
                        say("damaged frame %d: %s" % (m, e))
                        damaged[m] = stamp(path), damaged.get(m, (0, time.time()))[1]
                        if a.redo and os.path.exists(sidecar(path)):
                            os.remove(sidecar(path))
                            say("removed %s, to have the frame rendered again" % sidecar(path))
                        missing.append(m)
                        continue
                    damaged.pop(m, None)
                    h, w = pixels.shape[:2]
                    if card is None:
                        if from_scene:
                            check_scene(scene, w, h)
                        card = Card(w, h)
                    elif card.size != (w, h):
                        raise Problem("the frame size changes: frame %d is %dx%d, others are %dx%d" % (m, w, h, *card.size))
                    if from_scene:
                        camera = scene_camera(scene, m, w, h)
                    textures[m] = card.upload(pixels), camera, alpha, header, os.path.basename(path)
                if not missing or not follow or any(hopeless(m) for m in missing):
                    break
                if time.time() - told > 60:
                    say("waiting for frames %s (for frame %d)" % (ranges(missing), n))
                    told = time.time()
                time.sleep(3)
                waited += 3
            if done(n):
                skipped += 1
                continue
            if missing:
                left.append(n)
                continue
            frame = card.filter({m - n: textures[m][:2] for m in need(n)}, settings)
            _, _, alpha, header, name = textures[n]
            if alpha is not None:
                frame = np.dstack([frame, alpha])
            while len(writing) > 3:
                writing.pop(0).result()
            writing.append(writers.submit(write, os.path.join(a.output, name), frame, header))
            written += 1
            now = time.time()
            times.append(now - clock - waited)
            clock = now
            say("frame %d, %.2f s" % (n, times[-1]))
        for w in writing:
            w.result()
    if len(times) > 6:
        say("%.3f s a frame once running" % np.mean(times[3:]))
    say("done: %d written, %d already there, left out: %s, damaged: %s" %
        (written, skipped, ranges(left), ranges(damaged)))
    if left or damaged:
        if left:
            say("frames were left out because they or a neighbour are damaged: render the damaged ones again and run "
                "the same command")
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    except Problem as e:
        raise SystemExit("deflicker: %s" % e)
    except Exception:
        traceback.print_exc()               # Blender would end with code 0
        raise SystemExit(1)
