"""cycles-deflicker: takes the flicker out of a Blender Cycles animation, on the graphics card.

    blender -b film.blend --python deflicker.py -- <folder or pattern of frames> <output folder>

The frames are MultiLayer EXR files with the Combined and Depth passes, their names ending in the frame number. The
cameras are read from the open .blend. Without a .blend, every NNNN.exr needs a NNNN.json beside it with its camera:
{"place": 4x4 camera to world (no scale), "lens": 4x4 projection matrix}, both as lists of rows. Optional: "name", the
name of the camera, which tells a cut from a movement.
Add --help after the -- for the options.

Every frame is looked at together with the frames around it, each reprojected by depth and camera, in squeezed light
x/(1+max). Its soft part (a small blur) follows a robust curve over time, which keeps pace with changing light;
what is left (edges, texture, grain) is a robust mean, so a scratch or dot in one frame does not count.

With the Vector pass, what moves on its own is followed along its way; with the Emission pass, pixels that only show
their own light (screens, lamps) stay as rendered. Both come from the frames, or from --passes.
"""
import argparse
import fnmatch
import json
import os
import re
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import bpy
import gpu
import numpy as np
import OpenImageIO as oiio
from mathutils import Matrix

__version__ = "0.2.1"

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
AGAIN = 5             # with --redo: seconds before a frame that did not load is tried once more
AGREE = .25           # pixels a vector may differ from what depth and camera say before the thing counts as moving
# how much of the filtered picture a thing moving on its own gets, at its depth edges and inside; the rest is the frame
# itself: following it is never exact
OWN_TRUST = .15, .5
OWN_LIGHT = .10, .25  # Emission pass: keep the frame's pixel wholly / not at all when the rest of it is below / above this
# --passes: a pixel of a passes file is off when its depth lies this far (part of it) outside all the depths that its
# frame has in the block of pixels about there; with more than this share of the pixels off, it shows something else.
# A frame does not see a point where any pixel that makes its colour is nearer than the point by more than SAME_DEPTH.
SAME_DEPTH, DEPTH_BLOCK, DEPTH_OFF = .05, 8, .02
NO_SHADERS = "the compute shaders do not build with this graphics card and Blender"

# the colour at `at` (pixels) and in alpha whether that is inside the picture
CUBIC = """
vec4 cubic(sampler2D src, vec2 at, vec2 wh) {
  float inside = float(all(greaterThanEqual(at, vec2(-0.01))) && all(lessThanEqual(at, wh - 0.99)));
  ivec2 size = ivec2(wh);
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
  return vec4(sum, inside);
}
"""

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
  // behind the camera there is nothing to see, and no place to look it up
  vec2 at = q.w > 0.0 ? vec2(q.x / q.w + 1.0, 1.0 - q.y / q.w) * 0.5 * wh - 0.5 : vec2(-1e6);
  vec4 seen = cubic(src, at, wh);
  // Alpha 1: the frame sees the point. .5: it is in its picture, but hidden: one of the pixels its colour is made of
  // is clearly nearer (a thin wire too). The filter weighs it by what it shows, the comparison of light leaves it out.
  // 0: outside.
  if (seen.a > 0.0) {
    // the colour is that of one pixel where `at` lies on it, else of two to each side
    ivec2 on = ivec2(floor(at + 0.01)), wide = ivec2(greaterThan(at - vec2(on), vec2(0.01)));
    float nearest = FAR;
    for (int j = -wide.y; j <= 2 * wide.y; j++)
      for (int i = -wide.x; i <= 2 * wide.x; i++)
        nearest = min(nearest, texelFetch(src, clamp(on + ivec2(i, j), ivec2(0), size - 1), 0).a);
    // FAR: the sky is cut off there, also where a turned camera has it deeper
    if (nearest < (1.0 - SAME_DEPTH) * min(q.w, FAR)) seen.a = 0.5;
  }
  imageStore(dst, ivec3(p, layer), seen);
}
"""

# Runs after WARP, once towards the earlier and once towards the later frames, and overwrites the layers of those pixels
# only that show something moving on its own. Frame j is j frames from the middle one in that direction: cur<j> (colour
# and depth), mv<j> (where its points were in the frame before, xy, and will be in the next one, zw; pixels, y down).
# cams, row j: the matrix from camera j to camera j + 1 (its columns), the lens of camera j, and what Cycles leaves out
# of the vectors from j to j + 1: the movement by a change of lens shift, the same all over the picture.
FOLLOW = """
#define SKY (0.99 * FAR)
// the point at `at` (pixels) with depth d of frame j, from the camera one frame on: where, and its depth there
vec3 onward(int j, vec2 at, float d, vec2 wh) {
  mat4 M = mat4(texelFetch(cams, ivec2(0, j), 0), texelFetch(cams, ivec2(1, j), 0), texelFetch(cams, ivec2(2, j), 0),
                texelFetch(cams, ivec2(3, j), 0));
  vec4 lens = texelFetch(cams, ivec2(4, j), 0);
  vec2 ndc = (at + 0.5) / wh * 2.0 - 1.0;
  vec4 q = M * vec4((ndc.x + lens.z) * d / lens.x, (-ndc.y + lens.w) * d / lens.y, -d, 1.0);
  if (q.w <= 0.0) return vec3(-1e6, -1e6, 0);
  return vec3(vec2(q.x / q.w + 1.0, 1.0 - q.y / q.w) * 0.5 * wh - 0.5, q.w);
}

vec2 left_out(int j) { return texelFetch(cams, ivec2(5, j), 0).xy; }
vec2 forward(int j, ivec2 q) { vec4 v = motion(j, q); return (direction < 0 ? v.xy : v.zw) + left_out(j); }
vec2 backward(int j, ivec2 q) { vec4 v = motion(j, q); return (direction < 0 ? v.zw : v.xy) - left_out(j - 1); }

// Whether the vector of pixel q of frame j says other than depth and camera. At blurred edges it is a mix of the
// parallax of front and back, so anything between the nearest and the farthest depth around it agrees. The sky has no
// vectors and counts as still.
bool moves(int j, ivec2 q, vec2 wh) {
  float d = scene(j, q).a;
  if (d >= SKY) return false;
  vec2 v = forward(j, q), o = vec2(q);
  if (distance(v, onward(j, o, d, wh).xy - o) <= AGREE) return false;
  float near = d, far = d;
  for (int y = -NEAR; y <= NEAR; y++)
    for (int x = -NEAR; x <= NEAR; x++) {
      float e = scene(j, clamp(q + ivec2(x, y), ivec2(0), ivec2(wh) - 1)).a;
      near = min(near, e);
      far = max(far, e);
    }
  vec2 a = onward(j, o, near, wh).xy - o, ab = onward(j, o, far, wh).xy - o - a;
  return distance(v, a + ab * clamp(dot(v - a, ab) / max(dot(ab, ab), 1e-12), 0.0, 1.0)) > AGREE;
}

void main() {
  ivec2 size = textureSize(cur0, 0), p = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(p, size))) return;
  vec2 wh = vec2(size);

  // what counts at p: the nearest thing around it, as in WARP
  float dp = scene(0, p).a, near = dp, far = dp;
  ivec2 q = p;
  for (int j = -NEAR; j <= NEAR; j++)
    for (int i = -NEAR; i <= NEAR; i++) {
      ivec2 r = clamp(p + ivec2(i, j), ivec2(0), size - 1);
      float d = scene(0, r).a;
      if (d < near) { near = d; q = r; }
      far = max(far, d);
    }
  if (near < SKY) {
    // of the pixels at that depth the one that moves least like what is behind: at blurred edges others hold a mix
    vec2 behind = onward(0, vec2(q), far, wh).xy - vec2(q);
    float most = -1.0;
    for (int j = -NEAR; j <= NEAR; j++)
      for (int i = -NEAR; i <= NEAR; i++) {
        ivec2 r = clamp(p + ivec2(i, j), ivec2(0), size - 1);
        float unlike = distance(forward(0, r), behind);
        if (scene(0, r).a <= near * 1.02 && unlike > most) { most = unlike; q = r; }
      }
    vec2 v = forward(0, q);
    // Its own vector where all around is one surface (turning things), and where it moves alike.
    if (far <= near * 1.05 || dp <= near * 1.02 && distance(forward(0, p), v) < AGREE + 0.1 * length(v)) q = p;
  }
  bool moving = moves(0, q, wh);
  if (!moving && q != p && moves(0, p, wh)) { q = p; moving = true; }

  // Step by step: where the point is in the next frame, and whether that frame has it there: a pixel about there at
  // the expected depth whose vector points back. Still things go by the camera, which is more exact.
  vec2 at = vec2(q), v = forward(0, q);
  float d = scene(0, q).a;
  bool own = moving;                  // whether it has moved on its own so far: only then WARP is overruled
  int j = 1;
  for (; j <= count; j++) {
    vec3 by_camera = onward(j - 1, at, d, wh);
    vec2 next = moving ? at + v : by_camera.xy;
    ivec2 n = ivec2(floor(next + 0.5)), found = n;
    float error = 1e9, deep = own ? 0.15 : 0.05;
    for (int y = -1; y <= 1; y++)
      for (int x = -1; x <= 1; x++) {
        ivec2 r = n + ivec2(x, y);
        if (any(lessThan(r, ivec2(0))) || any(greaterThanEqual(r, size))) continue;
        if (abs(scene(j, r).a - by_camera.z) > deep * by_camera.z) continue;
        float e = distance(backward(j, r), at - next) + 0.01 * distance(vec2(r), next);
        if (e < error) { error = e; found = r; }
      }
    if (error > 0.5 + 0.2 * length(next - at)) break;            // hidden, or gone from the picture: the trail ends
    if (own) {
      imageStore(dst, ivec3(p, REACH + direction * j), colour_of(j, next + vec2(p - q), wh));
      // alpha of the middle frame, 1 everywhere else: how far the filtered picture is to be trusted here
      imageStore(dst, ivec3(p, REACH), vec4(scene(0, p).rgb, far > near * 1.05 ? TRUST_EDGE : TRUST_INSIDE));
    }
    at = next;
    d = scene(j, found).a;
    if (j < count) {
      v = forward(j, found);
      moving = moves(j, found, wh);
      own = own || moving;
    }
  }
  // past the end of the trail the plain warp would show something else there
  if (own)
    for (; j <= REACH; j++)
      imageStore(dst, ivec3(p, REACH + direction * j), vec4(scene(0, p).rgb, 0));
}
"""


def per_frame(head, call):
    """A GLSL function that picks among the samplers of the frames 0..REACH."""
    body = "".join("  if (j == %d) return %s;\n" % (j, call % j) for j in range(REACH))
    return "%s {\n%s  return %s;\n}\n" % (head, body, call % REACH)


def follow_source():
    return ("#define REACH %d\n#define NEAR %d\n#define FAR %r\n#define AGREE %r\n" % (REACH, NEAR, FAR_DEPTH, AGREE)
            + "#define TRUST_EDGE %r\n#define TRUST_INSIDE %r\n" % OWN_TRUST
            + CUBIC + per_frame("vec4 scene(int j, ivec2 q)", "texelFetch(cur%d, q, 0)")
            + per_frame("vec4 motion(int j, ivec2 q)", "texelFetch(mv%d, q, 0)")
            + per_frame("vec4 colour_of(int j, vec2 at, vec2 wh)", "cubic(cur%d, at, wh)") + FOLLOW)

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
    ivec2 period = max(2 * (size - 1), ivec2(1));      // mirrored borders, over and over in a tiny picture
    ivec2 q = abs(p + axis * i) % period;
    q = min(q, period - q);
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
#define SEEN 0.998      // of the blur around a place: less, and part of it was not seen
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
float step_up(float u) { return 1.0 - exp(-u * u * u * u); }      // a change of light, relative to it: none .. sudden
void around(ivec2 p, ivec2 size, out vec3 lo, out vec3 hi) {   // of the pixels next to p in the middle frame
  lo = vec3(BIG);
  hi = vec3(-BIG);
  for (int j = -1; j <= 1; j++)
    for (int i = -1; i <= 1; i++) {
      if (i == 0 && j == 0) continue;
      vec3 v = texelFetch(colour, ivec3(clamp(p + ivec2(i, j), ivec2(0), size - 1), REACH), 0).rgb;
      lo = min(lo, v);
      hi = max(hi, v);
    }
}

// How much the light changes right around p, unblurred, three pixels away: from the frame `side` before to the one
// `side` after (x), and over the frames up to two away (y). The least of the four sides, as a light next to p changes
// one side and not the others. A frame counts for a side where it sees all of it; 0 where no side can be told.
vec2 close_change(ivec2 p, ivec2 size, int side) {
  vec2 found = vec2(BIG);
  for (int s = 0; s < 4; s++) {
    vec3 least = vec3(BIG), most = vec3(-BIG), before = vec3(BIG), after = vec3(BIG);
    float darkest = BIG;
    for (int k = REACH - 2; k <= REACH + 2; k++) {
      if (k == REACH || (present & (1 << k)) == 0) continue;
      vec3 sum = vec3(0);
      float pixels = 0.0, sees = 1.0;
      for (int i = -3; i < 3; i++) {
        ivec2 r = p + (s == 0 ? ivec2(i, -3) : s == 1 ? ivec2(3, i) : s == 2 ? ivec2(-i, 3) : ivec2(-3, -i));
        if (any(lessThan(r, ivec2(0))) || any(greaterThanEqual(r, size))) continue;
        vec4 v = texelFetch(colour, ivec3(r, k), 0);
        sum += v.rgb;
        pixels += 1.0;
        sees = min(sees, v.a);
      }
      if (pixels == 0.0 || sees < 1.0) continue;
      vec3 mean = sum / pixels;
      least = min(least, mean);
      most = max(most, mean);
      darkest = min(darkest, top(mean));
      if (k == REACH - side) before = mean;
      if (k == REACH + side) after = mean;
    }
    if (darkest < BIG) found.y = min(found.y, top(most - least) / (max(darkest, 0.0) + 0.002));
    if (before.r < BIG && after.r < BIG)
      found.x = min(found.x, top(abs(after - before)) / (max(0.0, min(top(before), top(after))) + 0.002));
  }
  return found * vec2(lessThan(found, vec2(BIG)));
}

// Pixel r of this frame against the frames `side` before and after (those that see it). x: how far it lies outside
// what they have there, which is in this frame only; y: how far it is from the farther one. 0 where neither does.
vec2 only_now(ivec2 r, int side) {
  vec3 lo = vec3(BIG), hi = vec3(-BIG), mine = texelFetch(colour, ivec3(r, REACH), 0).rgb;
  for (int k = REACH - side; k <= REACH + side; k += 2 * side) {
    if ((present & (1 << k)) == 0) continue;
    vec4 v = texelFetch(colour, ivec3(r, k), 0);
    if (v.a < 1.0) continue;
    lo = min(lo, v.rgb);
    hi = max(hi, v.rgb);
  }
  if (lo.r > hi.r) return vec2(0);
  return vec2(top(abs(mine - clamp(mine, lo, hi))), top(max(abs(mine - lo), abs(mine - hi))));
}

void main() {
  ivec2 size = imageSize(dst), p = ivec2(gl_GlobalInvocationID.xy) + ivec2(0, row);
  if (any(greaterThanEqual(p, size))) return;
  vec3 c[N], m[N], s[N];       // detail, soft part and scratch space of every frame
  float g[N], seen[N];         // how far a frame shows the same thing here; whether the point is in it at all
  for (int k = 0; k < N; k++) {
    g[k] = 0.0;
    seen[k] = 0.0;
    c[k] = vec3(0);
    m[k] = vec3(0);
    if ((present & (1 << k)) == 0) continue;
    vec4 w = texelFetch(colour, ivec3(p, k), 0);
    c[k] = w.rgb;
    m[k] = texelFetch(low, ivec3(p, k), 0).rgb;
    g[k] = ceil(w.a);                                  // in the picture, hidden or not (see WARP)
    seen[k] = g[k];
  }
  float b = top(m[REACH]);
  float fine_s = max(pa.x + pa.y * b, 1e-6), move_s = max(pb.x + pb.y * b, 1e-6);     // 0 on black with X0 = 0
  for (int k = 0; k < N; k++) {
    if (k == REACH || g[k] == 0.0) continue;
    float v = texelFetch(moving, ivec3(p, k), 0).r / move_s;
    g[k] *= exp(-v * v * v * v);
  }
  g[REACH] = 1.0;
  // the frames before and after show the same, but neither shows what this one does: this one is wrong, not the scene.
  // Not where the light changes suddenly, about twice as bright or more. Judged here and 16 px to each side: either one
  // of those two is unlike the other somewhere there (where an edge has moved, one pixel can be dark in both though the
  // light came on all around it), or this frame is unlike both everywhere there (a flash; a dot is too small for that).
  // A frame says nothing about a place it has not seen (outside its picture, hidden): low's alpha is how much it saw.
  // Where no frame up to two away before (or after) has seen a place, this frame stands for that side.
  float wrong = 0.0, sudden = 0.0;
  // the frames beside this one; where one of them is missing (every second frame rendered), those two further off
  int side = (present & (5 << (REACH - 1))) == (5 << (REACH - 1)) ? 1 : 2;
  int both = (1 << (REACH - side)) | (1 << (REACH + side));
  const ivec2 APART[5] = ivec2[5](ivec2(0), ivec2(16, 0), ivec2(-16, 0), ivec2(0, 16), ivec2(0, -16));
  float u = 0.0, here = 0.0, everywhere = BIG, spread = 0.0, spread_here = 0.0;
  int judged = 0;
  // the frames up to two away; where both of those on one side are missing, all there are on that side
  int from = (present & (3 << (REACH - 2))) != 0 ? REACH - 2 : 0;
  int to = (present & (3 << (REACH + 1))) != 0 ? REACH + 2 : N - 1;
  for (int i = 0; i < 5; i++) {
    ivec2 q = clamp(p + APART[i], ivec2(0), size - 1);
    vec3 own = texelFetch(low, ivec3(q, REACH), 0).rgb;
    // how much the light changes over those frames
    vec3 least = vec3(BIG), most = vec3(-BIG);
    float darkest = BIG;
    bool saw_before = false, saw_after = false;
    for (int k = from; k <= to; k++) {
      if (k == REACH || (present & (1 << k)) == 0) continue;
      vec4 v = texelFetch(low, ivec3(q, k), 0);
      if (v.a < SEEN) continue;
      saw_before = saw_before || k < REACH;
      saw_after = saw_after || k > REACH;
      least = min(least, v.rgb);
      most = max(most, v.rgb);
      darkest = min(darkest, top(v.rgb));
    }
    if (i == 0 && darkest < BIG) spread_here = top(most - least) / (max(darkest, 0.0) + 0.002);
    if (!(saw_before && saw_after) && darkest < BIG) {
      least = min(least, own);
      most = max(most, own);
      darkest = min(darkest, top(own));
    }
    if (darkest < BIG) spread = max(spread, top(most - least) / (max(darkest, 0.0) + 0.002));
    if ((present & both) != both) continue;
    vec4 before = texelFetch(low, ivec3(q, REACH - side), 0), after = texelFetch(low, ivec3(q, REACH + side), 0);
    if (min(before.a, after.a) < SEEN) continue;
    float dim = max(0.0, min(top(before.rgb), top(after.rgb))) + 0.002;     // Catmull-Rom can go below 0
    float change = top(abs(after.rgb - before.rgb)) / dim;
    u = max(u, change);
    if (i == 0) here = change;
    everywhere = min(everywhere, min(top(abs(own - before.rgb)), top(abs(own - after.rgb))) / dim);
    judged++;
  }
  if (judged >= 3) u = max(u, everywhere);
  sudden = step_up(u);
  float shrink = max(sudden, step_up(spread));
  // A change seen only to the sides, or spilling over from a light next to it, says nothing about a pixel that stands
  // out from all pixels three away (a dot): for such a pixel the light has to change at those too. It also is a dot
  // where it is in this frame only by more than anything three pixels away differs from the frames before or after: a
  // still bright thing beside it hides nothing then
  if (shrink > 0.001) {                                       // less changes nothing that can be seen
    vec3 lo = vec3(BIG), hi = vec3(-BIG), mine = texelFetch(colour, ivec3(p, REACH), 0).rgb;
    float only = only_now(p, side).x, theirs = 0.0;
    for (int j = -3; j <= 3; j++)
      for (int i = -3; i <= 3; i++) {
        ivec2 r = p + ivec2(i, j);
        if (max(abs(i), abs(j)) != 3 || any(lessThan(r, ivec2(0))) || any(greaterThanEqual(r, size))) continue;
        vec3 w = texelFetch(colour, ivec3(r, REACH), 0).rgb;
        lo = min(lo, w);
        hi = max(hi, w);
        if (only > fine_s) theirs = max(theirs, only_now(r, side).y);
      }
    float out_of = max(top(abs(mine - clamp(mine, lo, hi))), only - theirs);
    // a picture of a few pixels has none three away
    float dot_here = lo.r > hi.r ? 0.0 : clamp(out_of / fine_s - 1.0, 0.0, 1.0);
    if (dot_here > 0.0) {
      vec2 close = close_change(p, size, side);
      float sudden_here = step_up(min(here, close.x));
      float shrink_here = max(sudden_here, step_up(min(spread_here, close.y)));
      sudden = mix(sudden, min(sudden, sudden_here), dot_here);
      shrink = mix(shrink, min(shrink, shrink_here), dot_here);
    }
  }
  if (side == 1 && (present & both) == both) {      // only the two direct neighbours can tell that this frame is wrong
    float v = texelFetch(moving, ivec3(p, REACH), 0).r / move_s;
    wrong = exp(-v * v * v * v) * (1.0 - sudden) * (1.0 - max(g[REACH - 1], g[REACH + 1]))
            * seen[REACH - 1] * seen[REACH + 1];
    if (wrong > 0.0) {
      for (int k = 0; k < N; k++) g[k] = mix(g[k], seen[k], wrong);
      g[REACH] = 1.0 - wrong;
    }
  }

  // frames lit unlike this one count less: where light changes fast, the window closes by itself. Where it changes a
  // lot within two frames the floors for grain shrink with the picture: in the dark a little light of another frame is
  // a lot to the eye. Only a change from the frame before to the one after also narrows what grows with brightness
  float like_s = max(mix(pc.x, min(pc.x, 0.5 * b), shrink) + pc.y * b * mix(1.0, 0.4, sudden), 1e-6);
  float lim_s = max(mix(pc.z, min(pc.z, 0.5 * b), shrink) + pc.w * b, 1e-6);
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
    vec3 lo, hi, own = texelFetch(colour, ivec3(p, REACH), 0).rgb;
    around(p, size, lo, hi);
    result = mix(result, clamp(own, lo, hi), alone);
  }
  float trust = texelFetch(colour, ivec3(p, REACH), 0).a;        // below 1 only where FOLLOW followed something
  if (trust < 1.0) {
    // the frame itself, as far as the frames before and after have something like it about here: not a dot of its own
    vec3 lo = vec3(BIG), hi = vec3(-BIG), own = texelFetch(colour, ivec3(p, REACH), 0).rgb;
    for (int k = REACH - 1; k <= REACH + 1; k += 2) {
      if ((present & (1 << k)) == 0) continue;
      for (int j = -1; j <= 1; j++)
        for (int i = -1; i <= 1; i++) {
          vec4 v = texelFetch(colour, ivec3(clamp(p + ivec2(i, j), ivec2(0), size - 1), k), 0);
          if (v.a == 0.0) continue;                              // hidden there
          lo = min(lo, v.rgb);
          hi = max(hi, v.rgb);
        }
    }
    if (lo.r > hi.r) around(p, size, lo, hi);                    // neither sees it
    float out_of = top(abs(own - clamp(own, lo, hi))) / fine_s;
    result = mix(own, result, max(max(trust, wrong), min(out_of, 1.0)));
  }
  result = max(result, vec3(0));
  // squeezed light near 1 has too few steps in half float: very bright light is taken from the frame itself
  vec3 mine = texelFetch(raw, p, 0).rgb;
  float bright = smoothstep(0.98, 0.99, min(top(result), top(mine)));
  result /= 1.0 - min(top(result), 0.9999);
  if (bright > 0.0) result = mix(result, mine / max(1.0 - top(mine), 1e-7), bright);
  result = min(result, vec3(65504.0));                          // the most a half float holds
  imageStore(dst, p, vec4(result, count));
}
"""


class Problem(Exception):
    """Something the user can put right: shown without a traceback."""


class BadCamera(ValueError):
    """The camera .json is at fault, not the frame: --redo leaves both alone."""


class BadPasses(Exception):
    """A file of the --passes folder cannot be read: the frame itself is not at fault."""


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


def out_of_memory(w, h, vectors, error):
    # 196 bytes a pixel of working textures and 16 for each frame held, 8 more with its vectors
    need = w * h * (196 + (24 if vectors else 16) * (2 * REACH + 1)) / 1e9
    return Problem("not enough graphics card memory: %dx%d frames need about %.1f GB free (%s)" % (w, h, need, error))


class Card:
    """The textures and programs for one picture size. Layer REACH of the arrays is the frame being filtered."""

    def __init__(self, w, h, vectors=False):
        self.size = (w, h)
        self.vectors = vectors                      # whether frames are held with their vectors
        self.follow, self.followed = None, False    # the program of follow_all; whether it followed the last frame
        limit = gpu.capabilities.max_texture_size_get()
        if max(w, h) > limit:
            raise Problem("%dx%d frames are larger than the %d pixels this graphics card takes" % (w, h, limit))
        try:
            self.build_shaders()
        except Exception as e:
            raise Problem("%s: %s" % (NO_SHADERS, e)) from e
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
            raise out_of_memory(w, h, vectors, e) from e

    def build_shaders(self):
        arr, two = "FLOAT_2D_ARRAY", "FLOAT_2D"
        define = "#define REACH %d\n" % REACH
        self.warp = shader("#define SAME_DEPTH %r\n#define FAR %r\n" % (SAME_DEPTH, FAR_DEPTH) + CUBIC + WARP,
                           [(two, "cur"), (two, "src")], [("RGBA16F", arr, "dst")],
                           [("MAT4", "M"), ("VEC4", "lens"), ("INT", "layer"), ("INT", "grow")])
        inputs = [(arr, "colour"), (arr, "low"), (two, "one")]
        turns = [("IVEC2", "axis"), ("FLOAT", "sigma"), ("INT", "layer"), ("INT", "kind"), ("INT", "middle")]
        formats = ("RGBA16F", "R16F")
        self.across = {f: shader("#define STORE(v) imageStore(dst, p, v)\n" + BLUR, inputs, [(f, two, "dst")], turns)
                       for f in formats}
        self.down = {f: shader("#define STORE(v) imageStore(dst, ivec3(p, layer), v)\n" + BLUR, inputs,
                               [(f, arr, "dst")], turns) for f in formats}
        self.combine = shader(define + COMBINE, [(arr, "colour"), (arr, "low"), (arr, "moving"), (two, "raw")],
                              [("RGBA32F", two, "dst")],
                              [("VEC2", "pa"), ("VEC4", "pb"), ("VEC4", "pc"), ("FLOAT", "span"), ("INT", "present"), ("INT", "row")])
        self.tickle = shader("void main() { imageStore(dst, ivec2(gl_GlobalInvocationID.xy), vec4(0)); }", [],
                             [("RGBA32F", two, "dst")])

    def follow_shader(self):
        """Built on first use: a card that refuses its many samplers still does everything else."""
        if self.follow is None:
            frames = [("FLOAT_2D", "%s%d" % (name, j)) for name in ("cur", "mv") for j in range(REACH + 1)]
            try:
                self.follow = shader(follow_source(), [*frames, ("FLOAT_2D", "cams")],
                                     [("RGBA16F", "FLOAT_2D_ARRAY", "dst")], [("INT", "direction"), ("INT", "count")])
            except Exception as e:
                raise Problem("%s: %s; run without the Vector pass" % (NO_SHADERS, e)) from e
        return self.follow

    def upload(self, pixels, fmt="RGBA32F"):
        buf = gpu.types.Buffer("FLOAT", pixels.size, pixels.reshape(-1))
        try:
            return texture(self.size, fmt, data=buf)
        except Exception as e:
            raise out_of_memory(*self.size, self.vectors, e) from e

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

    def follow_all(self, frames, vectors):
        """Overrules the warp where something moves on its own, as far as the vectors lead from frame to frame. Gives
        whether there was anything to follow."""
        followed = False
        for direction in (-1, 1):
            count = 0
            while count < REACH and leads(frames, vectors, direction * count, direction * (count + 1)):
                count += 1
            # where all vectors are zero and the camera stands still, nothing can count as moving
            if not count or all(vectors[direction * j][1] for j in range(count + 1)):
                continue
            followed = True
            cams = np.zeros((REACH, 6, 4), np.float32)
            for j in range(count):
                here, there = frames[direction * j][1], frames[direction * (j + 1)][1]
                lens = here["lens"]
                cams[j, :4] = (there["lens"] @ np.linalg.inv(there["place"]) @ here["place"]).T       # its columns
                cams[j, 4] = lens[0, 0], lens[1, 1], lens[0, 2], lens[1, 2]
                cams[j, 5, :2] = shift_step(here, there, *self.size)
            matrices = texture((6, REACH), "RGBA32F", data=gpu.types.Buffer("FLOAT", cams.size, cams.reshape(-1)))
            sh = self.follow_shader()
            sh.bind()
            for j in range(REACH + 1):
                off = direction * j if j <= count else 0
                sh.uniform_sampler("cur%d" % j, frames[off][0])
                sh.uniform_sampler("mv%d" % j, vectors[off][0])
            sh.uniform_sampler("cams", matrices)
            sh.image("dst", self.colour)
            sh.uniform_int("direction", direction)
            sh.uniform_int("count", count)
            self.run(sh)
            self.wait()
        return followed

    def filter(self, frames, p, vectors=None):
        """frames: offset -REACH..REACH -> (texture, camera); vectors: offset -> (texture, whether all zero), for those
        that have them. Gives the filtered middle frame as (h, w, 3) float32."""
        h = self.size[1]
        present = sum(1 << (off + REACH) for off in frames)
        self.warp_all(frames)
        self.followed = self.follow_all(frames, vectors or {})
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
            sh.uniform_sampler("raw", frames[0][0])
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


def shift_step(here, there, w, h):
    """What Cycles leaves out of the Vector pass between two cameras: the movement by a change of lens shift, as (right,
    down) in pixels of a picture of w x h."""
    a, b = here["lens"], there["lens"]
    return -(b[0, 2] - a[0, 2]) * w / 2, (b[1, 2] - a[1, 2]) * h / 2


def camera_moved(a, b):
    """Whether going from camera a to b shows in the Vector pass: moved, turned or zoomed (a lens shift does not)."""
    return (np.abs(a["place"] - b["place"]).max() > 1e-6 or
            np.abs(a["lens"].diagonal()[:2] - b["lens"].diagonal()[:2]).max() > 1e-6)


def leads(frames, vectors, a, b):
    """Whether the vectors lead from frame a to frame b (offsets; see Card.filter for frames and vectors)."""
    if a not in vectors or b not in vectors:
        return False
    here, there = frames[a][1], frames[b][1]
    if here.get("name") != there.get("name"):      # a cut: Cycles wrote them as if the camera stayed the same one
        return False
    # all zero is right while everything pauses before a still camera; before a moving one it is motion blur
    return not (vectors[a][1] or vectors[b][1]) or not camera_moved(here, there)


def start_gpu():
    if not hasattr(gpu, "init"):
        raise Problem("needs Blender 5.2 or newer (tested on 5.3)")
    try:
        gpu.init()
    except Exception as e:          # a machine without a usable card raises here
        raise Problem("no graphics card with compute shaders that this Blender can use: %s" % e) from e


def split(source):
    """(folder, name pattern) of the frames argument. A folder that is there counts as one, whatever its name."""
    folder, name = os.path.split(source)
    if os.path.isdir(source) or not any(c in name for c in "#*?"):
        return source or ".", "*"
    return folder or ".", name


def scan(source):
    """{frame number: path} of the .exr files of a folder, or of a pattern (# for the digits, or * and ?)."""
    folder, name = split(source)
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
        if file[:found.start("number")] == "-":
            raise Problem("negative frame numbers are not supported: %s in %s" % (file, folder))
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


def stamp(path, passes=None):
    """Changes when the frame, its camera file or its passes file is written again."""
    files = [path, sidecar(path)] + ([os.path.join(passes, os.path.basename(path))] if passes else [])
    return tuple((os.stat(p).st_mtime_ns, os.stat(p).st_size) for p in files if os.path.exists(p))


def inside(path, folder):
    """Whether path is the folder or lies in it, also when reached another way (a share, a mapped drive)."""
    path, folder = os.path.realpath(path), os.path.realpath(folder)
    if os.path.normcase(os.path.join(path, "")).startswith(os.path.normcase(os.path.join(folder, ""))):
        return True
    while True:
        if os.path.exists(path) and os.path.isdir(folder) and os.path.samefile(path, folder):
            return True
        parent = os.path.dirname(path)
        if parent == path:
            return False
        path = parent


def ranges(numbers):
    """[1, 2, 3, 7] -> "1-3, 7"."""
    runs = []
    for n in sorted(numbers):
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    return spans(runs)


def spans(runs):
    """[(1, 3), (7, 7)] -> "1-3, 7"."""
    return ", ".join(str(a) if a == b else "%d-%d" % (a, b) for a, b in runs) or "none"


def say(text):
    print("deflicker: " + text, flush=True)


def read_camera(path):
    """{"place": camera to world, "lens": projection}, both 4x4."""
    try:
        with open(path) as f:
            data = json.load(f)
        camera = {k: np.array(data[k], np.float64) for k in ("place", "lens")}
        if any(v.shape != (4, 4) for v in camera.values()):
            raise ValueError("place and lens must be 4x4")
        if "name" in data:
            camera["name"] = data["name"]
    except KeyError as e:
        raise BadCamera("%s has no %s" % (path, e)) from e
    except (OSError, ValueError, TypeError) as e:
        raise BadCamera("%s: %s" % (path, e)) from e
    if camera["lens"][3, 3] != 0:
        raise Problem("%s: only perspective cameras are supported, not orthographic ones" % path)
    return camera


def scene_camera(scene, n, w, h):
    """The camera of frame n as the renderer used it, for a frame of w x h pixels, and which camera it is."""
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
    return {"place": np.array(camera.matrix_world.normalized()), "lens": np.array(lens), "name": camera.name}


def check_scene(scene, w, h):
    r = scene.render
    if r.use_multiview:
        raise Problem("the .blend renders stereo (multi-view), which is not supported")
    if r.use_border and r.use_crop_to_border:
        raise Problem("the .blend crops to a render region, which is not supported")
    wide, high = r.resolution_x * r.resolution_percentage // 100, r.resolution_y * r.resolution_percentage // 100
    if abs(w * high - h * wide) > max(wide, high):
        say("warning: the frames are %dx%d but the .blend renders %dx%d: is this the .blend that rendered them?" %
            (w, h, wide, high))


def read_layers(path):
    """Channels of the first view layer with colour and depth ("Combined.R", "Depth.Z", and "Vector.X", "Emission.R"
    if rendered) -> (h, w) float32, the header entries to copy into the result, what to say about the other layers of
    the file ("" if none), and the name of the view layer."""
    f = oiio.ImageInput.open(path)
    if not f:
        raise OSError(oiio.geterror())
    layers, header, part = {}, [], 0
    try:
        while f.seek_subimage(part, 0):
            spec = f.spec()
            stereo = Problem("%s: stereo (multi-view) frames are not supported" % path)
            if spec.getattribute("view"):
                raise stereo
            names = [name.rsplit(".", 2) for name in spec.channelnames]         # view layer, pass, channel
            if any(len(k) > 1 and k[-2] in ("Combined", "Depth", "Vector", "Emission", "Emit") for k in names):
                if ((spec.x, spec.y, spec.width, spec.height) !=
                        (spec.full_x, spec.full_y, spec.full_width, spec.full_height)):
                    raise Problem("%s is cropped (its data window is not the whole picture), which is not supported" %
                                  path)
                px = f.read_image(part, 0, 0, spec.nchannels, "float")
                if px is None or f.has_error:
                    raise OSError(f.geterror())
                header = header or [(a.name, a.type, a.value) for a in spec.extra_attribs
                                    if a.name in ("chromaticities", "colorInteropID", "PixelAspectRatio")]
                for i, k in enumerate(names):
                    layer = layers.setdefault(k[0] if len(k) > 2 else "", {})
                    if ".".join(k[-2:]) in layer:
                        raise stereo
                    layer[".".join(k[-2:])] = px[..., i]
            part += 1
    finally:
        f.close()
    colour = [name for name, c in layers.items() if all("Combined." + x in c for x in "RGB")]
    if not colour:
        raise Problem("%s has no Combined pass: render with Output > Media Type > Multi-Layer EXR" % path)
    both = [name for name in colour if "Depth.Z" in layers[name]]
    if not both:
        raise Problem("%s has no Depth pass: turn on View Layer > Passes > Data > Depth (Z in older versions) and "
                      "render the frames again" % path)
    others = ", ".join(sorted(set(layers) - {both[0]}))
    return layers[both[0]], header, others and "using view layer %s; ignored: %s" % (both[0], others), both[0]


def vectors(found):
    """(h, w, 4): the movement in pixels, x right and y down, to where the point was in the frame before and to where
    it will be in the next one. None without a Vector pass; all zero with motion blur on, or when all stands still."""
    if not all("Vector." + c in found for c in "XYZW"):
        return None
    # Blender's: X, Y = before - here, Z, W = here - next, y up
    out = np.stack([found["Vector.X"], -found["Vector.Y"], -found["Vector.Z"], found["Vector.W"]], -1)
    np.nan_to_num(out, copy=False, posinf=0, neginf=0)
    np.clip(out, -6e4, 6e4, out=out)                                    # half float on the card
    return out


def own_light(found, colour):
    """Where the (h, w, 3) picture is (nearly) all directly seen emission, which has no grain but may change by itself
    (a screen): (flat indices, how much of the frame's own pixel to keep, those pixels). None without such pixels."""
    name = next((n for n in ("Emission", "Emit") if all(n + "." + c in found for c in "RGB")), None)
    if name is None:
        return None
    glow = np.stack([found[name + "." + c] for c in "RGB"], -1)
    top = colour.max(-1)
    rest = np.abs(colour - glow).max(-1) / np.maximum(top, 1e-6)
    keep = np.clip((OWN_LIGHT[1] - rest) / (OWN_LIGHT[1] - OWN_LIGHT[0]), 0, 1)
    keep[~(glow.max(-1) > .01)] = 0                                     # black, or not a number
    where = np.flatnonzero(keep)
    return (where, keep.reshape(-1)[where, None], np.minimum(colour.reshape(-1, 3)[where], 65504)) if where.size else None


def depth_of(z):
    """A Depth pass cut off at FAR_DEPTH; no depth counts as far away."""
    return np.where(z > 0, np.minimum(z, FAR_DEPTH), FAR_DEPTH)


def shows_else(z, again):
    """Whether two Depth passes of the same size show different things. Not pixel by pixel: where blur, leaves or hair
    mix front and back, the depth of a single pixel is a matter of chance (of most pixels, with much depth of field)."""
    h, w = (s - s % DEPTH_BLOCK for s in z.shape)
    z, again = (depth_of(d[:h, :w]).reshape(h // DEPTH_BLOCK, DEPTH_BLOCK, w // DEPTH_BLOCK, DEPTH_BLOCK)
                for d in (z, again))
    off = ((again < (1 - SAME_DEPTH) * z.min((1, 3), keepdims=True)) |
           (again > (1 + SAME_DEPTH) * z.max((1, 3), keepdims=True)))
    return bool(off.size and off.mean() > DEPTH_OFF)


def load(path, with_camera, redo, passes=None):
    """read_frame, and with --redo once more after a failure: what deletes a camera file must not be a short one (a
    network drive, say)."""
    try:
        return read_frame(path, with_camera, redo, passes)
    except (Problem, MemoryError, BadCamera):
        raise
    except Exception:
        if not redo:
            raise
        time.sleep(AGAIN)
        return read_frame(path, with_camera, redo, passes)


def read_frame(path, with_camera, redo, passes=None):
    """What the card needs of a frame: (h, w, 4) squeezed light and depth; then its alpha (or None), its camera (None
    if it comes from the .blend), header entries, the note of read_layers, its vectors and its own light (see there;
    None without the pass). passes: folder to take those two from. Raises for a damaged frame."""
    found, header, note, layer = read_layers(path)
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
    if passes:
        other = os.path.join(passes, os.path.basename(path))
        try:
            found_in, _, _, layer_in = read_layers(other)
        except Problem:
            raise
        except Exception as e:
            raise BadPasses("%s: %s" % (other, e)) from e
        if found_in["Depth.Z"].shape != z.shape:
            raise Problem("%s is not the size of its frame" % other)
        if layer and layer_in and layer != layer_in:
            raise Problem("%s holds view layer %s, its frame %s: render the passes from the same one" %
                          (other, layer_in, layer))
        if not any(k.startswith(("Vector.", "Emission.", "Emit.")) for k in found_in):
            raise Problem("%s has neither a Vector nor an Emission pass" % other)
        if shows_else(z, found_in["Depth.Z"]):
            raise Problem("%s does not show what its frame shows (the depth differs): is it from another camera, frame "
                          "range or view layer?" % other)
    else:
        found_in = found
    motion, glow = vectors(found_in), own_light(found_in, light)
    light /= 1 + np.maximum(np.maximum(out[..., 0:1], out[..., 1:2]), out[..., 2:3])
    out[..., 3] = depth_of(z)
    alpha = found["Combined.A"].copy() if "Combined.A" in found else None
    return out, alpha, camera, header, note, motion, glow


def write(path, a, header):
    spec = oiio.ImageSpec(a.shape[1], a.shape[0], a.shape[2], "half")
    spec.attribute("compression", "piz")
    for name, kind, value in header:
        spec.attribute(name, kind, value)
    tmp = "%s.%d-%d.part" % (path, os.getpid(), threading.get_ident())     # two runs at once must not share it
    f = oiio.ImageOutput.create(path)
    try:
        if not f or not f.open(tmp, spec):
            raise Problem("cannot write %s: %s" % (path, f.geterror() if f else oiio.geterror()))
        ok = f.write_image(np.ascontiguousarray(a))
        error = f.geterror()
        if not (f.close() and ok):
            raise Problem("cannot write %s: %s" % (path, error or f.geterror()))
        try:
            os.replace(tmp, path)                                     # a file that is there is whole
        except OSError as e:
            raise Problem("cannot replace %s: is it open in another program? (%s)" % (path, e)) from e
    finally:
        if os.path.exists(tmp):                                       # something failed
            f.close()
            os.remove(tmp)


def setting(text, least=0.0):
    value = float(text)
    if not least <= value < float("inf"):                             # also refuses nan
        raise argparse.ArgumentTypeError("must be a number of %g or more, not %s" % (least, text))
    return value


def radius(text):
    return setting(text, .01)                                         # a blur of no size divides by zero


def arguments(argv):
    p = argparse.ArgumentParser(
        prog="blender -b [film.blend] --python deflicker.py --", allow_abbrev=False,
        description="Takes the flicker out of a Cycles animation. Exit code 1: something is damaged or was left out.")
    p.add_argument("frames", help="folder of the EXR frames, or a pattern such as render/shot_####.exr")
    p.add_argument("output", help="folder for the results, which get the names of the frames")
    p.add_argument("--first", type=int, help="first frame to write (default: the first there is)")
    p.add_argument("--last", type=int, help="last frame to write (default: the last there is)")
    p.add_argument("--overwrite", action="store_true", help="make results that are already there again")
    p.add_argument("--passes", metavar="FOLDER",
                   help="take the Vector and Emission passes from the files of the same names in FOLDER")
    p.add_argument("--follow", type=int, metavar="END",
                   help="run beside a render: wait for frames that are not there yet, up to frame END")
    p.add_argument("--redo", action="store_true",
                   help="for render queues, camera .json only: DELETE the .json of a damaged or black frame")
    tune = p.add_argument_group("filter settings (see SETTINGS in the script)")
    for name, value in SETTINGS.items():
        kind = radius if name in ("soft", "span") else setting
        tune.add_argument("--" + name, type=kind, default=value, metavar="X", help="default %g" % value)
    a = p.parse_args(argv)
    for name in ("fine", "move", "like", "limit"):
        if not getattr(a, name + "0") + getattr(a, name + "1") > 0:
            p.error("--%s0 and --%s1 cannot both be 0" % (name, name))
    return a


def main(argv):
    """Returns when everything asked for is written. Raises Problem, or SystemExit(1) if frames are left out."""
    a = arguments(argv)
    follow = a.follow is not None
    from_scene = bool(bpy.data.filepath)
    folder = split(a.frames)[0]
    if from_scene and a.redo:
        raise Problem("--redo works only with camera .json files: run without a .blend")
    if not follow and not os.path.isdir(folder):
        raise Problem("no such folder: %s" % folder)
    if inside(a.output, folder):
        raise Problem("the output folder must not be the folder of the frames, or inside it")
    if a.passes and inside(a.output, a.passes):
        raise Problem("the output folder must not be the --passes folder, or inside it")
    if a.passes and not follow and not os.path.isdir(a.passes):
        raise Problem("no such folder: %s" % a.passes)

    def passed(path):
        if not a.passes:
            return True
        other = os.path.join(a.passes, os.path.basename(path))
        return os.path.exists(other) and os.path.getsize(other) > 0

    unpassed = set()            # following: the frames that are there but for their passes

    def find():
        """The frames that are there: with camera files, one is there when its .json is. Following with --passes,
        its passes file has to be there too."""
        files = scan(a.frames)
        if follow:                              # an empty file is a renderer's placeholder, not a frame yet
            files = {n: p for n, p in files.items() if os.path.exists(p) and os.path.getsize(p)}
        if not from_scene:
            files = {n: p for n, p in files.items() if os.path.exists(sidecar(p))}
        if follow:
            unpassed.clear()
            unpassed.update(n for n, p in files.items() if not passed(p))
        return {n: p for n, p in files.items() if n not in unpassed}

    paths = find()
    if follow:
        told = 0.0
        while not paths and a.first is None:
            if time.time() - told > 60:
                say("waiting for the passes of frames %s in %s" % (ranges(unpassed), a.passes) if unpassed else
                    "waiting for the first frame in %s" % a.frames)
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
        have = sorted(paths)
        gaps = [(low + 1, high - 1) for low, high in zip(have, have[1:]) if high > low + 1]
        if gaps:
            say("gap: frames %s are not there. The frames beside a gap are made from fewer neighbours; once it is "
                "rendered, run again with --overwrite" % spans(gaps))
        wanted = [n for n in sorted(paths)
                  if (a.first is None or n >= a.first) and (a.last is None or n <= a.last)]
    if not len(wanted):
        raise Problem("no frames to write between --first and --last")
    film = range(start, end + 1) if follow else set(paths)

    def need(n):
        return [m for m in range(n - REACH, n + REACH + 1) if m in film]

    if not follow:
        without = {m for n in wanted for m in need(n) if not passed(paths[m])}
        if without:
            raise Problem("no file in %s for frames %s" % (a.passes, ranges(without)))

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
    damaged, left, written, times = {}, [], 0, []       # damaged: frame -> (stamp of the files, unreadable since,
    #                                                                       whether the passes file is at fault)
    # frames with a Vector pass that says something, with one that is all zero, without one, and with one but no frame
    # right before or after
    moving, still, bare, alone = set(), set(), set(), set()
    said = set()

    def once(text):
        if text and text not in said:
            said.add(text)
            say(text)

    def unchanged(m):
        return m in damaged and damaged[m][0] == stamp(paths[m], a.passes)

    def hopeless(m):
        """Not worth waiting for. A camera .json says its frame is finished; without it, and for a passes file, the file
        may be in writing."""
        return (m in paths and unchanged(m) and
                (not (from_scene or damaged[m][2]) or time.time() - damaged[m][1] >= PATIENCE))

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
                        # the stamp from before the read: a file finished during it counts as changed
                        loading[m] = (paths[m], stamp(paths[m], a.passes),
                                      readers.submit(load, paths[m], not from_scene, a.redo, a.passes))
                missing = []
                for m in need(n):
                    if m in textures:
                        continue
                    if m not in loading:
                        missing.append(m)
                        continue
                    path, at, reading = loading.pop(m)
                    try:
                        pixels, alpha, camera, header, note, motion, glow = reading.result()
                    except (Problem, MemoryError):
                        raise
                    except Exception as e:
                        say("damaged frame %d: %s" % (m, e))
                        before = damaged.get(m)
                        since = before[1] if before and before[0] == at else time.time()
                        damaged[m] = at, since, isinstance(e, BadPasses)
                        if a.redo and not isinstance(e, (BadCamera, BadPasses)) and os.path.exists(sidecar(path)):
                            os.remove(sidecar(path))
                            say("removed %s, to have the frame rendered again" % sidecar(path))
                        missing.append(m)
                        continue
                    damaged.pop(m, None)
                    once(note)
                    h, w = pixels.shape[:2]
                    if card is None:
                        if from_scene:
                            check_scene(scene, w, h)
                        card = Card(w, h, motion is not None)
                    elif card.size != (w, h):
                        raise Problem("the frame size changes: frame %d is %dx%d, others are %dx%d" % (m, w, h, *card.size))
                    if from_scene:
                        camera = scene_camera(scene, m, w, h)
                        if bpy.app.autoexec_fail:
                            once("warning: Blender did not run a Python script of the .blend (%s): if this moves the "
                                 "camera, run again with -y" % bpy.app.autoexec_fail_message)
                    if glow is not None:
                        once("using the Emission pass")
                    if motion is None:
                        bare.add(m)
                    else:
                        empty = not motion.any()
                        (still if empty else moving).add(m)
                        card.vectors = True
                        motion = card.upload(motion, "RGBA16F"), empty
                    textures[m] = card.upload(pixels), camera, alpha, header, path, motion, glow
                if not missing or not follow or any(hopeless(m) for m in missing):
                    break
                if time.time() - told > 60:
                    behind = unpassed.intersection(missing)
                    if behind:
                        say("waiting for the passes of frames %s in %s (for frame %d)" % (ranges(behind), a.passes, n))
                    if len(behind) < len(missing):
                        say("waiting for frames %s (for frame %d)" % (ranges(set(missing) - behind), n))
                    told = time.time()
                time.sleep(3)
                waited += 3
            if done(n):
                skipped += 1
                continue
            if missing:
                left.append(n)
                continue
            _, _, alpha, header, path, _, glow = textures[n]
            target = os.path.join(a.output, os.path.basename(path))
            sources = [path] + ([os.path.join(a.passes, os.path.basename(path))] if a.passes else [])
            if os.path.exists(target) and any(os.path.samefile(target, s) for s in sources):
                raise Problem("%s is one of the frames under another path: give another output folder" % target)
            frame = card.filter({m - n: textures[m][:2] for m in need(n)}, settings,
                                {m - n: textures[m][5] for m in need(n) if textures[m][5] is not None})
            if card.followed:
                once("using the Vector pass")
            if textures[n][5] is not None and not {n - 1, n + 1}.intersection(need(n)):
                alone.add(n)
            if glow is not None:
                where, keep, own = glow
                flat = frame.reshape(-1, 3)
                flat[where] += keep * (own - flat[where])
            if alpha is not None:
                frame = np.dstack([frame, alpha])
            while len(writing) > 3:
                writing.pop(0).result()
            writing.append(writers.submit(write, target, frame, header))
            written += 1
            now = time.time()
            times.append(now - clock - waited)
            clock = now
            say("frame %d, %.2f s" % (n, times[-1]))
        for w in writing:
            w.result()
    if len(times) > 6:
        say("%.3f s a frame once running" % np.mean(times[3:]))
    if moving or still:                                 # there is a Vector pass: say where it could not be used
        if bare:
            say("Vector pass missing on frames %s: what moves on its own is not followed there" % ranges(bare))
        if not moving:
            say("Vector pass empty on all frames: was motion blur on?")
        if alone:
            say("Vector pass not used on frames %s: neither the frame before nor the one after is there" %
                ranges(alone))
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
