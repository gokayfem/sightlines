"""Render our measured frame records at delivery resolution, with no second tracking pass."""

import argparse
import subprocess as sp
import time

import cv2
import numpy as np

from graphics import Scope

ap = argparse.ArgumentParser()
ap.add_argument("--source", default="footage/40772168.mp4")
ap.add_argument("--data", default="cache/records.npz")
ap.add_argument("--width", default=3840, type=int)
ap.add_argument("--out", default="cache/graded.mp4")
args = ap.parse_args()
v = cv2.VideoCapture(args.source)
cv2.setNumThreads(3)
w = args.width
h = round(9 * w / 16)
fps = v.get(cv2.CAP_PROP_FPS)
ctx = Scope(w, h)
length = int(v.get(cv2.CAP_PROP_FRAME_COUNT))
tracks = np.load(args.data)
assert len(tracks.files) == length
p = sp.Popen(
    [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-s",
        f"{w}x{h}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-vf",
        "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
        "-c:v",
        "h264_videotoolbox",
        "-allow_sw",
        "1",
        "-b:v",
        "64M" if w >= 3000 else "21M",
        "-g",
        str(round(fps)),
        "-profile:v",
        "high",
        "-color_trc",
        "bt709",
        "-color_primaries",
        "bt709",
        "-colorspace",
        "bt709",
        "-movflags",
        "+faststart",
        args.out,
    ],
    stdin=sp.PIPE,
)
start = time.perf_counter()
for k in range(length):
    ok, im = v.read()
    if not ok:
        raise RuntimeError("decode stopped")
    a = tracks["arr_" + str(k)]
    ctx.draw(im, a, k / fps, True)
    p.stdin.write(ctx.pixels().data)
    if k % 75 == 0:
        print(k, round((k + 1) / (time.perf_counter() - start), 1), flush=True)
p.stdin.close()
assert p.wait() == 0
print("Done", length, flush=True)
