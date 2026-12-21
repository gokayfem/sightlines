"""Validate the rendered sample, numeric records, and audiovisual timing."""

import json
import subprocess as sp
from pathlib import Path

import numpy as np

with np.load("cache/records.npz", allow_pickle=False) as archive:
    assert len(archive.files) == 660
    sizes = []
    for i in range(660):
        rows = archive[f"arr_{i}"]
        assert rows.ndim == 2 and rows.shape[1] == 17
        assert 0 < len(rows) <= 100 and np.isfinite(rows).all()
        assert len(np.unique(rows[:, 0])) == len(rows)
        np.testing.assert_allclose(
            np.linalg.norm(rows[:, 9:12], axis=1), 1.0, atol=0.00001
        )
        sizes.append(len(rows))
print("Estimates per frame, min / median / max", np.percentile(sizes, [0, 50, 100]))
for title, width in [("Sightlines-4K", 3840), ("Sightlines", 1920)]:
    movie = Path("dist") / (title + ".mp4")
    streams = json.loads(
        sp.check_output(
            ["ffprobe", "-v", "error", "-of", "json", "-show_streams", str(movie)]
        )
    )["streams"]
    video, audio = streams[:2]
    assert video["width"] == width and video["height"] == width * 9 // 16
    assert int(video["nb_frames"]) == 660 and video["r_frame_rate"] == "25/1"
    assert video["codec_name"] == "h264" and audio["codec_name"] == "aac"
    assert audio["channels"] == 2 and audio["sample_rate"] == "48000"
    assert all(
        abs(float(stream["duration"]) - 26.4) < 0.01 for stream in (video, audio)
    )
    sp.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(movie),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0",
            "-f",
            "null",
            "-",
        ],
        check=True,
    )
    print("Decoded", movie)
