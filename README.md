# Sightlines

**Where are 100 people looking?** Watch the cyan arrows at the start. Around 20 seconds in, a wave of orange moves through the audience.

[Watch in 1080p](https://v3b.fal.media/files/b/0ab74ce8/BhtlQ1edlJLZkA3EA168v_Sightlines.mp4) · [Watch in 4K](https://v3b.fal.media/files/b/0ab74ce9/iq4fv4rQoHL4KxLnIbA10_Sightlines-4K.mp4) · [Download the 720p demo](https://raw.githubusercontent.com/gokayfem/sightlines/main/docs/demo.mp4)

[![Sightlines showing 100 simultaneous gaze estimates over a seated audience, with an eye close-up and a direction histogram](docs/sightlines.jpg)](https://v3b.fal.media/files/b/0ab74ce8/BhtlQ1edlJLZkA3EA168v_Sightlines.mp4)

Sightlines estimates gaze direction from a moving crowd on Apple Silicon. The interactive player analyzes the original movie as it runs. Click a face to see the eye crops change as the person turns. Press **V** to compare the overlay with the original.

## Try it

Tested on an Apple M4 Mac with Python 3.12. The player uses MLX, Metal, OpenGL 4.1, GLFW and the macOS Helvetica Neue and Menlo fonts. Use a local desktop session. Allow about 2 GB for the environment and assets, plus room for video exports.

```sh
git clone https://github.com/gokayfem/sightlines.git
cd sightlines
./Sightlines.command
```

The launcher creates a virtual environment, installs dependencies and retrieves the example video and model weights. The downloads are checked against [assets.json](assets.json). The player runs locally after setup. You can also double-click `Sightlines.command` in Finder.

| Control | Action |
| --- | --- |
| Click a face | Follow that track in the eye detail view |
| A | Resume automatic selection |
| Space | Pause or resume |
| V | Switch between source and visualization |
| Esc or Q | Close |

### Use your own 16:9 footage

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python fetch.py --models-only
.venv/bin/python src/live.py --video /path/to/movie.mp4
```

Use a steady shot with visible eyes. The example scans the upper 61% of the frame because the remaining area contains the audience's legs and the floor. Other videos default to the whole frame. Set `--top 0.75` to scan only the upper three quarters. On slower hardware, try `--detector-width 1536 --stride 4`. The custom grade and automatic close-up sequence were designed for this audience shot.

## Reading the view

- **Rings** mark the estimated midpoint between the eyes. Each arrow is the image-plane projection of a 3D gaze vector. It gets shorter when the estimate points toward the camera.
- **Amber** means more than 10° toward screen-left. **White** is within 10° of center. **Turquoise** means more than 10° toward screen-right. Directions are relative to the image.
- **The curve** shows a smoothed distribution of horizontal gaze angles from −70° to +70°. The percentages include all displayed estimates. Counts and percentages refresh about six times a second for readability. Arrows update every frame.
- **The inset** magnifies the selected eye region. The signed angle is estimated gaze yaw. Track numbers are temporary within a shot.

The model can miss or misread small, dark, blurred and occluded faces. A head turn, a blink or glasses can throw off the estimate. The system does not determine the object being viewed, attention, intention or identity. The example has no ground-truth gaze labels. Use it as a visualization, and avoid decisions about individual people.

## Pipeline

1. **Detect** · [RetinaFace](https://github.com/yakhyo/retinaface-pytorch) MobileNet 0.50 runs on the CPU with ONNX Runtime every third frame. A three-frame queue overlaps detection with rendering.
2. **Track** · Pyramidal Lucas–Kanade optical flow propagates facial landmarks. A gated assignment of positions and sizes associates detections. Weak and missing tracks fade. No face embeddings are used.
3. **Estimate** · The [head pose](https://docs.openvino.ai/2023.3/omz_models_model_head_pose_estimation_adas_0001.html) and [gaze](https://docs.openvino.ai/2023.3/omz_models_model_gaze_estimation_adas_0002.html) networks run as batched FP16 convolutions in MLX. The second model takes the two eye crops and head angles. The IR reader in `src/eyes.py` implements the operations used by these two specific model files.
4. **Stabilize** · A short median filter and an adaptive blend damp jitter while responding to turns. A quality heuristic sets brightness. It is separate from the angle and has no probability interpretation.
5. **Draw** · Custom GLSL renders signed-distance arrowheads, iris markers, pulses, the eye magnifier, and a density field. A glyph atlas keeps the text sharp. The archive records numeric estimates only when requested.
6. **Score** · The offline soundtrack is synthesized with NumPy and SciPy. The fraction looking left affects the stereo panning of the high notes. The interactive player is silent.

## Measured performance

The [M4 benchmark](docs/m4.json) used 3840 × 2160 input at 25 fps and a 1920 × 1080 offscreen target. Across all 660 frames, processing averaged **28.1 fps**. Median frame time after warm-up was **35.6 ms** and the 95th percentile was **40.5 ms**. This includes decoding, detection, tracking, inference and GPU rendering through `glFinish`. It excludes initial model loading, display refresh, disk writes and video encoding. The 4K film was rendered offline.

The tracker is capped at 100 estimates per frame. This run produced **91 to 100**, with a median of **97**. It reached 100 on **33 frames**. These are counts of model estimates. They do not measure gaze accuracy or count unique people across time.

```sh
.venv/bin/python src/live.py --smoke
.venv/bin/python src/live.py --benchmark
```

## Reproduce the film

Install FFmpeg with H.264 VideoToolbox and libx264 support. From the project root, after setup, run the following.

```sh
.venv/bin/python fetch.py
./render.sh
.venv/bin/python verify.py
```

This records the time series to `cache/records.npz`, renders the original 26.4-second example at 4K, synthesizes the score and creates two MP4s in `dist/`. The cues in the score and titles are specific to the example. The live player does not need the archive.

## Credits

Footage by **Kuiyibo Campos**, [Audience Applauding During Live Performance](https://www.pexels.com/video/audience-applauding-during-live-performance-40772168/) on Pexels. See the [Pexels license](https://www.pexels.com/license/). Original footage and network weights are retrieved from the upstream providers. Their respective terms apply.

The distance primitives in [src/sdf.glsl](src/sdf.glsl) come from [Shader Skills](https://github.com/gokayfem/shader-skills) with credit to Inigo Quilez. See the [included license](src/Shader-Skills-LICENSE).
