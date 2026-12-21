"""Sightlines. Live, causal inference, independent of the film or exported tracks."""

import argparse
import json
import time
from pathlib import Path

import cv2
import moderngl as gl
import numpy as np

from graphics import Scope
from tracker import Audience

clock = time.perf_counter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--video", default="footage/40772168.mp4", help="16:9 input movie"
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Time decode through completed GPU frames. Does not pace to the movie clock.",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Save observed numeric estimates to cache/records.npz",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Hidden window, exercise controls and stop after 70 frames",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--detector-width", type=int, default=2048)
    parser.add_argument(
        "--top",
        type=float,
        default=None,
        help="Fraction of frame height to scan, anchored at the top",
    )
    args = parser.parse_args()
    if args.stride < 1 or args.width < 64 or args.detector_width < 64:
        parser.error("Choose a positive frame stride and widths of at least 64.")
    if args.limit is not None and args.limit < 1:
        parser.error("Limit must be positive.")
    if args.top is not None and not (0 < args.top <= 1):
        parser.error("Use a fraction from 0 to 1 for --top.")
    demo = Path(args.video).name == "40772168.mp4"
    top = (0.61 if demo else 1.0) if args.top is None else args.top
    cv2.setNumThreads(3)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError("Input movie could not be opened.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if abs(cap.get(3) / cap.get(4) - 16 / 9) > 0.006:
        raise ValueError("Please use a 16:9 input.")
    width = args.width
    height = round(width * 9 / 16)
    agent = Audience(top, args.detector_width, args.stride)
    agent.tinted = demo
    window = None
    state = {"pause": False, "show": True, "key": None, "dirty": True, "rows": []}
    if args.benchmark:
        scope = Scope(width, height)
    else:
        import glfw

        assert glfw.init(), "GLFW needs a Mac desktop session"
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 4)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 1)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, glfw.TRUE)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE if args.smoke else glfw.TRUE)
        window = glfw.create_window(
            1280,
            720,
            "SIGHTLINES     /     click a face to follow      ·      SPACE pause      ·      V vectors      ·      A auto      ·      ESC close",
            None,
            None,
        )
        assert window
        glfw.set_window_aspect_ratio(window, 16, 9)
        glfw.make_context_current(window)
        glfw.swap_interval(0)
        ctx = gl.create_context(require=330)
        scope = Scope(*glfw.get_framebuffer_size(window), ctx, ctx.screen)

        def click(win, button, action, mod):
            rows = state["rows"]
            if not len(rows) or action != glfw.PRESS:
                return
            pos = np.array(glfw.get_cursor_pos(win)) / glfw.get_window_size(win)[0]
            d = np.linalg.norm((rows[:, 5:7] + rows[:, 7:9]) * 0.5 - pos, axis=1)
            state["key"] = int(rows[d.argmin(), 0]) if d.min() < 0.048 else None
            state["dirty"] = True

        def key(win, k, code, action, mods):
            if action != glfw.PRESS:
                return
            if k in [glfw.KEY_ESCAPE, glfw.KEY_Q]:
                glfw.set_window_should_close(win, True)
            if k == glfw.KEY_SPACE:
                state["pause"] = not state["pause"]
            if k == glfw.KEY_V:
                state["show"] = not state["show"]
            if k == glfw.KEY_A:
                state["key"] = None
            state["dirty"] = True

        glfw.set_mouse_button_callback(window, click)
        glfw.set_key_callback(window, key)
    measurements = []
    counts = []
    records = []
    print("Device", scope.ctx.info["GL_RENDERER"], flush=True)
    print(
        "Press Esc to close. Space pauses, V toggles overlay, A returns to automatic focus.",
        flush=True,
    )
    running = True
    while running:
        scope.reset()
        last = clock()
        epoch = None
        for k, im, rows in agent.stream(cap, 70 if args.smoke else args.limit):
            if epoch is None:
                epoch = clock()
            state["rows"] = rows
            if window:
                glfw.poll_events()
                if glfw.window_should_close(window):
                    running = False
                    break
                if args.smoke:
                    if k in (12, 20):
                        key(window, glfw.KEY_V, 0, glfw.PRESS, 0)
                    if k == 27:
                        state["key"] = int(rows[25, 0])
                    if k == 45:
                        key(window, glfw.KEY_A, 0, glfw.PRESS, 0)
            pending = True
            while pending or state["pause"]:
                if window and glfw.window_should_close(window):
                    break
                if window:
                    sw, sh = glfw.get_framebuffer_size(window)
                    scope.output.viewport = (0, 0, sw, sh)
                if pending or state["dirty"]:
                    state["dirty"] = False
                    scope.draw(im, rows, k / fps, False, state["show"], state["key"])
                    if window:
                        lag = epoch + k / fps - clock()
                        if lag > 0.0003 and not args.smoke:
                            time.sleep(lag)
                        glfw.swap_buffers(window)
                    else:
                        scope.ctx.finish()
                pending = False
                if state["pause"]:
                    start = clock()
                    glfw.wait_events_timeout(0.025)
                    epoch += clock() - start
            now = clock()
            measurements.append(now - last)
            last = now
            counts.append(len(rows))
            if args.record:
                records.append(rows)
            if args.benchmark and k % 150 == 149:
                print(
                    "Frames",
                    k + 1,
                    "rate",
                    round(1 / np.mean(measurements[-140:]), 2),
                    flush=True,
                )
        if args.benchmark or args.limit or args.smoke or args.record or not running:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        agent.prev = None
        agent.tracks = []
        agent.serial = 0
        state["key"] = None
    cap.release()
    if window:
        glfw.destroy_window(window)
        glfw.terminate()
    if args.benchmark and measurements:
        times = np.array(measurements)
        steady = times[15:] if len(times) > 15 else times
        report = {
            "device": scope.ctx.info["GL_RENDERER"],
            "input": args.video,
            "output": [width, height],
            "input_fps": fps,
            "measured_frames": len(times),
            "throughput_fps": 1.0 / float(np.mean(times)),
            "warm_fps": 1.0 / float(np.mean(steady)),
            "steady_ms_median_p95": [
                float(x) for x in np.percentile(steady, [50, 95]) * 1e3
            ],
            "counts_min_median_max": [
                int(x) for x in np.percentile(counts, [0, 50, 100])
            ],
            "frames_at_100": counts.count(100),
            "method": "Local file decode, pipelined detection, optical flow, batched head and eye inference, OpenGL overlays with glFinish. Excludes startup, display vsync, export and disk recording. Warm statistics omit 15 frames.",
        }
        print(json.dumps(report, indent=2))
        Path("cache").mkdir(exist_ok=True)
        Path("cache/benchmark.json").write_text(json.dumps(report, indent=2))
    if args.record:
        Path("cache").mkdir(exist_ok=True)
        np.savez_compressed("cache/records.npz", *records)


if __name__ == "__main__":
    main()
