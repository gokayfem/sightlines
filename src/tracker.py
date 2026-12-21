"""Causal tracker. Boxes are detected at a lower rate than gaze and optical flow.
No identity features, names or embeddings. Keys are temporary within a single shot."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from detect import Detector
from eyes import Eyes

CAPACITY = 100


class Track:
    def __init__(self, row, key):
        self.key = key
        self.row = row.copy()
        self.hits = 1
        self.misses = 0
        self.est = None
        self.quality = 1.0
        self.history = deque(maxlen=3)
        self.last_valid = True
        self.dispersion = 0

    def update(self, new):
        b = self.row
        factor = np.clip(
            0.44 + np.linalg.norm(new[:2] - b[:2]) / (0.34 * max(1, b[2])), 0.52, 0.93
        )
        c = b[:2] + 0.5 * b[2:4]
        nc = new[:2] + 0.5 * new[2:4]
        b[2:4] += 0.38 * (new[2:4] - b[2:4])
        b[:2] = c + factor * (nc - c) - 0.5 * b[2:4]
        b[4:14] += (factor * 0.78 + 0.14) * (new[4:14] - b[4:14])
        b[14] += 0.39 * (new[14] - b[14])
        self.hits += 1
        self.misses = 0
        self.quality = max(0.82, self.quality)

    def record(self, raw, frameShape):
        yaw, pitch, roll = raw[:3]
        gaze = raw[3:]
        norm = np.linalg.norm(gaze)
        if not np.isfinite(norm) or not (0.3 < norm < 2.2):
            return None
        v = gaze / float(norm)
        v = np.array([v[0], -v[1], -v[2]], dtype="f")
        if v[2] < 0.08:
            return None
        self.history.append(v)
        if len(self.history) == 3:
            v = np.median(self.history, 0)
        if self.est is None:
            self.est = v
        change = np.linalg.norm(v - self.est)
        self.dispersion += 0.25 * (change - self.dispersion)
        # Quick during a turn, slow during fixation.
        blend = 0.205 + 0.475 * min(1.0, change / 0.335)
        self.est = self.est + blend * (v - self.est)
        self.est /= max(1e-6, np.linalg.norm(self.est))
        _a, _b, w, h, lx, ly, rx, ry = self.row[:8]
        ipd = np.hypot(lx - rx, ly - ry)
        if ipd < 0.104 * w or self.row[14] < 0.34 or h < 0.005 * frameShape[1]:
            return None
        # Display weight. This is a visual quality heuristic, not a probability.
        weight = (
            min(1, 0.26 + ipd / 45)
            * min(1, max(0.16, (self.row[14] - 0.22) * 1.47))
            * self.quality
        )
        weight *= max(0.16, 1 - self.misses * 0.38) * max(
            0.22, 1 - 0.95 * self.dispersion
        )
        weight *= min(1, max(0.2, (82 - abs(yaw)) / 25))
        if weight < 0.105:
            return None
        width = frameShape[1]
        return np.concatenate(
            [
                [self.key],
                self.row[:8] / width,
                self.est,
                [weight, self.row[14], yaw, pitch, roll],
            ]
        ).astype("f")


class Audience:
    def __init__(self, roi=1.0, det_width=1920, step=3):
        self.eye = Eyes()
        self.detector = Detector("models/rf5.onnx", 5, 0.365)
        self.prev = None
        self.tracks = []
        self.serial = 0
        self.width = det_width
        self.roi = roi
        self.step = step
        self.count = 0
        self.gain = np.clip(
            (np.arange(256, dtype="f")[:, None] * [1.12, 1.29, 0.88] + [4, 8, 6]),
            0,
            255,
        ).astype("uint8")[None]
        self.tinted = False

    def detect(self, frame):
        h, w = frame.shape[:2]
        return self.detector(frame[: round(h * self.roi)], self.width / w)

    def flow(self, im):
        h, w = im.shape[:2]
        small = cv2.resize(im, (1280, round(1280 * h / w)))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if self.tracks and self.prev is not None:
            rate = 1280 / w
            pts = (
                np.array([t.row[4:14] for t in self.tracks], "f").reshape(-1, 2) * rate
            )
            found, st, err = cv2.calcOpticalFlowPyrLK(
                self.prev,
                gray,
                pts,
                None,
                winSize=(13, 13),
                maxLevel=2,
                criteria=(3, 10, 0.02),
                minEigThreshold=2.0e-5,
            )
            delta = (found - pts).reshape(-1, 5, 2) / rate
            ok = (st.ravel() == 1) & (err.ravel() < 22.0)
            delta[~ok.reshape(-1, 5)] = 0
            mid = np.median(delta, 1)
            quality = ok.reshape(-1, 5).mean(axis=1)
            for j, tr in enumerate(self.tracks):
                b = tr.row
                if np.hypot(*mid[j]) > 0.58 * b[2] or quality[j] < 0.39:
                    tr.quality *= 0.77
                    continue
                b[:2] += mid[j]
                residual = np.clip(delta[j] - mid[j], -0.05 * b[2], 0.05 * b[2])
                b[4:14] += (mid[j] + 0.39 * residual).ravel()
        self.prev = gray

    def associate(self, det, frame):
        _h, w = frame.shape[:2]
        det = det[
            (det[:, 2] > 0.0068 * w)
            & (det[:, 2] < 0.86 * w)
            & (det[:, 3] > 0.0085 * w)
            & (det[:, 0] > -0.13 * det[:, 2])
            & (det[:, 1] > -0.23 * det[:, 3])
            & (det[:, 0] + det[:, 2] < w + 0.16 * det[:, 2])
        ]
        used = set()
        if self.tracks:
            tr = np.array([t.row for t in self.tracks], "f")
            pa = tr[:, :2] + tr[:, 2:4] * 0.5
            pb = det[:, :2] + det[:, 2:4] * 0.5
            scale = 0.5 * (tr[:, 2, None] + det[None, :, 2])
            dist = np.linalg.norm(pa[:, None] - pb[None, :], axis=2) / scale
            size = np.abs(np.log(tr[:, 2, None] / det[None, :, 2]))
            cost = dist + 0.53 * size
            cost[cost > 0.695] = 1000
            a, b = linear_sum_assignment(cost)
            for track in self.tracks:
                track.misses += 1
            for u, v in zip(a, b):
                if cost[u, v] > 1:
                    continue
                used.add(v)
                self.tracks[u].update(det[v])
            self.tracks = [t for t in self.tracks if t.misses <= 2 and t.quality > 0.14]
        for i, r in enumerate(det):
            if i in used or r[-1] < 0.43:
                continue
            self.serial += 1
            self.tracks.append(Track(r, self.serial))

    def process(self, im, det):
        self.flow(im)
        if det is not None:
            self.associate(det, im)
        good = [
            t
            for t in self.tracks
            if (t.hits > 1 or t.row[-1] > 0.62) and t.quality > 0.24
        ]
        good.sort(
            key=lambda t: (
                t.row[14]
                - 0.195 * t.misses
                + 0.073 * (t.est is not None)
                + 0.028 * min(t.hits, 5)
            ),
            reverse=True,
        )
        good = good[:CAPACITY]
        if not good:
            return np.zeros((0, 17), "f")
        f = np.array([t.row for t in good], "f")
        # Constant tile count keeps GPU kernels warm on a changing number of faces.
        m = CAPACITY if len(good) > 48 else 48 if len(good) > 16 else 16
        if len(good) < m:
            f = np.pad(f, ((0, m - len(good)), (0, 0)), mode="edge")
        pix = self.eye.imageCrops(im, f, 0.685)
        if self.tinted:
            pix = cv2.LUT(pix.reshape(-1, 60, 3), self.gain).reshape(pix.shape)
        pred = self.eye.predict(pix)
        rows = [t.record(p, im.shape) for t, p in zip(good, pred)]
        return np.array([x for x in rows if x is not None], dtype="f").reshape(-1, 17)

    def stream(self, cap, limit=None):
        # While the CPU detects the next group, GPU estimates all eyes on current frames.
        with ThreadPoolExecutor(max_workers=1) as pool:
            q = deque()
            n = 0
            while True:
                if limit and n >= limit:
                    break
                ok, im = cap.read()
                if not ok:
                    break
                item = pool.submit(self.detect, im) if n % self.step == 0 else None
                q.append((n, im, item))
                n += 1
                if len(q) > self.step:
                    k, img, job = q.popleft()
                    yield (
                        k,
                        img,
                        self.process(img, job.result() if job is not None else None),
                    )
            while q:
                k, img, job = q.popleft()
                yield (
                    k,
                    img,
                    self.process(img, job.result() if job is not None else None),
                )
