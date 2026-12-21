"""Batched Metal implementation of two Open Model Zoo models, via their original IR."""

import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import cv2
import mlx.core as mx
import numpy as np
from mlx.nn import MaxPool2d


class Network:
    def __init__(self, model):
        root = ET.parse(model + ".xml")
        blob = Path(model + ".bin").read_bytes()
        sources = defaultdict(list)
        for a in root.find("edges"):
            sources[int(a.get("to-layer"))].append(
                (int(a.get("to-port")), int(a.get("from-layer")))
            )
        self.plan = []
        self.tables = {}
        for item in sorted(root.find("layers"), key=lambda v: int(v.get("id"))):
            i = int(item.get("id"))
            kind = item.get("type")
            prop = item.find("data")
            p = {} if prop is None else prop.attrib
            src = [k for _, k in sorted(sources[i])]
            if kind == "Const":
                if p["element_type"] != "f32":
                    continue
                shape = tuple(map(int, p["shape"].split(",")))
                v = np.frombuffer(
                    blob,
                    dtype="<f4",
                    offset=int(p["offset"]),
                    count=int(p["size"]) // 4,
                ).reshape(shape)
                if len(shape) == 4:
                    v = v.transpose(0, 2, 3, 1)
                self.tables[i] = mx.array(v.copy()).astype(mx.float16)
            else:
                shape = tuple(int(d.text) for d in item.findall("output/port/dim"))
                if kind == "Convolution":
                    p = (
                        int(p["strides"].split(",")[0]),
                        int(p["pads_begin"].split(",")[0]),
                    )
                if kind == "MatMul":
                    assert p["transpose_b"] == "true"
                self.plan.append((i, item.get("name"), kind, p, src, shape))
        mx.eval(*self.tables.values())

    def __call__(self, inputs):
        a = self.tables.copy()
        out = {}
        for i, name, kind, p, src, shape in self.plan:
            if kind == "Parameter":
                a[i] = inputs[name]
                continue
            x = a[src[0]]
            if kind == "Result":
                out[name] = x
                continue
            if kind == "ReLU":
                y = mx.maximum(x, 0)
            elif kind == "Add":
                y = x + a[src[1]]
            elif kind == "Multiply":
                y = x * a[src[1]]
            elif kind == "Subtract":
                y = x - a[src[1]]
            elif kind == "MatMul":
                y = x @ a[src[1]].T
            elif kind == "Convolution":
                y = mx.conv2d(x, a[src[1]], stride=p[0], padding=p[1])
            elif kind == "MaxPool":
                pad = 2 * (shape[2] - 1) + 3 - x.shape[1]
                y = MaxPool2d(3, 2)(
                    mx.pad(
                        x,
                        [(0, 0), (0, pad), (0, pad), (0, 0)],
                        constant_values=-65504.0,
                    )
                )
            elif kind == "Concat":
                y = mx.concatenate([a[j] for j in src], axis=-1)
            elif kind == "StridedSlice":
                y = x
            elif kind in ("Squeeze", "Unsqueeze", "Reshape"):
                if x.ndim == 4 and x.shape[1] > 1:
                    x = x.transpose(0, 3, 1, 2)
                y = x.reshape((x.shape[0], *shape[1:]))
                if len(shape) == 4:
                    y = y.transpose(0, 2, 3, 1)
            else:
                raise ValueError(kind)
            a[i] = y
        return out


class Eyes:
    def __init__(self):
        self.head = Network("models/head-pose-estimation-adas-0001")
        self.eye = Network("models/gaze-estimation-adas-0002")
        self.run = mx.compile(self._forward)
        self.rx, self.ry = np.meshgrid(
            (np.arange(60, dtype="f") - 29.5) / 60.0,
            (np.arange(60, dtype="f") - 29.5) / 60.0,
        )

    def _forward(self, ims):
        x = ims.astype(mx.float16)
        h = self.head({"data": x[0]})
        head = mx.concatenate([h[k] for k in ["fc_y", "fc_p", "fc_r"]], 1)
        eye = self.eye(
            {"left_eye_image": x[1], "right_eye_image": x[2], "head_pose_angles": head}
        )
        return mx.concatenate([head, next(iter(eye.values()))], axis=-1).astype(
            mx.float32
        )

    def imageCrops(self, frame, bb, eyeScale=0.7):
        # Image-left eye first, BGR pixels. Use the same frame for the head and both eyes.
        x, y, w, h = bb[:, :4].T
        size = np.maximum(w * 1.15, h * 1.13)
        side = np.maximum(
            np.hypot(bb[:, 4] - bb[:, 6], bb[:, 5] - bb[:, 7]) * eyeScale, 0.288 * w
        )
        sizes = np.concatenate((size, side, side))[:, None, None]
        cx = np.concatenate((x + 0.51 * w, bb[:, 4], bb[:, 6]))[:, None, None]
        cy = np.concatenate((y + 0.528 * h, bb[:, 5], bb[:, 7]))[:, None, None]
        u = cx + sizes * self.rx
        v = cy + sizes * self.ry
        pixels = cv2.remap(
            frame,
            u.reshape(-1, 60),
            v.reshape(-1, 60),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return pixels.reshape(3, len(bb), 60, 60, 3)

    def predict(self, pix):
        return np.asarray(self.run(mx.array(pix)))
