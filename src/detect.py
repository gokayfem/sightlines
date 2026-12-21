import cv2
import numpy as np
import onnxruntime as ort


class Detector:
    def __init__(self, path="models/rf.onnx", threads=4, threshold=0.51):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.model = ort.InferenceSession(
            path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.anchors = {}
        self.threshold = threshold

    def __call__(self, img, scale=1.0, lift=False):
        h, w = img.shape[:2]
        if scale != 1:
            img = cv2.resize(img, (round(w * scale), round(h * scale)))
            h, w = img.shape[:2]
        if lift:
            img = cv2.convertScaleAbs(img, alpha=1.51, beta=8.0)
        if (h, w) not in self.anchors:
            points = []
            for a in (8, 16, 32):
                y, x = np.mgrid[: (h + a - 1) // a, : (w + a - 1) // a].reshape(2, -1)
                pts = np.stack([x + 0.5, y + 0.5], 1).repeat(2, 0) * a
                sizes = np.tile(
                    ({8: 16, 16: 64, 32: 256}[a]) * np.array([[1], [2]]), (len(x), 1)
                )
                points.append(np.concatenate([pts, sizes], 1))
            self.anchors[h, w] = np.vstack(points).astype("f")
        x = cv2.dnn.blobFromImage(img, 1.0, (w, h), (104, 117, 123))
        l, c, m = self.model.run(None, {"input": x})
        ok = c[0, :, 1] >= self.threshold
        p = self.anchors[h, w][ok]
        wh = p[:, 2:]
        pt = p[:, :2]
        delta = l[0, ok]
        scores = c[0, ok, 1]
        sizes = wh * np.exp(delta[:, 2:] * 0.2)
        corner = pt + delta[:, :2] * wh * 0.1 - 0.5 * sizes
        boxes = np.hstack([corner, sizes])
        marks = (
            m[0, ok].reshape(-1, 5, 2) * wh[:, None, :] * 0.1 + pt[:, None, :]
        ).reshape(-1, 10)
        keep = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), self.threshold, 0.33)
        if len(keep) == 0:
            return np.empty((0, 15), "f")
        return np.hstack((boxes / scale, marks / scale, scores[:, None]))[keep]
