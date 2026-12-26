"""Find people in a video with D-FINE-X, looking at the whole picture and at three enlarged parts of it."""
import hashlib
import pickle
import time as clock
from pathlib import Path

import cv2
import numpy as np
import openvino as ov

HERE = Path(__file__).resolve().parent
SIZE = 640
# left, top, right, bottom as shares of the picture: everything, then three overlapping parts where people look small
PARTS = [(0, 0, 1, 1), (0, 0.12, 0.40, 0.66), (0.30, 0.12, 0.70, 0.66), (0.60, 0.12, 1, 0.66)]


def overlap(a, b):
    """Intersection over union for every pair of boxes."""
    a, b = np.asarray(a).reshape(-1, 4), np.asarray(b).reshape(-1, 4)
    corner1, corner2 = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.clip(corner2 - corner1, 0, None).prod(2)
    return shared / ((a[:, 2:] - a[:, :2]).prod(1)[:, None] + (b[:, 2:] - b[:, :2]).prod(1)[None] - shared + 1e-9)


class Detector:
    def __init__(self, path=HERE / "models" / "dfine_x.onnx"):
        core = ov.Core()
        model = core.read_model(str(path))
        model.reshape([1, 3, SIZE, SIZE])
        self.model = core.compile_model(model, "CPU", {"PERFORMANCE_HINT": "THROUGHPUT"})

    def many(self, frames, minimum=0.2):
        """[(number, frame)] in, {number: (boxes, confidence)} out. Uses all processor cores."""
        parts = {}

        def done(request, where):
            number, left, top, right, bottom, width, height = where
            confidence = 1 / (1 + np.exp(-request.get_output_tensor(0).data[0, :, 0]))  # class 0 is "person"
            x, y, w, h = request.get_output_tensor(1).data[0].T
            boxes = np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], 1) * np.tile([right - left, bottom - top], 2)
            keep = confidence >= minimum
            # someone cut off by the edge of a part is left to the other parts
            cut = ((boxes[:, 0] < 3) & (left > 0)) | ((boxes[:, 1] < 3) & (top > 0)) | \
                  ((boxes[:, 2] > right - left - 3) & (right < width)) | ((boxes[:, 3] > bottom - top - 3) & (bottom < height))
            keep &= ~cut
            parts.setdefault(number, []).append((boxes[keep] + [left, top, left, top], confidence[keep].copy()))

        queue = ov.AsyncInferQueue(self.model)
        queue.set_callback(done)
        for number, frame in frames:
            height, width = frame.shape[:2]
            for a, b, c, d in PARTS:
                left, top, right, bottom = int(a * width), int(b * height), int(c * width), int(d * height)
                small = cv2.resize(frame[top:bottom, left:right], (SIZE, SIZE), interpolation=cv2.INTER_AREA if a == 0 and c == 1 else cv2.INTER_LINEAR)
                queue.start_async({0: small[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255},
                                  (number, left, top, right, bottom, width, height))
        queue.wait_all()
        return {number: together(found) for number, found in parts.items()}


def together(found, same=0.55):
    boxes, confidence, keep = np.concatenate([f[0] for f in found]), np.concatenate([f[1] for f in found]), []
    for i in np.argsort(-confidence):
        if not keep or overlap(boxes[i], boxes[keep]).max() < same:
            keep.append(i)
    return boxes[keep], confidence[keep]


def frames_of(path, per_second, start=0.0, end=float("inf")):
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise SystemExit(f"Cannot open video {path}")
    fps = video.get(cv2.CAP_PROP_FPS)
    every, number = max(1, round(fps / per_second)), round(start * fps) - 1
    video.set(cv2.CAP_PROP_POS_FRAMES, number + 1)
    while video.grab():
        number += 1
        if number / fps >= end:
            return
        if number % every == 0:
            yield number / fps, video.retrieve()[1]


def clothing_colour(frame, box):
    """Average colour (Lab) of the upper body."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    part = frame[max(0, int(y1 + 0.2 * h)):int(y1 + 0.5 * h) + 1, max(0, int(x1 + 0.3 * w)):int(x2 - 0.3 * w) + 1]
    if not part.size:
        return np.zeros(3)
    return np.median(cv2.cvtColor(part, cv2.COLOR_BGR2LAB).reshape(-1, 3), 0).astype(float)


def find(path, per_second=1.0, start=0.0, end=float("inf")):
    """[(seconds, boxes, confidence, colours)]. Slow, so the result is kept in output/cache."""
    path, per_second = Path(path).resolve(), float(per_second)
    key = hashlib.sha256(f"1{path.name}{path.stat().st_size}{per_second}{start}{end}{PARTS}".encode()).hexdigest()[:12]
    saved = HERE / "output" / "cache" / f"{path.stem}-{key}.pickle"
    if not saved.exists():
        begin, detect, result, group = clock.perf_counter(), Detector(), [], []

        def flush():
            found = detect.many([(i, frame) for i, (_, frame) in enumerate(group)])
            for i, (time, frame) in enumerate(group):
                boxes, confidence = found[i]
                result.append((time, boxes, confidence, np.array([clothing_colour(frame, b) for b in boxes]).reshape(-1, 3)))
            group.clear()

        for item in frames_of(path, per_second, start, end):
            group.append(item)
            if len(group) == 8:
                flush()
        if group:
            flush()
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_bytes(pickle.dumps(result))
        print(f"{path.name}: {len(result)} pictures in {clock.perf_counter() - begin:.0f} s", flush=True)
    return pickle.loads(saved.read_bytes())  # only ever reads files this program wrote
