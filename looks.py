"""A fingerprint of how each person looks (OSNet x1.0, trained on MSMT17), to tell people in the same shirt apart."""
import hashlib
import pickle
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

from people import frames_of

HERE = Path(__file__).resolve().parent
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def looks(path, found, wanted, per_second, start, end):
    """One array per picture, in the order of its boxes. Boxes not in `wanted` get zeros."""
    key = hashlib.sha256(pickle.dumps((Path(path).name, per_second, start, end, [np.flatnonzero(w).tolist() for w in wanted]))).hexdigest()[:12]
    saved = HERE / "output" / "cache" / f"looks-{key}.pickle"
    if not saved.exists():
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 6
        model = onnxruntime.InferenceSession(str(HERE / "models" / "osnet_x1_0_msmt17.onnx"), options, providers=["CPUExecutionProvider"])
        name, result = model.get_inputs()[0].name, []
        for (_, frame), (_, boxes, *_), want in zip(frames_of(path, per_second, start, end), found, wanted):
            prints = np.zeros((len(boxes), 512), np.float32)
            for i in np.flatnonzero(want):
                x1, y1, x2, y2 = boxes[i].round().astype(int)
                part = frame[max(0, y1):y2, max(0, x1):x2]
                if min(part.shape[:2]) < 8:
                    continue
                photo = cv2.resize(part, (128, 256), interpolation=cv2.INTER_AREA if part.shape[0] > 256 else cv2.INTER_LINEAR)[:, :, ::-1]
                one = model.run(None, {name: ((photo / 255 - MEAN) / STD).astype(np.float32).transpose(2, 0, 1)[None]})[0][0]
                prints[i] = one / np.linalg.norm(one)
            result.append(prints)
        saved.write_bytes(pickle.dumps(result))
    return pickle.loads(saved.read_bytes())  # only ever reads files this program wrote
