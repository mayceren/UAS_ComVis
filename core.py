from pathlib import Path
import hashlib
import platform
import json
import logging
import cv2
import numpy as np

TARGETS = ("bottle", "mouse", "book", "keyboard")
RATIOS = (0.10, 0.15, 0.20)
PATTERNS = ("checkerboard", "gray")
GRID = 10
THRESHOLD = 0.25
MIN_CONF = 0.001
MATCH_IOU = 0.30
NMS_IOU = 0.70


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Detector:
    def __init__(self, weights="yolo11n.pt", imgsz=640, threads=6):
        import torch
        import ultralytics
        from ultralytics import YOLO

        torch.set_num_threads(threads)
        self.model = YOLO(weights)
        self.names = self.model.names
        self.imgsz = imgsz
        self.log = []
        self.weights = Path(self.model.ckpt_path)
        self.config = dict(
            model=str(self.weights.name),
            weights_sha256=digest(self.weights),
            python=platform.python_version(),
            platform=platform.platform(),
            torch=torch.__version__,
            ultralytics=ultralytics.__version__,
            opencv=cv2.__version__,
            numpy=np.__version__,
            device="cpu",
            threads=threads,
            imgsz=imgsz,
            rect=True,
            quantize=32,
            extraction_threshold=MIN_CONF,
            decision_threshold=THRESHOLD,
            match_iou=MATCH_IOU,
            nms_iou=NMS_IOU,
            max_det=300,
        )

    def predict(self, images):
        class Collector(logging.Handler):
            def __init__(self):
                super().__init__(logging.WARNING)
                self.messages = []

            def emit(self, record):
                self.messages.append(record.getMessage())

        logger = logging.getLogger("ultralytics")
        for attempt in range(1, 4):
            handler = Collector()
            logger.addHandler(handler)
            try:
                results = self.model.predict(
                    images,
                    imgsz=self.imgsz,
                    device="cpu",
                    conf=MIN_CONF,
                    iou=NMS_IOU,
                    max_det=300,
                    rect=True,
                    quantize=32,
                    verbose=False,
                    agnostic_nms=False,
                )
            finally:
                logger.removeHandler(handler)
            warning = any(
                "nms" in m.lower() and "time limit" in m.lower()
                for m in handler.messages
            )
            self.log.append(
                dict(
                    batch=len(images),
                    attempt=attempt,
                    nms_warning=warning,
                    messages=" | ".join(handler.messages),
                )
            )
            if not warning and len(results) == len(images):
                return [r.boxes.data.cpu().numpy() for r in results]
        if len(images) > 1:
            return [self.predict([image])[0] for image in images]
        raise RuntimeError("Inference incomplete; NMS timeout or missing result.")

    def warmup(self, image):
        self.predict([image])
        self.predict([image])

    def class_id(self, target):
        return next(k for k, v in self.names.items() if v == target)


def iou(ref, candidates):
    ref = np.asarray(ref, dtype=float)
    candidates = np.asarray(candidates, dtype=float).reshape(-1, 4)
    inter = np.maximum(
        np.minimum(ref[2:], candidates[:, 2:]) - np.maximum(ref[:2], candidates[:, :2]),
        0,
    ).prod(axis=1)
    a = np.maximum(ref[2:] - ref[:2], 0).prod()
    b = np.maximum(candidates[:, 2:] - candidates[:, :2], 0).prod(axis=1)
    return inter / np.maximum(a + b - inter, 1e-9)


def best(rows):
    return rows[np.argmax(rows[:, 4])] if len(rows) else None


def baseline(detections, class_id):
    return best(
        detections[(detections[:, 5] == class_id) & (detections[:, 4] >= THRESHOLD)]
    )


def fields(prefix, row, ref, names):
    return {
        f"{prefix}_class": names[int(row[5])] if row is not None else "none",
        f"{prefix}_confidence": float(row[4]) if row is not None else 0.0,
        f"{prefix}_iou": float(iou(ref, row[None, :4])[0])
        if row is not None
        else np.nan,
        **{
            f"{prefix}_{k}": float(row[i]) if row is not None else np.nan
            for i, k in enumerate(("x1", "y1", "x2", "y2"))
        },
    }


def status_at(candidate_class, candidate_confidence, target, threshold=THRESHOLD):
    if candidate_class == "none" or candidate_confidence < threshold:
        return "not_detected"
    return "correct" if candidate_class == target else "misclassified"


def evaluate(detections, ref, class_id, names):
    matched = detections[iou(ref, detections[:, :4]) >= MATCH_IOU]
    target = best(matched[matched[:, 5] == class_id])
    candidate = best(matched)
    pred = candidate if candidate is not None and candidate[4] >= THRESHOLD else None
    out = {
        **fields("target", target, ref, names),
        **fields("candidate", candidate, ref, names),
        **fields("predicted", pred, ref, names),
    }
    out["status"] = status_at(
        out["candidate_class"], out["candidate_confidence"], names[class_id]
    )
    out["target_found"] = target is not None
    return out


def bounds(ref, shape):
    h, w = shape[:2]
    x1, y1 = np.maximum(np.floor(ref[:2]).astype(int), 0)
    x2, y2 = np.minimum(np.ceil(ref[2:]).astype(int), (w, h))
    return int(x1), int(y1), int(x2), int(y2)


def geometry(ref, shape, ratio, grid=GRID):
    x1, y1, x2, y2 = bounds(ref, shape)
    w, h = x2 - x1, y2 - y1
    if min(w, h) < 30:
        raise ValueError("Object bounding box too small; move closer.")
    pw, ph = max(1, round(w * np.sqrt(ratio))), max(1, round(h * np.sqrt(ratio)))
    xs = np.rint(np.linspace(x1, x2 - pw, grid)).astype(int)
    ys = np.rint(np.linspace(y1, y2 - ph, grid)).astype(int)
    if len(set(xs)) != grid or len(set(ys)) != grid:
        raise ValueError("Grid has duplicate positions; move closer.")
    return pw, ph, xs, ys, pw * ph / (w * h)


def patch(image, x, y, w, h, pattern):
    out = image.copy()
    if pattern == "gray":
        out[y : y + h, x : x + w] = 128
    else:
        tiles = (
            (np.arange(h) * 8 // h)[:, None] + (np.arange(w) * 8 // w)[None, :]
        ) % 2
        out[y : y + h, x : x + w] = (tiles * 255).astype(np.uint8)[..., None]
    return out


def draw_box(image, box, label, color):
    x1, y1, x2, y2 = np.rint(box).astype(int)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        image,
        label,
        (max(0, x1), max(18, y1 - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )


def annotated_pair(image, ref, target, base_conf, patched, result):
    left, right = image.copy(), patched.copy()
    draw_box(left, ref, f"{target} {base_conf:.3f}", (30, 215, 70))
    draw_box(right, ref, "reference", (30, 215, 70))
    if result["candidate_class"] != "none":
        candidate = [result[f"candidate_{k}"] for k in ("x1", "y1", "x2", "y2")]
        color = (0, 180, 255) if result["status"] == "correct" else (0, 70, 255)
        draw_box(
            right,
            candidate,
            f"{result['candidate_class']} {result['candidate_confidence']:.3f}",
            color,
        )
    return left, right
