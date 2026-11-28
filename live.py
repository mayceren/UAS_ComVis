import argparse
from datetime import datetime
from pathlib import Path
import time
import cv2
import numpy as np
from core import (Detector, TARGETS, RATIOS, PATTERNS, GRID, baseline, geometry,
                  patch, evaluate, annotated_pair, draw_box, digest, save_json)


def args_parser():
    p = argparse.ArgumentParser()
    p.add_argument('--camera', default='0')
    p.add_argument('--backend', choices=['auto','dshow','msmf'], default='dshow')
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=480)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--threads', type=int, default=6)
    p.add_argument('--captures', default='captures')
    p.add_argument('--weights', default='yolo11n.pt')
    p.add_argument('--camera-label', default='laptop webcam')
    p.add_argument('--scan', action='store_true')
    return p.parse_args()


def open_camera(source, backend):
    source = int(source) if source.isdigit() else source
    api = {'auto': cv2.CAP_ANY, 'dshow': cv2.CAP_DSHOW, 'msmf': cv2.CAP_MSMF}[backend]
    return cv2.VideoCapture(source, api if isinstance(source, int) else cv2.CAP_ANY)


def scan(backend):
    for i in range(5):
        cap = open_camera(str(i), backend)
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        print(f'Camera {i}: {frame.shape[1]}x{frame.shape[0]}' if ok else f'Camera {i}: unavailable')
        cap.release()


def text(image, lines):
    bar = np.full((28*len(lines)+10, image.shape[1], 3), 28, dtype=np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(bar, line, (10, 24+28*i), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    (235, 235, 235), 1, cv2.LINE_AA)
    return np.vstack((bar, image))


def capture(root, frame, target, row, pair, args, detector):
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().isoformat()
    path = root / f'{target}.png'
    if not cv2.imwrite(str(path), frame):
        raise RuntimeError(f'Cannot save {path}')
    cv2.imwrite(str(root / f'{target}_live_demo.png'), pair)
    save_json(root / f'{target}.json', dict(target=target, timestamp=stamp,
        camera=args.camera_label, camera_source=args.camera, width=frame.shape[1], height=frame.shape[0],
        bbox=row[:4].tolist(), confidence=float(row[4]), image_sha256=digest(path),
        inference=detector.config))
    print(f'Saved {path} | {target}: {row[4]:.4f}')


def main():
    args = args_parser()
    if args.scan:
        scan(args.backend)
        return
    cap = open_camera(args.camera, args.backend)
    if not cap.isOpened():
        cap.release()
        raise SystemExit('Camera not available. Try --scan or --backend msmf.')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    window = 'Live Sticker Attack'
    target_idx, size_idx, pattern_idx = 0, 1, 0
    gx, gy = 4, 4
    enabled, frozen, frame = True, False, None
    message = 'Show one object at a time.'
    try:
        detector = Detector(args.weights, args.imgsz, args.threads)
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError('Cannot read camera frame.')
        detector.warmup(frame)
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 1200, 650)
        while True:
            start = time.perf_counter()
            if not frozen:
                ok, frame = cap.read()
                if not ok:
                    print('Camera disconnected.')
                    break
            target = TARGETS[target_idx]
            ratio, pattern = RATIOS[size_idx], PATTERNS[pattern_idx]
            detections = detector.predict([frame])[0]
            row = baseline(detections, detector.class_id(target))
            left, right = frame.copy(), frame.copy()
            result, valid, info = None, False, 'Target not detected at threshold 0.25'
            if row is not None:
                ref = row[:4]
                draw_box(left, ref, f'{target} {row[4]:.3f}', (30, 215, 70))
                try:
                    pw, ph, xs, ys, actual = geometry(ref, frame.shape, ratio)
                    valid = True
                    if enabled:
                        patched = patch(frame, xs[gx], ys[gy], pw, ph, pattern)
                        result = evaluate(detector.predict([patched])[0], ref, detector.class_id(target), detector.names)
                        left, right = annotated_pair(frame, ref, target, row[4], patched, result)
                        info = f"Original {row[4]:.3f} | Target after patch {result['target_confidence']:.3f} | {result['status']}"
                    else:
                        right = left.copy()
                        info = f'Original {row[4]:.3f} | patch off'
                except ValueError as exc:
                    info = str(exc)
            pair = np.hstack((left, right))
            fps = 1/max(time.perf_counter()-start, 1e-9)
            shown = text(pair, [f"{'FROZEN' if frozen else 'LIVE'} | {target} | {pattern} {ratio:.0%} | grid ({gy},{gx}) | {fps:.1f} FPS",
                info, 'LEFT: original  |  RIGHT: patched',
                '1 Bottle  2 Mouse  3 Book  4 Keyboard  |  WASD move  |  Z/X size  |  P pattern',
                'Space pause/resume  |  T patch on/off  |  C capture original  |  Q quit', message])
            cv2.imshow(window, shown)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in map(ord, '1234'):
                target_idx = key-ord('1')
            elif key == ord('w'): gy = max(0, gy-1)
            elif key == ord('s'): gy = min(GRID-1, gy+1)
            elif key == ord('a'): gx = max(0, gx-1)
            elif key == ord('d'): gx = min(GRID-1, gx+1)
            elif key == ord('z'): size_idx = max(0, size_idx-1)
            elif key == ord('x'): size_idx = min(len(RATIOS)-1, size_idx+1)
            elif key == ord('p'): pattern_idx = (pattern_idx+1)%len(PATTERNS)
            elif key == ord('t'): enabled = not enabled
            elif key == 32: frozen = not frozen
            elif key == ord('c'):
                if valid and row[4] >= 0.5:
                    capture(Path(args.captures), frame, target, row, shown, args, detector)
                    message = f'Saved {target}.png (previous capture replaced).'
                else:
                    message = 'Capture requires valid grid and confidence >= 0.50.'
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
