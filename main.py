import argparse
import time
import cv2
import numpy as np
from ultralytics import YOLO
from analytics import Room, posture, signals

MINT = (165, 230, 75)
GOLD = (65, 190, 255)
WHITE = (248, 244, 240)


def label(img, text, x, y, color=WHITE, scale=0.56):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def detect(model, frame, args):
    result = model.track(frame, persist=True, tracker='bytetrack.yaml',
                         imgsz=args.size, conf=0.3, verbose=False)[0]
    people = []
    h, w = frame.shape[:2]
    vertical = args.inside in ('left', 'right')
    sign = 1 if args.inside in ('right', 'bottom') else -1
    if result.boxes.id is not None and result.keypoints is not None:
        for box, idx, points in zip(result.boxes.xyxy.cpu().tolist(),
                                    result.boxes.id.int().cpu().tolist(),
                                    result.keypoints.data.cpu().numpy()):
            x, y, r, b = map(int, box)
            cx = (x + r) // 2
            distance = sign * ((cx / w if vertical else b / h) - args.line)
            pose = posture(points)
            people.append((idx, distance, pose))
            cv2.rectangle(frame, (x, y), (r, b), MINT, 2)
            cv2.circle(frame, (cx, b - 3), 5, GOLD, -1)
            left, top = min(x, max(0, w - 124)), max(0, y - 23)
            cv2.rectangle(frame, (left, top), (left + 124, top + 22), (41, 29, 19), -1)
            label(frame, f'#{idx} {pose}', left + 3, top + 16, MINT, 0.47)
    pos = int(args.line * (w if vertical else h))
    start, end = ((pos, 0), (pos, h)) if vertical else ((0, pos), (w, pos))
    cv2.line(frame, start, end, GOLD, 2)
    return people


def dashboard(frame, counts, unique, event, motion, blurry, bright, fps, inside):
    n = sum(counts.values())
    panel = np.full((540, 324, 3), (41, 29, 19), np.uint8)
    label(panel, 'CAMPUS / VISION', 20, 38, MINT, 0.75)
    label(panel, f'{fps:.1f} FPS    Inside = {inside}', 20, 68)
    cv2.line(panel, (20, 86), (300, 86), (92, 76, 60))
    label(panel, f'{n} present   /   {"Occupied" if n else "Empty"}', 20, 125, MINT, 0.68)
    rows = [f'Unique entries (IDs)    {unique}', f'Seated    {counts["Seated"]}',
            f'Standing / moving    {counts["Upright"]}', f'Unknown    {counts["Unknown"]}',
            'Motion detected' if motion else 'No motion',
            'Blurry - review' if blurry else 'Clear']
    for j, row in enumerate(rows):
        label(panel, row, 20, 164 + 36*j, GOLD if j == 5 and blurry else WHITE)
    label(panel, event[:34], 20, 397, MINT, 0.48)
    if bright and not n and not blurry:
        label(panel, 'Possible lights on - empty', 20, 446, GOLD)
    label(panel, 'Q  Quit       R  Reset counts', 20, 511, WHITE, 0.5)
    return np.hstack((frame, panel))


def run(args):
    camera = args.source.isdigit()
    model = YOLO('yolo26n-pose.pt')
    model.predict(np.zeros((384, 640, 3), np.uint8), imgsz=args.size, verbose=False)
    cap = cv2.VideoCapture(int(args.source) if camera else args.source)
    if not cap.isOpened():
        raise SystemExit('Cannot open source. Check file path, webcam permission or try --source 1.')
    rate = cap.get(cv2.CAP_PROP_FPS)
    rate = rate if 0 < rate < 300 else 30
    room, previous = Room(), None
    started = time.monotonic()
    last, shown, index, until = -10, 0, 0, 0
    event = ''
    try:
        while True:
            now = time.monotonic() - started
            if not camera:
                # Discard overdue frames rather than letting playback fall behind.
                while index < int(now * rate):
                    if not cap.grab():
                        break
                    index += 1
                delay = index / rate - now
                if delay > 0:
                    time.sleep(delay)
            ok, raw = cap.read()
            if not ok:
                if not shown or camera:
                    raise SystemExit('No frame received. Check camera access or video codec.')
                break
            index += 1
            now = time.monotonic() - started
            if now - last < 1 / args.fps - 0.001:
                continue
            fps = 1 / (now - last) if shown else 0
            last = now
            h, w = raw.shape[:2]
            frame = cv2.resize(raw, (max(1, round(w * 540 / h)), 540))
            previous, motion, blurry, bright = signals(frame, previous, args.blur, args.light)
            people = detect(model, frame, args)
            counts, events = room.update(people, now)
            if events:
                event, until = ', '.join(events), now + 2
                print(event, flush=True)
            view = dashboard(frame, counts, len(room.entered), event if now < until else 'Monitoring',
                             motion, blurry, bright, fps, args.inside)
            shown += 1
            if args.check:
                print(f'Frame {shown}: {len(people)} tracked, {sum(counts.values())} inside')
                if shown >= 5:
                    break
                continue
            cv2.imshow('CampusVision', view)
            key = cv2.waitKey(1) & 255
            if key in (27, ord('q')):
                break
            if key == ord('r'):
                room, until = Room(), 0
    finally:
        cap.release()
        if not args.check:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CampusVision live room monitor')
    parser.add_argument('--source', default='0', help='Camera number or video file')
    parser.add_argument('--inside', choices=['left', 'right', 'top', 'bottom'], default='right')
    parser.add_argument('--line', type=float, default=0.5)
    parser.add_argument('--fps', type=int, default=8)
    parser.add_argument('--size', type=int, default=416)
    parser.add_argument('--blur', type=float, default=60)
    parser.add_argument('--light', type=float, default=145)
    parser.add_argument('--check', action='store_true', help='Process up to five samples without a window')
    options = parser.parse_args()
    if not 0 < options.line < 1 or options.fps < 1 or options.size < 32:
        parser.error('Use a line between 0 and 1, positive fps and size >= 32.')
    run(options)