from collections import Counter
import cv2
import numpy as np


class Room:
    """Positive distance means inside. Keep the last stable side near the line."""
    def __init__(self):
        self.tracks = {}
        self.entered = set()

    def update(self, people, now):
        self.tracks = {i: t for i, t in self.tracks.items() if now - t[2] <= 0.8}
        events = []
        for i, distance, pose in people:
            old = self.tracks.get(i, (None, None, None))[0]
            inside = distance > 0 if old is None or abs(distance) > 0.035 else old
            if old is not None and inside != old:
                if inside:
                    self.entered.add(i)
                events.append(f"{'Entry' if inside else 'Exit'} #{i}")
            self.tracks[i] = inside, pose, now
        counts = Counter(p for inside, p, _ in self.tracks.values() if inside)
        return counts, events


def posture(points):
    angles = []
    for leg in ([11, 13, 15], [12, 14, 16]):
        joints = points[leg]
        if joints[:, 2].min() < 0.45:
            continue
        hip, knee, ankle = joints[:, :2]
        a, b = hip - knee, ankle - knee
        scale = np.linalg.norm(a) * np.linalg.norm(b)
        if scale > 1:
            angles.append(np.degrees(np.arccos(np.clip(a @ b / scale, -1, 1))))
    if not angles:
        return 'Unknown'
    return 'Seated' if np.mean(angles) < 125 else 'Upright'


def signals(frame, previous, blur_limit, light_limit):
    gray = cv2.cvtColor(cv2.resize(frame, (480, 270)), cv2.COLOR_BGR2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    smooth = cv2.GaussianBlur(gray, (7, 7), 0)
    motion = previous is not None and np.mean(cv2.absdiff(previous, smooth) > 22) > 0.008
    return smooth, motion, sharpness < blur_limit, gray.mean() > light_limit