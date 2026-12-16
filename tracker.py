import numpy as np
from scipy.optimize import linear_sum_assignment


def xyxy_to_cxcywh(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2,
                     max(b[2] - b[0], 1.0), max(b[3] - b[1], 1.0)], float)


class Track:
    """Constant-velocity Kalman filter on the box centre; w,h smoothed separately."""
    F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
    Q = np.diag([4., 4., 9., 9.])
    R = np.diag([9., 9.])

    def __init__(self, box, tid):
        c = xyxy_to_cxcywh(box)
        self.id = tid
        self.x = np.array([c[0], c[1], 0., 0.])
        self.P = np.diag([25., 25., 400., 400.])
        self.w, self.h = c[2], c[3]
        self.start = (c[0], c[1])
        self.hits, self.tsu = 1, 0          # tsu = frames since last update
        self.confirmed, self.moving = False, False

    @property
    def size(self):
        return max(np.sqrt(self.w * self.h), 20.0)

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.tsu += 1

    def update(self, box):
        c = xyxy_to_cxcywh(box)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (c[:2] - self.H @ self.x)
        self.P = (np.eye(4) - K @ self.H) @ self.P
        self.w = 0.7 * self.w + 0.3 * c[2]
        self.h = 0.7 * self.h + 0.3 * c[3]
        self.hits += 1
        self.tsu = 0

    def box(self):
        return (self.x[0] - self.w / 2, self.x[1] - self.h / 2,
                self.x[0] + self.w / 2, self.x[1] + self.h / 2)


class Tracker:
    def __init__(self, hi=0.30, gate=4.0, min_hits=3, max_age=8,
                 move_px=30, move_rel=1.5):
        self.hi, self.gate = hi, gate
        self.min_hits, self.max_age = min_hits, max_age
        self.move_px, self.move_rel = move_px, move_rel
        self.tracks, self._next = [], 1

    def _cost(self, tracks, boxes):
        C = np.full((len(tracks), len(boxes)), 1e6)
        for i, t in enumerate(tracks):
            g = self.gate * (1 + 0.25 * max(t.tsu - 1, 0))   # widen gate after misses
            for j, b in enumerate(boxes):
                c = xyxy_to_cxcywh(b)
                dn = np.hypot(c[0] - t.x[0], c[1] - t.x[1]) / t.size  # distance in body sizes
                if dn > g:
                    continue
                sc = 0.5 * (abs(np.log(c[2] / t.w)) + abs(np.log(c[3] / t.h)))
                C[i, j] = dn + 0.5 * sc
        return C

    def _match(self, tracks, boxes):
        if not tracks or not boxes:
            return [], list(range(len(tracks))), list(range(len(boxes)))
        C = self._cost(tracks, boxes)
        r, c = linear_sum_assignment(C)
        m = [(i, j) for i, j in zip(r, c) if C[i, j] < 1e5]
        mt, md = {i for i, _ in m}, {j for _, j in m}
        return (m, [i for i in range(len(tracks)) if i not in mt],
                [j for j in range(len(boxes)) if j not in md])

    def update(self, boxes, scores):
        for t in self.tracks:
            t.predict()
        hi_idx = [j for j, s in enumerate(scores) if s >= self.hi]
        lo_idx = [j for j, s in enumerate(scores) if s < self.hi]
        hb = [boxes[j] for j in hi_idx]
        lb = [boxes[j] for j in lo_idx]

        # Stage 1: all tracks vs high-confidence detections
        m, ut, ud = self._match(self.tracks, hb)
        for i, j in m:
            self.tracks[i].update(hb[j])
        # Stage 2: leftover confirmed tracks vs low-confidence detections
        rem = [self.tracks[i] for i in ut if self.tracks[i].confirmed]
        m2, _, _ = self._match(rem, lb)
        for i, j in m2:
            rem[i].update(lb[j])
        # Birth: only unmatched high-confidence detections start tracks
        for j in ud:
            self.tracks.append(Track(hb[j], self._next))
            self._next += 1

        for t in self.tracks:
            if not t.confirmed and t.hits >= self.min_hits:
                t.confirmed = True
            if not t.moving:
                d = np.hypot(t.x[0] - t.start[0], t.x[1] - t.start[1])
                if d > max(self.move_px, self.move_rel * t.size):
                    t.moving = True
        # Death
        self.tracks = [t for t in self.tracks
                       if t.tsu <= (self.max_age if t.confirmed else 2)]
        # Output only confirmed AND moving tracks
        return [t for t in self.tracks if t.confirmed and t.moving and t.tsu <= 2]
