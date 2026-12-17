import cv2
import numpy as np

# Normalized image coordinates, clockwise from top-left.
SOURCE = [[0.42, 0.60], [0.58, 0.60], [0.80, 0.86], [0.20, 0.86]]


def transform(mask, source=SOURCE):
    h, w = mask.shape
    src = np.float32(source) * [w-1, h-1]
    dst = np.float32([[0.25, 0], [0.75, 0], [0.75, 1], [0.25, 1]]) * [w-1, h-1]
    matrix = cv2.getPerspectiveTransform(src.astype("f"), dst.astype("f"))
    return cv2.warpPerspective(mask, matrix, (w, h), flags=cv2.INTER_NEAREST), matrix


def ransac(points, width, height):
    """Score quadratic hypotheses by the number of supported sliding windows."""
    y, x = np.array(points).T
    t = y / height
    triads = np.random.default_rng(42).random((72, len(t))).argsort(axis=1)[:, :3]
    triads = triads[np.ptp(t[triads], axis=1) > .35]
    if not len(triads):
        return None
    design = np.column_stack((t*t, t, np.ones_like(t)))
    hypotheses = np.linalg.solve(design[triads], x[triads, None])[..., 0]
    residual = np.abs(hypotheses @ design.T - x)
    inliers = residual < .024 * width
    score = inliers.sum(1) - np.minimum(residual/width, .04).mean(1)
    keep = inliers[score.argmax()]
    if keep.sum() < max(6, .65*len(x)) or np.ptp(t[keep]) < .45 or t[keep].max() < .75:
        return None
    return np.polyfit(y[keep], x[keep], 2)


def fit_side(mask, right):
    h, w = mask.shape
    hist = mask[h//2:].sum(0)
    low, high = (int(w*.56), int(w*.93)) if right else (int(w*.07), int(w*.44))
    center = low + hist[low:high].argmax()
    rows, cols = np.nonzero(mask)
    points = []
    for band in reversed(np.array_split(np.arange(h), 12)):
        keep = (rows >= band[0]) & (rows <= band[-1]) & (abs(cols-center) < w*.085)
        if keep.sum() >= 5:
            center = np.median(cols[keep])
            points.append((np.median(rows[keep]), center))
    if len(points) < 6:
        return None
    return ransac(points, w, h)


class LaneTracker:
    """Smooth both boundaries. Reuse a fit briefly only with supporting pixels."""
    def __init__(self):
        self.lines = None
        self.misses = 0

    def update(self, bev, lines):
        h, w = bev.shape
        if lines is None:
            self.misses += 1
            if self.lines is not None and self.misses <= 2 and self.lines.shape[1] == h:
                nearby = cv2.dilate(bev, np.ones((1, 2*int(.025*w)+1), np.uint8))
                x = self.lines.round().astype(int).clip(0, w-1)
                support = nearby[np.arange(h), x].astype(bool).mean(1)
                if support.min() >= .2 and support.max() >= .5:
                    return self.lines
            self.lines = None
            return None
        self.misses = 0
        current = np.stack(lines)
        if (self.lines is not None and self.lines.shape == current.shape
                and np.abs(self.lines-current).max() < .10*w):
            current = .6*self.lines + .4*current
        self.lines = current
        return current


def estimate(bev, lane_width=3.7, depth=30.0, tracker=None):
    h, w = bev.shape
    if np.count_nonzero(bev) > .25 * h * w:
        if tracker is not None:
            tracker.lines = None
        return None
    left, right = (fit_side(bev, flag) for flag in (False, True))
    lines = None
    if left is not None and right is not None:
        y = np.arange(h)
        a, b = np.polyval(left, y), np.polyval(right, y)
        gap = b - a
        if (a.min() >= 0 and b.max() < w and gap.min() >= .22*w
                and gap.max() <= .85*w and gap.max() <= 2*gap.min()
                and a[-1] < w/2 < b[-1]):
            lines = a, b
    if tracker is not None:
        lines = tracker.update(bev, lines)
    if lines is None:
        return None
    a, b = lines
    gap = b - a
    scale = lane_width / gap[-1]
    center = (a+b)/2
    offset = ((w-1)/2-center[-1])*scale
    # Fit in metres, with longitudinal origin at the bottom of the BEV.
    A, B, _ = np.polyfit(np.linspace(depth, 0, h), center*scale, 2)
    radius = (1+B**2)**1.5 / max(abs(2*A), 1e-9)
    return a, b, radius, offset
