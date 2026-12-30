"""
skeleton.py : everything about the skeleton data that does NOT need PyTorch.

Saved layout of one video (one .npy file), shape (frames, 105, 2):
    points   0..32   body pose (MediaPipe pose, 33 points)
    points  33..53   left hand (21 points)
    points  54..74   right hand (21 points)
    points  75..104  face: 20 lip points + 10 eyebrow points
A point that was not detected in a frame is stored as (0, 0).
"""
import numpy as np

N_POSE, N_HAND = 33, 21
L0, R0, F0 = 33, 54, 75           # where left hand, right hand, face start

# MediaPipe face-mesh ids we keep: outer lip ring (20) then two eyebrows (5 + 5)
FACE_IDS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
            375, 321, 405, 314, 17, 84, 181, 91, 146,
            70, 63, 105, 66, 107,
            336, 296, 334, 293, 300]
N_FACE = len(FACE_IDS)            # 30
TOTAL = N_POSE + 2 * N_HAND + N_FACE   # 105

# upper body points we keep from the pose: nose, eyes, ears, mouth, shoulders, elbows, wrists
POSE_KEEP = [0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]


def keep_indices(use_face):
    idx = POSE_KEEP + list(range(L0, F0))
    if use_face:
        idx += list(range(F0, TOTAL))
    return idx


# ---------------------------------------------------------------- graph
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
              (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def _all_edges():
    e = [(0, 2), (0, 5), (2, 7), (5, 8), (9, 10), (0, 9), (0, 10), (11, 12),
         (0, 11), (0, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
    e += [(L0 + a, L0 + b) for a, b in HAND_EDGES]
    e += [(R0 + a, R0 + b) for a, b in HAND_EDGES]
    e += [(L0, 15), (R0, 16)]                                   # hand wrist to body wrist
    e += [(F0 + i, F0 + (i + 1) % 20) for i in range(20)]       # lip ring
    for s in (F0 + 20, F0 + 25):                                # eyebrows
        e += [(s + i, s + i + 1) for i in range(4)]
    e += [(0, F0 + 5), (2, F0 + 22), (5, F0 + 27)]              # face attached to head
    return e


def build_adjacency(use_face):
    """Normalised adjacency matrix (V x V) of the kept points."""
    idx = keep_indices(use_face)
    pos = {g: i for i, g in enumerate(idx)}
    V = len(idx)
    A = np.eye(V, dtype=np.float32)
    for a, b in _all_edges():
        if a in pos and b in pos:
            A[pos[a], pos[b]] = A[pos[b], pos[a]] = 1.0
    d = A.sum(1)
    D = np.diag(d ** -0.5)
    return (D @ A @ D).astype(np.float32)


# ---------------------------------------------------------------- preprocessing
def normalize(raw, use_face):
    """raw: (T, 105, 2) image coordinates -> (pts (T,V,2), mask (T,V)).
    Origin = middle of the shoulders, unit = shoulder width, so the result does not
    depend on where the person stands or how far they are from the camera."""
    raw = np.asarray(raw, dtype=np.float32)
    present = np.abs(raw).sum(-1) > 0                      # (T, 105)
    ls, rs = raw[:, 11], raw[:, 12]
    ok = present[:, 11] & present[:, 12]
    if ok.any():
        center = np.median((ls[ok] + rs[ok]) / 2, axis=0)
        scale = float(np.median(np.linalg.norm(ls[ok] - rs[ok], axis=1)))
    else:
        center, scale = np.array([0.5, 0.5], np.float32), 0.25
    scale = max(scale, 0.05)
    out = (raw - center) / scale
    out[~present] = 0
    idx = keep_indices(use_face)
    return out[:, idx].astype(np.float32), present[:, idx].astype(np.float32)


def resample(pts, mask, T):
    """Make every clip exactly T frames long (nearest frame)."""
    n = len(pts)
    idx = np.round(np.linspace(0, n - 1, T)).astype(int)
    return pts[idx], mask[idx]


def random_crop(pts, mask, rng, lo=0.8):
    n = len(pts)
    L = max(2, int(n * rng.uniform(lo, 1.0)))
    s = int(rng.integers(0, n - L + 1))
    return pts[s:s + L], mask[s:s + L]


def augment(pts, mask, rng):
    """Small random rotation, stretch, shift and jitter (only on detected points)."""
    ang = np.deg2rad(rng.uniform(-10, 10))
    c, s = np.cos(ang), np.sin(ang)
    R = np.array([[c, -s], [s, c]], dtype=np.float32)
    sc = rng.uniform(0.9, 1.1, size=2).astype(np.float32)
    shift = rng.uniform(-0.1, 0.1, size=2).astype(np.float32)
    out = (pts @ R.T) * sc + shift
    out = out + rng.normal(0, 0.01, out.shape).astype(np.float32)
    return (out * mask[..., None]).astype(np.float32)


def with_velocity(pts, mask):
    """Add frame-to-frame movement as 2 extra channels -> (T, V, 4)."""
    vel = np.zeros_like(pts)
    vel[1:] = pts[1:] - pts[:-1]
    m = np.zeros_like(mask)
    m[1:] = mask[1:] * mask[:-1]
    vel = vel * m[..., None]
    return np.concatenate([pts, vel], axis=-1).astype(np.float32)


# ---------------------------------------------------------------- splits
def make_splits(labels, seed=0, test=0.2, val=0.1):
    """Stratified train / val / test split (same seed -> same split)."""
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for c in sorted(set(labels)):
        ids = np.array([i for i, l in enumerate(labels) if l == c])
        rng.shuffle(ids)
        n = len(ids)
        nt = max(1, round(n * test))
        nv = max(1, round(n * val))
        te += ids[:nt].tolist()
        va += ids[nt:nt + nv].tolist()
        tr += ids[nt + nv:].tolist()
    return tr, va, te


def few_shot(train_ids, labels, k, seed=0):
    """Keep only k training videos per class (k=None keeps everything)."""
    if k is None:
        return list(train_ids)
    rng = np.random.default_rng(1000 + seed)
    keep = []
    for c in sorted(set(labels[i] for i in train_ids)):
        ids = [i for i in train_ids if labels[i] == c]
        rng.shuffle(ids)
        keep += ids[:k]
    return keep
