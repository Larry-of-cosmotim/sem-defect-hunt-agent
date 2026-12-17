"""Pretrained DINOv2 patch features for training-free anomaly search (needs the ``vision`` extra)."""
import functools

import numpy as np

MODEL = "facebook/dinov2-small"
PATCH = 14


def to8(img, lo=0.5, hi=99.5):
    """Percentile-stretch a 16-bit frame to float [0, 1]."""
    a, b = np.percentile(img, [lo, hi])
    return np.clip((img.astype(np.float32) - a) / max(b - a, 1.0), 0, 1).astype(np.float32)


@functools.lru_cache(maxsize=1)
def _model():
    import torch
    from transformers import AutoModel
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    return AutoModel.from_pretrained(MODEL).eval().to(dev), dev


def patch_features(img, scale=1.0):
    """(rows, cols, dim) L2-normalised patch descriptors of one frame."""
    import torch
    import torch.nn.functional as F
    model, dev = _model()
    x = torch.from_numpy(to8(img))[None, None]
    h, w = (int(round(s * scale / PATCH)) * PATCH for s in img.shape)
    x = F.interpolate(x, size=(h, w), mode="bilinear", antialias=True).repeat(1, 3, 1, 1)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    with torch.inference_mode():
        out = model(pixel_values=((x - mean) / std).to(dev)).last_hidden_state[0, 1:]
    f = F.normalize(out, dim=-1).reshape(h // PATCH, w // PATCH, -1)
    return f.cpu().numpy()


def anomaly_map(f, k=5, exclude=2):
    """Per patch: cosine distance to its k-th most similar patch farther than ``exclude`` patches away.

    A patch of a repeated structure has look-alikes elsewhere in the frame (low score); a lone object does not.
    """
    r, c, d = f.shape
    v = f.reshape(-1, d)
    sim = v @ v.T
    yy, xx = np.divmod(np.arange(r * c), c)
    near = (np.abs(yy[:, None] - yy[None]) <= exclude) & (np.abs(xx[:, None] - xx[None]) <= exclude)
    sim[near] = -1.0
    kth = np.partition(sim, -k, axis=1)[:, -k]
    return (1.0 - kth).reshape(r, c)


def clusters(f, n=6, seed=0):
    """K-means labels (rows, cols) of the patch descriptors."""
    from sklearn.cluster import KMeans
    r, c, d = f.shape
    return KMeans(n, n_init=4, random_state=seed).fit_predict(f.reshape(-1, d)).reshape(r, c)
