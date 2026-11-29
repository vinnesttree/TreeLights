"""Simulated recordings are deterministic: the same frames encode to the same bytes, whatever
the process encoded before.

With x264's mbtree, a simulated walk's recording came out different depending on what the
process had encoded before, and with it the results of walk tests (an uneven-walk test failed
alone and passed after test_walk_offline, or the other way round). That variation depends on
memory contents and comes and goes; this test doesn't reproduce it reliably and is a guard for
the setting, not proof of the fix. The proof was the walk itself: with mbtree=0 its recording
was byte-identical alone and after test_walk_offline."""

import hashlib
import io
from fractions import Fraction

import av
import cv2
import numpy as np

from treelights.sim.walksim import SIM_X264


def _frames(n: int, w: int, h: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.integers(0, 60, (h, w, 3), dtype=np.uint8), (0, 0), 3)
    out = []
    for k in range(n):
        f = base.copy()
        for x, y in rng.uniform([0, 0], [w, h], (200, 2)).astype(int):
            cv2.circle(f, (int(x), int(y)), 2, (40, 255 if (k + x) % 3 else 120, 40), -1)  # blinking LEDs
        out.append(f)
    return out


def _encode(frames: list[np.ndarray]) -> str:
    h, w = frames[0].shape[:2]
    buf = io.BytesIO()
    with av.open(buf, "w", format="mp4") as c:
        s = c.add_stream("libx264", rate=30)
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        s.time_base = Fraction(1, 90000)
        s.options = dict(SIM_X264)
        for i, img in enumerate(frames):
            fr = av.VideoFrame.from_ndarray(img[..., ::-1].copy(), format="rgb24")
            fr.pts, fr.time_base = i * 3000, s.time_base
            for p in s.encode(fr):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    return hashlib.md5(buf.getvalue()).hexdigest()


def test_same_frames_same_bytes_whatever_was_encoded_before():
    walk = _frames(40, 960, 540, seed=1)
    others = [_frames(15, 1280, 720, seed=2), _frames(15, 640, 360, seed=3)]
    hashes = [_encode(walk)]
    for o in others * 2:
        _encode(o)  # another recording in the same process, as another test would make
        hashes += [_encode(walk), _encode(walk)]
    assert len(set(hashes)) == 1
