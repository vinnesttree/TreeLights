"""The phone side of WLED volumetric scanning (treelights/wled_volumetric.py): the binary map
format against the effects' own features, and a walk processed the way the phone page does it
(green channel per frame, video only, no orientation log), checked against ground truth."""

import struct
import zlib

import numpy as np
import pytest

from treelights.effects.base import Effect, TreeGeometry
from treelights.sim.scene import Faults
from treelights.sim.tree import make_tree
from treelights.sim.walksim import WalkConfig, decode_video_frames, simulate
from treelights.walk.blobs import detect_blobs
from treelights.wled_volumetric import PhoneScan, decode_map, encode_map, summary, to_json


def _map(n=50, seed=3, height=None):
    rng = np.random.default_rng(seed)
    leds = []
    for i in range(n):
        h = 20 + 150 * i / n
        r = 60 * (1 - i / n) + 3
        a = rng.uniform(0, 2 * np.pi)
        p = [r * np.cos(a), h, r * np.sin(a)]
        st = ["measured", "single_view", "estimated", "manual"][i % 4]
        if i % 7 == 3:
            leds.append({"i": i, "p": None, "status": "unknown"})
        else:
            leds.append({"i": i, "p": p, "status": st})
    m = {"units": "cm" if height else "tree_heights", "tree_height": height,
         "surface": {"h": [0, 100, 200], "r": [70.0, 40.0, 5.0]}, "leds": leds}
    if not height:  # map units are tree heights
        for l in leds:
            if l["p"]:
                l["p"] = [v / 150 for v in l["p"]]
        m["surface"]["h"] = [v / 150 for v in m["surface"]["h"]]
        m["surface"]["r"] = [v / 150 for v in m["surface"]["r"]]
    return m


class _E(Effect):
    def render(self, t, out):
        pass


@pytest.mark.parametrize("height", [None, 180.0])
def test_encode_decode_matches_effect_features(height):
    m = _map(height=height)
    b = encode_map(m)
    assert len(b) == 32 + 12 * len(m["leds"])
    assert b[:4] == b"VMAP" and struct.unpack_from("<HHI", b, 4) == (1, 32, len(m["leds"]))
    d = decode_map(b)
    assert d["id"] == zlib.crc32(b[32:]) & 0xFFFFFFFF
    tree = TreeGeometry.from_map(m)
    e = _E()
    e.setup(tree)
    has = tree.has_pos
    assert d["placed"] == has.sum()
    q = 1 / 8192
    assert np.allclose(d["x"][has], e.P[has, 0], atol=q) and np.allclose(d["y"][has], e.P[has, 1], atol=q)
    assert np.allclose(d["z"][has], e.P[has, 2], atol=q) and np.allclose(d["rs"][has], e.rs[has], atol=q)
    du = (d["u"][has] - e.u[has] + 0.5) % 1.0 - 0.5
    assert np.abs(du).max() <= 1 / 65536
    assert d["rmax"] == pytest.approx(e.rmax, rel=1e-6) and d["center_y"] == pytest.approx(e.center[1], rel=1e-6)
    codes = {"measured": 1, "single_view": 2, "estimated": 3, "manual": 4}
    assert list(d["status"]) == [codes[l["status"]] if l["p"] else 0 for l in m["leds"]]
    none = ~has
    assert not d["x"][none].any() and not d["y"][none].any() and not d["rs"][none].any() and not d["u"][none].any()
    if height:
        assert d["span_cm"] == pytest.approx(tree.span, rel=1e-6)
    else:
        assert d["span_cm"] == 0
    with pytest.raises(ValueError):
        decode_map(b[:-1] + bytes([b[-1] ^ 1]))  # CRC
    s = summary(m)
    assert s["counts"]["unknown"] == none.sum() and s["placed"] == has.sum()


def test_detect_blobs_green_equals_rgb():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 30, (240, 320, 3)).astype(np.uint8)
    for x, y, v in zip(rng.integers(10, 310, 40), rng.integers(10, 230, 40), rng.integers(60, 256, 40)):
        img[y - 1:y + 2, x - 1:x + 2, 1] = v
    a = detect_blobs(img)
    b = detect_blobs(np.ascontiguousarray(img[..., 1]))
    assert len(a) >= 30 and np.array_equal(a, b)


N = 80


def _align_error(m, tree):
    st = np.array([l["status"] for l in m["leds"]])
    ok = st == "measured"
    P = np.array([l["p"] for l, o in zip(m["leds"], ok) if o], float)
    Y = tree.positions[ok]
    ma, mb = P.mean(0), Y.mean(0)
    U, S, Vt = np.linalg.svd((P - ma).T @ (Y - mb))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = (U @ D @ Vt).T
    s = (S * np.diag(D)).sum() / ((P - ma) ** 2).sum()
    return ok, s, np.linalg.norm(s * (P - ma) @ R.T + mb - Y, axis=1)


@pytest.mark.timeout(900)
def test_phone_scan_against_truth(tmp_path):
    k = (N / 600) ** 0.5
    tree = make_tree(n=N, seed=21, height=180 * k, base_radius=65 * k, bottom=25 * k)
    cfg = WalkConfig(duration=40.0, seed=21, led_stale_prob=0.02)
    cap = simulate(tree, cfg, Faults(foliage=0.0, glint_prob=0.1, noise_sigma=1.5), str(tmp_path / "walk.mp4"))
    scan = PhoneScan(N)
    for t, img in decode_video_frames(cap.video_path):
        scan.add_frame(t, np.ascontiguousarray(img[..., 1]))
    assert all(f.blobs.dtype == np.float32 for f in scan.frames)
    stages = []
    span = float(np.ptp(tree.positions[:, 1]))
    m = scan.process(tree_height_cm=span, progress=lambda s, f, d: stages.append(s))
    assert "decode" in stages and stages[-1] == "solve"
    ok, s, err = _align_error(m, tree)
    assert ok.mean() > 0.85
    assert abs(s - 1) < 0.03
    assert np.median(err) < 0.01 * span and err.max() < 0.05 * span
    summ = PhoneScan.summary(m)
    assert summ["counts"]["measured"] == ok.sum() and summ["n"] == N
    to_json(m)  # serialisable for the page
    d = decode_map(encode_map(m))
    assert d["placed"] == summ["placed"] and d["span_cm"] == pytest.approx(span, rel=0.01)
