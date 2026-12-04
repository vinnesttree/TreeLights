"""Volumetric scanning built into WLED: the phone side.

The WLED usermod `volumetric` serves a page that records the walk-around on the phone and runs
this module in Pyodide (a Web Worker): `PhoneScan` collects the blobs of every video frame (the
page sends each frame's green channel; images are not kept) and then runs the walk pipeline
(timing, tracking, decoding, keyframes, solve) on the recording alone, without an orientation
log. `encode_map` turns the resulting map into the binary `VMAP` v1 the firmware stores.

VMAP v1 (little-endian): a 32-byte header

    0 char[4] "VMAP" | 4 u16 version 1 | 6 u16 header size 32 | 8 u32 n | 12 f32 span_cm (0 unknown)
    16 f32 rmax | 20 f32 center_y | 24 u32 CRC-32 of the records | 28 u16 placed LEDs | 30 u16 flags 0

then n records of 12 bytes: i16 x, y, z (normalised x 8192), i16 rs (normalised x 8192),
u16 u (angle / 2 pi x 65536), u8 status (0 none, 1 measured, 2 single_view, 3 estimated,
4 manual), u8 0. The features are those effects compute (effects/base.py: `TreeGeometry.from_map`
and `Effect.setup`): coordinates normalised by the height span of the placed LEDs, y from the
lowest LED, the axis at x = z = 0.
"""

from __future__ import annotations

import json
import struct
import zlib
from typing import Callable

import numpy as np

from .effects.base import Effect, TreeGeometry
from .reconstruction.solve import SolveInput, solve
from .walk.blobs import detect_blobs
from .walk.process import WalkResult, analyze
from .walk.tracking import Frame

MAGIC = b"VMAP"
VERSION = 1
HEADER = struct.Struct("<4sHHIfffIHH")  # 32 bytes
RECORD = struct.Struct("<hhhhHBB")  # 12 bytes
SCALE = 8192.0
STATUS_CODES = {"measured": 1, "single_view": 2, "estimated": 3, "manual": 4}
STATUS_NAMES = {0: "unknown", **{v: k for k, v in STATUS_CODES.items()}}
MAX_LEDS = 2048  # the scan pattern's code covers this many LEDs


class _Features(Effect):
    """Effect.setup's normalised features, without rendering."""

    def render(self, t, out):  # pragma: no cover - never rendered
        pass


def features(m: dict) -> dict:
    """The per-LED features the effects use, computed exactly as the effects do."""
    tree = TreeGeometry.from_map(m)
    e = _Features()
    e.setup(tree)
    return {"P": e.P, "rs": e.rs, "u": e.u, "rmax": e.rmax, "center_y": float(e.center[1]),
            "has_pos": tree.has_pos, "status": tree.status, "span": tree.span}


def _q(v: np.ndarray, scale: float, lo: int, hi: int) -> np.ndarray:
    return np.clip(np.round(np.asarray(v, float) * scale), lo, hi).astype(np.int64)


def encode_map(m: dict) -> bytes:
    """A TreeLights map dict (map.json) -> VMAP v1 bytes."""
    n = len(m["leds"])
    if n == 0 or n > 65535:
        raise ValueError(f"bad LED count {n}")
    f = features(m)
    has = f["has_pos"]
    st = np.array([STATUS_CODES.get(s, 0) if h else 0 for s, h in zip(f["status"], has)], np.int64)
    placed = st > 0
    P = np.where(placed[:, None], f["P"], 0.0)
    xyz = _q(P, SCALE, -32768, 32767)
    rs = np.where(placed, _q(f["rs"], SCALE, -32768, 32767), 0)
    u = np.where(placed, np.round(f["u"] * 65536.0).astype(np.int64) % 65536, 0)
    rec = bytearray(RECORD.size * n)
    for i in range(n):
        RECORD.pack_into(rec, i * RECORD.size, int(xyz[i, 0]), int(xyz[i, 1]), int(xyz[i, 2]), int(rs[i]), int(u[i]),
                         int(st[i]), 0)
    span_cm = 0.0
    if m.get("units") == "cm" and m.get("tree_height"):
        span_cm = float(f["span"])  # the map is in cm: the LEDs' height span
    hdr = HEADER.pack(MAGIC, VERSION, HEADER.size, n, span_cm, f["rmax"], f["center_y"],
                      zlib.crc32(bytes(rec)) & 0xFFFFFFFF, int(placed.sum()), 0)
    return hdr + bytes(rec)


def decode_map(b: bytes) -> dict:
    """VMAP v1 bytes -> dict with header fields and arrays (x, y, z, rs, u as floats; status)."""
    if len(b) < HEADER.size:
        raise ValueError("too short")
    magic, ver, hsize, n, span_cm, rmax, cy, crc, placed, flags = HEADER.unpack_from(b, 0)
    if magic != MAGIC or ver != VERSION or hsize != HEADER.size:
        raise ValueError("not a VMAP v1 map")
    body = b[hsize:hsize + n * RECORD.size]
    if len(body) != n * RECORD.size:
        raise ValueError("truncated")
    if zlib.crc32(body) & 0xFFFFFFFF != crc:
        raise ValueError("CRC mismatch")
    a = np.frombuffer(body, np.dtype([("x", "<i2"), ("y", "<i2"), ("z", "<i2"), ("rs", "<i2"), ("u", "<u2"),
                                      ("status", "u1"), ("pad", "u1")]))
    return {"n": n, "span_cm": span_cm, "rmax": rmax, "center_y": cy, "id": crc, "placed": placed, "flags": flags,
            "x": a["x"] / SCALE, "y": a["y"] / SCALE, "z": a["z"] / SCALE, "rs": a["rs"] / SCALE,
            "u": a["u"] / 65536.0, "status": a["status"].astype(int)}


def summary(m: dict) -> dict:
    """LED counts by status, plus the warnings."""
    counts = {"measured": 0, "single_view": 0, "estimated": 0, "manual": 0, "unknown": 0}
    for led in m["leds"]:
        s = led["status"] if led.get("p") else "unknown"
        counts[s] = counts.get(s, 0) + 1
    q = m.get("quality", {})
    return {"n": len(m["leds"]), "counts": counts, "placed": len(m["leds"]) - counts["unknown"],
            "warnings": list(q.get("warnings", [])), "median_err_px": q.get("median_err_px")}


def _plain(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def to_json(m: dict) -> str:
    return json.dumps(m, default=_plain, allow_nan=False)


Progress = Callable[[str, float, str], None]  # (stage, fraction 0..1, detail)


class PhoneScan:
    """A walk recorded on the phone: blobs per frame as frames arrive, then the map."""

    def __init__(self, n_leds: int):
        n_leds = int(n_leds)
        if not 1 <= n_leds <= MAX_LEDS:
            raise ValueError(f"LED count {n_leds} outside 1..{MAX_LEDS}")
        self.n = n_leds
        self.frames: list[Frame] = []
        self.width = self.height = 0
        self.result: WalkResult | None = None

    def add_frame(self, t_seconds: float, green: np.ndarray) -> int:
        """Blobs of one frame (green channel, uint8 HxW, or an RGB image); returns the blob count."""
        g = np.asarray(green)
        if g.ndim not in (2, 3):
            raise ValueError("expected an HxW green channel")
        h, w = g.shape[:2]
        if self.frames and (w, h) != (self.width, self.height):
            raise ValueError("frame size changed during the walk")
        self.width, self.height = w, h
        b = detect_blobs(g)
        self.frames.append(Frame(float(t_seconds), b))
        return len(b)

    def process(self, tree_height_cm: float | None = None, progress: Progress | None = None) -> dict:
        """The map (TreeLights map.json dict, with quality and warnings). Raises RuntimeError
        when no LEDs were identified."""
        report = progress or (lambda stage, frac, detail: None)
        if len(self.frames) < 30:
            raise RuntimeError(f"Only {len(self.frames)} frames: the video is too short.")

        def rep_decode(frac: float = 0.0, detail: str = "") -> None:
            report("decode", float(frac), str(detail))

        wr = analyze(self.n, None, (self.frames, self.width, self.height), None, None, None,
                     report_video=rep_decode)
        self.result = wr
        report("decode", 1.0, f"{sum(wr.info.get('decoded', {}).values())} LEDs identified")
        notes = [s for s in wr.notes if not s.startswith("Video frames were timed")]
        if not wr.obs:
            why = " ".join(notes) or "Is the pattern visible in the video?"
            raise RuntimeError("No LEDs were identified in the walk. " + why)
        report("solve", 0.0, "Building the 3D map")
        steps = {"Solving camera positions": 0.0, "Building LED hypotheses": 0.55, "Selecting the chain": 0.7,
                 "Filling in LEDs": 0.9}

        def solve_progress(msg: str) -> None:
            frac = next((v for k, v in steps.items() if msg.startswith(k)), None)
            if frac is not None:
                report("solve", frac, msg.rstrip("."))

        h = float(tree_height_cm) if tree_height_cm else None
        m = solve(SolveInput(self.n, wr.obs, wr.segments, h, [], {}, None, wr.info.get("focal_prior"), "phone"),
                  progress=solve_progress)
        m["quality"]["walk"] = {k: v for k, v in wr.info.items() if k != "window_s"}
        m["quality"]["warnings"] = notes + m["quality"]["warnings"]
        report("solve", 1.0, "Done")
        return m

    @staticmethod
    def summary(m: dict) -> dict:
        return summary(m)
