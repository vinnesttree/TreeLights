"""The Rust kernels (server/native) compiled to WebAssembly, for Pyodide.

The same functions, arguments and results as the PyO3 module `treelights_native`, so that
`treelights/native.py` loads this file unchanged when it is importable as
`treelights_native` (put this directory on sys.path, or copy the file to the top level).

The JavaScript side instantiates server/native/wasm/treelights_native.wasm (no imports)
before Python imports this module:
    globalThis.treelightsNative = (await WebAssembly.instantiate(bytes, {})).instance.exports
Without it, importing this module raises ImportError (and the Python fallbacks are used).

Arguments go to the kernels as one blob in wasm memory, and the results come back as
another; the format is in server/native/WASM.md (and src/wasm.rs).
"""

from __future__ import annotations

import struct

import numpy as np

try:
    import js  # type: ignore[import-not-found]

    _x = getattr(js, "treelightsNative", None)
except ImportError:
    _x = None
if _x is None or not hasattr(_x, "tl_version"):
    raise ImportError("treelightsNative (the wasm kernels) is not set up")

_NONE, _F64, _I64, _U8 = 0, 1, 2, 3
_DTYPES = {_F64: np.dtype("<f8"), _I64: np.dtype("<i8"), _U8: np.dtype("u1")}
_CODES = {np.dtype("<f8"): _F64, np.dtype("<i8"): _I64, np.dtype("u1"): _U8}
_HEADER = struct.Struct("<IIiI")


def _pad8(n: int) -> int:
    return (n + 7) & ~7


def _arr(a, dtype, ndim: int, name: str) -> np.ndarray:
    a = np.ascontiguousarray(a, dtype)
    if a.ndim != ndim:
        raise TypeError(f"{name}: expected a {ndim}-d array, got {a.ndim}-d")
    return a


def _f(v) -> np.ndarray:
    return np.array(float(v), np.float64)


def _i(v) -> np.ndarray:
    return np.array(int(v), np.int64)


def _view(ptr: int, n: int):
    # A fresh view each time: growing the wasm memory detaches the old buffer.
    return js.Uint8Array.new(_x.memory.buffer, ptr, n)


def _encode(items: list) -> bytearray:
    total = _HEADER.size
    for a in items:
        total = _pad8(_pad8(total + 4 + 4 * (0 if a is None else a.ndim)) + (0 if a is None else a.nbytes))
    buf = bytearray(total)
    raw = np.frombuffer(buf, np.uint8)
    _HEADER.pack_into(buf, 0, total, len(items), 0, 0)
    o = _HEADER.size
    for a in items:
        if a is None:
            struct.pack_into("<BBH", buf, o, _NONE, 0, 0)
            o = _pad8(o + 4)
            continue
        struct.pack_into(f"<BBH{a.ndim}I", buf, o, _CODES[a.dtype], a.ndim, 0, *a.shape)
        o = _pad8(o + 4 + 4 * a.ndim)
        if a.nbytes:
            raw[o : o + a.nbytes] = a.reshape(-1).view(np.uint8)
        o = _pad8(o + a.nbytes)
    return buf


def _decode(ptr: int) -> list:
    """The items of a result blob (arrays; 0-d i64 items as int), freeing it."""
    ptr &= 0xFFFFFFFF
    if not ptr:
        raise MemoryError("wasm kernels: out of memory")
    head = bytearray(_HEADER.size)
    _view(ptr, _HEADER.size).assign_to(head)
    total = _HEADER.unpack_from(head)[0]
    buf = bytearray(total)
    _view(ptr, total).assign_to(buf)
    _x.tl_free(ptr, total)
    _total, n, status, _ = _HEADER.unpack_from(buf)
    out = []
    o = _HEADER.size
    for _ in range(n):
        code, ndim, _z = struct.unpack_from("<BBH", buf, o)
        shape = struct.unpack_from(f"<{ndim}I", buf, o + 4)
        o = _pad8(o + 4 + 4 * ndim)
        dt = _DTYPES[code]
        count = int(np.prod(shape, dtype=np.int64))
        a = np.frombuffer(buf, dt, count, o).reshape(shape) if count else np.zeros(shape, dt)
        o = _pad8(o + count * dt.itemsize)
        out.append(int(a) if ndim == 0 and code == _I64 else a)
    if status != 0:
        raise ValueError(bytes(out[0]).decode("utf-8", "replace"))
    return out


def _call(name: str, items: list) -> list:
    buf = _encode(items)
    ptr = _x.tl_alloc(len(buf)) & 0xFFFFFFFF
    if not ptr:
        raise MemoryError("wasm kernels: out of memory")
    try:
        _view(ptr, len(buf)).assign(buf)
        res = getattr(_x, "tl_" + name)(ptr)
    finally:
        _x.tl_free(ptr, len(buf))
    return _decode(res)


def version() -> str:
    return bytes(_decode(_x.tl_version())[0]).decode()


def _ba_args(obs_s, obs_p, obs_uv, size, cx, cy, free_idx, r_fix, t_fix, npts, fix_f0, logf0, focal_prior,
             scale_ref, scale0) -> list:
    f8, i8 = np.float64, np.int64
    return [_arr(obs_s, i8, 1, "obs_s"), _arr(obs_p, i8, 1, "obs_p"), _arr(obs_uv, f8, 2, "obs_uv"),
            _arr(size, f8, 1, "size"), _arr(cx, f8, 1, "cx"), _arr(cy, f8, 1, "cy"),
            _arr(free_idx, i8, 1, "free_idx"), _arr(r_fix, f8, 2, "r_fix"), _arr(t_fix, f8, 1, "t_fix"),
            _i(npts), _i(bool(fix_f0)), _f(logf0), _f(focal_prior), _i(scale_ref), _f(scale0)]


def ba_minimize(x0, obs_s, obs_p, obs_uv, size, cx, cy, free_idx, r_fix, t_fix, npts, fix_f0, logf0, focal_prior,
                scale_ref, scale0, max_nfev, f_scale) -> np.ndarray:
    args = _ba_args(obs_s, obs_p, obs_uv, size, cx, cy, free_idx, r_fix, t_fix, npts, fix_f0, logf0, focal_prior,
                    scale_ref, scale0)
    return _call("ba_minimize", [_arr(x0, np.float64, 1, "x0"), *args, _i(max_nfev), _f(f_scale)])[0]


def ba_residuals(x, obs_s, obs_p, obs_uv, size, cx, cy, free_idx, r_fix, t_fix, npts, fix_f0, logf0, focal_prior,
                 scale_ref, scale0) -> tuple[np.ndarray, np.ndarray]:
    args = _ba_args(obs_s, obs_p, obs_uv, size, cx, cy, free_idx, r_fix, t_fix, npts, fix_f0, logf0, focal_prior,
                    scale_ref, scale0)
    r, g = _call("ba_residuals", [_arr(x, np.float64, 1, "x"), *args])
    return r, g


def solve_gap(a, b, links, path, x0, ray_k, ray_c, ray_d, scale_ref) -> np.ndarray:
    f8 = np.float64
    return _call("solve_gap", [
        _arr(a, f8, 1, "a"), None if b is None else _arr(b, f8, 1, "b"), _arr(links, f8, 1, "links"),
        _arr(path, f8, 2, "path"), _arr(x0, f8, 2, "x0"), _arr(ray_k, np.int64, 1, "ray_k"),
        _arr(ray_c, f8, 2, "ray_c"), _arr(ray_d, f8, 2, "ray_d"), _f(scale_ref)])[0]


def build_hypotheses(cam_r, cam_t, cam_k, e_led, e_seg, e_xy, e_score, e_sigma, e_diffuse, n_leds, merge):
    f8, i8 = np.float64, np.int64
    led, x, stats, off, idx = _call("build_hypotheses", [
        _arr(cam_r, f8, 3, "cam_r"), _arr(cam_t, f8, 2, "cam_t"), _arr(cam_k, f8, 2, "cam_k"),
        _arr(e_led, i8, 1, "e_led"), _arr(e_seg, i8, 1, "e_seg"), _arr(e_xy, f8, 2, "e_xy"),
        _arr(e_score, f8, 1, "e_score"), _arr(e_sigma, f8, 1, "e_sigma"), _arr(e_diffuse, np.uint8, 1, "e_diffuse"),
        _i(n_leds), _f(merge)])
    return led, x, stats, off, idx


def refine_points(cam_r, cam_t, cam_k, p0, obs_k, obs_cam, obs_uv, link_k, allowed, scale) -> np.ndarray:
    f8, i8 = np.float64, np.int64
    return _call("refine_points", [
        _arr(cam_r, f8, 3, "cam_r"), _arr(cam_t, f8, 2, "cam_t"), _arr(cam_k, f8, 2, "cam_k"), _arr(p0, f8, 2, "p0"),
        _arr(obs_k, i8, 1, "obs_k"), _arr(obs_cam, i8, 1, "obs_cam"), _arr(obs_uv, f8, 2, "obs_uv"),
        _arr(link_k, i8, 1, "link_k"), _arr(allowed, f8, 1, "allowed"), _f(scale)])[0]


def track(blobs, offsets, t, h, has_h, params, progress=None):
    """-> (rows (M,7), n_tracks, shifts (F,2)); progress(fraction) is called as by the
    native module (every 1% of the frames, from 0)."""
    params = [float(p) for p in params]
    f8 = np.float64
    t = _arr(t, f8, 1, "t")
    (handle,) = _call("track_new", [
        _arr(blobs, f8, 2, "blobs"), _arr(offsets, np.int64, 1, "offsets"), t, _arr(h, f8, 3, "h"),
        _arr(has_h, bool, 1, "has_h").view(np.uint8), np.array(params, f8)])
    try:
        nf = len(t)
        every = max(nf // 100, 1)
        fi = 0
        while progress is not None and fi < nf:
            if fi % every == 0:
                progress(fi / nf)
            fi = _x.tl_track_step(handle, every - fi % every)
    except BaseException:
        _x.tl_track_drop(handle)
        raise
    rows, n_tracks, shifts = _decode(_x.tl_track_finish(handle))
    return rows, n_tracks, shifts
