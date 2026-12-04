"""The kernels compiled to WebAssembly (server/native, build_wasm.sh), through the Pyodide shim
(treelights/pyodide/treelights_native.py), against the native module (or the Python fallbacks
where it isn't installed).

Pyodide runs under Node. The cases are pickled here, run there through the same callers as in
CPython (sfm.bundle_adjust, fill.solve_gap, ...), and their results compared here. Skipped
unless Node, the `pyodide` npm package, the Pyodide runtime with numpy/scipy/opencv, and the
built wasm are all found:
  TREELIGHTS_NODE              node (default: node on the PATH, or /opt/node22/bin/node)
  TREELIGHTS_PYODIDE_NODE_MODULES  directory holding node_modules/pyodide (or node_modules itself)
  TREELIGHTS_PYODIDE_DIR       the Pyodide distribution (pyodide.asm.wasm, the wheels)
  TREELIGHTS_WASM              the kernels (default: server/native/wasm/treelights_native.wasm)
  TREELIGHTS_WASM_WALK         optional pickled WalkResult for the end-to-end solve
                               (TREELIGHTS_WASM_WALK_N: its LED count, default 120); without
                               it a small walk is simulated.
"""

from __future__ import annotations

import copy
import os
import pickle
import shutil
import subprocess
import textwrap
from pathlib import Path

import numpy as np
import pytest

from treelights import native
from treelights.walk.tracking import Frame

SERVER = Path(__file__).resolve().parents[1]
_SCRATCH = Path("/tmp/claude-0/s/897527558794/scratchpad/pyo")  # where the defaults happen to be


def _first(*paths) -> Path | None:
    for p in paths:
        if p and Path(p).exists():
            return Path(p)
    return None


def _node() -> Path | None:
    return _first(os.environ.get("TREELIGHTS_NODE"), shutil.which("node"), "/opt/node22/bin/node")


def _pyodide_module() -> Path | None:
    base = _first(os.environ.get("TREELIGHTS_PYODIDE_NODE_MODULES"), _SCRATCH / "node_modules")
    if base is None:
        return None
    return _first(base / "pyodide" / "pyodide.mjs", base / "node_modules" / "pyodide" / "pyodide.mjs")


def _pyodide_dir() -> Path | None:
    d = _first(os.environ.get("TREELIGHTS_PYODIDE_DIR"), _SCRATCH / "full")
    if d is None or not (d / "pyodide.asm.wasm").exists() or not list(d.glob("scipy-*.whl")):
        return None
    return d


def _wasm() -> Path | None:
    return _first(os.environ.get("TREELIGHTS_WASM"), SERVER / "native" / "wasm" / "treelights_native.wasm")


NODE, PYODIDE_MJS, PYODIDE_DIR, WASM = _node(), _pyodide_module(), _pyodide_dir(), _wasm()
pytestmark = pytest.mark.skipif(
    None in (NODE, PYODIDE_MJS, PYODIDE_DIR, WASM),
    reason="needs node, the pyodide npm package, the Pyodide runtime and the built wasm (see the docstring)")

# Runs in Node: instantiates the kernels (no imports), starts Pyodide, runs a Python file.
RUNNER = """
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
const [pyMod, indexURL, serverDir, wasmPath, workDir, script] = process.argv.slice(2);
const { loadPyodide } = await import(pathToFileURL(pyMod).href);
globalThis.treelightsNative = (await WebAssembly.instantiate(readFileSync(wasmPath), {})).instance.exports;
const py = await loadPyodide({ indexURL });
await py.loadPackage(["numpy", "scipy", "opencv-python"], { messageCallback: () => {} });
py.mountNodeFS("/tl", serverDir);
py.mountNodeFS("/work", workDir);
await py.runPythonAsync(readFileSync(script, "utf8"));
"""

# The cases, through the same callers in CPython and in Pyodide.
RUN_CASES = """
import copy, time
from treelights import native
from treelights.reconstruction import fill as F, hypotheses as H, sfm
from treelights.walk import tracking
from treelights.walk.process import solve_walk


def run_cases(cases):
    out = {}
    for name, (kind, args) in cases.items():
        t0 = time.perf_counter()
        if kind == "bundle_adjust":
            segs, cams, kw = args
            r = copy.deepcopy(cams)
            sfm.bundle_adjust(segs, r, "s0", "s1", **kw)
        elif kind == "ba_residuals":
            r = native.lib.ba_residuals(*args) if native.lib is not None else None
        elif kind == "solve_gap":
            r = F.solve_gap(*args)
        elif kind == "build_hypotheses":
            r = H.build_hypotheses(*args)
        elif kind == "refine_points":
            r = F.refine_points(*args)
        elif kind == "track":
            frames, K, gyro = args
            seen = []
            ts = tracking.track(frames, K, use_gyro=gyro, progress=seen.append)
            r = (ts.rows, ts.n_tracks, ts.shifts, seen)
        elif kind == "solve_walk":
            wr, n, span = args
            r = solve_walk(wr, n, span, [], {})
        out[name] = (r, time.perf_counter() - t0)
    return out
"""

# Runs in Pyodide: the shim as `treelights_native`, counting the kernel calls.
IN_PYODIDE = """
import pickle, sys, types
sys.path[:0] = ["/tl", "/tl/treelights/pyodide"]
import treelights_native as shim
from treelights import native
assert native.lib is shim, native.lib
calls = {}
def counted(name):
    f = getattr(shim, name)
    def g(*a, **k):
        calls[name] = calls.get(name, 0) + 1
        return f(*a, **k)
    return g
native.lib = types.SimpleNamespace(**{n: counted(n) for n in
    ("ba_minimize", "ba_residuals", "solve_gap", "build_hypotheses", "refine_points", "track", "version")})
with open("/work/cases.pkl", "rb") as f:
    cases = pickle.load(f)
exec(RUN_CASES)
res = run_cases(cases)
with open("/work/out.pkl", "wb") as f:
    pickle.dump({"res": res, "calls": calls, "version": shim.version()}, f)
"""


def _track_frames():
    """test_native_track's noisy constellation (shorter) and its gyro case."""
    from test_native_track import _blobs  # noqa: PLC0415

    rng = np.random.default_rng(11)
    base = rng.uniform([50, 50], [910, 490], (120, 2))
    frames = []
    for i in range(150):
        t = i / 30 + rng.normal(0, 0.002)
        shift = np.array([40 * t + 4 * np.sin(5 * t), 8 * np.sin(1.5 * t)])
        xy = base + shift + rng.normal(0, 0.4, base.shape)
        show = rng.random(len(base)) > (0.9 if i % 15 in (7, 8) else 0.1)
        clutter = rng.uniform([0, 0], [960, 540], (rng.integers(0, 30), 2))
        pts = np.vstack([xy[show], clutter])
        frames.append(Frame(t, _blobs(pts, rng) if len(pts) else np.zeros((0, 6), np.float32)))
    frames.append(Frame(frames[-1].t + 0.05, np.zeros((0, 6), np.float32)))
    rng = np.random.default_rng(6)
    f = 750.0
    K = np.array([[f, 0, 479.5], [0, f, 269.5], [0, 0, 1.0]])
    P = np.c_[rng.uniform(-60, 60, (80, 2)), rng.uniform(250, 350, 80)]
    gyro = []
    for i in range(120):
        a = np.radians(40 * i / 30)
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        X = P @ R.T + [0.02 * i, 0, 0]
        uv = X[:, :2] / X[:, 2:3] * f + K[:2, 2] + rng.normal(0, 0.3, (len(P), 2))
        ok = (X[:, 2] > 0) & (uv[:, 0] > 0) & (uv[:, 0] < 960) & (uv[:, 1] > 0) & (uv[:, 1] < 540)
        ok &= rng.random(len(P)) > 0.05
        gyro.append(Frame(i / 30, _blobs(uv[ok], rng), R=None if i == 50 else R))
    return frames, (gyro, K)


def _ba_residual_args(fix_f0: bool):
    """The problem of test_native_ba's gradient test, as bundle_adjust lays it out."""
    from test_native_ba import scene  # noqa: PLC0415

    from treelights.reconstruction import sfm  # noqa: PLC0415
    from treelights.reconstruction.camera import to_rvec  # noqa: PLC0415

    segs, cams = scene(1, n_cams=5, n_pts=30)
    sids = list(cams.poses)
    free = [s for s in sids if s != "s0"]
    leds = sorted(cams.points)
    li = {l: k for k, l in enumerate(leds)}
    obs = [(sids.index(s), li[l], uv) for s in sids for l, uv in segs[s].leds.items() if l in li]
    rng = np.random.default_rng(3)
    x = np.concatenate([[np.log(cams.f0), -0.03, 0.01], rng.normal(0, 0.01, len(sids)),
                        np.concatenate([np.r_[to_rvec(cams.poses[s][0]), cams.poses[s][1]] for s in free]),
                        np.array([cams.points[l] for l in leds]).ravel()])
    R0, t0 = cams.poses["s0"]
    C1 = -cams.poses["s1"][0].T @ cams.poses["s1"][1]
    return (x, np.array([o[0] for o in obs], np.int64), np.array([o[1] for o in obs], np.int64),
            np.array([o[2] for o in obs], float), np.full(len(sids), 1280.0), np.full(len(sids), 639.5),
            np.full(len(sids), 359.5), np.array([-1] + list(range(len(free))), np.int64), R0, t0, len(leds), fix_f0,
            float(np.log(cams.f0)) + 0.01, sfm.FOCAL_PRIOR, 1, float(np.linalg.norm(C1 + R0.T @ t0)) * 1.1)


def _walk(tmp: Path):
    """(WalkResult, n, span): a pickled walk if given, else a small simulated one."""
    path = os.environ.get("TREELIGHTS_WASM_WALK")
    if path:
        n = int(os.environ.get("TREELIGHTS_WASM_WALK_N", "120"))
        with open(path, "rb") as f:
            return pickle.load(f), n, 180 * (n / 600) ** 0.5
    from treelights.sim.scene import Faults  # noqa: PLC0415
    from treelights.sim.tree import make_tree  # noqa: PLC0415
    from treelights.sim.walksim import WalkConfig, decode_video_frames, simulate  # noqa: PLC0415
    from treelights.walk.process import analyze, frames_from_images  # noqa: PLC0415

    n = 60
    k = (n / 600) ** 0.5
    tree = make_tree(n=n, seed=21, height=180 * k, base_radius=65 * k, bottom=25 * k)
    cap = simulate(tree, WalkConfig.ideal(duration=40.0, seed=21),
                   Faults(foliage=0.0, glint_prob=0.0, noise_sigma=0.0, shot_noise=0.0), str(tmp / "walk.mp4"))
    video = frames_from_images(decode_video_frames(cap.video_path))
    return analyze(n, None, video, None, None, None), n, 180 * k


def _cases(tmp: Path) -> dict:
    from test_native_ba import scene as ba_scene  # noqa: PLC0415
    from test_native_fill import _gap  # noqa: PLC0415
    from test_native_hyp import scene as hyp_scene  # noqa: PLC0415

    from treelights.reconstruction import fill as F  # noqa: PLC0415
    from treelights.reconstruction.chain import Bounds  # noqa: PLC0415

    cases: dict = {}
    for seed, fix_f0, nfev in ((5, False, 25), (4, True, 10)):
        segs, cams = ba_scene(seed)
        cases[f"ba{seed}"] = ("bundle_adjust", (segs, cams, {"max_nfev": nfev, "fix_f0": fix_f0}))
    for fix_f0 in (False, True):
        cases[f"res{int(fix_f0)}"] = ("ba_residuals", _ba_residual_args(fix_f0))
    for m, tight, seed in ((5, 0.8, 0), (30, 0.7, 1), (40, 1.2, 2)):
        cases[f"gap{m}"] = ("solve_gap", _gap(m, seed, tight))
    a, _b, links, path, rays, s = _gap(20, 5, 0.7)
    cases["gap_open"] = ("solve_gap", (a, None, links[:-1], path, rays, s))  # the end of the chain
    for seed, k1, k2 in ((0, 0.05, -0.01), (2, -0.2, 0.08)):
        _P, cams, obs = hyp_scene(seed, k1=k1, k2=k2)
        obs["s0"][999] = [{"x": 1.0, "y": 2.0}]
        cases[f"hyp{seed}"] = ("build_hypotheses", (obs, cams, 60))
    P, cams, obs = hyp_scene(3, k1=0.03, k2=0.0)
    views = {s: F.View(s, R, t, cams.intrinsics(s), 1280, 720) for s, (R, t) in cams.poses.items()}
    rng = np.random.default_rng(5)
    leds = [i for i in range(60) if i not in (20, 21)]
    support = {i: [(s, np.array([o[i][0]["x"], o[i][0]["y"]])) for s, o in obs.items() if i in o] for i in leds}
    pos = {i: P[i] + rng.normal(0, 0.5, 3) for i in leds}
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    bounds = Bounds(base=float(np.median(d)), base_raw=float(np.median(d)),
                    bound=np.where(np.arange(59) % 13 == 5, np.inf, 0.8 * d), kind=["normal"] * 59, trusted_links=50)
    cases["refine"] = ("refine_points", (pos, support, views, bounds, {i: 0.05 for i in leds}))
    frames, (gyro, K) = _track_frames()
    cases["track"] = ("track", (frames, None, False))
    cases["track_gyro"] = ("track", (gyro, K, True))
    cases["walk"] = ("solve_walk", _walk(tmp))
    return cases


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """(cases, CPython results, Pyodide results, kernel calls in Pyodide, version)."""
    tmp = tmp_path_factory.mktemp("wasm")
    cases = _cases(tmp)
    ns: dict = {}
    exec(RUN_CASES, ns)  # noqa: S102
    ref = ns["run_cases"](copy.deepcopy(cases))
    with open(tmp / "cases.pkl", "wb") as f:
        pickle.dump(cases, f)
    (tmp / "runner.mjs").write_text(RUNNER)
    (tmp / "run.py").write_text(f"RUN_CASES = {RUN_CASES!r}\n" + textwrap.dedent(IN_PYODIDE))
    p = subprocess.run([str(NODE), str(tmp / "runner.mjs"), str(PYODIDE_MJS), str(PYODIDE_DIR) + "/", str(SERVER),
                        str(WASM), str(tmp), str(tmp / "run.py")], capture_output=True, text=True, timeout=1200)
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-3000:])
    with open(tmp / "out.pkl", "rb") as f:
        out = pickle.load(f)
    t_ref, t_wasm = ref["walk"][1], out["res"]["walk"][1]
    print(f"\nsolve_walk ({cases['walk'][1][1]} LEDs): CPython {t_ref:.1f} s, Pyodide with the wasm kernels {t_wasm:.1f} s")
    return cases, ref, out["res"], out["calls"], out["version"]


REF_NATIVE = native.lib is not None


def test_every_kernel_ran_in_wasm(runs):
    _cases, _ref, _res, calls, version = runs
    assert version == (native.lib.version() if REF_NATIVE else "0.1.0")
    for name in ("ba_minimize", "ba_residuals", "solve_gap", "build_hypotheses", "refine_points", "track"):
        assert calls.get(name, 0) > 0, (name, calls)


def test_bundle_adjust(runs):
    cases, ref, res, _calls, _v = runs
    for name in ("ba5", "ba4"):
        a, b = ref[name][0], res[name][0]
        if REF_NATIVE:  # the same solver: the same minimum, up to libm's last bits
            assert b.cost == pytest.approx(a.cost, rel=1e-6)
            assert b.f0 == pytest.approx(a.f0, rel=1e-6)
            scale = max(np.linalg.norm(a.center(s)) for s in a.poses)
            for s in a.poses:
                assert np.abs(b.center(s) - a.center(s)).max() < 1e-6 * scale
            assert set(a.points) == set(b.points)
            assert max(np.abs(a.points[i] - b.points[i]).max() for i in a.points) < 1e-6 * scale
        else:  # as test_native_ba: no worse than scipy at the same budget
            assert b.cost <= a.cost * 1.001


def test_ba_residuals(runs):
    cases, ref, res, _calls, _v = runs
    for name in ("res0", "res1"):
        r, g = res[name][0]
        x = cases[name][1][0]
        assert r.dtype == g.dtype == np.float64 and g.shape == x.shape
        if REF_NATIVE:
            ra, ga = ref[name][0]
            np.testing.assert_allclose(r, ra, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(g, ga, rtol=1e-9, atol=1e-9 * np.abs(ga).max())


def test_solve_gap(runs):
    from test_native_fill import _cost  # noqa: PLC0415

    cases, ref, res, _calls, _v = runs
    for name in ("gap5", "gap30", "gap40", "gap_open"):
        g = cases[name][1]
        a, b = ref[name][0], res[name][0]
        assert b.shape == a.shape and b.dtype == np.float64
        if REF_NATIVE:
            np.testing.assert_allclose(b, a, rtol=0, atol=1e-6 * g[5])
        elif g[1] is not None:  # as test_native_fill: never a higher cost than scipy's
            assert _cost(*g, b) <= _cost(*g, a) * (1 + 1e-9) + 1e-9


def test_build_hypotheses(runs):
    _cases, ref, res, _calls, _v = runs
    for name in ("hyp0", "hyp2"):
        a, b = ref[name][0], res[name][0]
        assert set(a) == set(b) and len(a) > 50
        for led in a:
            assert len(a[led]) == len(b[led])
            for x, y in zip(a[led], b[led]):
                assert x.segs == y.segs
                assert all(np.array_equal(u, v) for u, v in zip(x.uv, y.uv))
                # The tolerances of test_native_hyp (native against Python).
                assert np.abs(y.X - x.X).max() < 1e-6 + 1e-5 * x.sigma
                assert y.sigma == pytest.approx(x.sigma, rel=1e-4, abs=1e-6)
                for f in ("err_px", "nerr", "angle_deg", "score", "diffuse"):
                    assert getattr(y, f) == pytest.approx(getattr(x, f), abs=1e-5), f


def test_refine_points(runs):
    cases, ref, res, _calls, _v = runs
    pos = cases["refine"][1][0]
    a, b = ref["refine"][0], res["refine"][0]
    assert set(a) == set(b) == set(pos)
    moved = max(np.linalg.norm(a[i] - pos[i]) for i in pos)
    diff = max(np.linalg.norm(a[i] - b[i]) for i in pos)
    assert moved > 0.1
    assert diff < (1e-9 if REF_NATIVE else 1e-3) * moved, (diff, moved)


def test_track(runs):
    _cases, ref, res, _calls, _v = runs
    for name in ("track", "track_gyro"):
        (ra, na, sa, pa), (rb, nb, sb, pb) = ref[name][0], res[name][0]
        assert nb == na and isinstance(nb, int)
        assert rb.shape == ra.shape and rb.dtype == np.float64
        np.testing.assert_array_equal(rb, ra)  # same detections, same ids, same order
        np.testing.assert_allclose(sb, sa, rtol=0, atol=1e-9)
        assert pb and pb[0] == 0.0 and all(0 <= s < 1 for s in pb)
        if REF_NATIVE:
            assert pb == pa


def test_solve_walk_end_to_end(runs):
    """A whole solve in Pyodide with the wasm kernels gives the map CPython gives."""
    cases, ref, res, _calls, _v = runs
    _wr, n, span = cases["walk"][1]
    a, b = ref["walk"][0], res["walk"][0]
    sa = [l["status"] for l in a["leds"]]
    sb = [l["status"] for l in b["leds"]]
    assert len(sa) == len(sb) == n
    assert sum(s == "measured" for s in sa) > 0.8 * n
    same = [k for k in range(n) if sa[k] == sb[k] and a["leds"][k].get("p") is not None]
    assert len(same) >= (n if REF_NATIVE else 0.95 * n) - sum(a["leds"][k].get("p") is None for k in range(n))
    d = np.array([np.linalg.norm(np.subtract(a["leds"][k]["p"], b["leds"][k]["p"])) for k in same])
    if REF_NATIVE:
        assert d.max() < 1e-4 * span, d.max()
    else:
        assert np.median(d) < 0.01 * span
