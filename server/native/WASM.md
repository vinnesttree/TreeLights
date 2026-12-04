# The kernels as WebAssembly

The same Rust kernels as the PyO3 module, built for `wasm32-unknown-unknown` so that the
Python pipeline can use them in Pyodide (in the browser), where the pure-Python fallbacks
are far too slow.

## Build

```sh
rustup target add wasm32-unknown-unknown   # once
server/native/build_wasm.sh                # -> server/native/wasm/treelights_native.wasm
```

That is `cargo build --release --target wasm32-unknown-unknown --no-default-features
--features wasm` (opt-level 3, fat LTO, one codegen unit, symbols stripped, panic = abort),
then `wasm-opt -O3` if binaryen is installed. Cargo features:

| feature | default | what |
|---|---|---|
| `python` | yes | the PyO3 module `treelights_native` (maturin) |
| `parallel` | yes | rayon for the per-LED hypotheses; without it the same loop runs sequentially, with identical results |
| `wasm` | no | the C ABI below (`src/wasm.rs`) |

## JavaScript side

The module has **no imports** and exports its memory:

```js
const bytes = await (await fetch("treelights_native.wasm")).arrayBuffer();
globalThis.treelightsNative = (await WebAssembly.instantiate(bytes, {})).instance.exports;
// then, in Pyodide: sys.path holds the directory of treelights_native.py (the shim)
```

The shim `server/treelights/pyodide/treelights_native.py` must be importable as
`treelights_native`; `treelights/native.py` then loads it like the PyO3 module. It has the
same functions, arguments, dtypes and results. If `globalThis.treelightsNative` is missing,
importing it raises ImportError and the Python fallbacks are used. One instance serves one
Pyodide (calls are synchronous; no threads).

## Exports

All pointers and sizes are i32. Every kernel takes one input blob and returns a new result
blob, which the caller frees.

| export | |
|---|---|
| `memory` | the linear memory (re-create views after any call: it may grow) |
| `tl_alloc(size) -> ptr` | allocate `size` bytes, 8-byte aligned (0: out of memory) |
| `tl_free(ptr, size)` | free memory from `tl_alloc`, or a result blob (`size` = its total bytes) |
| `tl_version() -> blob` | the crate version (u8 item, UTF-8) |
| `tl_ba_minimize(in) -> blob` | `ba_minimize`: inputs in the order of the Python signature |
| `tl_ba_residuals(in) -> blob` | `ba_residuals` |
| `tl_solve_gap(in) -> blob` | `solve_gap` (`b` may be a none item) |
| `tl_build_hypotheses(in) -> blob` | `build_hypotheses` |
| `tl_refine_points(in) -> blob` | `refine_points` |
| `tl_track_new(in) -> blob` | `track` without `progress` (`has_h` as u8): a blob with one i64 scalar, the run's handle; the input can be freed at once |
| `tl_track_step(handle, n) -> frames` | process up to `n` more frames; returns the frames done so far |
| `tl_track_finish(handle) -> blob` | finish the frames left and free the run: (rows, n_tracks, shifts) |
| `tl_track_drop(handle)` | free a run without finishing it |

`track` runs in steps so that the shim calls `progress` at the same frames as the native
module (every 1% of the frames).

## Blobs

Inputs and results use one format: little-endian, the blob 8-byte aligned.

```
header, 16 bytes: u32 total bytes, u32 number of items, i32 status (0 ok, 1 error), u32 0
item:             u8 dtype, u8 ndim, u16 0, u32 shape[ndim], zero padding to a multiple of 8,
                  the data in C order, zero padding to a multiple of 8
dtype:            0 none (ndim 0, no data), 1 f64, 2 i64, 3 u8
```

Scalars are 0-d items (floats f64; ints and bools i64). Results are the arrays of the Python
function, in order; an i64 scalar is returned to Python as int. A result with status 1 holds
one u8 item, the error message: the shim raises ValueError with it, where the PyO3 module
raises ValueError with the same message. The shim checks dtypes and dimensions itself
(converting arrays to the dtype the kernel takes, TypeError on the wrong number of
dimensions).

A panic (a bug, not bad input) traps: the call raises a JavaScript RuntimeError in Python.
The instance can still be used, but memory held by the failed call is not freed.
