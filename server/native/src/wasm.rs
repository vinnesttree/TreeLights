//! C ABI for wasm32-unknown-unknown (feature `wasm`): the kernels without Python, for the
//! Pyodide shim `treelights/pyodide/treelights_native.py`. The protocol is in WASM.md.
//!
//! Inputs and results are "blobs" in wasm memory, 8-byte aligned, little-endian:
//!   header (16 bytes): u32 total bytes, u32 number of items, i32 status (0 ok, 1 error), u32 0
//!   item: u8 dtype, u8 ndim, u16 0, u32 shape[ndim], zero padding to 8 bytes, then the data
//!         in C order, zero padding to 8 bytes.
//! dtypes: 0 none (ndim 0, no data), 1 f64, 2 i64, 3 u8. Scalars are 0-d arrays. An error
//! result has status 1 and one u8 item, the message (UTF-8).

use std::alloc::{alloc, dealloc, Layout};

use crate::{ba, fill, hyp, track, Nd};

const HEADER: usize = 16;
const NONE: u8 = 0;
const F64: u8 = 1;
const I64: u8 = 2;
const U8: u8 = 3;

fn pad8(n: usize) -> usize {
    (n + 7) & !7
}

/// Allocate `size` bytes (8-byte aligned) for the caller; free with `tl_free(ptr, size)`.
#[no_mangle]
pub extern "C" fn tl_alloc(size: usize) -> *mut u8 {
    let Ok(layout) = Layout::from_size_align(size.max(1), 8) else {
        return std::ptr::null_mut();
    };
    unsafe { alloc(layout) }
}

/// Free memory from `tl_alloc`, or a result blob (size = its total bytes).
///
/// # Safety
/// `ptr` must come from `tl_alloc(size)` or be a result blob of `size` bytes.
#[no_mangle]
pub unsafe extern "C" fn tl_free(ptr: *mut u8, size: usize) {
    if !ptr.is_null() {
        dealloc(ptr, Layout::from_size_align_unchecked(size.max(1), 8));
    }
}

// ---- reading an input blob ---------------------------------------------------------------

struct Item<'a> {
    dtype: u8,
    shape: Vec<usize>,
    data: &'a [u8],
}

fn rd32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// The items of the blob at `ptr`.
///
/// # Safety
/// `ptr` must point to a blob (8-byte aligned) whose header holds its true size.
unsafe fn parse<'a>(ptr: *const u8) -> Result<Vec<Item<'a>>, String> {
    if ptr.is_null() || !(ptr as usize).is_multiple_of(8) {
        return Err("input blob: bad pointer".into());
    }
    let head = std::slice::from_raw_parts(ptr, HEADER);
    let total = rd32(head, 0) as usize;
    let n = rd32(head, 4) as usize;
    if total < HEADER {
        return Err("input blob: bad size".into());
    }
    let b = std::slice::from_raw_parts(ptr, total);
    let mut o = HEADER;
    let mut items = Vec::with_capacity(n);
    for _ in 0..n {
        if o + 4 > total {
            return Err("input blob: truncated".into());
        }
        let (dtype, ndim) = (b[o], b[o + 1] as usize);
        let size = match dtype {
            NONE => 0,
            F64 | I64 => 8,
            U8 => 1,
            _ => return Err("input blob: unknown dtype".into()),
        };
        if o + 4 + 4 * ndim > total {
            return Err("input blob: truncated".into());
        }
        let shape: Vec<usize> = (0..ndim).map(|k| rd32(b, o + 4 + 4 * k) as usize).collect();
        o = pad8(o + 4 + 4 * ndim);
        let len = shape.iter().product::<usize>() * size;
        if o + len > total {
            return Err("input blob: truncated".into());
        }
        items.push(Item {
            dtype,
            shape,
            data: &b[o..o + len],
        });
        o = pad8(o + len);
    }
    Ok(items)
}

impl<'a> Item<'a> {
    fn typed<T>(&self, dtype: u8, what: &str) -> Result<&'a [T], String> {
        if self.dtype != dtype {
            return Err(format!("{what}: wrong dtype"));
        }
        // The data starts 8-byte aligned in an 8-byte aligned blob.
        let (pre, mid, post) = unsafe { self.data.align_to::<T>() };
        if !pre.is_empty() || !post.is_empty() {
            return Err(format!("{what}: misaligned"));
        }
        Ok(mid)
    }

    fn nd(&self, ndim: usize, what: &str) -> Result<Nd<'_, f64>, String> {
        if self.shape.len() != ndim {
            return Err(format!("{what}: expected {ndim} dimensions"));
        }
        Ok(Nd::new(self.typed(F64, what)?, &self.shape))
    }

    fn arr<T>(&self, dtype: u8, what: &str) -> Result<&'a [T], String> {
        if self.shape.len() != 1 {
            return Err(format!("{what}: expected 1 dimension"));
        }
        self.typed(dtype, what)
    }

    fn f64s(&self, what: &str) -> Result<&'a [f64], String> {
        self.arr(F64, what)
    }

    fn i64s(&self, what: &str) -> Result<&'a [i64], String> {
        self.arr(I64, what)
    }

    fn scalar<T: Copy>(&self, dtype: u8, what: &str) -> Result<T, String> {
        if !self.shape.is_empty() {
            return Err(format!("{what}: expected a scalar"));
        }
        Ok(self.typed::<T>(dtype, what)?[0])
    }

    fn f(&self, what: &str) -> Result<f64, String> {
        self.scalar(F64, what)
    }

    fn i(&self, what: &str) -> Result<i64, String> {
        self.scalar(I64, what)
    }
}

fn args<'a>(ptr: *const u8, n: usize) -> Result<Vec<Item<'a>>, String> {
    let items = unsafe { parse(ptr)? };
    if items.len() != n {
        return Err(format!("expected {n} arguments, got {}", items.len()));
    }
    Ok(items)
}

// ---- writing a result blob ---------------------------------------------------------------

#[derive(Default)]
struct Out {
    items: Vec<(u8, Vec<usize>, Vec<u8>)>,
}

fn bytes<T: Copy>(v: &[T]) -> Vec<u8> {
    let n = std::mem::size_of_val(v);
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, n) }.to_vec()
}

impl Out {
    fn f64s(mut self, v: &[f64], shape: &[usize]) -> Self {
        self.items.push((F64, shape.to_vec(), bytes(v)));
        self
    }

    fn i64s(mut self, v: &[i64], shape: &[usize]) -> Self {
        self.items.push((I64, shape.to_vec(), bytes(v)));
        self
    }

    fn i(self, v: i64) -> Self {
        self.i64s(&[v], &[])
    }

    fn text(mut self, s: &str) -> Self {
        self.items.push((U8, vec![s.len()], s.as_bytes().to_vec()));
        self
    }

    fn blob(&self, status: i32) -> *mut u8 {
        let mut total = HEADER;
        for (_, shape, data) in &self.items {
            total = pad8(pad8(total + 4 + 4 * shape.len()) + data.len());
        }
        let ptr = tl_alloc(total);
        if ptr.is_null() {
            return ptr;
        }
        let b = unsafe { std::slice::from_raw_parts_mut(ptr, total) };
        b.fill(0);
        b[0..4].copy_from_slice(&(total as u32).to_le_bytes());
        b[4..8].copy_from_slice(&(self.items.len() as u32).to_le_bytes());
        b[8..12].copy_from_slice(&status.to_le_bytes());
        let mut o = HEADER;
        for (dtype, shape, data) in &self.items {
            b[o] = *dtype;
            b[o + 1] = shape.len() as u8;
            for (k, &s) in shape.iter().enumerate() {
                b[o + 4 + 4 * k..o + 8 + 4 * k].copy_from_slice(&(s as u32).to_le_bytes());
            }
            o = pad8(o + 4 + 4 * shape.len());
            b[o..o + data.len()].copy_from_slice(data);
            o = pad8(o + data.len());
        }
        ptr
    }
}

/// The result blob of a kernel: its arrays, or the error message.
fn finish(r: Result<Out, String>) -> *mut u8 {
    match r {
        Ok(out) => out.blob(0),
        Err(e) => Out::default().text(&e).blob(1),
    }
}

// ---- kernels -----------------------------------------------------------------------------

/// version() -> the crate version (u8 item, UTF-8).
#[no_mangle]
pub extern "C" fn tl_version() -> *mut u8 {
    finish(Ok(Out::default().text(crate::VERSION)))
}

fn ba_input<'a>(a: &'a [Item<'a>]) -> Result<ba::BaInput<'a>, String> {
    Ok(ba::BaInput {
        obs_s: a[0].i64s("obs_s")?,
        obs_p: a[1].i64s("obs_p")?,
        obs_uv: a[2].nd(2, "obs_uv")?,
        size: a[3].f64s("size")?,
        cx: a[4].f64s("cx")?,
        cy: a[5].f64s("cy")?,
        free_idx: a[6].i64s("free_idx")?,
        r_fix: a[7].nd(2, "r_fix")?,
        t_fix: a[8].f64s("t_fix")?,
        npts: a[9].i("npts")?.max(0) as usize,
        fix_f0: a[10].i("fix_f0")? != 0,
        logf0: a[11].f("logf0")?,
        focal_prior: a[12].f("focal_prior")?,
        scale_ref: a[13].i("scale_ref")?,
        scale0: a[14].f("scale0")?,
    })
}

/// ba_minimize(x0, <the 15 BaInput arguments>, max_nfev, f_scale) -> x
#[no_mangle]
pub extern "C" fn tl_ba_minimize(ptr: *const u8) -> *mut u8 {
    finish((|| {
        let a = args(ptr, 18)?;
        let x0 = a[0].f64s("x0")?;
        let inp = ba_input(&a[1..16])?;
        let max_nfev = a[16].i("max_nfev")?.max(0) as usize;
        let x = ba::ba_minimize(&inp, x0, max_nfev, a[17].f("f_scale")?)?;
        Ok(Out::default().f64s(&x, &[x.len()]))
    })())
}

/// ba_residuals(x, <the 15 BaInput arguments>) -> (residuals, gradient)
#[no_mangle]
pub extern "C" fn tl_ba_residuals(ptr: *const u8) -> *mut u8 {
    finish((|| {
        let a = args(ptr, 16)?;
        let inp = ba_input(&a[1..16])?;
        let (r, g) = ba::ba_residuals(&inp, a[0].f64s("x")?)?;
        Ok(Out::default().f64s(&r, &[r.len()]).f64s(&g, &[g.len()]))
    })())
}

/// solve_gap(a, b or none, links, path, x0, ray_k, ray_c, ray_d, scale_ref) -> P (m,3)
#[no_mangle]
pub extern "C" fn tl_solve_gap(ptr: *const u8) -> *mut u8 {
    finish((|| {
        let a = args(ptr, 9)?;
        let b = if a[1].dtype == NONE {
            None
        } else {
            Some(a[1].f64s("b")?)
        };
        let path = a[3].nd(2, "path")?;
        let p = fill::solve_gap(
            a[0].f64s("a")?,
            b,
            a[2].f64s("links")?,
            path,
            a[4].nd(2, "x0")?,
            a[5].i64s("ray_k")?,
            a[6].nd(2, "ray_c")?,
            a[7].nd(2, "ray_d")?,
            a[8].f("scale_ref")?,
        )?;
        Ok(Out::default().f64s(&p, &[p.len() / 3, 3]))
    })())
}

/// build_hypotheses(cam_r, cam_t, cam_k, e_led, e_seg, e_xy, e_score, e_sigma, e_diffuse,
/// n_leds, merge) -> (led, X (H,3), stats (H,6), offsets, entry indices)
#[no_mangle]
pub extern "C" fn tl_build_hypotheses(ptr: *const u8) -> *mut u8 {
    finish((|| {
        let a = args(ptr, 11)?;
        let h = hyp::build_hypotheses(
            a[0].nd(3, "cam_r")?,
            a[1].nd(2, "cam_t")?,
            a[2].nd(2, "cam_k")?,
            a[3].i64s("e_led")?,
            a[4].i64s("e_seg")?,
            a[5].nd(2, "e_xy")?,
            a[6].f64s("e_score")?,
            a[7].f64s("e_sigma")?,
            a[8].arr(U8, "e_diffuse")?,
            a[9].i("n_leds")?,
            a[10].f("merge")?,
        )?;
        let n = h.led.len();
        Ok(Out::default()
            .i64s(&h.led, &[n])
            .f64s(&h.x, &[n, 3])
            .f64s(&h.stats, &[n, 6])
            .i64s(&h.off, &[h.off.len()])
            .i64s(&h.idx, &[h.idx.len()]))
    })())
}

/// refine_points(cam_r, cam_t, cam_k, p0, obs_k, obs_cam, obs_uv, link_k, allowed, scale)
/// -> P (L,3)
#[no_mangle]
pub extern "C" fn tl_refine_points(ptr: *const u8) -> *mut u8 {
    finish((|| {
        let a = args(ptr, 10)?;
        let p = hyp::refine_points(
            a[0].nd(3, "cam_r")?,
            a[1].nd(2, "cam_t")?,
            a[2].nd(2, "cam_k")?,
            a[3].nd(2, "p0")?,
            a[4].i64s("obs_k")?,
            a[5].i64s("obs_cam")?,
            a[6].nd(2, "obs_uv")?,
            a[7].i64s("link_k")?,
            a[8].f64s("allowed")?,
            a[9].f("scale")?,
        )?;
        Ok(Out::default().f64s(&p, &[p.len() / 3, 3]))
    })())
}

// ---- track, in steps so that the caller can report progress ------------------------------

/// A tracking run: its own copy of the inputs and the tracker.
struct TrackRun {
    blobs: Vec<f64>,
    bshape: [usize; 2],
    offsets: Vec<i64>,
    t: Vec<f64>,
    h: Vec<f64>,
    hshape: [usize; 3],
    has_h: Vec<bool>,
    params: Vec<f64>,
    tracker: Option<track::Tracker>,
}

impl TrackRun {
    fn input(&self) -> track::TrackInput<'_> {
        track::TrackInput::new(
            Nd::new(&self.blobs, &self.bshape),
            &self.offsets,
            &self.t,
            Nd::new(&self.h, &self.hshape),
            &self.has_h,
            &self.params,
        )
        .expect("checked in tl_track_new")
    }
}

/// track_new(blobs (N,>=6), offsets, t, H (F,3,3), has_h (u8), params (11,)) -> handle (i64
/// scalar) for tl_track_step / tl_track_finish / tl_track_drop. The input blob can be freed
/// right after.
#[no_mangle]
pub extern "C" fn tl_track_new(ptr: *const u8) -> *mut u8 {
    finish((|| {
        let a = args(ptr, 6)?;
        let b = a[0].nd(2, "blobs")?;
        let h = a[3].nd(3, "h")?;
        let has_h: Vec<bool> = a[4]
            .arr::<u8>(U8, "has_h")?
            .iter()
            .map(|&v| v != 0)
            .collect();
        let params = a[5].f64s("params")?;
        let (offsets, t) = (a[1].i64s("offsets")?, a[2].f64s("t")?);
        // Check before copying.
        track::TrackInput::new(b, offsets, t, h, &has_h, params)?;
        let mut run = Box::new(TrackRun {
            blobs: b.data.to_vec(),
            bshape: [b.shape[0], b.shape[1]],
            offsets: offsets.to_vec(),
            t: t.to_vec(),
            h: h.data.to_vec(),
            hshape: [h.shape[0], 3, 3],
            has_h,
            params: params.to_vec(),
            tracker: None,
        });
        run.tracker = Some(track::Tracker::new(&run.input()));
        Ok(Out::default().i(Box::into_raw(run) as usize as i64))
    })())
}

/// Process up to `n` more frames; returns the number of frames processed so far.
///
/// # Safety
/// `handle` must come from tl_track_new and not be finished or dropped.
#[no_mangle]
pub unsafe extern "C" fn tl_track_step(handle: usize, n: u32) -> u32 {
    let run = &mut *(handle as *mut TrackRun);
    let mut tr = run.tracker.take().expect("tracker");
    {
        let inp = run.input();
        for _ in 0..n {
            if tr.frame() >= inp.frames() {
                break;
            }
            tr.step(&inp);
        }
    }
    let done = tr.frame() as u32;
    run.tracker = Some(tr);
    done
}

/// Finish (running any frames left) and free the run -> (rows (M,7), n_tracks, shifts (F,2)).
///
/// # Safety
/// `handle` must come from tl_track_new and not be finished or dropped.
#[no_mangle]
pub unsafe extern "C" fn tl_track_finish(handle: usize) -> *mut u8 {
    let mut run = Box::from_raw(handle as *mut TrackRun);
    let mut tr = run.tracker.take().expect("tracker");
    let inp = run.input();
    while tr.frame() < inp.frames() {
        tr.step(&inp);
    }
    let nf = inp.frames();
    let (rows, n_tracks, shifts) = tr.finish();
    finish(Ok(Out::default()
        .f64s(&rows, &[rows.len() / 7, 7])
        .i(n_tracks)
        .f64s(&shifts, &[nf, 2])))
}

/// Free a run without finishing it (e.g. when the progress callback raised).
///
/// # Safety
/// `handle` must come from tl_track_new and not be finished or dropped.
#[no_mangle]
pub unsafe extern "C" fn tl_track_drop(handle: usize) {
    drop(Box::from_raw(handle as *mut TrackRun));
}
