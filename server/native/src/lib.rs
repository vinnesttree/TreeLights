//! Native (Rust) kernels for the heaviest parts of walk processing and reconstruction.
//!
//! Python (`treelights/native.py`) imports this module if it is installed and falls back
//! to the pure-Python implementations otherwise.
//!
//! The kernels themselves are plain Rust on slices (`Nd` below for n-d inputs); each module
//! validates its inputs and returns `Result<_, String>`. Two thin front ends call them:
//! - feature `python` (default): the PyO3 module `treelights_native`; each module registers
//!   its own functions (`mod py` at the end of each file).
//! - feature `wasm`: a C ABI for wasm32-unknown-unknown (`wasm.rs`, WASM.md), used in
//!   Pyodide through `treelights/pyodide/treelights_native.py`.
//!
//! Feature `parallel` (default) runs the per-LED hypotheses with rayon; without it the same
//! loop runs sequentially, with identical results.

#![cfg_attr(not(any(feature = "python", feature = "wasm")), allow(dead_code))]

mod ba;
mod fill;
mod hyp;
mod track;
#[cfg(feature = "wasm")]
mod wasm;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// A read-only n-d array in C order: the data and its shape.
#[derive(Clone, Copy)]
pub struct Nd<'a, T> {
    pub data: &'a [T],
    pub shape: &'a [usize],
}

impl<'a, T> Nd<'a, T> {
    pub fn new(data: &'a [T], shape: &'a [usize]) -> Self {
        Nd { data, shape }
    }

    /// The number of rows of a (k, cols) array, or an error naming it.
    pub fn rows(&self, cols: usize, what: &str) -> Result<usize, String> {
        if self.shape.len() != 2 || self.shape[1] != cols {
            return Err(format!("{what} must be (k,{cols})"));
        }
        Ok(self.shape[0])
    }
}

#[cfg(feature = "python")]
mod py {
    use pyo3::prelude::*;

    #[pyfunction]
    fn version() -> &'static str {
        super::VERSION
    }

    #[pymodule]
    fn treelights_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(version, m)?)?;
        super::ba::py::register(m)?;
        super::fill::py::register(m)?;
        super::hyp::py::register(m)?;
        super::track::py::register(m)?;
        Ok(())
    }
}

/// Helpers for the PyO3 front end: numpy arrays as `Nd` (copied only if not C-contiguous).
#[cfg(feature = "python")]
pub(crate) mod pyarr {
    use numpy::ndarray::{ArrayBase, CowArray, Data, Dimension};
    use numpy::{Element, PyReadonlyArray};
    use pyo3::exceptions::PyValueError;
    use pyo3::PyErr;

    /// The array in standard (C) layout; borrow it as `Nd` with `nd`.
    pub fn std<'a, T: Element + Clone, D: Dimension>(
        a: &'a PyReadonlyArray<'_, T, D>,
    ) -> CowArray<'a, T, D> {
        let v = a.as_array();
        if v.is_standard_layout() {
            CowArray::from(v)
        } else {
            CowArray::from(v.as_standard_layout().into_owned())
        }
    }

    pub fn nd<'a, T, S: Data<Elem = T>, D: Dimension>(a: &'a ArrayBase<S, D>) -> super::Nd<'a, T> {
        super::Nd::new(a.as_slice().expect("standard layout"), a.shape())
    }

    pub fn err(e: String) -> PyErr {
        PyValueError::new_err(e)
    }
}
