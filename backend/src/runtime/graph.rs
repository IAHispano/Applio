//! One graph per fixed-shape streaming stage. Replay never owns a model.
//! Keep these caches private, drop them before replacing weights, and
//! consume the returned tensor before the next call overwrites its storage.
use anyhow::Result;
use tch::{Device, Tensor};

pub(crate) fn enabled(device: Device) -> bool {
    cfg!(cuda_graphs)
        && crate::runtime::nvidia(device)
        && std::env::var("APPLIO_ENABLE_CUDA_GRAPHS").as_deref() != Ok("0")
        && std::env::var("APPLIO_DISABLE_CUDA_GRAPHS").as_deref() != Ok("1")
}

#[derive(Default)]
pub(crate) struct Replay {
    #[cfg(cuda_graphs)]
    cache: Option<cuda::Cache>,
    #[cfg(cuda_graphs)]
    disabled: bool,
}
impl Replay {
    pub fn run(
        &mut self,
        inputs: &[&Tensor],
        mut f: impl FnMut(&[&Tensor]) -> Result<Tensor>,
    ) -> Result<Tensor> {
        #[cfg(cuda_graphs)]
        if let Device::Cuda(device) = inputs[0].device()
            && !self.disabled
        {
            if let Some(output) = cuda::run(&mut self.cache, device, inputs, &mut f)? {
                return Ok(output);
            }
            // Capture is optional. Release static storage and stop trying
            // this stage for the rest of the session.
            self.cache = None;
            self.disabled = true;
            eprintln!("CUDA graph unavailable for this stage. Using regular inference.");
        }
        f(inputs)
    }
}

#[cfg(cuda_graphs)]
mod cuda {
    use super::*;
    use std::{ffi::c_void, ptr::NonNull};
    unsafe extern "C" {
        fn applio_capture_start(device: i32) -> *mut c_void;
        fn applio_capture_end(p: *mut c_void) -> bool;
        fn applio_graph_replay(p: *mut c_void) -> bool;
        fn applio_graph_free(p: *mut c_void);
    }
    struct Graph {
        handle: NonNull<c_void>,
        capturing: bool,
    }
    impl Drop for Graph {
        fn drop(&mut self) {
            // SAFETY: this is the unique owner. Unwind also ends capture
            // and restores the original stream before the handle is freed.
            unsafe {
                if self.capturing {
                    applio_capture_end(self.handle.as_ptr());
                }
                applio_graph_free(self.handle.as_ptr());
            }
        }
    }
    pub(super) struct Cache {
        graph: Option<(Graph, Tensor)>,
        inputs: Vec<Tensor>,
    }
    pub(super) fn run(
        slot: &mut Option<Cache>,
        device: usize,
        inputs: &[&Tensor],
        f: impl FnOnce(&[&Tensor]) -> Result<Tensor>,
    ) -> Result<Option<Tensor>> {
        let matches = slot.as_ref().is_some_and(|c| {
            c.inputs.len() == inputs.len()
                && c.inputs.iter().zip(inputs).all(|(a, b)| {
                    a.size() == b.size() && a.kind() == b.kind() && a.device() == b.device()
                })
        });
        if !matches {
            *slot = None;
            let output = f(inputs)?;
            *slot = Some(Cache {
                graph: None,
                inputs: inputs.iter().map(|t| t.contiguous().copy()).collect(),
            });
            return Ok(Some(output));
        }
        let cache = slot.as_mut().unwrap();
        for (dst, src) in cache.inputs.iter_mut().zip(inputs) {
            dst.copy_(src);
        }
        if cache.graph.is_none() {
            tch::Cuda::synchronize(device as i64);
            // SAFETY: the capture runs entirely on this thread. All device
            // tensors referenced by the graph have stable storage.
            let Some(handle) = NonNull::new(unsafe { applio_capture_start(device as i32) }) else {
                return Ok(None);
            };
            let mut graph = Graph {
                handle,
                capturing: true,
            };
            // Some tch operators panic on an unsupported capture. End
            // capture and restore the stream before retrying outside it.
            let captured = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                f(&cache.inputs.iter().collect::<Vec<_>>())
            }));
            graph.capturing = false;
            if !unsafe { applio_capture_end(handle.as_ptr()) } {
                return Ok(None);
            }
            let Ok(result) = captured else {
                return Ok(None);
            };
            let output = result?;
            cache.graph = Some((graph, output));
        }
        let (graph, output) = cache.graph.as_ref().unwrap();
        // SAFETY: the graph is finalized and the cache has exclusive access.
        if !unsafe { applio_graph_replay(graph.handle.as_ptr()) } {
            return Ok(None);
        }
        Ok(Some(output.shallow_clone()))
    }
}

/// Only share CPU audio between the two streams. Encoder features stay on
/// the caller's stream and pitch estimation synchronizes on its CPU result.
#[cfg(cuda_graphs)]
pub(crate) struct PitchStream(std::ptr::NonNull<std::ffi::c_void>);
#[cfg(cuda_graphs)]
unsafe extern "C" {
    fn applio_pitch_prepare(device: i32) -> *mut std::ffi::c_void;
    fn applio_pitch_enter(p: *mut std::ffi::c_void);
    fn applio_pitch_leave(p: *mut std::ffi::c_void);
    fn applio_pitch_free(p: *mut std::ffi::c_void);
}
#[cfg(cuda_graphs)]
impl PitchStream {
    pub fn prepare(device: Device) -> Option<Self> {
        let Device::Cuda(index) = device else {
            return None;
        };
        if !crate::runtime::nvidia(device)
            || std::env::var("APPLIO_DISABLE_CUDA_STREAMS").as_deref() == Ok("1")
        {
            return None;
        }
        // SAFETY: the returned stream guard has one owner on this thread.
        std::ptr::NonNull::new(unsafe { applio_pitch_prepare(index as i32) }).map(Self)
    }
    pub fn enter(&mut self) -> PitchGuard<'_> {
        // SAFETY: the exclusive borrow covers both entry and restoration.
        unsafe {
            applio_pitch_enter(self.0.as_ptr());
        }
        PitchGuard { stream: self }
    }
}

#[cfg(cuda_graphs)]
pub(crate) struct PitchGuard<'a> {
    stream: &'a mut PitchStream,
}
#[cfg(cuda_graphs)]
impl Drop for PitchGuard<'_> {
    fn drop(&mut self) {
        // Restore the caller's stream on return, error or unwind.
        unsafe {
            applio_pitch_leave(self.stream.0.as_ptr());
        }
    }
}

#[cfg(cuda_graphs)]
impl Drop for PitchStream {
    fn drop(&mut self) {
        // SAFETY: the guard can no longer be active at this point.
        unsafe {
            applio_pitch_free(self.0.as_ptr());
        }
    }
}

#[cfg(all(test, cuda_graphs))]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires an isolated CUDA device for graph capture"]
    fn replay_changes_shape_and_recovers_from_capture_failure() -> Result<()> {
        let device = Device::Cuda(0);
        let mut replay = Replay::default();
        for size in [4, 8] {
            for value in [1., 2., 3.] {
                let x = Tensor::full([size], value, (tch::Kind::Float, device));
                let y = replay.run(&[&x], |inputs| Ok(inputs[0] * 2.))?;
                assert!(y.equal(&(&x * 2.)));
                assert!(!replay.disabled);
            }
        }
        let x = Tensor::ones([10], (tch::Kind::Float, device));
        let _ = replay.run(&[&x], |inputs| Ok(inputs[0] + 1.))?;
        let mut calls = 0;
        let y = replay.run(&[&x], |inputs| {
            calls += 1;
            // Simulate a tch wrapper rejecting a capture-only operation.
            let output = inputs[0] + 1.;
            assert!(calls > 1, "simulated capture failure");
            Ok(output)
        })?;
        assert!(replay.disabled && y.equal(&(&x + 1.)));
        let z = replay.run(&[&x], |inputs| Ok(inputs[0] + 2.))?;
        assert!(z.equal(&(&x + 2.)));
        Ok(())
    }
}
