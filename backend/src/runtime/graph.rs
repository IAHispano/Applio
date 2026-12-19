//! One graph per fixed-shape streaming stage. Replay never owns a model.
//! Keep these caches private, drop them before replacing weights, and
//! consume the returned tensor before the next call overwrites its storage.
use anyhow::Result;
use tch::{Device, Tensor};

pub(crate) fn enabled(device: Device) -> bool {
    cfg!(cuda_graphs)
        && crate::runtime::nvidia(device)
        && std::env::var("APPLIO_ENABLE_CUDA_GRAPHS").as_deref() == Ok("1")
        && std::env::var("APPLIO_DISABLE_CUDA_GRAPHS").as_deref() != Ok("1")
}

#[derive(Default)]
pub(crate) struct Replay {
    #[cfg(cuda_graphs)]
    cache: Option<cuda::Cache>,
}
impl Replay {
    pub fn run(
        &mut self,
        inputs: &[&Tensor],
        f: impl FnOnce(&[&Tensor]) -> Result<Tensor>,
    ) -> Result<Tensor> {
        #[cfg(cuda_graphs)]
        if let Device::Cuda(device) = inputs[0].device() {
            return cuda::run(&mut self.cache, device, inputs, f);
        }
        f(inputs)
    }
}

#[cfg(cuda_graphs)]
mod cuda {
    use super::*;
    use anyhow::{Context, ensure};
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
    ) -> Result<Tensor> {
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
            return Ok(output);
        }
        let cache = slot.as_mut().unwrap();
        for (dst, src) in cache.inputs.iter_mut().zip(inputs) {
            dst.copy_(src);
        }
        if cache.graph.is_none() {
            tch::Cuda::synchronize(device as i64);
            // SAFETY: the capture runs entirely on this thread. All device
            // tensors referenced by the graph have stable storage.
            let handle = NonNull::new(unsafe { applio_capture_start(device as i32) })
                .context("CUDA graph capture failed, disable APPLIO_ENABLE_CUDA_GRAPHS")?;
            let mut graph = Graph {
                handle,
                capturing: true,
            };
            let output = f(&cache.inputs.iter().collect::<Vec<_>>())?;
            graph.capturing = false;
            ensure!(
                unsafe { applio_capture_end(handle.as_ptr()) },
                "CUDA graph capture failed, restart without APPLIO_ENABLE_CUDA_GRAPHS"
            );
            cache.graph = Some((graph, output));
        }
        let (graph, output) = cache.graph.as_ref().unwrap();
        // SAFETY: the graph is finalized and the cache has exclusive access.
        ensure!(
            unsafe { applio_graph_replay(graph.handle.as_ptr()) },
            "CUDA graph replay failed"
        );
        Ok(output.shallow_clone())
    }
}
