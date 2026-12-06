#![deny(unsafe_op_in_unsafe_fn)]

//! Milestone 18 — Hardware CUDA Streams & CUDA Graph Capture / Replay (`cuStreamBeginCapture` ->
//! `cuGraphInstantiateWithFlags` -> `cuGraphLaunch`).
//!
//! Captures an entire multi-kernel compiled training step (forward + fused DAG clusters +
//! autodiff backward + GPU-resident AdamW tick/step) into a single executable hardware CUDA Graph
//! so every training step executes with ONE host `cuGraphLaunch` call and zero mid-step sync.

use std::fmt;
use std::ptr;
use std::rc::Rc;

use crate::ffi::{
    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, CU_STREAM_NON_BLOCKING, CuEvent, CuGraph, CuGraphExec,
    CuStream,
};
use crate::{CudaSession, RuntimeError, SessionInner, check_cu};

/// RAII non-blocking CUDA hardware stream (`cuStreamCreate(CU_STREAM_NON_BLOCKING)`).
pub struct CudaStream {
    pub(crate) session: Rc<SessionInner>,
    pub(crate) stream: CuStream,
}

impl fmt::Debug for CudaStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaStream")
            .field("stream", &(self.stream as usize))
            .finish()
    }
}

impl CudaStream {
    /// Create a new non-blocking CUDA stream on `session`.
    pub fn new(session: &CudaSession) -> Result<Self, RuntimeError> {
        let mut stream: CuStream = ptr::null_mut();
        check_cu("cuStreamCreate", unsafe {
            (session.inner.api.cu_stream_create)(&mut stream, CU_STREAM_NON_BLOCKING)
        })?;
        Ok(Self {
            session: Rc::clone(&session.inner),
            stream,
        })
    }

    /// Create a non-blocking high-priority CUDA stream (`cuStreamCreateWithPriority`) using the
    /// device's greatest hardware scheduling priority for zero-bubble collective/compute overlap.
    pub fn new_high_priority(session: &CudaSession) -> Result<Self, RuntimeError> {
        if let (Some(get_range), Some(create_prio)) = (
            session.inner.api.cu_ctx_get_stream_priority_range,
            session.inner.api.cu_stream_create_with_priority,
        ) {
            let mut least: std::ffi::c_int = 0;
            let mut greatest: std::ffi::c_int = 0;
            let _ = unsafe { get_range(&mut least, &mut greatest) };
            let mut stream: CuStream = ptr::null_mut();
            check_cu("cuStreamCreateWithPriority", unsafe {
                create_prio(&mut stream, CU_STREAM_NON_BLOCKING, greatest)
            })?;
            return Ok(Self {
                session: Rc::clone(&session.inner),
                stream,
            });
        }
        Self::new(session)
    }

    /// Raw `CUstream` handle for async launches and CUDA Graph operations.
    #[must_use]
    pub const fn raw(&self) -> CuStream {
        self.stream
    }

    /// Block the host until all operations enqueued on this stream finish.
    pub fn synchronize(&self) -> Result<(), RuntimeError> {
        check_cu("cuStreamSynchronize", unsafe {
            (self.session.api.cu_stream_synchronize)(self.stream)
        })
    }

    /// Make all future work on this stream wait on `event` purely on GPU hardware (zero host sync!).
    pub fn wait_event(&self, event: &CudaEvent) -> Result<(), RuntimeError> {
        check_cu("cuStreamWaitEvent", unsafe {
            (self.session.api.cu_stream_wait_event)(self.stream, event.event, 0)
        })
    }
}

/// RAII CUDA hardware event (`CUevent`) for zero-host-sync compute/communication stream overlap.
pub struct CudaEvent {
    session: Rc<SessionInner>,
    pub(crate) event: CuEvent,
}

impl fmt::Debug for CudaEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaEvent")
            .field("event", &(self.event as usize))
            .finish()
    }
}

impl CudaEvent {
    /// Allocate a lightweight hardware CUDA event (`CU_EVENT_DISABLE_TIMING = 0x2`).
    pub fn new(session: &CudaSession) -> Result<Self, RuntimeError> {
        let mut event: CuEvent = ptr::null_mut();
        check_cu("cuEventCreate", unsafe {
            (session.inner.api.cu_event_create)(&mut event, 0x2)
        })?;
        Ok(Self {
            session: Rc::clone(&session.inner),
            event,
        })
    }

    /// Allocate a hardware timing-enabled CUDA event (`CU_EVENT_DEFAULT = 0x0`).
    pub fn new_timed(session: &CudaSession) -> Result<Self, RuntimeError> {
        let mut event: CuEvent = ptr::null_mut();
        check_cu("cuEventCreate(timed)", unsafe {
            (session.inner.api.cu_event_create)(&mut event, 0x0)
        })?;
        Ok(Self {
            session: Rc::clone(&session.inner),
            event,
        })
    }

    /// Record this event onto `stream` (completes when all prior work on `stream` finishes).
    pub fn record(&self, stream: &CudaStream) -> Result<(), RuntimeError> {
        check_cu("cuEventRecord", unsafe {
            (self.session.api.cu_event_record)(self.event, stream.stream)
        })
    }

    /// Record this event onto an arbitrary raw `CUstream` (zero host sync!).
    ///
    /// # Safety
    /// `raw_stream` must be null (default stream) or a valid `CUstream` on this CUDA context.
    pub unsafe fn record_on_raw_stream(&self, raw_stream: CuStream) -> Result<(), RuntimeError> {
        check_cu("cuEventRecord(raw)", unsafe {
            (self.session.api.cu_event_record)(self.event, raw_stream)
        })
    }

    /// Make an arbitrary raw `CUstream` wait on this event purely on GPU hardware (zero host sync!).
    ///
    /// # Safety
    /// `raw_stream` must be null (default stream) or a valid `CUstream` on this CUDA context.
    pub unsafe fn wait_on_raw_stream(&self, raw_stream: CuStream) -> Result<(), RuntimeError> {
        check_cu("cuStreamWaitEvent(raw)", unsafe {
            (self.session.api.cu_stream_wait_event)(raw_stream, self.event, 0)
        })
    }

    /// Record this event onto the default null CUDA stream (`stream = 0`).
    pub fn record_default(&self) -> Result<(), RuntimeError> {
        check_cu("cuEventRecord(default)", unsafe {
            (self.session.api.cu_event_record)(self.event, ptr::null_mut())
        })
    }

    /// Elapsed milliseconds between `self` (start) and `end` via hardware `cuEventElapsedTime`.
    pub fn elapsed_ms(&self, end: &Self) -> Result<f32, RuntimeError> {
        let mut ms = 0.0_f32;
        check_cu("cuEventElapsedTime", unsafe {
            (self.session.api.cu_event_elapsed_time)(&mut ms, self.event, end.event)
        })?;
        Ok(ms)
    }

    /// Block host until this event completes.
    pub fn synchronize(&self) -> Result<(), RuntimeError> {
        check_cu("cuEventSynchronize", unsafe {
            (self.session.api.cu_event_synchronize)(self.event)
        })
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.event.is_null() {
            let _ = unsafe { (self.session.api.cu_event_destroy)(self.event) };
            self.event = ptr::null_mut();
        }
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            // SAFETY: Stream was created by `cuStreamCreate` and is destroyed once here.
            let _ = unsafe { (self.session.api.cu_stream_destroy)(self.stream) };
            self.stream = ptr::null_mut();
        }
    }
}

/// RAII instantiated executable hardware CUDA Graph (`CUgraphExec`).
pub struct CudaGraphExec {
    session: Rc<SessionInner>,
    exec: CuGraphExec,
    node_count: usize,
}

impl fmt::Debug for CudaGraphExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaGraphExec")
            .field("node_count", &self.node_count)
            .finish()
    }
}

impl CudaGraphExec {
    /// Capture every CUDA operation enqueued onto `stream` during `record_fn` into an executable
    /// hardware CUDA Graph (`cuStreamBeginCapture_v2` -> `cuStreamEndCapture` ->
    /// `cuGraphInstantiateWithFlags`).
    ///
    /// NOTE: No `cuMemAlloc`, synchronous `cuMemcpy*`, or `cuCtxSynchronize` may occur during
    /// `record_fn` (all device buffers must be pre-allocated before capture).
    pub fn capture<F>(stream: &CudaStream, record_fn: F) -> Result<Self, RuntimeError>
    where
        F: FnOnce(CuStream) -> Result<(), RuntimeError>,
    {
        let api = &stream.session.api;
        check_cu("cuStreamBeginCapture", unsafe {
            (api.cu_stream_begin_capture)(stream.stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        })?;

        let body_res = record_fn(stream.stream);

        let mut graph: CuGraph = ptr::null_mut();
        let end_code = unsafe { (api.cu_stream_end_capture)(stream.stream, &mut graph) };
        if let Err(e) = body_res {
            if !graph.is_null() {
                let _ = unsafe { (api.cu_graph_destroy)(graph) };
            }
            return Err(e);
        }
        check_cu("cuStreamEndCapture", end_code)?;

        let mut node_count: usize = 0;
        let nodes_res = check_cu("cuGraphGetNodes", unsafe {
            (api.cu_graph_get_nodes)(graph, ptr::null_mut(), &mut node_count)
        });
        if let Err(e) = nodes_res {
            let _ = unsafe { (api.cu_graph_destroy)(graph) };
            return Err(e);
        }

        let mut exec: CuGraphExec = ptr::null_mut();
        let inst_res = check_cu("cuGraphInstantiateWithFlags", unsafe {
            (api.cu_graph_instantiate_with_flags)(&mut exec, graph, 0)
        });
        // SAFETY: `graph` template is no longer needed once instantiated (or on error).
        let _ = unsafe { (api.cu_graph_destroy)(graph) };
        inst_res?;

        Ok(Self {
            session: Rc::clone(&stream.session),
            exec,
            node_count,
        })
    }

    /// Exact number of GPU nodes inside the captured hardware CUDA Graph (reported by `cuGraphGetNodes`).
    #[must_use]
    pub const fn node_count(&self) -> usize {
        self.node_count
    }

    /// Launch the entire captured CUDA Graph asynchronously onto `stream` in ONE driver call.
    pub fn launch(&self, stream: &CudaStream) -> Result<(), RuntimeError> {
        check_cu("cuGraphLaunch", unsafe {
            (self.session.api.cu_graph_launch)(self.exec, stream.stream)
        })
    }

    /// Launch the entire captured CUDA Graph asynchronously onto an external raw `CUstream`.
    ///
    /// # Safety
    /// `raw_stream` must be null (default stream) or a valid `CUstream` on this CUDA context.
    pub unsafe fn launch_on_raw_stream(&self, raw_stream: CuStream) -> Result<(), RuntimeError> {
        check_cu("cuGraphLaunch", unsafe {
            (self.session.api.cu_graph_launch)(self.exec, raw_stream)
        })
    }

    /// Launch the captured CUDA Graph onto `stream` and return hardware GPU elapsed time (`us`)
    /// measured via `cuEventRecord` / `cuEventElapsedTime` on `stream`.
    pub fn launch_timed(&self, stream: &CudaStream) -> Result<f64, RuntimeError> {
        let api = &self.session.api;
        let mut start_ev: CuEvent = ptr::null_mut();
        let mut end_ev: CuEvent = ptr::null_mut();
        check_cu("cuEventCreate(start)", unsafe {
            (api.cu_event_create)(&mut start_ev, 0)
        })?;
        if let Err(e) = check_cu("cuEventCreate(end)", unsafe {
            (api.cu_event_create)(&mut end_ev, 0)
        }) {
            let _ = unsafe { (api.cu_event_destroy)(start_ev) };
            return Err(e);
        }

        let res = (|| -> Result<f64, RuntimeError> {
            check_cu("cuEventRecord(start)", unsafe {
                (api.cu_event_record)(start_ev, stream.stream)
            })?;
            check_cu("cuGraphLaunch", unsafe {
                (api.cu_graph_launch)(self.exec, stream.stream)
            })?;
            check_cu("cuEventRecord(end)", unsafe {
                (api.cu_event_record)(end_ev, stream.stream)
            })?;
            check_cu("cuEventSynchronize", unsafe {
                (api.cu_event_synchronize)(end_ev)
            })?;
            let mut elapsed_ms: f32 = 0.0;
            check_cu("cuEventElapsedTime", unsafe {
                (api.cu_event_elapsed_time)(&mut elapsed_ms, start_ev, end_ev)
            })?;
            Ok(f64::from(elapsed_ms) * 1_000.0)
        })();

        let _ = unsafe { (api.cu_event_destroy)(start_ev) };
        let _ = unsafe { (api.cu_event_destroy)(end_ev) };
        res
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            // SAFETY: Graph exec was instantiated by `cuGraphInstantiateWithFlags`.
            let _ = unsafe { (self.session.api.cu_graph_exec_destroy)(self.exec) };
            self.exec = ptr::null_mut();
        }
    }
}
