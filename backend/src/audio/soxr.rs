//! Match librosa's soxr_vhq resampling when the system has libsoxr.
//! Keep the portable windowed-sinc implementation for standalone installs.
use libloading::Library;
use std::{
    ffi::{c_char, c_uint, c_ulong, c_void},
    ptr,
    sync::LazyLock,
};

// Stable libsoxr 0.x C API. A null I/O specification selects interleaved f32.
#[repr(C)]
struct Quality {
    precision: f64,
    phase: f64,
    passband: f64,
    stopband: f64,
    reserved: *mut c_void,
    flags: c_ulong,
}
type Spec = unsafe extern "C" fn(c_ulong, c_ulong) -> Quality;
type Convert = unsafe extern "C" fn(
    f64,
    f64,
    c_uint,
    *const f32,
    usize,
    *mut usize,
    *mut f32,
    usize,
    *mut usize,
    *const c_void,
    *const Quality,
    *const c_void,
) -> *const c_char;

struct Api {
    _library: Library,
    spec: Spec,
    convert: Convert,
}
static API: LazyLock<Option<Api>> = LazyLock::new(|| {
    #[cfg(target_os = "linux")]
    let names = ["libsoxr.so.0"];
    #[cfg(target_os = "macos")]
    let names = [
        "libsoxr.0.dylib",
        "/opt/homebrew/lib/libsoxr.0.dylib",
        "/usr/local/lib/libsoxr.0.dylib",
    ];
    #[cfg(windows)]
    let names = ["soxr.dll", "libsoxr-0.dll"];
    #[cfg(not(any(windows, target_os = "macos", target_os = "linux")))]
    let names: [&str; 0] = [];
    // SAFETY: resolve only the public ABI from the installed library, keeping
    // it alive for every invocation of both function pointers.
    names.into_iter().find_map(|name| unsafe {
        let lib = Library::new(name).ok()?;
        Some(Api {
            spec: *lib.get::<Spec>(b"soxr_quality_spec\0").ok()?,
            convert: *lib.get::<Convert>(b"soxr_oneshot\0").ok()?,
            _library: lib,
        })
    })
});

pub fn available() -> bool {
    API.is_some()
}

pub fn process(x: &[f32], from: u32, to: u32, recipe: c_ulong) -> Option<Vec<f32>> {
    let api = API.as_ref()?;
    let len = (x.len() * to as usize).div_ceil(from as usize);
    let mut result = vec![0.; len];
    let (mut read, mut written) = (0, 0);
    // SAFETY: one mono channel, separate input/output buffers, frame counts
    // bounded by the slices. The one-shot call retains no pointers.
    let error = unsafe {
        let quality = (api.spec)(recipe, 0);
        (api.convert)(
            from.into(),
            to.into(),
            1,
            x.as_ptr(),
            x.len(),
            &mut read,
            result.as_mut_ptr(),
            len,
            &mut written,
            ptr::null(),
            &quality,
            ptr::null(),
        )
    };
    // librosa pads a fractional final sample to ceil(length).
    (error.is_null() && read == x.len() && written.abs_diff(len) <= 1).then_some(result)
}
