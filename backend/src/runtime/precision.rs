use anyhow::Result;
use tch::Device;
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Precision {
    Fp32,
    Fp16,
    Bf16,
}
unsafe extern "C" {
    fn applio_amp_enter(bfloat16: bool) -> i32;
    fn applio_amp_leave(previous: i32);
}
impl Precision {
    pub fn select(preference: &str, device: Device) -> Result<Self> {
        if !device.is_cuda() {
            return Ok(Self::Fp32);
        }
        match preference.to_ascii_lowercase().as_str() {
            "fp32" | "float32" => Ok(Self::Fp32),
            "fp16" | "float16" => Ok(Self::Fp16),
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            _ => anyhow::bail!("precision must be fp32, fp16 or bf16"),
        }
    }
    pub fn autocast<T>(self, f: impl FnOnce() -> T) -> T {
        if self == Self::Fp32 {
            return f();
        }
        struct Restore(i32);
        impl Drop for Restore {
            fn drop(&mut self) {
                // SAFETY: the C shim changes only this thread's CUDA autocast dtype.
                unsafe {
                    applio_amp_leave(self.0);
                }
            }
        }
        // SAFETY: no pointers cross the boundary and the old dtype is restored
        // before any further work takes place on this thread.
        let _saved = Restore(unsafe { applio_amp_enter(self == Self::Bf16) });
        f()
    }
}
