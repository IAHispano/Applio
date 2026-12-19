mod fcpe;
mod rmvpe;
use crate::{
    checkpoint,
    model::{frozen::Frozen, layers::Layer},
    spectral::Mel,
};
use anyhow::Result;
pub use fcpe::Fcpe;
pub use rmvpe::Rmvpe;
use std::path::Path;
use tch::{Device, Kind, Tensor};

fn frozen(path: &Path, device: Device) -> Result<Frozen> {
    Ok(Frozen {
        device,
        values: checkpoint::load(path, Device::Cpu)?.weights,
    })
}
mod swift;
pub use swift::Swift;
mod crepe;
pub use crepe::Crepe;
mod track;
pub use track::{PitchTracker, Purpose, Tuning, coarse, stream_coarse};
