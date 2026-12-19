use super::*;
use crate::resources;
use std::fs;

#[derive(
    Clone, Copy, Debug, PartialEq, Default, clap::ValueEnum, serde::Deserialize, serde::Serialize,
)]
#[serde(rename_all = "lowercase")]
pub enum Cleanup {
    #[default]
    Off,
    Light,
    Speech,
}

fn deep_filter() -> Result<(PathBuf, PathBuf)> {
    let (target, digest) = match (std::env::consts::OS, std::env::consts::ARCH) {
        ("windows", "x86_64") => (
            "x86_64-pc-windows-msvc.exe",
            "75e11fa16445f560cb6b021521ddb89e89270d13b83089705d98776f58fd7915",
        ),
        ("macos", "aarch64") => (
            "aarch64-apple-darwin",
            "4601e7f4e4c03e59a4c5b5000216ef3add3e808799cfccd95e14e83ea4611081",
        ),
        ("macos", "x86_64") => (
            "x86_64-apple-darwin",
            "d3be84003acb7c23e738ad7f70a158ec779a8d233a82e7fa3e717d112eb5b50f",
        ),
        ("linux", "x86_64") => (
            "x86_64-unknown-linux-musl",
            "70775e251eee44c0f2451a1e833326cf8bcbbe304d3e7cd12851e6fce72ef7da",
        ),
        ("linux", "aarch64") => (
            "aarch64-unknown-linux-gnu",
            "14e02a1c0028f3ca0bdf83b62b3336e56ba0556894ef295a95e8573f06557166",
        ),
        ("linux", "arm") => (
            "armv7-unknown-linux-gnueabihf",
            "29feffdfacbaa30ff7811bd275f252d405d43ad6e5523ffcedeaf3ff5bb8335b",
        ),
        _ => bail!("DeepFilterNet unavailable for this platform"),
    };
    let root = std::env::var_os("APPLIO_CLEANUP_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| settings::config_path().with_file_name("audio-cleanup"))
        .join("0.5.6");
    let file = format!("deep-filter-0.5.6-{target}");
    let exe = root.join(&file);
    let model = root.join("DeepFilterNet3_onnx.tar.gz");
    resources::fetch(
        &format!("https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/{file}"),
        &exe,
        Some(digest),
    )?;
    resources::fetch(
        "https://raw.githubusercontent.com/Rikorose/DeepFilterNet/d375b2d8309e0935d165700c91da9de862a99c31/models/DeepFilterNet3_onnx.tar.gz",
        &model,
        Some("c94d91f70911001c946e0fabb4aa9adc37045f45a03b56008cb0c8244cb63616"),
    )?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o700))?;
    }
    Ok((exe, model))
}

impl Audio {
    pub fn cleanup(&mut self, mode: Cleanup, strength: f32) -> Result<()> {
        if mode == Cleanup::Off || self.samples.iter().all(|&x| x == 0.) {
            return Ok(());
        }
        ensure!(
            (1.0..=30.0).contains(&strength),
            "cleanup strength must be 1–30 dB"
        );
        let mut work = resample(&self.samples, self.rate, 48000);
        let n = work.len();
        let temp = tempfile::tempdir()?;
        let source = temp.path().join("input.wav");
        let path = if mode == Cleanup::Light {
            write_wav(&source, &work, 48000, true)?;
            let target = temp.path().join("output.wav");
            let filters = format!(
                "apad=pad_dur=0.05,afftdn=nr={strength}:nf=-50:tn=1:gs=8,atrim=start_sample=1200:end_sample={},asetpts=PTS-STARTPTS",
                n + 1200
            );
            checked(
                ffmpeg()
                    .arg("-i")
                    .arg(source)
                    .args(["-af", &filters, "-c:a", "pcm_f32le"])
                    .arg(&target),
            )?;
            target
        } else {
            let (exe, model) = deep_filter()?;
            work.resize(n + 4800, 0.);
            write_wav(&source, &work, 48000, true)?;
            let dir = temp.path().join("enhanced");
            fs::create_dir(&dir)?;
            checked(
                Command::new(exe)
                    .arg("-m")
                    .arg(model)
                    .args(["-D", "-a", "100", "-o"])
                    .arg(&dir)
                    .arg(source),
            )?;
            dir.join("input.wav")
        };
        let mut clean = Audio::load(&path)?;
        ensure!(
            clean.rate == 48000 && clean.samples.len() >= n,
            "truncated denoiser output"
        );
        clean.samples.truncate(n);
        if mode == Cleanup::Speech {
            let mix = 10f32.powf(-strength / 20.);
            for (s, x) in clean.samples.iter_mut().zip(work) {
                *s = *s * (1. - mix) + x * mix
            }
        }
        let mut result = clean.at_rate(self.rate).samples;
        result.truncate(self.samples.len());
        ensure!(
            result.len() == self.samples.len(),
            "cleanup changed audio length"
        );
        self.samples = result;
        Ok(())
    }
}
