//! Mono audio I/O, signal processing and file conversion.
mod filter;
pub mod resample;
pub(crate) mod soxr;
use crate::settings;
use anyhow::{Context, Result, bail, ensure};
pub use filter::*;
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
pub use resample::{Quality, Resampler, resample};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone)]
pub struct Audio {
    pub samples: Vec<f32>,
    pub rate: u32,
}
pub fn supported(path: &Path) -> bool {
    path.extension().and_then(|s| s.to_str()).is_some_and(|s| {
        matches!(
            s.to_ascii_lowercase().as_str(),
            "wav"
                | "mp3"
                | "flac"
                | "ogg"
                | "opus"
                | "m4a"
                | "mp4"
                | "aac"
                | "alac"
                | "wma"
                | "aiff"
                | "aif"
                | "webm"
                | "ac3"
        )
    })
}
pub fn ffmpeg() -> Command {
    let name = if cfg!(windows) {
        "ffmpeg.exe"
    } else {
        "ffmpeg"
    };
    let path = [settings::root(), settings::code_root()]
        .into_iter()
        .map(|dir| dir.join(name))
        .find(|p| p.is_file())
        .unwrap_or_else(|| PathBuf::from(name));
    let mut cmd = Command::new(path);
    cmd.args(["-hide_banner", "-nostdin", "-loglevel", "error", "-y"]);
    cmd
}
pub fn checked(command: &mut Command) -> Result<()> {
    let out = command
        .output()
        .with_context(|| format!("running {:?}", command.get_program()))?;
    if !out.status.success() {
        let detail = if out.stderr.is_empty() {
            out.stdout
        } else {
            out.stderr
        };
        bail!(
            "{:?} failed ({}): {}",
            command.get_program(),
            out.status,
            String::from_utf8_lossy(&detail[detail.len().saturating_sub(2048)..])
        )
    }
    Ok(())
}
impl Audio {
    fn wav(path: &Path) -> Result<Self> {
        let mut reader = WavReader::open(path)?;
        let spec = reader.spec();
        let channels = spec.channels as usize;
        ensure!(
            channels > 0 && (1..=32).contains(&spec.bits_per_sample),
            "invalid WAV header"
        );
        let mut samples = match spec.sample_format {
            SampleFormat::Float => reader.samples::<f32>().collect::<hound::Result<Vec<_>>>()?,
            SampleFormat::Int => {
                let scale = 2f32.powi(i32::from(spec.bits_per_sample) - 1);
                reader
                    .samples::<i32>()
                    .map(|r| r.map(|v| v as f32 / scale))
                    .collect::<hound::Result<Vec<_>>>()?
            }
        };
        if channels > 1 {
            for i in 0..samples.len() / channels {
                samples[i] = samples[i * channels..(i + 1) * channels]
                    .iter()
                    .sum::<f32>()
                    / channels as f32;
            }
            samples.truncate(samples.len() / channels);
        }
        Ok(Self {
            samples,
            rate: spec.sample_rate,
        })
    }
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        ensure!(
            path.is_file(),
            "audio file does not exist: {}",
            path.display()
        );
        let audio = match Self::wav(path) {
            Ok(wav) => wav,
            Err(_) => {
                let tmp = tempfile::tempdir()?;
                let dest = tmp.path().join("audio.wav");
                checked(
                    ffmpeg()
                        .args(["-protocol_whitelist", "file,pipe", "-i"])
                        .arg(std::path::absolute(path)?)
                        .args(["-vn", "-map", "0:a:0", "-c:a", "pcm_f32le"])
                        .arg(&dest),
                )
                .with_context(|| format!("decoding {}", path.display()))?;
                Self::wav(&dest)?
            }
        };
        ensure!(
            (1000..=768000).contains(&audio.rate),
            "unsupported sample rate {}",
            audio.rate
        );
        ensure!(
            !audio.samples.is_empty() && audio.samples.iter().all(|s| s.is_finite()),
            "audio is empty or non-finite: {}",
            path.display()
        );
        Ok(audio)
    }
    pub fn at_rate(self, rate: u32) -> Self {
        if self.rate == rate {
            self
        } else {
            Self {
                samples: resample(&self.samples, self.rate, rate),
                rate,
            }
        }
    }
    pub fn duration(&self) -> f64 {
        self.samples.len() as f64 / self.rate as f64
    }
    pub fn save(&self, path: &Path) -> Result<()> {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("wav")
            .to_ascii_lowercase();
        if ext == "wav" {
            return write_wav(path, &self.samples, self.rate, false);
        }
        let codec = match ext.as_str() {
            "flac" => "flac",
            "mp3" => "libmp3lame",
            "ogg" => "libvorbis",
            "m4a" | "aac" => "aac",
            "opus" => "libopus",
            _ => bail!("unsupported export extension {ext}"),
        };
        let dir = settings::parent(path)?;
        let tmp = tempfile::tempdir_in(dir)?;
        let input = tmp.path().join("input.wav");
        let output = tmp.path().join(format!("output.{ext}"));
        write_wav(&input, &self.samples, self.rate, true)?;
        let mut cmd = ffmpeg();
        // Hound marks a single float channel as front-left. Relabel it
        // explicitly without applying the gain of a stereo-to-mono downmix.
        cmd.arg("-i")
            .arg(&input)
            .args(["-af", "pan=mono|c0=c0", "-c:a", codec]);
        if codec == "libopus" {
            // Opus cannot encode common 32, 40 or 44.1 kHz voice rates.
            cmd.args(["-ar", "48000"]);
        } else if codec != "flac" {
            let rate = [8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000]
                .into_iter()
                .min_by_key(|r| self.rate.abs_diff(*r))
                .unwrap();
            cmd.arg("-ar").arg(rate.to_string());
            // FFmpeg 8's default mono AAC rate can produce large transient
            // overshoots. Keep its default for low rates with smaller frames.
            if codec == "aac" && rate >= 24000 {
                cmd.args(["-b:a", "128k"]);
            }
        }
        checked(cmd.arg(&output))?;
        std::fs::rename(output, path)?;
        Ok(())
    }
}
pub fn write_wav(path: &Path, samples: &[f32], rate: u32, float: bool) -> Result<()> {
    ensure!(
        !samples.is_empty() && samples.iter().all(|v| v.is_finite()),
        "cannot save empty or non-finite audio"
    );
    let mut file = tempfile::NamedTempFile::new_in(settings::parent(path)?)?;
    let spec = WavSpec {
        channels: 1,
        sample_rate: rate,
        bits_per_sample: if float { 32 } else { 16 },
        sample_format: if float {
            SampleFormat::Float
        } else {
            SampleFormat::Int
        },
    };
    let mut writer = WavWriter::new(std::io::BufWriter::new(file.as_file_mut()), spec)?;
    if float {
        for &s in samples {
            writer.write_sample(s)?;
        }
    } else {
        for &s in samples {
            writer.write_sample((s * 32768.).floor() as i16)?;
        }
    }
    writer.finalize()?;
    file.persist(path)?;
    Ok(())
}

pub fn peak(x: &[f32]) -> f32 {
    x.iter().fold(0f32, |max, s| max.max(s.abs()))
}
pub fn limit(x: &mut [f32], threshold: f32) {
    let max = peak(x);
    if max > threshold {
        for s in x {
            *s *= threshold / max
        }
    }
}
pub fn reflect_index(pos: i64, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let period = 2 * (n as i64 - 1);
    let idx = pos.rem_euclid(period);
    idx.min(period - idx) as usize
}
pub fn reflect(x: &[f32], pad: usize) -> Vec<f32> {
    if x.is_empty() {
        return vec![];
    }
    (-(pad as i64)..(x.len() + pad) as i64)
        .map(|i| x[reflect_index(i, x.len())])
        .collect()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn short_padding() {
        assert_eq!(
            reflect(&[1., 2., 3.], 4),
            [1., 2., 3., 2., 1., 2., 3., 2., 1., 2., 3.]
        );
    }
    #[test]
    #[ignore = "requires FFmpeg with Opus, MP3, Vorbis and AAC encoders"]
    fn ffmpeg_mono_exports() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let audio = Audio {
            rate: 44100,
            samples: (0..22050).map(|i| (i as f32 * 0.1).sin() * 0.5).collect(),
        };
        for ext in ["opus", "mp3", "flac", "ogg", "m4a", "aac"] {
            let path = tmp.path().join(format!("test.{ext}"));
            audio.save(&path)?;
            let decoded = Audio::load(&path)?;
            assert_eq!(
                decoded.rate,
                if ext == "opus" { 48000 } else { 44100 },
                "{ext}"
            );
            assert!((decoded.duration() - audio.duration()).abs() < 0.1, "{ext}");
            let amplitude = peak(&decoded.samples);
            assert!((amplitude - 0.5).abs() < 0.1, "{ext} peak {amplitude}");
            // Check sustained gain separately from encoder delay and padding.
            let margin = decoded.rate as usize / 10;
            let body = &decoded.samples[margin..decoded.samples.len() - margin];
            let rms = (body.iter().map(|x| x * x).sum::<f32>() / body.len() as f32).sqrt();
            assert!((rms - 0.5 / 2f32.sqrt()).abs() < 0.035, "{ext} RMS {rms}");
        }
        Ok(())
    }
    #[test]
    fn wav_round_trip() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("صوت.wav");
        let samples = [-1., -0.01, 0., 0.9, 1.];
        write_wav(&path, &samples, 40000, true)?;
        let x = Audio::load(&path)?;
        assert_eq!(x.samples, samples);
        x.save(&path)?;
        let pcm = Audio::load(&path)?;
        assert!(
            pcm.samples
                .iter()
                .zip(samples)
                .all(|(a, b)| (a - b).abs() <= 1. / 32768.)
        );
        Ok(())
    }
}
mod formant;
pub use formant::Formant;
mod cleanup;
pub use cleanup::Cleanup;
