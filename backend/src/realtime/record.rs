use crate::{audio, settings};
use anyhow::{Result, ensure};
use std::{
    fs::File,
    io::BufWriter,
    path::{Path, PathBuf},
};

/// Write incrementally so recording length does not increase memory usage.
/// Only a finalized recording replaces the requested output.
pub struct Recording {
    writer: hound::WavWriter<BufWriter<File>>,
    tmp: tempfile::TempDir,
    dest: PathBuf,
}
impl Recording {
    pub fn new(dest: &Path, rate: u32) -> Result<Self> {
        ensure!(
            matches!(
                dest.extension()
                    .and_then(|s| s.to_str())
                    .map(str::to_lowercase)
                    .as_deref(),
                Some("wav" | "mp3" | "flac" | "m4a" | "ogg" | "opus" | "aac")
            ),
            "unsupported recording extension"
        );
        let tmp = tempfile::tempdir_in(settings::parent(dest)?)?;
        let writer = hound::WavWriter::create(
            tmp.path().join("recording.wav"),
            hound::WavSpec {
                channels: 1,
                sample_rate: rate,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            },
        )?;
        Ok(Self {
            writer,
            tmp,
            dest: dest.to_owned(),
        })
    }
    pub fn push(&mut self, x: &[f32]) -> Result<()> {
        for &s in x {
            self.writer.write_sample((s * 32768.).floor() as i16)?;
        }
        Ok(())
    }
    pub fn finish(self) -> Result<PathBuf> {
        self.writer.finalize()?;
        let wav = self.tmp.path().join("recording.wav");
        let mut result = wav;
        if !self
            .dest
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("wav"))
        {
            let output = self
                .tmp
                .path()
                .join("encoded")
                .with_extension(self.dest.extension().unwrap());
            audio::checked(audio::ffmpeg().arg("-i").arg(&result).arg(&output))?;
            result = output;
        }
        std::fs::rename(result, &self.dest)?;
        Ok(self.dest)
    }
}
