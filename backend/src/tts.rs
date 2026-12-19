//! Synthesize speech using Edge's online TTS service. Input text is sent
//! only by an explicit TTS request. Voice conversion itself stays local.
use crate::{
    audio::{Audio, Cleanup},
    infer::{Options, Stage},
    settings,
    worker::Session,
};
use anyhow::{Context, Result, ensure};
use msedge_tts::tts::{SpeechConfig, client::connect};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::Write;
use std::path::{Path, PathBuf};

fn default_voice() -> String {
    "en-US-AnaNeural".to_owned()
}

#[derive(clap::Args, Deserialize)]
pub struct Speech {
    /// UTF-8 input. Takes precedence over --tts-text.
    #[arg(long)]
    #[serde(default)]
    pub tts_file: Option<PathBuf>,
    #[arg(long, default_value = "")]
    #[serde(default)]
    pub tts_text: String,
    #[arg(long, default_value = "en-US-AnaNeural")]
    #[serde(default = "default_voice")]
    pub tts_voice: String,
    #[arg(long, default_value_t = 0, allow_negative_numbers = true)]
    #[serde(default)]
    pub tts_rate: i32,
    #[arg(long, alias = "output-file")]
    pub output_tts_path: PathBuf,
    /// Optional converted file. Requires --pth-path.
    #[arg(long)]
    #[serde(default)]
    pub output_rvc_path: Option<PathBuf>,
}

// Keep each SSML message small, including XML escaping. Prefer a word
// boundary but break long unspaced inputs at a complete Unicode character.
fn utterances(mut text: &str) -> impl Iterator<Item = &str> {
    std::iter::from_fn(move || {
        text = text.trim_start();
        if text.is_empty() {
            return None;
        }
        let mut size = 0;
        let mut cut = text.len();
        let mut word = 0;
        for (i, c) in text.char_indices() {
            size += match c {
                '"' | '\'' => 6,
                '&' => 5,
                '<' | '>' => 4,
                _ => c.len_utf8(),
            };
            if c.is_whitespace() {
                word = i
            }
            if size > 3400 {
                cut = if word > i / 2 { word } else { i };
                break;
            }
        }
        let (part, rest) = text.split_at(cut);
        text = rest;
        Some(part)
    })
}

impl Speech {
    fn synthesize(&self, text: &str, dest: &Path) -> Result<()> {
        ensure!(
            std::env::var_os("APPLIO_OFFLINE").is_none(),
            "Edge TTS requires an internet connection and is disabled in offline mode"
        );
        let (lang, name) = self
            .tts_voice
            .rsplit_once('-')
            .context("expected a voice short name, e.g. en-US-AnaNeural")?;
        ensure!(
            lang.contains('-')
                && self
                    .tts_voice
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '-'),
            "invalid voice name"
        );
        let voices: Vec<Value> =
            serde_json::from_str(include_str!("../../assets/tts_voices.json"))?;
        let voice_name = voices
            .iter()
            .find(|v| {
                v["ShortName"]
                    .as_str()
                    .is_some_and(|s| s.eq_ignore_ascii_case(&self.tts_voice))
            })
            .and_then(|v| v["Name"].as_str())
            .map(str::to_owned)
            .unwrap_or_else(|| {
                format!("Microsoft Server Speech Text to Speech Voice ({lang}, {name})")
            });
        let mut file = std::fs::File::create(dest)?;
        for part in utterances(text) {
            let config = SpeechConfig {
                voice_name: voice_name.clone(),
                audio_format: "audio-24khz-48kbitrate-mono-mp3".into(),
                pitch: 0,
                volume: 0,
                rate: self.tts_rate,
            };
            // The SDK interpolates its argument into SSML.
            let escaped = part
                .replace(|c: char| c.is_control(), " ")
                .replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;");
            let (send, recv) = std::sync::mpsc::sync_channel(1);
            std::thread::spawn(move || {
                let response =
                    connect().and_then(|mut client| client.synthesize(&escaped, &config));
                let _ = send.send(response);
            });
            let response = recv
                .recv_timeout(std::time::Duration::from_secs(120))
                .context("Edge TTS request timed out")?
                .context("Edge TTS request failed")?;
            ensure!(
                !response.audio_bytes.is_empty(),
                "the voice service returned no audio"
            );
            file.write_all(&response.audio_bytes)?;
        }
        file.flush()?;
        Ok(())
    }
    pub fn run(self, session: &mut Session, mut options: Options) -> Result<Value> {
        ensure!(
            (-100..=100).contains(&self.tts_rate),
            "speaking rate must be -100 to 100"
        );
        let text = match self
            .tts_file
            .as_deref()
            .filter(|p| !p.as_os_str().is_empty())
        {
            Some(path) => {
                ensure!(
                    path.metadata()?.len() <= 4 * 1024 * 1024,
                    "text file exceeds 4 MiB"
                );
                std::fs::read_to_string(path).context("reading UTF-8 text file")?
            }
            None => self.tts_text.clone(),
        };
        let text = text.trim_start_matches('\u{feff}').trim();
        ensure!(!text.is_empty(), "no text provided for TTS synthesis");
        let tts = &self.output_tts_path;
        let output = self
            .output_rvc_path
            .as_deref()
            .filter(|p| !p.as_os_str().is_empty());
        ensure!(
            self.tts_file.as_ref() != Some(tts),
            "text file and audio file paths must differ"
        );
        if let Some(output) = output {
            ensure!(
                output.with_extension(options.export_format.ext()) != *tts,
                "TTS and converted audio must use separate output files"
            );
            options.validate()?;
            options.cleanup_stage = Stage::Output;
            session.converter(options.clone())?;
        }
        let dir = tempfile::tempdir_in(settings::parent(tts)?)?;
        let temp = dir.path().join("speech.mp3");
        self.synthesize(text, &temp)?;
        let cleanup = output.is_none() && options.cleanup_mode != Cleanup::Off;
        if tts
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("mp3"))
            && !cleanup
        {
            std::fs::rename(temp, tts)?;
        } else {
            let mut audio = Audio::load(temp)?;
            if cleanup {
                audio.cleanup(options.cleanup_mode, options.cleanup_strength)?;
            }
            audio.save(tts)?;
        }
        let converted = output
            .map(|p| session.converter(options)?.file(tts, p))
            .transpose()?;
        Ok(
            json!({"outputTtsPath":tts,"outputRvcPath":converted,"outputPath":converted.as_ref().unwrap_or(tts),"info":"TTS synthesis completed."}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn splits_unicode_and_xml() {
        for text in [
            "音".repeat(9000),
            "&".repeat(10000),
            "a sentence. ".repeat(1200),
        ] {
            let parts: Vec<_> = utterances(&text).collect();
            assert!(parts.len() > 1);
            assert!(parts.iter().all(|s| !s.is_empty() && s.len() <= 3400));
            assert_eq!(parts.concat().replace(' ', ""), text.replace(' ', ""));
        }
    }
}
