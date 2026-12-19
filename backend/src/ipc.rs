//! Newline-delimited JSON shared by the Gradio and desktop workers.
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::io::{BufRead, Write};

pub fn send(message: &Value) -> Result<()> {
    let mut out = std::io::stdout().lock();
    serde_json::to_writer(&mut out, message)?;
    out.write_all(b"\n")?;
    out.flush()?;
    Ok(())
}
pub fn ready() -> Result<()> {
    send(&json!({"type":"ready","pid":std::process::id()}))
}
pub fn reply(id: &Value, response: Result<Value>) -> Result<()> {
    let mut response = response
        .unwrap_or_else(|e| json!({"type":"error","success":false,"error":format!("{e:#}")}));
    response["id"] = id.clone();
    send(&response)
}
/// Read a bounded message without letting a missing newline grow memory
/// indefinitely. A full second of 192 kHz mono float audio fits in 2 MiB.
pub fn next(reader: &mut impl BufRead) -> Result<Option<Value>> {
    use std::io::Read;
    let mut line = String::new();
    if reader.take(2 * 1024 * 1024).read_line(&mut line)? == 0 {
        return Ok(None);
    }
    ensure!(line.len() < 2 * 1024 * 1024, "IPC message too long");
    let value: Value = serde_json::from_str(&line).context("invalid JSON request")?;
    ensure!(value.is_object(), "request must be an object");
    Ok(Some(value))
}

fn snake_case(key: &str) -> String {
    let mut s = String::new();
    for c in key.chars() {
        if c.is_ascii_uppercase() {
            s.push('_');
            s.push(c.to_ascii_lowercase());
        } else {
            s.push(c);
        }
    }
    match s.as_str() {
        "model_path" => "pth_path".into(),
        "f0_up_key" => "pitch".into(),
        "autotune" => "f0_autotune".into(),
        "autotune_strength" => "f0_autotune_strength".into(),
        _ => s,
    }
}

/// Accept desktop camelCase and Gradio snake_case at the process boundary.
pub fn parameters(raw: &Value) -> Result<Value> {
    let mut result = json!({});
    if raw.is_null() {
        return Ok(result);
    }
    for (name, value) in raw.as_object().context("settings must be an object")? {
        let key = snake_case(name);
        let value = match key.as_str() {
            "export_format" | "cleanup_mode" | "cleanup_stage" => {
                json!(value.as_str().context("expected a string")?.to_lowercase())
            }
            "index_path" | "embedder_model_custom"
                if matches!(value.as_str(), Some("" | "None" | "null")) =>
            {
                Value::Null
            }
            "pitch"
            | "protect"
            | "volume_envelope"
            | "index_rate"
            | "formant_qfrency"
            | "formant_timbre"
            | "f0_autotune_strength"
            | "proposed_pitch_threshold"
            | "cleanup_strength"
            | "silent_threshold"
                if value.is_string() =>
            {
                json!(value.as_str().unwrap().parse::<f64>()?)
            }
            "sid" | "block_frame" | "vad_sensitivity" | "vad_frame_ms" | "audio_sample_rate"
            | "resample_sr" => {
                let number = match value {
                    Value::String(s) => s.trim().parse::<f64>()?,
                    _ => value.as_f64().context("expected an integer")?,
                };
                ensure!(
                    number.fract() == 0. && (0.0..=u32::MAX as f64).contains(&number),
                    "invalid integer for {name}"
                );
                json!(number as u32)
            }
            "f0_autotune" | "formant_shifting" | "proposed_pitch" | "vad_enabled"
            | "decoder_fp16"
                if value.is_string() =>
            {
                json!(matches!(
                    value.as_str().unwrap().to_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                ))
            }
            _ => value.clone(),
        };
        result[&key] = value;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gradio_numbers_and_desktop_aliases() -> Result<()> {
        let options = parameters(
            &json!({"modelPath":"voice.pth","sid":2.0,"blockFrame":"4800.0","f0UpKey":"-3","indexPath":"","exportFormat":"FLAC"}),
        )?;
        assert_eq!(
            options,
            json!({"pth_path":"voice.pth","sid":2,"block_frame":4800,"pitch":-3.0,"index_path":null,"export_format":"flac"})
        );
        for value in [
            json!(-1),
            json!(1.1),
            json!("NaN"),
            json!(true),
            json!("Infinity"),
        ] {
            assert!(parameters(&json!({"sid":value})).is_err());
        }
        Ok(())
    }
}
