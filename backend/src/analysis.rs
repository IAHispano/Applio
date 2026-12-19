//! Audio and pitch plots for the CLI and the Gradio tools.
use crate::{
    audio::{Audio, peak},
    pitch::{PitchTracker, Purpose},
    settings,
};
use anyhow::{Result, ensure};
use plotters::prelude::*;
use rustfft::{FftPlanner, num_complex::Complex32};
use serde_json::{Value, json};
use std::io::Write;
use std::path::Path;
use tch::Device;

const FFT: usize = 2048;
const HOP: usize = 512;
const RATE: u32 = 22050;
const BINS: usize = FFT / 2 + 1;

// Compute all frames at full resolution, pooling only the displayed pixels.
// The memory needed for the spectrogram is bounded for long recordings.
struct Spectrum {
    columns: Vec<Vec<f32>>,
    features: Vec<[f32; 3]>,
    mean: [f32; 3],
}
impl Spectrum {
    fn new(x: &[f32]) -> Self {
        let n = 1 + x.len() / HOP;
        let width = n.min(1600);
        let mut columns = vec![vec![0f32; BINS]; width];
        let mut features = vec![[0f32; 3]; width];
        let mut counts = vec![0; width];
        let mut totals = [0f64; 3];
        let fft = FftPlanner::new().plan_fft_forward(FFT);
        let mut scratch = vec![Complex32::default(); fft.get_inplace_scratch_len()];
        let window: Vec<_> = (0..FFT)
            .map(|i| 0.5 - 0.5 * (i as f32 * std::f32::consts::TAU / FFT as f32).cos())
            .collect();
        let mut buffer = vec![Complex32::default(); FFT];
        let mut magnitude = vec![0.; BINS];
        for frame in 0..n {
            for (i, c) in buffer.iter_mut().enumerate() {
                let idx = (frame * HOP + i).wrapping_sub(FFT / 2);
                *c = Complex32::new(x.get(idx).copied().unwrap_or_default() * window[i], 0.);
            }
            fft.process_with_scratch(&mut buffer, &mut scratch);
            let col = frame * width / n;
            for (i, m) in magnitude.iter_mut().enumerate() {
                *m = buffer[i].norm();
                columns[col][i] = columns[col][i].max(*m);
            }
            let mass = magnitude.iter().sum::<f32>();
            let mut values = [0.; 3];
            if mass > 0. {
                let center = magnitude
                    .iter()
                    .enumerate()
                    .map(|(i, m)| i as f32 * m)
                    .sum::<f32>()
                    / mass;
                let bandwidth = (magnitude
                    .iter()
                    .enumerate()
                    .map(|(i, m)| (i as f32 - center).powi(2) * m)
                    .sum::<f32>()
                    / mass)
                    .sqrt();
                let mut sum = 0.;
                let roll = magnitude
                    .iter()
                    .position(|v| {
                        sum += v;
                        sum >= mass * 0.85
                    })
                    .unwrap_or(BINS - 1);
                values = [center, bandwidth, roll as f32].map(|v| v * RATE as f32 / FFT as f32);
            }
            for j in 0..3 {
                features[col][j] += values[j];
                totals[j] += values[j] as f64;
            }
            counts[col] += 1;
        }
        for (f, n) in features.iter_mut().zip(counts) {
            for v in f {
                *v /= n as f32
            }
        }
        Self {
            columns,
            features,
            mean: totals.map(|v| (v / n as f64) as f32),
        }
    }
}

fn color(v: f32) -> RGBColor {
    let stops = [
        [12., 9., 33.],
        [58., 18., 93.],
        [139., 39., 105.],
        [218., 73., 66.],
        [251., 158., 55.],
        [254., 253., 182.],
    ];
    let pos = v.clamp(0., 1.) * 5.;
    let i = (pos as usize).min(4);
    let at = |c: usize| (stops[i][c] + (stops[i + 1][c] - stops[i][c]) * (pos - i as f32)) as u8;
    RGBColor(at(0), at(1), at(2))
}

fn plot(
    path: &Path,
    size: (u32, u32),
    draw: impl FnOnce(DrawingArea<BitMapBackend<'_>, plotters::coord::Shift>) -> Result<()>,
) -> Result<()> {
    ensure!(
        path.extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("png")),
        "expected a .png output file"
    );
    let mut buffer = vec![255; (size.0 * size.1 * 3) as usize];
    let canvas = BitMapBackend::with_buffer(&mut buffer, size).into_drawing_area();
    draw(canvas)?;
    let mut file = tempfile::NamedTempFile::new_in(settings::parent(path)?)?;
    let mut encoder = png::Encoder::new(file.as_file_mut(), size.0, size.1);
    encoder.set_color(png::ColorType::Rgb);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(&buffer)?;
    writer.finish()?;
    file.persist(path)?;
    Ok(())
}

pub fn analyze(path: &Path, output: Option<&Path>) -> Result<Value> {
    let output = output
        .map(Path::to_path_buf)
        .unwrap_or(settings::logs()?.join("audio_analysis.png"));
    ensure!(output != path, "input and plot paths must differ");
    let raw = Audio::load(path)?;
    let rate = raw.rate;
    let samples = raw.samples.len();
    let duration = raw.duration();
    let mut info = format!(
        "Sample Rate: {rate} Hz\nDuration: {duration:.2} seconds\nNumber of Samples: {samples}"
    );
    if let Ok(wav) = hound::WavReader::open(path) {
        let spec = wav.spec();
        info.push_str(&format!(
            "\nBits per Sample: {}\nChannels: {}",
            spec.bits_per_sample, spec.channels
        ));
    }
    let audio = if rate != RATE
        && let Some(samples) = crate::audio::soxr::process(&raw.samples, rate, RATE, 4)
    {
        Audio {
            rate: RATE,
            samples,
        }
    } else {
        raw.at_rate(RATE)
    };
    let spectrum = Spectrum::new(&audio.samples);
    let duration = duration as f32;
    let cols = spectrum.columns.len();
    plot(&output, (1600, 1160), |canvas| {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let title = format!(
            "Audio analysis  ·  {}",
            name.chars().take(78).collect::<String>()
        );
        let panels = canvas
            .titled(&title, ("sans-serif", 32))?
            .split_evenly((3, 1));
        let mut chart = ChartBuilder::on(&panels[0])
            .margin(18)
            .x_label_area_size(50)
            .y_label_area_size(88)
            .caption("Spectrogram  /  −80 to 0 dB", ("sans-serif", 23))
            .build_cartesian_2d(0f32..duration, 0f32..RATE as f32 / 2000.)?;
        chart
            .configure_mesh()
            .disable_mesh()
            .x_desc("Time (s)")
            .y_desc("Frequency (kHz)")
            .draw()?;
        let max = spectrum
            .columns
            .iter()
            .map(|c| peak(c))
            .fold(0f32, f32::max)
            .max(1e-8);
        let area = chart.plotting_area().strip_coord_spec();
        let (width, height) = area.dim_in_pixel();
        for x in 0..width {
            let column = &spectrum.columns[x as usize * cols / width as usize];
            for y in 0..height {
                let from = y as usize * BINS / height as usize;
                let to = (y as usize + 1) * BINS / height as usize;
                let db = 20. * (peak(&column[from..to]) / max).max(0.0001).log10();
                area.draw_pixel((x as i32, (height - 1 - y) as i32), &color(1. + db / 80.))?;
            }
        }
        let bound = peak(&audio.samples).max(0.1) * 1.05;
        let mut wave = ChartBuilder::on(&panels[1])
            .margin(18)
            .x_label_area_size(50)
            .y_label_area_size(88)
            .caption("Waveform", ("sans-serif", 23))
            .build_cartesian_2d(0f32..duration, -bound..bound)?;
        wave.configure_mesh()
            .x_desc("Time (s)")
            .y_desc("Amplitude")
            .draw()?;
        let step = audio.samples.len().div_ceil(4800);
        let envelope = audio.samples.chunks(step).enumerate().flat_map(|(i, b)| {
            let t = (i * step) as f32 / RATE as f32;
            [
                (t, b.iter().copied().fold(f32::MAX, f32::min)),
                (t, b.iter().copied().fold(f32::MIN, f32::max)),
            ]
        });
        wave.draw_series(LineSeries::new(envelope, RGBColor(39, 92, 190)))?;
        let top = spectrum
            .features
            .iter()
            .map(|v| peak(v))
            .fold(1000f32, f32::max);
        let mut chart = ChartBuilder::on(&panels[2])
            .margin(18)
            .x_label_area_size(50)
            .y_label_area_size(88)
            .caption("Spectral features", ("sans-serif", 23))
            .build_cartesian_2d(0f32..duration, 0f32..top * 1.12 / 1000.)?;
        chart
            .configure_mesh()
            .x_desc("Time (s)")
            .y_desc("Frequency (kHz)")
            .draw()?;
        for (j, (title, style)) in [
            ("Centroid", RGBColor(39, 92, 190)),
            ("Bandwidth", RGBColor(0, 142, 116)),
            ("85% rolloff", RGBColor(206, 66, 33)),
        ]
        .into_iter()
        .enumerate()
        {
            let series = spectrum
                .features
                .iter()
                .enumerate()
                .map(|(i, f)| (duration * i as f32 / cols as f32, f[j] / 1000.));
            chart
                .draw_series(LineSeries::new(series, style.stroke_width(2)))?
                .label(title)
                .legend(move |(x, y)| {
                    PathElement::new(vec![(x, y), (x + 18, y)], style.stroke_width(3))
                });
        }
        chart
            .configure_series_labels()
            .background_style(WHITE.mix(0.92))
            .border_style(BLACK.mix(0.2))
            .draw()?;
        canvas.present()?;
        Ok(())
    })?;
    Ok(
        json!({"info":info,"plot":output,"sample_rate":rate,"samples":samples,"duration":duration,"analysis_rate":RATE,"centroid_hz":spectrum.mean[0],"bandwidth_hz":spectrum.mean[1],"rolloff_hz":spectrum.mean[2]}),
    )
}

pub fn f0(
    path: &Path,
    method: &str,
    image: Option<&Path>,
    txt: Option<&Path>,
    device: Device,
) -> Result<Value> {
    let image = image
        .map(Path::to_path_buf)
        .unwrap_or(settings::logs()?.join("f0_plot.png"));
    let txt = txt
        .map(Path::to_path_buf)
        .unwrap_or(settings::logs()?.join("f0_curve.txt"));
    ensure!(
        image != path && txt != path && txt != image,
        "input and output paths must differ"
    );
    let audio = Audio::load(path)?.at_rate(16000);
    let mut tracker = PitchTracker::load(method, device, Purpose::Analysis)?;
    let curve = tch::no_grad(|| tracker.extract(&audio.samples))?;
    let end = curve.len().max(1) as f32 / 100.;
    let upper = peak(&curve).max(100.) * 1.1;
    plot(&image, (1400, 540), |canvas| {
        let mut chart = ChartBuilder::on(&canvas)
            .margin(26)
            .x_label_area_size(54)
            .y_label_area_size(84)
            .caption(
                format!("Fundamental frequency  ·  {method}"),
                ("sans-serif", 28),
            )
            .build_cartesian_2d(0f32..end, 0f32..upper)?;
        chart
            .configure_mesh()
            .x_desc("Time (s)")
            .y_desc("Frequency (Hz)")
            .draw()?;
        let line = curve.iter().enumerate().map(|(i, p)| (i as f32 / 100., *p));
        chart.draw_series(LineSeries::new(line, RGBColor(39, 92, 190).stroke_width(2)))?;
        canvas.present()?;
        Ok(())
    })?;
    let mut file = tempfile::NamedTempFile::new_in(settings::parent(&txt)?)?;
    {
        let mut writer = std::io::BufWriter::new(file.as_file_mut());
        for (i, hz) in curve.iter().enumerate() {
            writeln!(writer, "{}.{:02},{hz}", i / 100, i % 100)?;
        }
        writer.flush()?;
    }
    file.persist(&txt)?;
    Ok(json!({"outputImage":image,"outputTxt":txt,"frames":curve.len(),"hop_seconds":0.01}))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn features_of_sine_and_silence() {
        let x: Vec<_> = (0..RATE)
            .map(|i| (std::f32::consts::TAU * 550. * i as f32 / RATE as f32).sin())
            .collect();
        let spectrum = Spectrum::new(&x);
        assert!((spectrum.features[16][0] - 550.).abs() < 3.);
        assert!((spectrum.features[16][2] - 550.).abs() < 17.);
        assert_eq!(Spectrum::new(&[0.; 4100]).mean, [0.; 3]);
    }
}
