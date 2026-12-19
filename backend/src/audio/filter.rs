//! The fifth-order Butterworth high pass used by RVC.
use super::reflect_index;

/// 48 Hz at 16 kHz, in direct-form II transposed order. Use the same
/// steady-state initial conditions and 18-sample odd extension as filtfilt.
pub fn zero_phase(x: &[f32]) -> Vec<f32> {
    const B: [f64; 6] = [
        0.9699606451838447,
        -4.849803225919223,
        9.699606451838447,
        -9.699606451838447,
        4.849803225919223,
        -0.9699606451838447,
    ];
    const A: [f64; 6] = [
        1.,
        -4.939001819168364,
        9.757863526739543,
        -9.639544849413458,
        4.761506797356209,
        -0.9408236532054606,
    ];
    const Z: [f64; 5] = [
        -0.9699607413707367,
        3.879842959615721,
        -5.81976443080129,
        3.879842948235015,
        -0.9699607356787477,
    ];
    if x.is_empty() {
        return vec![];
    }
    let n = x.len();
    let mut data: Vec<_> = (-18..n as i64 + 18)
        .map(|i| {
            let v = f64::from(x[reflect_index(i, n)]);
            if i < 0 {
                2. * f64::from(x[0]) - v
            } else if i >= n as i64 {
                2. * f64::from(x[n - 1]) - v
            } else {
                v
            }
        })
        .collect();
    for _ in 0..2 {
        let mut z = Z.map(|v| v * data[0]);
        for s in &mut data {
            let y = z[0] + *s * B[0];
            for i in 0..4 {
                z[i] = z[i + 1] + *s * B[i + 1] - y * A[i + 1]
            }
            z[4] = *s * B[5] - y * A[5];
            *s = y;
        }
        data.reverse();
    }
    data[18..18 + n].iter().map(|&s| s as f32).collect()
}

/// Causal training filter, expressed as first- and second-order sections
/// for stability even when the cutoff is small compared to the sample rate.
pub fn high_pass(x: &mut [f32], sr: u32) {
    let k = (std::f64::consts::PI * 48. / sr as f64).tan();
    let mut y: Vec<_> = x.iter().map(|&v| v as f64).collect();
    let mut z = 0.;
    let b = 1. / (1. + k);
    for v in &mut y {
        let t = *v * b + z;
        z = -*v * b - (k - 1.) * b * t;
        *v = t;
    }
    // Butterworth pole pairs for the fifth-order filter.
    let phi = (1. + 5.0_f64.sqrt()) / 2.;
    for q in [phi.recip(), phi] {
        let b = 1. / (1. + k / q + k * k);
        let a1 = 2. * (k * k - 1.) * b;
        let a2 = (1. - k / q + k * k) * b;
        let (mut z1, mut z2) = (0., 0.);
        for v in &mut y {
            let t = *v * b + z1;
            z1 = z2 - 2. * b * *v - a1 * t;
            z2 = *v * b - a2 * t;
            *v = t;
        }
    }
    for (a, b) in x.iter_mut().zip(y) {
        *a = b as f32
    }
}

pub fn rms_frames(x: &[f32], width: usize, hop: usize) -> Vec<f32> {
    let mut result = Vec::with_capacity(x.len() / hop + 1);
    let (mut left, mut right, mut total) = (0, 0, 0f64);
    for center in (0..=x.len()).step_by(hop) {
        let start = center.saturating_sub(width / 2);
        let end = (center + width - width / 2).min(x.len());
        while right < end {
            total += f64::from(x[right]).powi(2);
            right += 1
        }
        while left < start {
            total -= f64::from(x[left]).powi(2);
            left += 1
        }
        result.push((total.max(0.) / width as f64).sqrt() as f32);
    }
    result
}
pub fn blend_rms(src: &[f32], src_rate: u32, dst: &mut [f32], dst_rate: u32, rate: f32) {
    if rate == 1. || dst.is_empty() {
        return;
    }
    let curve = |wave: &[f32], sr: u32| rms_frames(wave, sr as usize, sr as usize / 2);
    let (a, b) = (curve(src, src_rate), curve(dst, dst_rate));
    let n = dst.len() as f64;
    let interp = |v: &[f32], i: usize| {
        let pos = ((i as f64 + 0.5) * v.len() as f64 / n - 0.5).clamp(0., (v.len() - 1) as f64);
        let j = pos as usize;
        let frac = pos.fract() as f32;
        v[j] * (1. - frac) + v[(j + 1).min(v.len() - 1)] * frac
    };
    for (i, s) in dst.iter_mut().enumerate() {
        *s *= (interp(&a, i) / interp(&b, i).max(1e-6)).powf(1. - rate)
    }
}
