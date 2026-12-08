#![forbid(unsafe_code)]
//! DewFormant: a talking vowel filter, five parallel band-pass resonators tuned to the formants of the vowels
//! A - E - I - O - U (after the tenor-voice table of the Csound manual), in pure `std` Rust.
//!
//! # The vowel (the data)
//!
//! A vowel is five peaks of the spectrum, F1 … F5, each with a frequency and a level (dB below F1). The table in
//! [`VOWELS`] holds them for A, E, I, O and U. `vowel` 0..=1 walks A → E → I → O → U (a quarter of the knob between
//! neighbours); between two vowels every formant moves along a straight line in log-frequency and in dB, so a
//! vowel morph glides rather than jumps. `shift` 0..=1 multiplies all five frequencies by 0.5 … 2 (a
//! speaker the size of a giant to a mouse); `resonance` 0..=1 sets the common Q, 2 … 18 (exponential), so a
//! formant's bandwidth is its frequency over Q. The values are typical textbook ones, not those of any one voice.
//!
//! # The resonator and the response (the maths)
//!
//! Each formant is a zero-delay-feedback state-variable band pass (Cytomic/Simper), unity gain at its centre:
//!
//! ```text
//! g = tan(π·f/fs)      k = 1/Q     a1 = 1/(1 + g(g + k))    a2 = g·a1    a3 = g·a2
//! v3 = x − ic2         v1 = a1·ic1 + a2·v3                  v2 = ic2 + a2·ic1 + a3·v3
//! ic1 = 2·v1 − ic1     ic2 = 2·v2 − ic2                     y = k·v1
//! ```
//!
//! It tracks `f`, `Q` and the other coefficients block by block without clicks. Its transfer function is the bilinear
//! image of `k·s/(s² + k·s + 1)`; on the unit circle `s = j·x` with `x = tan(ω/2)/g`, so
//!
//! ```text
//! H_i(ω) = j·k·x / (1 − x² + j·k·x)        H(ω) = norm · Σ aᵢ·H_i(ω)        aᵢ = 10^(dBᵢ/20)
//! ```
//!
//! exactly (a complex sum: the peaks add with their phase, which is what the filter does). [`DewFormant::formant_curve`]
//! plots `|H|`, the number the filter really has.
//!
//! # Level
//!
//! Five narrow peaks pass little of a broadband signal, and how little depends on the vowel and the Q. The gain `norm`
//! is chosen every time the voicing changes so that the mean of `|H|²` over the log-frequency axis between 100 Hz and
//! 8 kHz is 1: the filter then keeps the level of pink noise (equal power per octave), whatever the vowel.
//!
//! # Drive
//!
//! `drive` 0..=1 sets a pre-saturation of the wet path, `tanh(a·x)/tanh(a)` with `a = 10·drive`: linear at 0, always
//! exactly 1 at full scale, harder and harder towards 1, so the resonators ring on a richer signal. It is *not*
//! oversampled, so a very hard drive on bright material can alias; the dry path is untouched. The wet signal ends in a
//! soft clip (knee at 0.75, asymptote 1).
//!
//! # Real-time safety
//!
//! After [`DewFormant::new`] nothing allocates or locks; there is no clock; every recursive state goes through
//! [`flush`]. The parameters are smoothed by one pole once per [`CONTROL_BLOCK`] frames and the coefficients are moved
//! in a straight line per sample across each block.

use std::f64::consts::PI;

/// Resonators (formants).
pub const FORMANTS: usize = 5;
/// Points of the response curve, log-spaced from 20 Hz to 20 kHz.
pub const CURVE_POINTS: usize = 64;
/// Frames between control updates.
pub const CONTROL_BLOCK: usize = 32;
/// The vowels, in the order the `vowel` param walks them.
pub const VOWEL_NAMES: [&str; 5] = ["A", "E", "I", "O", "U"];

/// One formant of a vowel: its frequency in Hertz and its level in dB relative to F1.
pub type Formant = (f64, f64);

/// The formants F1 … F5 of A, E, I, O, U (the Csound manual's tenor table).
pub const VOWELS: [[Formant; FORMANTS]; 5] = [
    [(650.0, 0.0), (1080.0, -6.0), (2650.0, -7.0), (2900.0, -8.0), (3250.0, -11.0)],
    [(400.0, 0.0), (1700.0, -14.0), (2600.0, -12.0), (3200.0, -14.0), (3580.0, -20.0)],
    [(290.0, 0.0), (1870.0, -15.0), (2800.0, -18.0), (3250.0, -20.0), (3540.0, -30.0)],
    [(400.0, 0.0), (800.0, -10.0), (2600.0, -12.0), (2800.0, -12.0), (3000.0, -26.0)],
    [(350.0, 0.0), (600.0, -20.0), (2700.0, -17.0), (2900.0, -14.0), (3300.0, -26.0)],
];

/// The band the level normalisation averages over, Hz.
const NORM_LOW_HZ: f64 = 100.0;
const NORM_HIGH_HZ: f64 = 8_000.0;
const NORM_POINTS: usize = 256;
/// The response curve's range: 0 maps to −48 dB, 1 to +12 dB.
const CURVE_FLOOR_DB: f64 = -48.0;
const CURVE_SPAN_DB: f64 = 60.0;

/// Below 1e-20 a state is silence, stored as 0, so a tail ends instead of circling as subnormal floats.
#[inline]
fn flush(x: f64) -> f64 {
    if x.abs() < 1e-20 { 0.0 } else { x }
}

#[inline]
fn sanitize(x: f32) -> f64 {
    if x.is_finite() { f64::from(x) } else { 0.0 }
}

/// tanh for x ≥ 0 (a Padé form, within 2 %, exactly 1 from x = 3).
#[inline]
fn tanh_pos(x: f64) -> f64 {
    if x >= 3.0 {
        1.0
    } else {
        x * (27.0 + x * x) / (27.0 + 9.0 * x * x)
    }
}

/// Passes up to ±0.75 untouched, then bends towards ±1.
#[inline]
fn soft_clip(x: f64) -> f64 {
    const KNEE: f64 = 0.75;
    let a = x.abs();
    if a <= KNEE {
        x
    } else {
        (KNEE + (1.0 - KNEE) * tanh_pos((a - KNEE) / (1.0 - KNEE))).copysign(x)
    }
}

/// The pre-saturation: `x` through `tanh(a·x)/tanh(a)`; `a` ≤ 0.001 is the identity.
#[inline]
fn saturate(x: f64, a: f64) -> f64 {
    if a <= 1e-3 {
        x
    } else {
        (a * x).tanh() / a.tanh()
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The voicing: the five formants for a vowel, a shift and a resonance
// ---------------------------------------------------------------------------------------------------------------------

/// The formants of the current setting.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Voicing {
    /// Centre frequencies (Hz, shift applied, kept below 0.45·fs) and linear amplitudes (0 for a formant above that).
    freq: [f64; FORMANTS],
    amp: [f64; FORMANTS],
    q: f64,
}

impl Voicing {
    fn new(vowel: f32, shift: f32, resonance: f32, fs: f64) -> Self {
        let x = f64::from(vowel.clamp(0.0, 1.0)) * 4.0;
        let i = (x as usize).min(3);
        let t = x - i as f64;
        let ratio = (2.0 * f64::from(shift.clamp(0.0, 1.0)) - 1.0).exp2();
        let limit = 0.45 * fs;
        let mut freq = [0.0; FORMANTS];
        let mut amp = [0.0; FORMANTS];
        for n in 0..FORMANTS {
            let (fa, da) = VOWELS[i][n];
            let (fb, db) = VOWELS[i + 1][n];
            let f = ((1.0 - t) * fa.ln() + t * fb.ln()).exp() * ratio;
            let db = (1.0 - t) * da + t * db;
            if f <= limit {
                freq[n] = f;
                amp[n] = 10f64.powf(db / 20.0);
            } else {
                freq[n] = limit;
                amp[n] = 0.0;
            }
        }
        let q = 2.0 * 9f64.powf(f64::from(resonance.clamp(0.0, 1.0)));
        Self { freq, amp, q }
    }

    /// Formant `n`'s response at `hz`, without its amplitude: `j·k·x / (1 − x² + j·k·x)`.
    fn band_response(&self, n: usize, hz: f64, fs: f64) -> (f64, f64) {
        let g = (PI * self.freq[n] / fs).tan();
        let k = 1.0 / self.q;
        let w = (2.0 * PI * hz / fs).min(PI - 1e-6);
        let x = (0.5 * w).tan() / g;
        let (num_re, num_im) = (0.0, k * x);
        let (den_re, den_im) = (1.0 - x * x, k * x);
        let m = (den_re * den_re + den_im * den_im).max(1e-300);
        (
            (num_re * den_re + num_im * den_im) / m,
            (num_im * den_re - num_re * den_im) / m,
        )
    }

    /// The unnormalised sum Σ aᵢ·Hᵢ(hz) as a complex number.
    fn sum_response(&self, hz: f64, fs: f64) -> (f64, f64) {
        let (mut re, mut im) = (0.0, 0.0);
        for n in 0..FORMANTS {
            if self.amp[n] > 0.0 {
                let (r, i) = self.band_response(n, hz, fs);
                re += self.amp[n] * r;
                im += self.amp[n] * i;
            }
        }
        (re, im)
    }

    /// The gain that makes the mean of |H|² over the log axis between 100 Hz and 8 kHz equal 1. `tans` holds
    /// tan(ω/2) at the [`NORM_POINTS`] frequencies ([`norm_tangents`]), so no trigonometry runs per point.
    fn norm(&self, fs: f64, tans: &[f64; NORM_POINTS]) -> f64 {
        let k = 1.0 / self.q;
        let gs: [f64; FORMANTS] = std::array::from_fn(|n| (PI * self.freq[n] / fs).tan());
        let mut power = 0.0;
        for &t in tans {
            let (mut re, mut im) = (0.0, 0.0);
            for n in 0..FORMANTS {
                if self.amp[n] > 0.0 {
                    // j·k·x / (1 − x² + j·k·x) = (k·x·dim + j·k·x·dre) / |den|²
                    let x = t / gs[n];
                    let (dre, dim) = (1.0 - x * x, k * x);
                    let m = (dre * dre + dim * dim).max(1e-300);
                    re += self.amp[n] * k * x * dim / m;
                    im += self.amp[n] * k * x * dre / m;
                }
            }
            power += re * re + im * im;
        }
        let mean = power / NORM_POINTS as f64;
        if mean > 1e-12 { (1.0 / mean.sqrt()).clamp(0.05, 50.0) } else { 1.0 }
    }
}

/// tan(ω/2) at the normalisation's frequencies for a sample rate.
fn norm_tangents(fs: f64) -> [f64; NORM_POINTS] {
    let ratio = (NORM_HIGH_HZ / NORM_LOW_HZ).ln();
    std::array::from_fn(|p| {
        let hz = NORM_LOW_HZ * (ratio * p as f64 / (NORM_POINTS - 1) as f64).exp();
        (0.5 * (2.0 * PI * hz / fs).min(PI - 1e-6)).tan()
    })
}

// ---------------------------------------------------------------------------------------------------------------------
// Smoothing and coefficients
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Smoothed {
    target: f32,
    value: f32,
}

impl Smoothed {
    fn new(v: f32) -> Self {
        Self {
            target: v,
            value: v,
        }
    }

    fn set(&mut self, v: f32) {
        if v.is_finite() {
            self.target = v.clamp(0.0, 1.0);
        }
    }

    fn snap(&mut self) {
        self.value = self.target;
    }

    /// One block's step towards the target; whether the value moved.
    fn step(&mut self, coef: f32) -> bool {
        let d = self.target - self.value;
        if d == 0.0 {
            return false;
        }
        if d.abs() < 1e-6 {
            self.value = self.target;
        } else {
            self.value += d * coef;
        }
        true
    }
}

/// One formant's coefficients: the SVF's, and the output weight `aᵢ·k·norm`.
#[derive(Clone, Copy, Debug, Default)]
struct Coef {
    a1: f64,
    a2: f64,
    a3: f64,
    out: f64,
}

impl Coef {
    fn step_to(self, other: Self, n: f64) -> Self {
        Self {
            a1: (other.a1 - self.a1) / n,
            a2: (other.a2 - self.a2) / n,
            a3: (other.a3 - self.a3) / n,
            out: (other.out - self.out) / n,
        }
    }

    fn add(&mut self, s: Self) {
        self.a1 += s.a1;
        self.a2 += s.a2;
        self.a3 += s.a3;
        self.out += s.out;
    }
}

fn coefs_for(voicing: &Voicing, norm: f64, fs: f64) -> [Coef; FORMANTS] {
    let k = 1.0 / voicing.q;
    std::array::from_fn(|n| {
        let g = (PI * voicing.freq[n] / fs).tan();
        let a1 = 1.0 / (1.0 + g * (g + k));
        Coef {
            a1,
            a2: g * a1,
            a3: g * g * a1,
            out: voicing.amp[n] * k * norm,
        }
    })
}

// ---------------------------------------------------------------------------------------------------------------------
// The effect
// ---------------------------------------------------------------------------------------------------------------------

pub struct DewFormant {
    sample_rate: f32,
    param_coef: f32,

    vowel: Smoothed,
    shift: Smoothed,
    resonance: Smoothed,
    drive: Smoothed,
    mix: Smoothed,

    /// tan(ω/2) at the level normalisation's frequencies.
    norm_tan: [f64; NORM_POINTS],
    /// The coefficients now, the ones they are heading for and their step per frame; `settled` when they have arrived.
    coef: [Coef; FORMANTS],
    target: [Coef; FORMANTS],
    coef_step: [Coef; FORMANTS],
    settled: bool,
    /// The resonators' states, `[channel][formant]`.
    ic1: [[f64; FORMANTS]; 2],
    ic2: [[f64; FORMANTS]; 2],
    drive_now: f64,
    drive_step: f64,
    mix_now: f64,
    mix_step: f64,
    block_pos: usize,
}

impl DewFormant {
    /// A new filter: vowel A, no shift, medium resonance, no drive, fully wet.
    pub fn new(sample_rate: f32) -> Self {
        let sample_rate = Self::valid_rate(sample_rate);
        let mut formant = Self {
            sample_rate,
            param_coef: 0.0,
            vowel: Smoothed::new(0.0),
            shift: Smoothed::new(0.5),
            resonance: Smoothed::new(0.5),
            drive: Smoothed::new(0.0),
            mix: Smoothed::new(1.0),
            norm_tan: [0.0; NORM_POINTS],
            coef: [Coef::default(); FORMANTS],
            target: [Coef::default(); FORMANTS],
            coef_step: [Coef::default(); FORMANTS],
            settled: true,
            ic1: [[0.0; FORMANTS]; 2],
            ic2: [[0.0; FORMANTS]; 2],
            drive_now: 0.0,
            drive_step: 0.0,
            mix_now: 1.0,
            mix_step: 0.0,
            block_pos: 0,
        };
        formant.set_rate_coefficients();
        formant.reset();
        formant
    }

    fn valid_rate(sample_rate: f32) -> f32 {
        if sample_rate.is_finite() {
            sample_rate.clamp(8_000.0, 384_000.0)
        } else {
            48_000.0
        }
    }

    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Changes the sample rate: the smoothers and the coefficients are recomputed and the states cleared.
    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = Self::valid_rate(sample_rate);
        self.set_rate_coefficients();
        self.reset();
    }

    fn set_rate_coefficients(&mut self) {
        self.param_coef = 1.0 - (-(CONTROL_BLOCK as f32) / (self.sample_rate * 0.020)).exp();
        self.norm_tan = norm_tangents(f64::from(self.sample_rate));
    }

    /// Clears the states and jumps every smoothed value and the coefficients to their targets; the params stay.
    pub fn reset(&mut self) {
        for p in [
            &mut self.vowel,
            &mut self.shift,
            &mut self.resonance,
            &mut self.drive,
            &mut self.mix,
        ] {
            p.snap();
        }
        self.coef = self.target_coefs();
        self.target = self.coef;
        self.settled = true;
        self.coef_step = [Coef::default(); FORMANTS];
        self.ic1 = [[0.0; FORMANTS]; 2];
        self.ic2 = [[0.0; FORMANTS]; 2];
        self.drive_now = Self::drive_gain(self.drive.value);
        self.drive_step = 0.0;
        self.mix_now = f64::from(self.mix.value);
        self.mix_step = 0.0;
        self.block_pos = 0;
    }

    // ---- parameters --------------------------------------------------------------------------------------------

    /// Vowel, 0..=1: A, E, I, O, U a quarter apart, morphing between.
    pub fn set_vowel(&mut self, v: f32) {
        self.vowel.set(v);
    }

    /// Shift, 0..=1 → ×0.5 … ×2 on every formant frequency (exponential, ½ = ×1).
    pub fn set_shift(&mut self, v: f32) {
        self.shift.set(v);
    }

    /// Resonance, 0..=1 → Q 2 … 18 (exponential).
    pub fn set_resonance(&mut self, v: f32) {
        self.resonance.set(v);
    }

    /// Drive, 0..=1: the saturation in front of the resonators.
    pub fn set_drive(&mut self, v: f32) {
        self.drive.set(v);
    }

    /// Dry/wet, 0..=1.
    pub fn set_mix(&mut self, v: f32) {
        self.mix.set(v);
    }

    fn drive_gain(v: f32) -> f64 {
        10.0 * f64::from(v)
    }

    /// The five formant frequencies of the param targets, Hz (a formant past 0.45·fs is shown at that limit).
    pub fn formant_frequencies(&self) -> [f32; FORMANTS] {
        let v = Voicing::new(self.vowel.target, self.shift.target, self.resonance.target, f64::from(self.sample_rate));
        std::array::from_fn(|n| v.freq[n] as f32)
    }

    /// The Q of the param target.
    pub fn q(&self) -> f32 {
        Voicing::new(0.0, 0.5, self.resonance.target, f64::from(self.sample_rate)).q as f32
    }

    fn current_voicing(&self) -> Voicing {
        Voicing::new(
            self.vowel.value,
            self.shift.value,
            self.resonance.value,
            f64::from(self.sample_rate),
        )
    }

    fn target_coefs(&self) -> [Coef; FORMANTS] {
        let fs = f64::from(self.sample_rate);
        let voicing = self.current_voicing();
        coefs_for(&voicing, voicing.norm(fs, &self.norm_tan), fs)
    }

    // ---- control rate -------------------------------------------------------------------------------------------

    fn control_update(&mut self) {
        let c = self.param_coef;
        let mut moved = false;
        for p in [&mut self.vowel, &mut self.shift, &mut self.resonance] {
            moved |= p.step(c);
        }
        self.drive.step(c);
        self.mix.step(c);
        let n = CONTROL_BLOCK as f64;
        if moved {
            // The voicing is moving: new targets, reached by the end of the block.
            self.target = self.target_coefs();
            self.settled = false;
            for i in 0..FORMANTS {
                self.coef_step[i] = self.coef[i].step_to(self.target[i], n);
            }
        } else if !self.settled {
            // It has stopped: land exactly and stay (no per-block recomputation while nothing moves).
            self.coef = self.target;
            self.coef_step = [Coef::default(); FORMANTS];
            self.settled = true;
        }
        self.drive_step = (Self::drive_gain(self.drive.value) - self.drive_now) / n;
        self.mix_step = (f64::from(self.mix.value) - self.mix_now) / n;
    }

    // ---- audio rate ---------------------------------------------------------------------------------------------

    #[inline]
    fn bank(&mut self, ch: usize, x: f64) -> f64 {
        let mut sum = 0.0;
        for n in 0..FORMANTS {
            let c = self.coef[n];
            let (ic1, ic2) = (self.ic1[ch][n], self.ic2[ch][n]);
            let v3 = x - ic2;
            let v1 = c.a1 * ic1 + c.a2 * v3;
            let v2 = ic2 + c.a2 * ic1 + c.a3 * v3;
            self.ic1[ch][n] = flush(2.0 * v1 - ic1);
            self.ic2[ch][n] = flush(2.0 * v2 - ic2);
            sum += c.out * v1;
        }
        sum
    }

    /// One stereo frame in, one out. No allocation, no lock.
    #[inline]
    pub fn process_frame(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        if self.block_pos == 0 {
            self.control_update();
        }
        self.block_pos += 1;
        if self.block_pos == CONTROL_BLOCK {
            self.block_pos = 0;
        }
        let (l, r) = (sanitize(in_l), sanitize(in_r));
        let drive = self.drive_now;
        let mut wet_l = self.bank(0, saturate(l, drive));
        let mut wet_r = self.bank(1, saturate(r, drive));
        if !(wet_l.is_finite() && wet_r.is_finite()) {
            // Cannot happen with finite input and these coefficients, but a bad state must not live on.
            self.ic1 = [[0.0; FORMANTS]; 2];
            self.ic2 = [[0.0; FORMANTS]; 2];
            wet_l = 0.0;
            wet_r = 0.0;
        }
        wet_l = soft_clip(wet_l);
        wet_r = soft_clip(wet_r);
        for i in 0..FORMANTS {
            let step = self.coef_step[i];
            self.coef[i].add(step);
        }
        self.drive_now += self.drive_step;
        let mix = self.mix_now;
        self.mix_now += self.mix_step;
        (
            flush32((l + (wet_l - l) * mix) as f32),
            flush32((r + (wet_r - r) * mix) as f32),
        )
    }

    /// Processes `left` and `right` in place (the shorter length of the two).
    pub fn process_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (out_l, out_r) = self.process_frame(*l, *r);
            *l = out_l;
            *r = out_r;
        }
    }

    // ---- visualisation ------------------------------------------------------------------------------------------

    /// The frequency of curve point `index` in Hertz: 20 Hz … 20 kHz, log-spaced over [`CURVE_POINTS`] points.
    pub fn curve_frequency(index: usize) -> f32 {
        let t = index.min(CURVE_POINTS - 1) as f32 / (CURVE_POINTS - 1) as f32;
        20.0 * 1000f32.powf(t)
    }

    /// The filter's magnitude `|H|` at `hz` for the current (smoothed) params, linear: what a sine of that frequency is
    /// multiplied by in the wet path (before the drive and the soft clip).
    pub fn response_magnitude(&self, hz: f32) -> f32 {
        let fs = f64::from(self.sample_rate);
        let voicing = self.current_voicing();
        let (re, im) = voicing.sum_response(f64::from(hz), fs);
        (voicing.norm(fs, &self.norm_tan) * (re * re + im * im).sqrt()) as f32
    }

    /// The analytic magnitude response over 64 log-spaced frequencies (20 Hz … 20 kHz), 0.0..=1.0 for a graph: `|H|` in
    /// dB, −48 dB at 0 and +12 dB at 1 (so 0 dB is at 0.8). Computed from the formulas of the module docs, not by
    /// filtering, so it is exact and cheap enough to call every frame of the UI.
    pub fn formant_curve(&self, out: &mut [f32; CURVE_POINTS]) {
        let fs = f64::from(self.sample_rate);
        let voicing = self.current_voicing();
        let norm = voicing.norm(fs, &self.norm_tan);
        for (i, y) in out.iter_mut().enumerate() {
            let hz = f64::from(Self::curve_frequency(i));
            let (re, im) = voicing.sum_response(hz, fs);
            let magnitude = norm * (re * re + im * im).sqrt();
            let db = 20.0 * (magnitude + 1e-12).log10();
            *y = ((db - CURVE_FLOOR_DB) / CURVE_SPAN_DB).clamp(0.0, 1.0) as f32;
        }
    }
}

#[inline]
fn flush32(x: f32) -> f32 {
    if x.abs() < 1e-30 { 0.0 } else { x }
}

#[cfg(test)]
impl DewFormant {
    fn states_are_normal(&self) -> bool {
        let normal = |x: &f64| *x == 0.0 || x.abs() >= 1e-20;
        self.ic1.iter().flatten().all(normal) && self.ic2.iter().flatten().all(normal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    const FS: f32 = 48_000.0;

    /// The steady-state gain of a sine of `hz`: its RMS over the last quarter second, as a peak, over the input's.
    fn sine_amplitude(f: &mut DewFormant, hz: f32, amp: f32) -> f32 {
        let n = (1.0 * FS) as usize;
        let from = n - (0.25 * FS) as usize;
        let mut sum = 0.0f64;
        for i in 0..n {
            let x = amp * (TAU * hz * i as f32 / FS).sin();
            let (l, _) = f.process_frame(x, x);
            if i >= from {
                sum += f64::from(l) * f64::from(l);
            }
        }
        ((sum / (n - from) as f64).sqrt() * std::f64::consts::SQRT_2) as f32 / amp
    }

    fn argmax(curve: &[f32; CURVE_POINTS]) -> usize {
        curve
            .iter()
            .enumerate()
            .fold((0, -1.0f32), |b, (i, &v)| if v > b.1 { (i, v) } else { b })
            .0
    }

    fn peak_hz(f: &DewFormant) -> f32 {
        let mut curve = [0.0f32; CURVE_POINTS];
        f.formant_curve(&mut curve);
        DewFormant::curve_frequency(argmax(&curve))
    }

    fn voiced(vowel: f32, shift: f32, resonance: f32) -> DewFormant {
        let mut f = DewFormant::new(FS);
        f.set_vowel(vowel);
        f.set_shift(shift);
        f.set_resonance(resonance);
        f.reset();
        f
    }

    #[test]
    fn the_vowel_param_walks_the_table_and_morphs_between() {
        for (i, vowel) in [0.0, 0.25, 0.5, 0.75, 1.0].into_iter().enumerate() {
            let f = voiced(vowel, 0.5, 0.5);
            let got = f.formant_frequencies();
            for n in 0..FORMANTS {
                assert!((f64::from(got[n]) - VOWELS[i][n].0).abs() < 0.5, "vowel {i} F{n}: {} vs {}", got[n], VOWELS[i][n].0);
            }
        }
        // Halfway between A and E each formant is at the geometric mean.
        let got = voiced(0.125, 0.5, 0.5).formant_frequencies();
        assert!((f64::from(got[0]) - (650.0f64 * 400.0).sqrt()).abs() < 0.5);
        assert!((f64::from(got[1]) - (1080.0f64 * 1700.0).sqrt()).abs() < 0.5);
    }

    #[test]
    fn shift_and_resonance_have_their_ranges() {
        let base = voiced(0.0, 0.5, 0.0).formant_frequencies();
        let up = voiced(0.0, 1.0, 0.0).formant_frequencies();
        let down = voiced(0.0, 0.0, 0.0).formant_frequencies();
        for n in 0..FORMANTS {
            // The top formants of the doubled vowel are above 0.45·fs only at low rates.
            assert!((up[n] / base[n] - 2.0).abs() < 1e-3);
            assert!((down[n] / base[n] - 0.5).abs() < 1e-3);
        }
        assert!((voiced(0.0, 0.5, 0.0).q() - 2.0).abs() < 1e-4);
        assert!((voiced(0.0, 0.5, 1.0).q() - 18.0).abs() < 1e-3);
        assert!((voiced(0.0, 0.5, 0.5).q() - 6.0).abs() < 1e-3);
    }

    #[test]
    fn the_response_curve_peaks_at_the_first_formant_of_the_vowel() {
        // (vowel, the range the peak of the plotted curve lies in)
        for (vowel, lo, hi) in [(0.0, 500.0, 900.0), (0.25, 320.0, 480.0), (0.5, 230.0, 360.0), (0.75, 320.0, 480.0), (1.0, 280.0, 450.0)] {
            let hz = peak_hz(&voiced(vowel, 0.5, 0.5));
            assert!((lo..=hi).contains(&hz), "vowel {vowel}: {hz}");
        }
        // Double the frequencies, double the peak.
        let hz = peak_hz(&voiced(0.0, 1.0, 0.5));
        assert!((1_000.0..=1_800.0).contains(&hz), "{hz}");
        let hz = peak_hz(&voiced(0.0, 0.0, 0.5));
        assert!((250.0..=450.0).contains(&hz), "{hz}");
    }

    #[test]
    fn a_higher_resonance_makes_narrower_peaks() {
        let width = |resonance: f32| {
            let f = voiced(0.5, 0.5, resonance);
            // The vowel I is one dominant peak at 290 Hz: how much is left an octave above it.
            f.response_magnitude(580.0) / f.response_magnitude(290.0)
        };
        assert!(width(1.0) < 0.5 * width(0.0), "{} {}", width(1.0), width(0.0));
        // The curve is in 0..=1 and has real structure.
        let mut curve = [0.0f32; CURVE_POINTS];
        voiced(0.0, 0.5, 0.5).formant_curve(&mut curve);
        assert!(curve.iter().all(|v| (0.0..=1.0).contains(v)));
        let (lo, hi) = curve.iter().fold((1.0f32, 0.0f32), |(l, h), &v| (l.min(v), h.max(v)));
        assert!(hi - lo > 0.4, "{lo} {hi}");
    }

    #[test]
    fn the_level_is_normalised_over_the_log_axis() {
        for (vowel, resonance) in [(0.0, 0.5), (0.5, 0.0), (0.75, 1.0), (1.0, 0.3), (0.3, 0.9)] {
            let f = voiced(vowel, 0.5, resonance);
            let n = 400;
            let mean: f64 = (0..n)
                .map(|i| {
                    let hz = 100.0 * (80f64).powf(i as f64 / (n - 1) as f64);
                    f64::from(f.response_magnitude(hz as f32)).powi(2)
                })
                .sum::<f64>()
                / n as f64;
            assert!((mean - 1.0).abs() < 0.15, "vowel {vowel} resonance {resonance}: {mean}");
        }
    }

    #[test]
    fn the_filter_does_what_the_curve_says() {
        // The steady-state gain of a sine against the analytic |H| (small amplitude: the soft clip stays out of it).
        for (vowel, hz) in [(0.0, 650.0), (0.0, 400.0), (0.0, 1_500.0), (0.5, 290.0), (0.75, 2_000.0), (1.0, 4_000.0)] {
            let mut f = voiced(vowel, 0.5, 0.5);
            let want = f.response_magnitude(hz);
            let got = sine_amplitude(&mut f, hz, 0.02);
            assert!((got / want - 1.0).abs() < 0.04, "vowel {vowel} at {hz} Hz: measured {got}, analytic {want}");
        }
        // And it is a vowel: a formant passes, a far frequency does not.
        let mut f = voiced(0.0, 0.5, 0.5);
        assert!(sine_amplitude(&mut f, 650.0, 0.02) > 10.0 * sine_amplitude(&mut voiced(0.0, 0.5, 0.5), 8_000.0, 0.02));
    }

    #[test]
    fn zero_mix_is_the_dry_signal_and_zero_drive_is_linear() {
        let mut f = DewFormant::new(FS);
        f.set_mix(0.0);
        f.set_drive(1.0);
        f.reset();
        for i in 0..10_000 {
            let x = 0.5 * (TAU * 330.0 * i as f32 / FS).sin();
            let (l, r) = f.process_frame(x, -x);
            assert!((l - x).abs() < 1e-6 && (r + x).abs() < 1e-6);
        }
        // The shaper: the identity at 0, exactly 1 at full scale, odd, bounded, monotone.
        for x in [-1.0f64, -0.3, 0.0, 0.2, 0.9] {
            assert_eq!(saturate(x, 0.0), x);
        }
        for a in [0.5, 2.0, 5.0, 10.0] {
            assert!((saturate(1.0, a) - 1.0).abs() < 1e-12);
            assert_eq!(saturate(-0.4, a), -saturate(0.4, a));
            let mut last = -f64::MAX;
            for k in -20..=20 {
                let y = saturate(k as f64 / 10.0, a);
                assert!(y >= last, "not monotone at {k} for a = {a}");
                assert!(y.abs() <= 1.0 / a.tanh() + 1e-9);
                last = y;
            }
        }
        // More drive, more harmonics: what is left of the output once its fundamental is taken out.
        let distortion = |drive: f32| {
            let mut f = voiced(0.0, 0.5, 0.0);
            f.set_drive(drive);
            f.reset();
            let (mut s_sin, mut s_cos, mut total) = (0.0f64, 0.0f64, 0.0f64);
            let n = (0.5 * FS) as usize - 12_000;
            for i in 0..(0.5 * FS) as usize {
                let phase = TAU * 650.0 * i as f32 / FS;
                let (y, _) = f.process_frame(0.05 * phase.sin(), 0.05 * phase.sin());
                if i >= 12_000 {
                    s_sin += f64::from(y) * f64::from(phase.sin());
                    s_cos += f64::from(y) * f64::from(phase.cos());
                    total += f64::from(y) * f64::from(y);
                }
            }
            let fundamental_power = 0.5 * ((2.0 * s_sin / n as f64).powi(2) + (2.0 * s_cos / n as f64).powi(2));
            (total / n as f64 - fundamental_power).max(0.0).sqrt()
        };
        assert!(distortion(0.0) < 1e-3, "{}", distortion(0.0));
        assert!(distortion(1.0) > 10.0 * distortion(0.0) + 1e-3, "{} {}", distortion(1.0), distortion(0.0));
    }

    #[test]
    fn a_vowel_change_glides_without_clicks() {
        let mut f = voiced(0.0, 0.5, 0.5);
        let (mut last, mut biggest, mut level) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..(1.5 * FS) as usize {
            if i == FS as usize {
                f.set_vowel(1.0);
                f.set_shift(0.9);
                f.set_resonance(1.0);
            }
            let x = 0.1 * (TAU * 440.0 * i as f32 / FS).sin();
            let (y, _) = f.process_frame(x, x);
            if i > 4_800 {
                biggest = biggest.max((y - last).abs());
                level = level.max(y.abs());
            }
            last = y;
        }
        // The output slope is bounded by its own amplitude times ω; a click would be a jump of the amplitude.
        let slope_bound = level * TAU * 440.0 / FS * 3.0;
        assert!(biggest < slope_bound.max(0.05), "{biggest} vs {slope_bound} (level {level})");
    }

    #[test]
    fn it_survives_nonsense_and_extreme_settings() {
        let mut f = DewFormant::new(FS);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let (l, r) = f.process_frame(bad, bad);
            assert!(l.is_finite() && r.is_finite());
        }
        f.set_vowel(f32::NAN);
        f.set_shift(9.0);
        f.set_resonance(1.0);
        f.set_drive(1.0);
        f.set_mix(2.0);
        let mut seed = 0xACE1u32;
        for i in 0..(3.0 * FS) as usize {
            if i % 2_000 == 0 {
                f.set_vowel((i / 2_000 % 5) as f32 / 4.0);
                f.set_shift((i / 2_000 % 3) as f32 / 2.0);
            }
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let x = (seed as f32 / u32::MAX as f32 - 0.5) * 2.0;
            let (l, r) = f.process_frame(x, -x);
            assert!(l.is_finite() && r.is_finite() && l.abs() < 4.0 && r.abs() < 4.0);
        }
    }

    #[test]
    fn the_tail_ends_in_exact_zeros_without_subnormals() {
        let mut f = voiced(0.5, 0.5, 1.0);
        for i in 0..4_800 {
            let x = (TAU * 290.0 * i as f32 / FS).sin();
            f.process_frame(x, x);
        }
        let mut last = (1.0, 1.0);
        for _ in 0..4 {
            for _ in 0..FS as usize {
                last = f.process_frame(0.0, 0.0);
            }
            assert!(f.states_are_normal());
        }
        assert_eq!(last, (0.0, 0.0));
    }

    #[test]
    fn it_works_at_any_sample_rate_and_can_change_it() {
        for rate in [8_000.0, 22_050.0, 44_100.0, 96_000.0, 192_000.0] {
            let mut f = DewFormant::new(rate);
            f.set_shift(1.0);
            f.set_vowel(0.25);
            f.reset();
            for i in 0..(0.3 * rate) as usize {
                let x = 0.3 * (TAU * 300.0 * i as f32 / rate).sin();
                let (l, r) = f.process_frame(x, x);
                assert!(l.is_finite() && r.is_finite(), "{rate}");
            }
            let mut curve = [0.0f32; CURVE_POINTS];
            f.formant_curve(&mut curve);
            assert!(curve.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)), "{rate}");
        }
        let mut f = DewFormant::new(48_000.0);
        f.process_frame(1.0, 1.0);
        f.set_sample_rate(96_000.0);
        assert_eq!(f.sample_rate(), 96_000.0);
        assert!(f.states_are_normal());
        assert_eq!(f.process_frame(0.0, 0.0), (0.0, 0.0));
        f.set_sample_rate(f32::NAN);
        assert_eq!(f.sample_rate(), 48_000.0);
        // A formant that the sample rate cannot hold is silent, not unstable.
        let f = DewFormant::new(8_000.0);
        assert!(f.formant_frequencies().iter().all(|&hz| hz <= 0.45 * 8_000.0 + 1.0));
    }

    #[test]
    fn a_block_is_the_same_as_its_frames() {
        let make = || {
            let mut f = DewFormant::new(FS);
            f.set_vowel(0.6);
            f.set_shift(0.7);
            f.set_resonance(0.8);
            f.set_drive(0.4);
            f.set_mix(0.9);
            f
        };
        let input: Vec<(f32, f32)> = (0..9_000)
            .map(|i| (0.4 * (i as f32 * 0.045).sin(), 0.3 * (i as f32 * 0.17).sin()))
            .collect();
        let mut by_frame = make();
        let want: Vec<(f32, f32)> = input.iter().map(|&(l, r)| by_frame.process_frame(l, r)).collect();
        let mut by_block = make();
        let (mut l, mut r): (Vec<f32>, Vec<f32>) = input.iter().cloned().unzip();
        for (lc, rc) in l.chunks_mut(37).zip(r.chunks_mut(37)) {
            by_block.process_block(lc, rc);
        }
        for (i, w) in want.iter().enumerate() {
            assert_eq!((l[i], r[i]), *w, "frame {i}");
        }
    }
}
