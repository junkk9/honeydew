#![forbid(unsafe_code)]
//! DewSperser: a cascade of up to 64 second-order allpass filters, a disperser for laser kicks and basses (in the
//! manner of Kilohearts' Disperser), in pure `std` Rust.
//!
//! An allpass leaves the level of every frequency alone and delays them differently: the *group delay* τ(ω) of a
//! second-order section is a peak around its frequency, and the more sections in series the larger the peak. A kick
//! that goes through them arrives with its high frequencies earlier than its low ones, a falling "pew".
//!
//! # The section (the maths)
//!
//! The analogue prototype is `H(s) = (s² − k·s + 1) / (s² + k·s + 1)` with `k = 1/Q`, `s` normalised to the section's
//! frequency. Its group delay at the centre is 4Q/ω₀: the *pinch* (Q 0.4 … 12) sets how sharp and how long the delay
//! peak is. It is realised as a zero-delay-feedback (topology-preserving) state-variable filter (Cytomic/Simper):
//!
//! ```text
//! g  = tan(π·f/fs)         k = 1/Q          a1 = 1/(1 + g(g + k))    a2 = g·a1    a3 = g·a2
//! v3 = x − ic2
//! v1 = a1·ic1 + a2·v3                       (band pass, peak gain 1/k)
//! v2 = ic2 + a2·ic1 + a3·v3
//! ic1 = 2·v1 − ic1         ic2 = 2·v2 − ic2
//! y  = x − 2k·v1                            (allpass: 1 − 2k·s/(s² + ks + 1))
//! ```
//!
//! This has the transfer function of the RBJ-cookbook allpass exactly (the bilinear transform pre-warped at `f`), but
//! its states are integrator states rather than past samples: at 20 Hz in a 48 kHz system, where a direct-form biquad
//! has its poles a few parts in 10⁵ from the unit circle and loses its precision in `f32`, it stays accurate, and it
//! stays well-behaved when `f` and `Q` move every few samples, which a 64-deep cascade under automation must. All
//! the maths runs in `f64`.
//!
//! In z, with `den = 1 + k·g + g²`, the section is `H(z) = (c + b·z⁻¹ + z⁻²) / (1 + b·z⁻¹ + c·z⁻²)` with
//! `b = 2(g² − 1)/den` and `c = (1 − k·g + g²)/den`.
//!
//! ## Group delay (the curve)
//!
//! For a polynomial `P(z⁻¹) = Σ pₖ z⁻ᵏ` the group delay is `τ_P(ω) = Re{ Σ k·pₖ e^{−jkω} / Σ pₖ e^{−jkω} }`, and for
//! the allpass `H = N/D` it is `τ_N − τ_D` with `N = [c, b, 1]` and `D = [1, b, c]`: closed form, in samples, no FFT
//! and no sweep of the real filter. Sections in series add their delays, so `n` of them delay `n·τ`.
//!
//! ## A fractional number of sections
//!
//! `amount` 0 … 1 is 0 … 64 sections. With `n = amount·64 = k + f` (k whole, f the fraction) the wet signal is
//! `(1 − f)·y_k + f·y_{k+1}`, `y_j` being the output after `j` sections: as `amount` moves, one section fades in while
//! the previous output fades out, so there is no step and no click. The section that is about to fade in is kept
//! running (and fed) so its state is warm, sections beyond it are held at zero. While `f` is neither 0 nor 1 the mix of
//! the two outputs has a shallow notch where the new section turns the phase by half a turn (around its frequency);
//! it is the price of the crossfade, and it is there only while `amount` moves.
//!
//! ## Spread
//!
//! The left channel's sections are tuned `spread·½` octave below the frequency and the right channel's as much above
//! (a factor 2^∓(spread/2)), so a mono source gets two different phase curves and widens.
//!
//! # Real-time safety
//!
//! After [`DewSperser::new`] nothing allocates or locks: the states are fixed arrays, [`DewSperser::process_frame`]
//! and [`DewSperser::process_block`] only do arithmetic, and there is no clock or system call, so it builds for
//! Android and the web alike. Every state goes through [`flush`] (below 1e-30 is 0). Parameters are smoothed by
//! one-pole filters, once per [`CONTROL_BLOCK`] frames, and the coefficients and the section count are interpolated
//! in a straight line across each block, per sample.
//!
//! A word of warning about the ranges: the delay at the centre is `n·4Q/ω₀`, at 20 Hz, Q 12 and 64 sections about 24
//! seconds. The curve's scale ([`CURVE_REF_MS`]) clips that, the filter does not.

use std::f64::consts::PI;

/// Allpass sections in the cascade.
pub const SECTIONS: usize = 64;
/// Points of the group-delay curve: log-spaced from 20 Hz to 20 kHz.
pub const CURVE_POINTS: usize = 64;
/// Frames between control updates (parameter smoothing and coefficients).
pub const CONTROL_BLOCK: usize = 32;
/// The frequency range of the `frequency` param, Hz.
pub const FREQ_MIN: f32 = 20.0;
pub const FREQ_MAX: f32 = 20_000.0;
/// The range of the `pinch` param, as a Q.
pub const Q_MIN: f32 = 0.4;
pub const Q_MAX: f32 = 12.0;
/// How far `spread` 1 moves each channel's frequency, in octaves (left down, right up).
pub const SPREAD_OCTAVES: f32 = 0.5;
/// The group delay that the curve maps to 1.0, milliseconds (the scale is logarithmic: `ln(1 + τ) / ln(1 + ref)`).
pub const CURVE_REF_MS: f64 = 1000.0;

/// The channel frequency stays in this range, whatever the spread does: below it nothing moves, above 0.45·fs the
/// pre-warp of the bilinear transform blows up.
const MIN_SECTION_HZ: f64 = 10.0;

/// Below 1e-30 a state is silence, stored as 0, so a tail ends instead of circling as subnormal floats.
#[inline]
fn flush(x: f64) -> f64 {
    if x.abs() < 1e-30 { 0.0 } else { x }
}

#[inline]
fn flush32(x: f32) -> f32 {
    if x.abs() < 1e-30 { 0.0 } else { x }
}

#[inline]
fn sanitize(x: f32) -> f64 {
    if x.is_finite() { f64::from(x) } else { 0.0 }
}

// ---------------------------------------------------------------------------------------------------------------------
// The section
// ---------------------------------------------------------------------------------------------------------------------

/// The coefficients of one section (all sections of a channel share them).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Coef {
    a1: f64,
    a2: f64,
    a3: f64,
    /// 2k: the allpass is `x − m·v1`.
    m: f64,
}

impl Coef {
    fn new(freq: f64, q: f64, fs: f64) -> Self {
        let g = (PI * freq / fs).tan();
        let k = 1.0 / q;
        let a1 = 1.0 / (1.0 + g * (g + k));
        Self {
            a1,
            a2: g * a1,
            a3: g * g * a1,
            m: 2.0 * k,
        }
    }

    /// `(other − self) / n`, field by field.
    fn step_to(self, other: Self, n: f64) -> Self {
        Self {
            a1: (other.a1 - self.a1) / n,
            a2: (other.a2 - self.a2) / n,
            a3: (other.a3 - self.a3) / n,
            m: (other.m - self.m) / n,
        }
    }

    fn add(&mut self, step: Self) {
        self.a1 += step.a1;
        self.a2 += step.a2;
        self.a3 += step.a3;
        self.m += step.m;
    }
}

/// The z-domain denominator `1 + b·z⁻¹ + c·z⁻²` of the section at `freq` and `q` (see the module docs): `(b, c)`. The
/// numerator is its reverse, `c + b·z⁻¹ + z⁻²`.
fn section_poly(freq: f64, q: f64, fs: f64) -> (f64, f64) {
    let g = (PI * freq / fs).tan();
    let k = 1.0 / q;
    let den = 1.0 + k * g + g * g;
    (2.0 * (g * g - 1.0) / den, (1.0 - k * g + g * g) / den)
}

/// The group delay in samples of `Σ p_k z⁻ᵏ` (k = 0, 1, 2) at `w` rad/sample: Re{ Σ k·p_k e^{−jkw} / Σ p_k e^{−jkw} }.
fn poly_group_delay(p: [f64; 3], w: f64) -> f64 {
    let (c1, s1) = (w.cos(), w.sin());
    let (c2, s2) = ((2.0 * w).cos(), (2.0 * w).sin());
    let (re, im) = (p[0] + p[1] * c1 + p[2] * c2, -(p[1] * s1 + p[2] * s2));
    let (dre, dim) = (p[1] * c1 + 2.0 * p[2] * c2, -(p[1] * s1 + 2.0 * p[2] * s2));
    (dre * re + dim * im) / (re * re + im * im).max(1e-300)
}

/// One section's group delay at `w` rad/sample, in samples: `τ_N − τ_D` of the allpass `N/D`. Never negative.
fn section_group_delay(freq: f64, q: f64, fs: f64, w: f64) -> f64 {
    let (b, c) = section_poly(freq, q, fs);
    (poly_group_delay([c, b, 1.0], w) - poly_group_delay([1.0, b, c], w)).max(0.0)
}

// ---------------------------------------------------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------------------------------------------------

/// A param with its target and its smoothed value.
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

    /// One block's step towards the target.
    fn step(&mut self, coef: f32) {
        let d = self.target - self.value;
        if d.abs() < 1e-6 {
            self.value = self.target;
        } else {
            self.value += d * coef;
        }
    }
}

/// The one-pole coefficients of the smoothers, per block.
#[derive(Clone, Copy, Debug)]
struct Smoothing {
    frequency: f32,
    pinch: f32,
    spread: f32,
    amount: f32,
    mix: f32,
}

impl Smoothing {
    fn new(fs: f32) -> Self {
        let per_block = |tau: f32| 1.0 - (-(CONTROL_BLOCK as f32) / (fs * tau)).exp();
        Self {
            frequency: per_block(0.015),
            pinch: per_block(0.020),
            spread: per_block(0.020),
            amount: per_block(0.030),
            mix: per_block(0.010),
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The effect
// ---------------------------------------------------------------------------------------------------------------------

pub struct DewSperser {
    sample_rate: f32,
    smoothing: Smoothing,

    frequency: Smoothed,
    amount: Smoothed,
    pinch: Smoothed,
    spread: Smoothed,
    mix: Smoothed,

    /// Each channel's coefficients now and their step per frame.
    coef: [Coef; 2],
    coef_step: [Coef; 2],
    /// The section count `n = amount·64`, and the mix, now and per frame.
    sections: f64,
    sections_step: f64,
    mix_now: f64,
    mix_step: f64,

    /// The sections' states, `[channel][section]`.
    ic1: [[f64; SECTIONS]; 2],
    ic2: [[f64; SECTIONS]; 2],
    /// Sections that ran on the previous frame: the ones past the next frame's are cleared.
    running: usize,
    block_pos: usize,
}

impl DewSperser {
    /// A new disperser: 600 Hz, a quarter of the sections (16), medium pinch, no spread, fully wet.
    pub fn new(sample_rate: f32) -> Self {
        let sample_rate = Self::valid_rate(sample_rate);
        let mut sperser = Self {
            sample_rate,
            smoothing: Smoothing::new(sample_rate),
            frequency: Smoothed::new(0.49),
            amount: Smoothed::new(0.25),
            pinch: Smoothed::new(0.5),
            spread: Smoothed::new(0.0),
            mix: Smoothed::new(1.0),
            coef: [Coef::default(); 2],
            coef_step: [Coef::default(); 2],
            sections: 0.0,
            sections_step: 0.0,
            mix_now: 1.0,
            mix_step: 0.0,
            ic1: [[0.0; SECTIONS]; 2],
            ic2: [[0.0; SECTIONS]; 2],
            running: 0,
            block_pos: 0,
        };
        sperser.reset();
        sperser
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
        self.smoothing = Smoothing::new(self.sample_rate);
        self.reset();
    }

    /// Clears the states and jumps every smoothed value (and the coefficients) to its target; the params stay.
    pub fn reset(&mut self) {
        for p in [
            &mut self.frequency,
            &mut self.amount,
            &mut self.pinch,
            &mut self.spread,
            &mut self.mix,
        ] {
            p.snap();
        }
        let targets = self.target_coefs();
        self.coef = targets;
        self.coef_step = [Coef::default(); 2];
        self.sections = f64::from(self.amount.value) * SECTIONS as f64;
        self.sections_step = 0.0;
        self.mix_now = f64::from(self.mix.value);
        self.mix_step = 0.0;
        self.ic1 = [[0.0; SECTIONS]; 2];
        self.ic2 = [[0.0; SECTIONS]; 2];
        self.running = 0;
        self.block_pos = 0;
    }

    // ---- parameters --------------------------------------------------------------------------------------------

    /// Frequency, 0..=1 → 20 Hz … 20 kHz, logarithmic: where the phase turns.
    pub fn set_frequency(&mut self, v: f32) {
        self.frequency.set(v);
    }

    /// Amount, 0..=1 → 0 … 64 sections (fractions crossfade).
    pub fn set_amount(&mut self, v: f32) {
        self.amount.set(v);
    }

    /// Pinch, 0..=1 → Q 0.4 … 12 (exponential): how sharp and long the delay peak is.
    pub fn set_pinch(&mut self, v: f32) {
        self.pinch.set(v);
    }

    /// Spread, 0..=1: the left frequency down and the right up by up to half an octave each.
    pub fn set_spread(&mut self, v: f32) {
        self.spread.set(v);
    }

    /// Dry/wet, 0..=1.
    pub fn set_mix(&mut self, v: f32) {
        self.mix.set(v);
    }

    /// The frequency param's target in Hertz.
    pub fn frequency_hz(&self) -> f32 {
        Self::hz_of(self.frequency.target)
    }

    /// The pinch param's target as a Q.
    pub fn q(&self) -> f32 {
        Self::q_of(self.pinch.target)
    }

    /// The amount param's target as a number of sections (0 … 64).
    pub fn section_count(&self) -> f32 {
        self.amount.target * SECTIONS as f32
    }

    fn hz_of(v: f32) -> f32 {
        FREQ_MIN * (FREQ_MAX / FREQ_MIN).powf(v)
    }

    fn q_of(v: f32) -> f32 {
        Q_MIN * (Q_MAX / Q_MIN).powf(v)
    }

    /// Channel `ch`'s (0 left, 1 right) section frequency and the Q, from the smoothed params.
    fn channel_section(&self, ch: usize) -> (f64, f64) {
        let centre = f64::from(Self::hz_of(self.frequency.value));
        let shift = (f64::from(self.spread.value) * f64::from(SPREAD_OCTAVES)).exp2();
        let freq = if ch == 0 { centre / shift } else { centre * shift };
        let limit = 0.45 * f64::from(self.sample_rate);
        (
            freq.clamp(MIN_SECTION_HZ, limit),
            f64::from(Self::q_of(self.pinch.value)),
        )
    }

    fn target_coefs(&self) -> [Coef; 2] {
        let fs = f64::from(self.sample_rate);
        let (fl, q) = self.channel_section(0);
        let (fr, _) = self.channel_section(1);
        [Coef::new(fl, q, fs), Coef::new(fr, q, fs)]
    }

    // ---- control rate -------------------------------------------------------------------------------------------

    /// Once per block: the smoothers step, and everything that follows them is set to arrive over the next block.
    fn control_update(&mut self) {
        let s = self.smoothing;
        self.frequency.step(s.frequency);
        self.pinch.step(s.pinch);
        self.spread.step(s.spread);
        self.amount.step(s.amount);
        self.mix.step(s.mix);
        let n = CONTROL_BLOCK as f64;
        let targets = self.target_coefs();
        for ch in 0..2 {
            self.coef_step[ch] = self.coef[ch].step_to(targets[ch], n);
        }
        self.sections_step = (f64::from(self.amount.value) * SECTIONS as f64 - self.sections) / n;
        self.mix_step = (f64::from(self.mix.value) - self.mix_now) / n;
    }

    // ---- audio rate ---------------------------------------------------------------------------------------------

    /// Runs `x` through channel `ch`'s first `run` sections and returns `(1 − frac)·y_k + frac·y_{k+1}`.
    #[inline]
    fn cascade(&mut self, ch: usize, x: f64, run: usize, k: usize, frac: f64) -> f64 {
        let c = self.coef[ch];
        let (ic1, ic2) = (&mut self.ic1[ch][..run], &mut self.ic2[ch][..run]);
        let mut v = x;
        // The output after k sections: the input when there are none.
        let mut y_k = x;
        for s in 0..run {
            let v3 = v - ic2[s];
            let v1 = c.a1 * ic1[s] + c.a2 * v3;
            let v2 = ic2[s] + c.a2 * ic1[s] + c.a3 * v3;
            ic1[s] = flush(2.0 * v1 - ic1[s]);
            ic2[s] = flush(2.0 * v2 - ic2[s]);
            v -= c.m * v1;
            if s + 1 == k {
                y_k = v;
            }
        }
        y_k + (v - y_k) * frac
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

        let n = self.sections.clamp(0.0, SECTIONS as f64);
        let k = n as usize;
        let frac = n - k as f64;
        // Sections 0..=k run: the (k+1)th is the one fading in, kept warm.
        let run = (k + 1).min(SECTIONS);
        if run < self.running {
            for ch in 0..2 {
                self.ic1[ch][run..self.running].fill(0.0);
                self.ic2[ch][run..self.running].fill(0.0);
            }
        }
        self.running = run;

        let mut wet_l = self.cascade(0, l, run, k, frac);
        let mut wet_r = self.cascade(1, r, run, k, frac);
        if !(wet_l.is_finite() && wet_r.is_finite()) {
            // Cannot happen with finite input and these coefficients, but a bad state must not live on.
            self.ic1 = [[0.0; SECTIONS]; 2];
            self.ic2 = [[0.0; SECTIONS]; 2];
            wet_l = l;
            wet_r = r;
        }

        for ch in 0..2 {
            let step = self.coef_step[ch];
            self.coef[ch].add(step);
        }
        self.sections += self.sections_step;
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
        FREQ_MIN * (FREQ_MAX / FREQ_MIN).powf(t)
    }

    /// Channel `ch`'s (0 left, 1 right) total group delay at `hz`, in milliseconds, for the current (smoothed) params:
    /// the sections' count times one section's delay, so between whole counts it is the straight line between them.
    /// Analytic, no filtering: safe and cheap to call from the UI thread on a copy of the effect.
    pub fn group_delay_ms(&self, ch: usize, hz: f32) -> f32 {
        let fs = f64::from(self.sample_rate);
        let (freq, q) = self.channel_section(ch.min(1));
        let w = (2.0 * PI * f64::from(hz) / fs).clamp(1e-6, PI);
        let count = f64::from(self.amount.value) * SECTIONS as f64;
        (count * section_group_delay(freq, q, fs, w) / fs * 1000.0) as f32
    }

    /// The group-delay curve of channel `ch`, normalised 0.0..=1.0 for a graph: point `i` is the delay at
    /// [`Self::curve_frequency`]`(i)`, on the scale `ln(1 + ms) / ln(1 + `[`CURVE_REF_MS`]`)`, so a few milliseconds
    /// already show and a second is the top.
    pub fn group_delay_curve_ch(&self, ch: usize, out: &mut [f32; CURVE_POINTS]) {
        let scale = 1.0 / (1.0 + CURVE_REF_MS).ln();
        for (i, y) in out.iter_mut().enumerate() {
            let ms = f64::from(self.group_delay_ms(ch, Self::curve_frequency(i)));
            *y = ((1.0 + ms).ln() * scale).clamp(0.0, 1.0) as f32;
        }
    }

    /// The group-delay curve for the UI: the mean of the two channels' delays (in milliseconds, then normalised), which
    /// is what a mono sum sees; with no spread, both channels' curve.
    pub fn group_delay_curve(&self, out: &mut [f32; CURVE_POINTS]) {
        let scale = 1.0 / (1.0 + CURVE_REF_MS).ln();
        for (i, y) in out.iter_mut().enumerate() {
            let hz = Self::curve_frequency(i);
            let ms = 0.5 * f64::from(self.group_delay_ms(0, hz) + self.group_delay_ms(1, hz));
            *y = ((1.0 + ms).ln() * scale).clamp(0.0, 1.0) as f32;
        }
    }
}

#[cfg(test)]
impl DewSperser {
    /// Whether every state is zero or a normal float.
    fn states_are_normal(&self) -> bool {
        let normal = |x: &f64| *x == 0.0 || x.abs() >= 1e-30;
        self.ic1.iter().flatten().all(normal) && self.ic2.iter().flatten().all(normal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f32 = 48_000.0;

    fn noise(seed: &mut u32) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        (*seed as f32 / u32::MAX as f32 - 0.5) * 2.0
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt()
    }

    type Complex = (f64, f64);

    fn div(a: Complex, b: Complex) -> Complex {
        let m = b.0 * b.0 + b.1 * b.1;
        ((a.0 * b.0 + a.1 * b.1) / m, (a.1 * b.0 - a.0 * b.1) / m)
    }

    /// The allpass's response at `w` from its polynomials.
    fn response(b: f64, c: f64, w: f64) -> Complex {
        let e = |k: f64| ((k * w).cos(), -(k * w).sin());
        let (e1, e2) = (e(1.0), e(2.0));
        let num = (c + b * e1.0 + e2.0, b * e1.1 + e2.1);
        let den = (1.0 + b * e1.0 + c * e2.0, b * e1.1 + c * e2.1);
        div(num, den)
    }

    #[test]
    fn the_params_map_to_their_ranges() {
        let mut d = DewSperser::new(FS);
        d.set_frequency(0.0);
        d.set_pinch(0.0);
        d.set_amount(0.0);
        assert!((d.frequency_hz() - 20.0).abs() < 1e-3);
        assert!((d.q() - 0.4).abs() < 1e-6);
        assert_eq!(d.section_count(), 0.0);
        d.set_frequency(1.0);
        d.set_pinch(1.0);
        d.set_amount(1.0);
        assert!((d.frequency_hz() - 20_000.0).abs() < 1.0);
        assert!((d.q() - 12.0).abs() < 1e-4);
        assert_eq!(d.section_count(), 64.0);
        d.set_frequency(0.5);
        assert!((d.frequency_hz() - 632.45).abs() < 0.1);
        assert!((DewSperser::curve_frequency(0) - 20.0).abs() < 1e-3);
        assert!((DewSperser::curve_frequency(63) - 20_000.0).abs() < 1.0);
    }

    #[test]
    fn the_section_is_the_allpass_it_claims_to_be() {
        // The impulse response of the state-variable form, run with the module's own coefficients, against the
        // transfer function of the polynomials the group delay is built on.
        for (f, q) in [(1000.0, 2.0), (5000.0, 0.4), (300.0, 4.0), (12_000.0, 12.0)] {
            let fs = f64::from(FS);
            let c = Coef::new(f, q, fs);
            let (mut ic1, mut ic2) = (0.0f64, 0.0f64);
            let n = 16_384;
            let mut h = vec![0.0f64; n];
            for (i, y) in h.iter_mut().enumerate() {
                let x = if i == 0 { 1.0 } else { 0.0 };
                let v3 = x - ic2;
                let v1 = c.a1 * ic1 + c.a2 * v3;
                let v2 = ic2 + c.a2 * ic1 + c.a3 * v3;
                ic1 = 2.0 * v1 - ic1;
                ic2 = 2.0 * v2 - ic2;
                *y = x - c.m * v1;
            }
            let (b, cc) = section_poly(f, q, fs);
            for w in [0.01, 0.1, 0.5, 1.0, 2.0, 3.0] {
                let (mut re, mut im) = (0.0, 0.0);
                for (i, &y) in h.iter().enumerate() {
                    re += y * (w * i as f64).cos();
                    im -= y * (w * i as f64).sin();
                }
                let want = response(b, cc, w);
                assert!((re - want.0).abs() < 1e-4 && (im - want.1).abs() < 1e-4, "{f} Hz Q {q} w {w}: {re},{im} vs {want:?}");
                // And it is an allpass.
                assert!(((want.0 * want.0 + want.1 * want.1).sqrt() - 1.0).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn the_group_delay_formula_is_the_slope_of_the_phase() {
        for (f, q) in [(100.0, 12.0), (1000.0, 0.4), (5000.0, 4.0), (200.0, 0.7), (15_000.0, 12.0)] {
            let fs = f64::from(FS);
            let (b, c) = section_poly(f, q, fs);
            let w0 = 2.0 * PI * f / fs;
            for w in [0.5 * w0, 0.9 * w0, w0, 1.1 * w0, (2.0 * w0).min(3.0)] {
                let d = 1e-6;
                let ratio = div(response(b, c, w + d), response(b, c, w - d));
                let numeric = -ratio.1.atan2(ratio.0) / (2.0 * d);
                let analytic = section_group_delay(f, q, fs, w);
                assert!((numeric - analytic).abs() <= 1e-3 * numeric.abs().max(1.0), "{f} Hz Q {q} w {w}: {numeric} vs {analytic}");
            }
        }
    }

    #[test]
    fn zero_sections_and_zero_mix_leave_the_signal_alone() {
        for (amount, mix) in [(0.0, 1.0), (1.0, 0.0)] {
            let mut d = DewSperser::new(FS);
            d.set_amount(amount);
            d.set_mix(mix);
            d.reset();
            let mut seed = 7;
            let mut worst = 0.0f32;
            for _ in 0..20_000 {
                let (x, y) = (noise(&mut seed), noise(&mut seed));
                let (l, r) = d.process_frame(x, y);
                worst = worst.max((l - x).abs()).max((r - y).abs());
            }
            assert!(worst < 1e-6, "amount {amount} mix {mix}: {worst}");
        }
    }

    #[test]
    fn an_allpass_keeps_the_energy() {
        for (frequency, pinch, amount) in [(0.5, 0.5, 1.0), (0.3, 1.0, 0.5), (0.8, 0.0, 1.0)] {
            let mut d = DewSperser::new(FS);
            d.set_frequency(frequency);
            d.set_pinch(pinch);
            d.set_amount(amount);
            d.reset();
            let mut seed = 99;
            let (mut inp, mut out) = (Vec::new(), Vec::new());
            for _ in 0..(3.0 * FS) as usize {
                let x = noise(&mut seed) * 0.5;
                let (l, _) = d.process_frame(x, x);
                inp.push(x);
                out.push(l);
            }
            let (a, b) = (rms(&inp[48_000..]), rms(&out[48_000..]));
            assert!((b / a - 1.0).abs() < 0.04, "f {frequency} pinch {pinch} amount {amount}: {a} vs {b}");
        }
    }

    #[test]
    fn a_kick_is_dispersed_not_attenuated() {
        // A click through the full cascade spreads over time: its peak falls a lot, its energy stays.
        let mut d = DewSperser::new(FS);
        d.set_frequency(0.45);
        d.set_amount(1.0);
        d.set_pinch(0.6);
        d.reset();
        let mut out = Vec::new();
        for i in 0..(2.0 * FS) as usize {
            let x = if i == 0 { 1.0 } else { 0.0 };
            out.push(d.process_frame(x, x).0);
        }
        let peak = out.iter().fold(0.0f32, |p, v| p.max(v.abs()));
        let energy: f32 = out.iter().map(|v| v * v).sum();
        assert!(peak < 0.8, "{peak}");
        assert!((energy - 1.0).abs() < 0.05, "{energy}");
    }

    #[test]
    fn the_curve_peaks_at_the_frequency_and_is_flat_with_no_sections() {
        let mut d = DewSperser::new(FS);
        d.set_frequency(0.5);
        d.set_pinch(0.5);
        d.set_amount(1.0);
        d.set_spread(0.0);
        d.reset();
        let mut curve = [0.0f32; CURVE_POINTS];
        d.group_delay_curve(&mut curve);
        assert!(curve.iter().all(|v| (0.0..=1.0).contains(v)));
        let peak = curve
            .iter()
            .enumerate()
            .fold((0, -1.0f32), |best, (i, &v)| if v > best.1 { (i, v) } else { best })
            .0;
        // 632 Hz sits between points 31 (599 Hz) and 32 (667 Hz).
        assert!((30..=33).contains(&peak), "peak {peak}: {curve:?}");
        assert!(curve[peak] > curve[0] && curve[peak] > curve[63]);
        // No sections, no delay.
        d.set_amount(0.0);
        d.reset();
        d.group_delay_curve(&mut curve);
        assert!(curve.iter().all(|&v| v == 0.0));
        // More sections, more delay at the centre.
        let delay = |amount: f32| {
            let mut d = DewSperser::new(FS);
            d.set_amount(amount);
            d.reset();
            d.group_delay_ms(0, d.frequency_hz())
        };
        assert!((delay(1.0) / delay(0.5) - 2.0).abs() < 1e-3);
        // A sharper pinch makes a taller peak.
        let tall = |pinch: f32| {
            let mut d = DewSperser::new(FS);
            d.set_pinch(pinch);
            d.reset();
            d.group_delay_ms(0, d.frequency_hz())
        };
        assert!(tall(1.0) > 3.0 * tall(0.0));
    }

    #[test]
    fn the_spread_moves_the_two_curves_apart_and_widens_a_mono_source() {
        let mut d = DewSperser::new(FS);
        d.set_spread(1.0);
        d.set_amount(1.0);
        d.reset();
        let (mut left, mut right) = ([0.0f32; CURVE_POINTS], [0.0f32; CURVE_POINTS]);
        d.group_delay_curve_ch(0, &mut left);
        d.group_delay_curve_ch(1, &mut right);
        let argmax = |c: &[f32; CURVE_POINTS]| {
            c.iter().enumerate().fold((0, -1.0f32), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0
        };
        // Left is tuned down, right up: one octave apart is about 6 of the 64 points over the ten octaves.
        assert!(argmax(&right) > argmax(&left) + 3, "{} {}", argmax(&left), argmax(&right));

        let diff = |spread: f32| {
            let mut d = DewSperser::new(FS);
            d.set_spread(spread);
            d.set_amount(1.0);
            d.reset();
            let mut seed = 5;
            let mut worst = 0.0f32;
            for _ in 0..20_000 {
                let x = noise(&mut seed);
                let (l, r) = d.process_frame(x, x);
                worst = worst.max((l - r).abs());
            }
            worst
        };
        assert_eq!(diff(0.0), 0.0);
        assert!(diff(1.0) > 0.05);
    }

    #[test]
    fn moving_the_amount_does_not_click() {
        let mut d = DewSperser::new(FS);
        d.set_frequency(0.4);
        d.set_amount(0.2);
        d.reset();
        let mut last = 0.0f32;
        let mut biggest = 0.0f32;
        for i in 0..(2.0 * FS) as usize {
            if i % 64 == 0 {
                d.set_amount(0.2 + 0.4 * i as f32 / (2.0 * FS));
            }
            let x = 0.5 * (std::f32::consts::TAU * 200.0 * i as f32 / FS).sin();
            let y = d.process_frame(x, x).0;
            if i > 4_800 {
                biggest = biggest.max((y - last).abs());
            }
            last = y;
        }
        // A 200 Hz sine of 0.5 moves by at most 0.013 per sample; a click would be a jump of the amplitude.
        assert!(biggest < 0.03, "{biggest}");
    }

    #[test]
    fn a_jump_of_the_amount_is_smoothed() {
        let mut d = DewSperser::new(FS);
        d.set_amount(0.0);
        d.reset();
        d.set_amount(1.0);
        let mut last = 0.0f32;
        let mut biggest = 0.0f32;
        for i in 0..(0.5 * FS) as usize {
            let x = 0.5 * (std::f32::consts::TAU * 150.0 * i as f32 / FS).sin();
            let y = d.process_frame(x, x).0;
            biggest = biggest.max((y - last).abs());
            last = y;
        }
        // A whole sweep of 64 sections in 100 ms is a sweep, not a click: a jump would be 0.5, the sweep stays near 0.02.
        assert!(biggest < 0.1, "{biggest}");
    }

    #[test]
    fn it_stays_bounded_under_wild_automation_and_never_goes_non_finite() {
        let mut d = DewSperser::new(FS);
        let mut seed = 0xBEEF_1234u32;
        let mut peak = 0.0f32;
        for i in 0..(6.0 * FS) as usize {
            if i % 150 == 0 {
                d.set_frequency((noise(&mut seed) + 1.0) * 0.5);
                d.set_amount((noise(&mut seed) + 1.0) * 0.5);
                d.set_pinch((noise(&mut seed) + 1.0) * 0.5);
                d.set_spread((noise(&mut seed) + 1.0) * 0.5);
                d.set_mix((noise(&mut seed) + 1.0) * 0.5);
            }
            let x = noise(&mut seed);
            let (l, r) = d.process_frame(x, -x);
            assert!(l.is_finite() && r.is_finite());
            peak = peak.max(l.abs()).max(r.abs());
        }
        // Allpass: about the input's peak, with headroom for the parameter changes.
        assert!(peak < 20.0, "{peak}");
        // Nonsense in is harmless.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let (l, r) = d.process_frame(bad, bad);
            assert!(l.is_finite() && r.is_finite());
        }
        d.set_frequency(f32::NAN);
        d.set_amount(-3.0);
        d.set_mix(9.0);
        assert!(d.process_frame(0.5, 0.5).0.is_finite());
    }

    #[test]
    fn the_tail_ends_in_exact_zeros_without_subnormals() {
        let mut d = DewSperser::new(FS);
        d.set_frequency(0.7);
        d.set_pinch(0.3);
        d.set_amount(1.0);
        d.reset();
        let mut seed = 21;
        for _ in 0..(0.1 * FS) as usize {
            let x = noise(&mut seed);
            d.process_frame(x, x);
        }
        let mut last = (1.0, 1.0);
        for _ in 0..3 {
            for _ in 0..FS as usize {
                last = d.process_frame(0.0, 0.0);
            }
            assert!(d.states_are_normal());
        }
        assert_eq!(last, (0.0, 0.0));
    }

    #[test]
    fn sections_taken_out_restart_clean() {
        let mut d = DewSperser::new(FS);
        d.set_amount(1.0);
        d.reset();
        let mut seed = 3;
        for _ in 0..4_800 {
            let x = noise(&mut seed);
            d.process_frame(x, x);
        }
        d.set_amount(0.0);
        for _ in 0..(1.0 * FS) as usize {
            d.process_frame(0.0, 0.0);
        }
        // Everything past the first section is cleared once the amount is down.
        assert!(d.ic1[0][1..].iter().all(|&v| v == 0.0));
        assert!(d.ic2[1][1..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn it_works_at_any_sample_rate_and_can_change_it() {
        for rate in [22_050.0, 44_100.0, 48_000.0, 96_000.0, 192_000.0] {
            let mut d = DewSperser::new(rate);
            d.set_amount(1.0);
            d.set_frequency(1.0);
            d.set_spread(1.0);
            d.reset();
            let mut seed = 11;
            for _ in 0..(0.3 * rate) as usize {
                let x = noise(&mut seed);
                let (l, r) = d.process_frame(x, x);
                assert!(l.is_finite() && r.is_finite() && l.abs() < 20.0, "{rate}");
            }
            let mut curve = [0.0f32; CURVE_POINTS];
            d.group_delay_curve(&mut curve);
            assert!(curve.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)), "{rate}");
        }
        let mut d = DewSperser::new(48_000.0);
        d.set_amount(1.0);
        d.process_frame(1.0, 1.0);
        d.set_sample_rate(96_000.0);
        assert_eq!(d.sample_rate(), 96_000.0);
        assert!(d.states_are_normal());
        assert_eq!(d.process_frame(0.0, 0.0), (0.0, 0.0));
        d.set_sample_rate(f32::NAN);
        assert_eq!(d.sample_rate(), 48_000.0);
    }

    #[test]
    fn a_block_is_the_same_as_its_frames() {
        let make = || {
            let mut d = DewSperser::new(FS);
            d.set_frequency(0.3);
            d.set_amount(0.7);
            d.set_pinch(0.8);
            d.set_spread(0.4);
            d.set_mix(0.9);
            d
        };
        let mut seed = 1234;
        let input: Vec<(f32, f32)> = (0..9_000).map(|_| (noise(&mut seed) * 0.5, noise(&mut seed) * 0.5)).collect();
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
