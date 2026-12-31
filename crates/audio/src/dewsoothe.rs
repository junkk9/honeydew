#![forbid(unsafe_code)]
//! DewSoothe: a zero-latency dynamic resonance suppressor in the manner of oeksound's Soothe2, in pure `std` Rust.
//!
//! It finds the narrow peaks that stick out of a spectrum and turns them down, by as much and for as long as they
//! stick out, and leaves the rest alone.
//!
//! # How it works
//!
//! The spectrum is watched by [`BANDS`] = 28 band-pass detectors (state-variable filters, Q 4.5, so each is 0.31
//! octave wide) spaced evenly on a log axis from 60 Hz to 16.5 kHz (0.3 octave apart). Per band, every [`CONTROL`]
//! samples, for each channel:
//!
//! 1. **Level.** The band's power, smoothed (1.5 ms up to 25 ms, `3/f` in between), in dB: `L_i`. With the stereo link
//!    at 1 both channels use the mean of their powers; at 0 each uses its own.
//! 2. **Local background.** `M_i` is a weighted mean of the levels of the bands two to five away on either side
//!    (weights 4, 3, 2, 1). The two nearest are left out because they carry the skirts of the band's own peak
//!    (a pure tone shows in them 3 … 12 dB down, which would raise the background and hide it). A tone or a narrow
//!    peak is far above `M_i`; broadband noise and a gently sloping spectrum are not (their levels are about
//!    linear in the band number, and the symmetric mean of a line is its centre value).
//! 3. **Excess.** `e_i = L_i − M_i + S_i`, with `S_i` the sensitivity curve (below) at the band's frequency.
//! 4. **Target.** With a threshold `T`, a soft knee `K` and a slope `s` that depend on `selectivity` (`T` 1.5 … 8 dB,
//!    `K` 8 … 2 dB, `s` 0.45 … 1.6; the Hard mode ×1.2, Soft ×0.8), `over = knee(e_i − T)` and the reduction target is
//!    `depth · min(s·over, max)`, `max` = 24 dB (Hard) or 14 dB (Soft).
//! 5. **Ballistics.** The reduction (in dB) follows its target with a one-pole filter, the attack coefficient when it
//!    must grow and the release when it falls.
//! 6. **The cut.** A bell cut on the audio, in series with the other bands': `y = x + (G − 1)·k·band(x)`, `G = 10^(−R/20)`,
//!    a state-variable filter (Cytomic/Simper, zero-delay feedback) at the band's frequency with `k = 1/Q` and Q
//!    from `sharpness` (3 … 24). Only the gain moves per sample (linearly across a control block); the filter's
//!    coefficients only follow the tracking below.
//!
//! # Tracking
//!
//! Bands are 0.3 octave apart; a cut of Q 8 is 0.17 octave wide. A tone between two centres would fall in the gap
//! (measured: −1.5 dB where the tracked cut gives −10 dB). So where a band is a local maximum its cut moves to where
//! the peak is: `δ = ½·(L₋ − L₊)/(L₋ − 2L + L₊)` (the vertex of the parabola through the three levels, in bands,
//! limited to ±½), smoothed, and the cut's frequency is `f_i·2^(δ·0.3)`. A tie goes to the lower band, so a tone
//! exactly between two bands is followed by one cut, not two.
//!
//! # Sensitivity curve
//!
//! `S(f)` in dB is the sum of a 4th-order high-pass (below the low cut nothing is touched; −24 dB an octave below it), a
//! 4th-order low-pass (the high cut), two bells (±12 dB, a Gaussian 0.6 octave wide on the log axis) and a high shelf
//! (±12 dB, `n/(1 + n)` with `n = (f/7 kHz)^2.5`, so it works from about 3 to 16 kHz). The same function feeds the
//! detector and the UI curve ([`sensitivity_curve`]).
//!
//! # Real-time safety
//!
//! Zero latency (the detectors and the cuts only look at the present and the past). After [`DewSoothe::new`] nothing
//! allocates or locks, there is no clock, every state goes through [`flush`], and bands above 0.45·fs are switched off
//! at low sample rates.

use std::f64::consts::PI;

/// Bands of the detector and of the cut.
pub const BANDS: usize = 28;
/// Points of the sensitivity curve.
pub const CURVE_POINTS: usize = 96;
/// Samples between control updates.
pub const CONTROL: usize = 8;
const LOW_HZ: f64 = 60.0;
const HIGH_HZ: f64 = 16_500.0;
const DETECT_Q: f64 = 4.5;
/// How far (in bands) the local background looks.
const REACH: usize = 5;
/// The sensitivity weighting is limited to this range in dB.
const SENS_MIN: f64 = -48.0;
const SENS_MAX: f64 = 24.0;
/// ln(10)/20.
const DB_TO_NEPER: f64 = 0.115_129_254_6;

/// Below 1e-30 a state is silence, stored as 0, so a tail ends instead of circling as subnormal floats.
#[inline]
fn flush(x: f64) -> f64 {
    if x.abs() < 1e-30 { 0.0 } else { x }
}

#[inline]
fn flush32(x: f32) -> f32 {
    if x.abs() < 1e-30 { 0.0 } else { x }
}

fn unit(v: f32, default: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { default }
}

/// The centre frequency of band `index` in Hertz: 60 Hz … 16.5 kHz, logarithmic.
pub fn band_frequency(index: usize) -> f32 {
    band_hz(index) as f32
}

fn band_hz(index: usize) -> f64 {
    LOW_HZ * (HIGH_HZ / LOW_HZ).powf(index.min(BANDS - 1) as f64 / (BANDS - 1) as f64)
}

// ---------------------------------------------------------------------------------------------------------------------
// The sensitivity curve
// ---------------------------------------------------------------------------------------------------------------------

/// The sensitivity EQ's settings in physical units.
#[derive(Clone, Copy, Debug)]
struct Sens {
    low_cut: f64,
    high_cut: f64,
    b1_freq: f64,
    b1_gain: f64,
    b2_freq: f64,
    b2_gain: f64,
    hi_gain: f64,
}

impl Sens {
    /// From the 0..=1 values of the parameters.
    fn from_normalized(low_cut: f32, high_cut: f32, b1_freq: f32, b1_gain: f32, b2_freq: f32, b2_gain: f32, hi_gain: f32) -> Self {
        Self {
            low_cut: f64::from(low_cut_hz(low_cut)),
            high_cut: f64::from(high_cut_hz(high_cut)),
            b1_freq: f64::from(band1_hz(b1_freq)),
            b1_gain: f64::from(gain_db(b1_gain)),
            b2_freq: f64::from(band2_hz(b2_freq)),
            b2_gain: f64::from(gain_db(b2_gain)),
            hi_gain: f64::from(gain_db(hi_gain)),
        }
    }

    /// The weighting in dB at `f`.
    fn at(&self, f: f64) -> f64 {
        let high_pass = -10.0 * (1.0 + (self.low_cut / f).powi(8)).log10();
        let low_pass = -10.0 * (1.0 + (f / self.high_cut).powi(8)).log10();
        let bell = |centre: f64, gain: f64| gain * (-0.5 * ((f / centre).log2() / 0.6).powi(2)).exp();
        let n = (f / 7_000.0).powf(2.5);
        let shelf = self.hi_gain * n / (1.0 + n);
        (high_pass + low_pass + bell(self.b1_freq, self.b1_gain) + bell(self.b2_freq, self.b2_gain) + shelf).clamp(SENS_MIN, SENS_MAX)
    }
}

/// Low cut: 0..=1 → 20 Hz … 500 Hz (logarithmic).
pub fn low_cut_hz(v: f32) -> f32 {
    20.0 * 25f32.powf(unit(v, 0.0))
}

/// High cut: 0..=1 → 4 kHz … 20 kHz (logarithmic).
pub fn high_cut_hz(v: f32) -> f32 {
    4_000.0 * 5f32.powf(unit(v, 1.0))
}

/// Band 1's frequency: 0..=1 → 100 Hz … 1.5 kHz (logarithmic).
pub fn band1_hz(v: f32) -> f32 {
    100.0 * 15f32.powf(unit(v, 0.5))
}

/// Band 2's frequency: 0..=1 → 800 Hz … 6 kHz (logarithmic).
pub fn band2_hz(v: f32) -> f32 {
    800.0 * 7.5f32.powf(unit(v, 0.5))
}

/// A sensitivity gain: 0..=1 → −12 … +12 dB (½ is 0 dB).
pub fn gain_db(v: f32) -> f32 {
    (unit(v, 0.5) - 0.5) * 24.0
}

/// The frequency of point `index` of the sensitivity curve: 20 Hz … 20 kHz, logarithmic.
pub fn curve_frequency(index: usize) -> f32 {
    20.0 * 1000f32.powf(index.min(CURVE_POINTS - 1) as f32 / (CURVE_POINTS - 1) as f32)
}

/// The sensitivity curve in dB (−48 … +24) over [`CURVE_POINTS`] log-spaced points from 20 Hz to 20 kHz, to draw over the
/// spectrum. Positive means "listen harder here", negative "leave this alone". The arguments are the 0..=1 values
/// of the parameters, as the setters take them (`low_cut`, `high_cut`, band 1's frequency and gain, band 2's frequency
/// and gain, the high shelf's gain); [`low_cut_hz`] and its siblings give their physical values.
#[allow(clippy::too_many_arguments)]
pub fn sensitivity_curve(
    low_cut: f32,
    high_cut: f32,
    b1_freq: f32,
    b1_gain: f32,
    b2_freq: f32,
    b2_gain: f32,
    hi_gain: f32,
    out_db: &mut [f32; CURVE_POINTS],
) {
    let sens = Sens::from_normalized(low_cut, high_cut, b1_freq, b1_gain, b2_freq, b2_gain, hi_gain);
    for (i, y) in out_db.iter_mut().enumerate() {
        *y = sens.at(f64::from(curve_frequency(i))) as f32;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
struct Svf {
    ic1: f64,
    ic2: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct SvfCoef {
    a1: f64,
    a2: f64,
    a3: f64,
}

impl SvfCoef {
    fn new(freq: f64, k: f64, fs: f64) -> Self {
        let g = (PI * freq.clamp(10.0, 0.45 * fs) / fs).tan();
        let a1 = 1.0 / (1.0 + g * (g + k));
        Self {
            a1,
            a2: g * a1,
            a3: g * g * a1,
        }
    }
}

impl Svf {
    /// One sample; returns the band-pass `v1` (peak gain 1/k).
    #[inline]
    fn tick(&mut self, c: &SvfCoef, x: f64) -> f64 {
        let v3 = x - self.ic2;
        let v1 = c.a1 * self.ic1 + c.a2 * v3;
        let v2 = self.ic2 + c.a2 * self.ic1 + c.a3 * v3;
        self.ic1 = flush(2.0 * v1 - self.ic1);
        self.ic2 = flush(2.0 * v2 - self.ic2);
        v1
    }
}

/// One band's state in one channel.
#[derive(Clone, Copy, Debug, Default)]
struct BandChannel {
    detector: Svf,
    power: f64,
    cut: Svf,
    cut_coef: SvfCoef,
    /// The smoothed reduction in dB (≥ 0).
    reduction: f64,
    /// The cut's offset from the band's centre, in bands (−½ … ½).
    delta: f64,
    /// The cut's gain minus one, and its step per sample.
    gm1: f64,
    gm1_step: f64,
}

/// One band: both channels.
#[derive(Clone, Copy, Debug, Default)]
struct BandState {
    ch: [BandChannel; 2],
}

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

    fn step(&mut self, coef: f32) {
        let d = self.target - self.value;
        if d.abs() < 1e-6 {
            self.value = self.target;
        } else {
            self.value += d * coef;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The effect
// ---------------------------------------------------------------------------------------------------------------------

pub struct DewSoothe {
    sample_rate: f32,
    fs: f64,

    depth: Smoothed,
    sharpness: Smoothed,
    selectivity: Smoothed,
    link: Smoothed,
    mix: Smoothed,
    attack: f32,
    release: f32,
    hard: bool,
    delta: bool,
    low_cut: f32,
    high_cut: f32,
    b1_freq: f32,
    b1_gain: f32,
    b2_freq: f32,
    b2_gain: f32,
    hi_gain: f32,

    /// The sensitivity at each band's frequency, and whether it needs recomputing.
    sens: [f64; BANDS],
    sens_dirty: bool,

    freqs: [f64; BANDS],
    detector_coef: [SvfCoef; BANDS],
    power_alpha: [f64; BANDS],
    /// Bands whose frequency is below 0.45·fs.
    active: usize,
    bands: [BandState; BANDS],
    /// The cut's damping 1/Q.
    cut_k: f64,

    attack_coef: f64,
    release_coef: f64,
    param_coef: f32,
    tick: usize,
    /// The live reductions for the display, dB.
    reductions: [f32; BANDS],
}

impl DewSoothe {
    /// A new suppressor: Soft mode, depth, sharpness and selectivity at half, a 6 ms attack, a 60 ms release,
    /// stereo-linked, no sensitivity weighting, fully wet.
    pub fn new(sample_rate: f32) -> Self {
        let mut soothe = Self {
            sample_rate: 48_000.0,
            fs: 48_000.0,
            depth: Smoothed::new(0.5),
            sharpness: Smoothed::new(0.5),
            selectivity: Smoothed::new(0.5),
            link: Smoothed::new(1.0),
            mix: Smoothed::new(1.0),
            attack: 0.35,
            release: 0.35,
            hard: false,
            delta: false,
            low_cut: 0.0,
            high_cut: 1.0,
            b1_freq: 0.5,
            b1_gain: 0.5,
            b2_freq: 0.5,
            b2_gain: 0.5,
            hi_gain: 0.5,
            sens: [0.0; BANDS],
            sens_dirty: true,
            freqs: [0.0; BANDS],
            detector_coef: [SvfCoef::default(); BANDS],
            power_alpha: [0.0; BANDS],
            active: BANDS,
            bands: [BandState::default(); BANDS],
            cut_k: 1.0 / 8.5,
            attack_coef: 0.0,
            release_coef: 0.0,
            param_coef: 0.0,
            tick: 0,
            reductions: [0.0; BANDS],
        };
        soothe.apply_sample_rate(sample_rate);
        soothe.reset();
        soothe
    }

    fn apply_sample_rate(&mut self, sample_rate: f32) {
        let rate = if sample_rate.is_finite() { sample_rate.clamp(8_000.0, 384_000.0) } else { 48_000.0 };
        self.sample_rate = rate;
        self.fs = f64::from(rate);
        self.param_coef = 1.0 - (-(CONTROL as f32) / (rate * 0.020)).exp();
        let mut active = 0;
        for i in 0..BANDS {
            let f = band_hz(i);
            self.freqs[i] = f;
            if f <= 0.45 * self.fs {
                active = i + 1;
            }
            self.detector_coef[i] = SvfCoef::new(f, 1.0 / DETECT_Q, self.fs);
            // The power follower's time constant: 3 periods, between 1.5 ms and 25 ms.
            let tau = (3.0 / f).clamp(0.0015, 0.025);
            self.power_alpha[i] = 1.0 - (-1.0 / (self.fs * tau)).exp();
        }
        self.active = active.max(1);
        self.sens_dirty = true;
        self.update_ballistics();
    }

    fn update_ballistics(&mut self) {
        let attack_s = 0.5e-3 * 160f64.powf(f64::from(self.attack));
        let release_s = 10e-3 * 40f64.powf(f64::from(self.release));
        self.attack_coef = 1.0 - (-(CONTROL as f64) / (self.fs * attack_s)).exp();
        self.release_coef = 1.0 - (-(CONTROL as f64) / (self.fs * release_s)).exp();
    }

    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Changes the sample rate; the detectors and cuts are rebuilt and every state cleared.
    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.apply_sample_rate(sample_rate);
        self.reset();
    }

    /// Clears every state and jumps the smoothed params to their targets; the params stay.
    pub fn reset(&mut self) {
        for p in [&mut self.depth, &mut self.sharpness, &mut self.selectivity, &mut self.link, &mut self.mix] {
            p.snap();
        }
        let k = 1.0 / (3.0 * 8f64.powf(f64::from(self.sharpness.value)));
        self.cut_k = k;
        for i in 0..BANDS {
            for c in 0..2 {
                self.bands[i].ch[c] = BandChannel {
                    cut_coef: SvfCoef::new(self.freqs[i], k, self.fs),
                    ..BandChannel::default()
                };
            }
        }
        self.reductions = [0.0; BANDS];
        self.tick = 0;
    }

    // ---- parameters --------------------------------------------------------------------------------------------

    /// Depth, 0..=1: how much of the detected excess is taken out (up to 24 dB in Hard, 14 dB in Soft).
    pub fn set_depth(&mut self, v: f32) {
        self.depth.set(v);
    }

    /// Sharpness, 0..=1 → the cuts' Q, 3 … 24 (exponential).
    pub fn set_sharpness(&mut self, v: f32) {
        self.sharpness.set(v);
    }

    /// Selectivity, 0..=1: at 0 every band above its surroundings is smoothed gently, at 1 only the sharpest peaks
    /// that stand well above the local background are attacked.
    pub fn set_selectivity(&mut self, v: f32) {
        self.selectivity.set(v);
    }

    /// Attack, 0..=1 → 0.5 … 80 ms (exponential).
    pub fn set_attack(&mut self, v: f32) {
        self.attack = unit(v, self.attack);
        self.update_ballistics();
    }

    /// Release, 0..=1 → 10 … 400 ms (exponential).
    pub fn set_release(&mut self, v: f32) {
        self.release = unit(v, self.release);
        self.update_ballistics();
    }

    /// `false` is Soft (gentler, at most 14 dB), `true` is Hard (steeper, at most 24 dB).
    pub fn set_mode(&mut self, hard: bool) {
        self.hard = hard;
    }

    /// Delta listening: the output is what is taken out (`dry − wet`).
    pub fn set_delta(&mut self, delta: bool) {
        self.delta = delta;
    }

    /// Stereo link, 0..=1: 0 is dual mono (each channel is watched and cut on its own), 1 is linked (both use the
    /// mean of their band powers).
    pub fn set_stereo_link(&mut self, v: f32) {
        self.link.set(v);
    }

    /// Sensitivity low cut, 0..=1 → 20 … 500 Hz: below it resonances are not touched.
    pub fn set_low_cut(&mut self, v: f32) {
        self.low_cut = unit(v, self.low_cut);
        self.sens_dirty = true;
    }

    /// Sensitivity high cut, 0..=1 → 4 … 20 kHz.
    pub fn set_high_cut(&mut self, v: f32) {
        self.high_cut = unit(v, self.high_cut);
        self.sens_dirty = true;
    }

    /// Sensitivity band 1's frequency, 0..=1 → 100 Hz … 1.5 kHz.
    pub fn set_band1_freq(&mut self, v: f32) {
        self.b1_freq = unit(v, self.b1_freq);
        self.sens_dirty = true;
    }

    /// Sensitivity band 1's gain, 0..=1 → −12 … +12 dB.
    pub fn set_band1_gain(&mut self, v: f32) {
        self.b1_gain = unit(v, self.b1_gain);
        self.sens_dirty = true;
    }

    /// Sensitivity band 2's frequency, 0..=1 → 800 Hz … 6 kHz.
    pub fn set_band2_freq(&mut self, v: f32) {
        self.b2_freq = unit(v, self.b2_freq);
        self.sens_dirty = true;
    }

    /// Sensitivity band 2's gain, 0..=1 → −12 … +12 dB (the sibilants).
    pub fn set_band2_gain(&mut self, v: f32) {
        self.b2_gain = unit(v, self.b2_gain);
        self.sens_dirty = true;
    }

    /// The high shelf of the sensitivity (about 3 … 16 kHz), 0..=1 → −12 … +12 dB.
    pub fn set_band3_gain(&mut self, v: f32) {
        self.hi_gain = unit(v, self.hi_gain);
        self.sens_dirty = true;
    }

    /// Dry/wet, 0..=1.
    pub fn set_mix(&mut self, v: f32) {
        self.mix.set(v);
    }

    // ---- visualisation ------------------------------------------------------------------------------------------

    /// The reduction now in each band, dB (0 … 24; the larger of the two channels), for the live display. Band `i` is
    /// at [`band_frequency`]`(i)`.
    pub fn band_reductions_db(&self, out: &mut [f32; BANDS]) {
        *out = self.reductions;
    }

    // ---- control rate -------------------------------------------------------------------------------------------

    fn control(&mut self) {
        let c = self.param_coef;
        for p in [&mut self.depth, &mut self.sharpness, &mut self.selectivity, &mut self.link, &mut self.mix] {
            p.step(c);
        }
        let n = self.active;
        if self.sens_dirty {
            let sens = Sens::from_normalized(self.low_cut, self.high_cut, self.b1_freq, self.b1_gain, self.b2_freq, self.b2_gain, self.hi_gain);
            for i in 0..n {
                self.sens[i] = sens.at(self.freqs[i]);
            }
            self.sens_dirty = false;
        }

        let depth = f64::from(self.depth.value);
        let selectivity = f64::from(self.selectivity.value);
        let link = f64::from(self.link.value);
        let (mode_slope, max_db) = if self.hard { (1.2, 24.0) } else { (0.8, 14.0) };
        let threshold = 1.5 + 6.5 * selectivity;
        let knee = 8.0 - 6.0 * selectivity;
        let slope = (0.45 + 1.15 * selectivity) * mode_slope;
        self.cut_k = 1.0 / (3.0 * 8f64.powf(f64::from(self.sharpness.value)));
        let step_octaves = (HIGH_HZ / LOW_HZ).log2() / (BANDS - 1) as f64;

        // The band levels in dB, with the channels blended by the link.
        let mut level = [[0.0f64; BANDS]; 2];
        for i in 0..n {
            let (p0, p1) = (self.bands[i].ch[0].power, self.bands[i].ch[1].power);
            let mean = 0.5 * (p0 + p1);
            level[0][i] = 10.0 * ((1.0 - link) * p0 + link * mean + 1e-14).log10();
            level[1][i] = 10.0 * ((1.0 - link) * p1 + link * mean + 1e-14).log10();
        }

        for ch in 0..2 {
            let l = &level[ch];
            for i in 0..n {
                // The local background: the bands two to five away, weighted 4, 3, 2, 1.
                let (mut acc, mut weights) = (0.0, 0.0);
                for j in i.saturating_sub(REACH)..=(i + REACH).min(n - 1) {
                    let d = i.abs_diff(j);
                    if d >= 2 {
                        let w = (REACH + 1 - d) as f64;
                        acc += w * l[j];
                        weights += w;
                    }
                }
                let background = if weights > 0.0 { acc / weights } else { l[i] };
                let excess = l[i] - background + self.sens[i] - threshold;
                let over = if excess <= -0.5 * knee {
                    0.0
                } else if excess >= 0.5 * knee {
                    excess
                } else {
                    (excess + 0.5 * knee).powi(2) / (2.0 * knee)
                };
                let target = (slope * over).min(max_db) * depth;

                // Where the peak is, between the centres: the vertex of the parabola through the three levels.
                let mut offset = 0.0;
                if i > 0 && i + 1 < n && l[i] > l[i - 1] && l[i] >= l[i + 1] {
                    let denominator = l[i - 1] - 2.0 * l[i] + l[i + 1];
                    if denominator < -0.5 {
                        offset = (0.5 * (l[i - 1] - l[i + 1]) / denominator).clamp(-0.5, 0.5);
                    }
                }

                let band = &mut self.bands[i].ch[ch];
                let coef = if target > band.reduction { self.attack_coef } else { self.release_coef };
                band.reduction += (target - band.reduction) * coef;
                if band.reduction < 1e-4 {
                    band.reduction = 0.0;
                }
                band.delta += (offset - band.delta) * 0.3;
                if band.reduction > 0.01 || band.gm1 != 0.0 {
                    let f = self.freqs[i] * (band.delta * step_octaves).exp2();
                    band.cut_coef = SvfCoef::new(f, self.cut_k, self.fs);
                }
                let gm1 = if band.reduction > 0.0 { (-band.reduction * DB_TO_NEPER).exp() - 1.0 } else { 0.0 };
                band.gm1_step = (gm1 - band.gm1) / CONTROL as f64;
            }
        }
        for i in 0..n {
            self.reductions[i] = self.bands[i].ch[0].reduction.max(self.bands[i].ch[1].reduction) as f32;
        }
    }

    // ---- audio rate ---------------------------------------------------------------------------------------------

    /// One stereo frame through the suppressor. No allocation, no lock, no latency.
    #[inline]
    pub fn process_frame(&mut self, left: f32, right: f32) -> (f32, f32) {
        if self.tick == 0 {
            self.control();
        }
        self.tick += 1;
        if self.tick == CONTROL {
            self.tick = 0;
        }
        let clean = |x: f32| if x.is_finite() { f64::from(x) } else { 0.0 };
        let dry = [clean(left), clean(right)];
        let n = self.active;

        // The detectors listen to the input.
        let kd = 1.0 / DETECT_Q;
        for i in 0..n {
            let alpha = self.power_alpha[i];
            let coef = self.detector_coef[i];
            for c in 0..2 {
                let band = &mut self.bands[i].ch[c];
                let b = kd * band.detector.tick(&coef, dry[c]);
                band.power = flush(band.power + (b * b - band.power) * alpha);
            }
        }

        // The cuts, in series.
        let mut y = dry;
        let k = self.cut_k;
        for i in 0..n {
            for c in 0..2 {
                let band = &mut self.bands[i].ch[c];
                let coef = band.cut_coef;
                let v1 = band.cut.tick(&coef, y[c]);
                band.gm1 += band.gm1_step;
                y[c] += band.gm1 * k * v1;
            }
        }

        let mix = f64::from(self.mix.value);
        let mut out = [0.0f64; 2];
        for c in 0..2 {
            let mixed = dry[c] + (y[c] - dry[c]) * mix;
            out[c] = if self.delta { dry[c] - mixed } else { mixed };
        }
        if !(out[0].is_finite() && out[1].is_finite()) {
            // A bad state must not live on.
            self.reset();
            return (0.0, 0.0);
        }
        (flush32(out[0] as f32), flush32(out[1] as f32))
    }
}

#[cfg(test)]
impl DewSoothe {
    fn channel_reduction(&self, ch: usize, band: usize) -> f64 {
        self.bands[band].ch[ch].reduction
    }

    fn states_are_normal(&self) -> bool {
        let normal = |x: f64| x == 0.0 || x.abs() >= 1e-30;
        self.bands.iter().flat_map(|b| b.ch.iter()).all(|c| {
            normal(c.detector.ic1) && normal(c.detector.ic2) && normal(c.cut.ic1) && normal(c.cut.ic2) && normal(c.power) && normal(c.reduction)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    const FS: f32 = 48_000.0;

    fn noise(seed: &mut u32) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        (*seed as f32 / u32::MAX as f32 - 0.5) * 2.0
    }

    /// A suppressor with the settings of the main tests: Hard, depth 1, a quick attack and release.
    fn hard() -> DewSoothe {
        let mut s = DewSoothe::new(FS);
        s.set_mode(true);
        s.set_depth(1.0);
        s.set_sharpness(0.5);
        s.set_selectivity(0.5);
        s.set_attack(0.2);
        s.set_release(0.3);
        s.set_stereo_link(1.0);
        s.reset();
        s
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt()
    }

    /// The level change in dB over the second half of `input`.
    fn change_db(s: &mut DewSoothe, input: &[f32]) -> f32 {
        let out: Vec<f32> = input.iter().map(|&x| s.process_frame(x, x).0).collect();
        let half = input.len() / 2;
        20.0 * (rms(&out[half..]) / rms(&input[half..])).log10()
    }

    fn sine(freq: f32, amp: f32, seconds: f32) -> Vec<f32> {
        (0..(seconds * FS) as usize).map(|i| amp * (TAU * freq * i as f32 / FS).sin()).collect()
    }

    fn white(rms_level: f32, seconds: f32, seed: u32) -> Vec<f32> {
        let mut s = seed;
        // Uniform noise of that RMS: ±a has an RMS of a/√3.
        (0..(seconds * FS) as usize).map(|_| noise(&mut s) * rms_level * 3f32.sqrt()).collect()
    }

    #[test]
    fn a_narrow_resonance_is_cut_far_more_than_wide_noise() {
        let level = 0.2 / 2f32.sqrt();
        let tone = change_db(&mut hard(), &sine(3_500.0, 0.2, 1.0));
        let hiss = change_db(&mut hard(), &white(level, 1.0, 11));
        assert!(tone < -6.0, "the 3.5 kHz tone changed by {tone} dB");
        assert!(hiss > -1.5, "the noise changed by {hiss} dB");
        assert!(hiss - tone > 5.0, "tone {tone} noise {hiss}");
        // Where the tone sits makes no difference: at a band centre, or in the gap between two (3.5 kHz is the middle of two).
        for freq in [band_frequency(19), 3_500.0, band_frequency(8), 1_000.0, 8_000.0] {
            let change = change_db(&mut hard(), &sine(freq, 0.2, 1.0));
            assert!(change < -4.0, "{freq} Hz: {change} dB");
        }
    }

    #[test]
    fn a_resonance_standing_out_of_noise_is_cut_and_the_noise_is_not() {
        let bed = white(0.05, 1.5, 21);
        let tone = sine(3_500.0, 0.15, 1.5);
        let mixed: Vec<f32> = bed.iter().zip(&tone).map(|(a, b)| a + b).collect();
        let mut s = hard();
        let out: Vec<f32> = mixed.iter().map(|&x| s.process_frame(x, x).0).collect();
        // The sine's energy: the Goertzel power at 3.5 kHz before and after.
        let power = |x: &[f32]| {
            let w = TAU * 3_500.0 / FS;
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for (i, &v) in x.iter().enumerate() {
                re += f64::from(v) * f64::from((w * i as f32).cos());
                im -= f64::from(v) * f64::from((w * i as f32).sin());
            }
            (re * re + im * im) / (x.len() as f64).powi(2)
        };
        let n = mixed.len();
        let drop_db = 10.0 * (power(&out[n / 2..]) / power(&mixed[n / 2..])).log10();
        assert!(drop_db < -6.0, "{drop_db}");
        // The rest of the spectrum keeps its level (the noise at 1 kHz, far from the tone).
        let at_1k = 10.0 * (power_at(&out[n / 2..], 1_000.0) / power_at(&mixed[n / 2..], 1_000.0)).log10();
        assert!(at_1k.abs() < 1.5, "{at_1k}");
    }

    fn power_at(x: &[f32], freq: f32) -> f64 {
        let w = TAU * freq / FS;
        let (mut re, mut im) = (0.0f64, 0.0f64);
        for (i, &v) in x.iter().enumerate() {
            re += f64::from(v) * f64::from((w * i as f32).cos());
            im -= f64::from(v) * f64::from((w * i as f32).sin());
        }
        (re * re + im * im) / (x.len() as f64).powi(2)
    }

    #[test]
    fn depth_zero_and_mix_zero_pass_the_signal_untouched() {
        let input = sine(3_500.0, 0.3, 0.5);
        for (depth, mix) in [(0.0, 1.0), (1.0, 0.0)] {
            let mut s = hard();
            s.set_depth(depth);
            s.set_mix(mix);
            s.reset();
            for &x in &input {
                let (l, r) = s.process_frame(x, -x);
                assert!((l - x).abs() < 1e-6 && (r + x).abs() < 1e-6, "depth {depth} mix {mix}");
            }
        }
    }

    #[test]
    fn delta_is_exactly_what_the_suppressor_takes_out() {
        let bed = white(0.05, 1.0, 5);
        let tone = sine(3_500.0, 0.15, 1.0);
        let input: Vec<f32> = bed.iter().zip(&tone).map(|(a, b)| a + b).collect();
        let (mut normal, mut delta) = (hard(), hard());
        delta.set_delta(true);
        let mut removed = 0.0f32;
        for &x in &input {
            let (a, _) = normal.process_frame(x, x);
            let (d, _) = delta.process_frame(x, x);
            assert!((a + d - x).abs() < 2e-6, "{a} + {d} != {x}");
            removed += d * d;
        }
        assert!(removed > 0.0);
        // The delta carries the resonance: strong at 3.5 kHz.
        let mut d2 = hard();
        d2.set_delta(true);
        let out: Vec<f32> = input.iter().map(|&x| d2.process_frame(x, x).0).collect();
        assert!(power_at(&out[24_000..], 3_500.0) > 20.0 * power_at(&out[24_000..], 1_000.0));
    }

    #[test]
    fn the_stereo_link_shares_the_decision_between_channels() {
        let tone = sine(3_500.0, 0.2, 0.6);
        let bed = white(0.02, 0.6, 3);
        for (link, shared) in [(1.0, true), (0.0, false)] {
            let mut s = hard();
            s.set_stereo_link(link);
            s.reset();
            for i in 0..tone.len() {
                s.process_frame(tone[i], bed[i]);
            }
            let (left, right) = (s.channel_reduction(0, 19).max(s.channel_reduction(0, 20)), s.channel_reduction(1, 19).max(s.channel_reduction(1, 20)));
            assert!(left > 2.0, "link {link}: {left}");
            if shared {
                assert!((left - right).abs() < 1e-9, "linked: {left} vs {right}");
            } else {
                assert!(right < 0.5 * left, "dual mono: {left} vs {right}");
            }
        }
    }

    #[test]
    fn the_sensitivity_eq_protects_and_exposes() {
        // Low cut at 500 Hz: a 100 Hz tone is left alone; with no low cut it is cut.
        let tone = sine(100.0, 0.2, 1.5);
        let mut free = hard();
        let mut guarded = hard();
        guarded.set_low_cut(1.0);
        guarded.reset();
        let (cut_free, cut_guarded) = (change_db(&mut free, &tone), change_db(&mut guarded, &tone));
        assert!(cut_free < -3.0, "{cut_free}");
        assert!(cut_guarded > -0.5, "{cut_guarded}");
        // High cut at 4 kHz protects 12 kHz.
        let tone = sine(12_000.0, 0.2, 1.0);
        let mut guarded = hard();
        guarded.set_high_cut(0.0);
        guarded.reset();
        assert!(change_db(&mut guarded, &tone) > -0.5);
        // A boost at the high shelf makes a weak peak a target that a flat setting passes.
        let bed = white(0.04, 1.5, 9);
        let weak: Vec<f32> = bed.iter().zip(sine(9_000.0, 0.012, 1.5)).map(|(a, b)| a + b).collect();
        let mut flat = hard();
        flat.set_selectivity(1.0);
        flat.reset();
        let mut boosted = hard();
        boosted.set_selectivity(1.0);
        boosted.set_band3_gain(1.0);
        boosted.reset();
        let measure = |s: &mut DewSoothe| {
            let out: Vec<f32> = weak.iter().map(|&x| s.process_frame(x, x).0).collect();
            10.0 * (power_at(&out[36_000..], 9_000.0) / power_at(&weak[36_000..], 9_000.0)).log10()
        };
        assert!(measure(&mut boosted) < measure(&mut flat) - 1.0, "flat {} boosted {}", measure(&mut flat), measure(&mut boosted));
    }

    #[test]
    fn the_sensitivity_curve_has_the_shape_of_its_settings() {
        let mut c = [0.0f32; CURVE_POINTS];
        // Neutral settings: flat through the middle of the range.
        sensitivity_curve(0.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5, &mut c);
        for i in 0..CURVE_POINTS {
            let f = curve_frequency(i);
            if (60.0..12_000.0).contains(&f) {
                assert!(c[i].abs() < 0.6, "{f} Hz: {}", c[i]);
            }
        }
        // The low cut at 500 Hz removes the bass; the high cut at 4 kHz the top.
        sensitivity_curve(1.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5, &mut c);
        let at = |hz: f32, c: &[f32; CURVE_POINTS]| c[(0..CURVE_POINTS).min_by(|&a, &b| (curve_frequency(a) - hz).abs().total_cmp(&(curve_frequency(b) - hz).abs())).unwrap()];
        assert!(at(100.0, &c) < -30.0 && at(16_000.0, &c) < -20.0, "{} {}", at(100.0, &c), at(16_000.0, &c));
        assert!(at(1_500.0, &c).abs() < 3.0);
        // A +12 dB bell at 1.5 kHz, a −12 dB one at 6 kHz, a +12 dB shelf.
        sensitivity_curve(0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, &mut c);
        assert!((at(1_500.0, &c) - 12.0).abs() < 1.5, "{}", at(1_500.0, &c));
        assert!(at(6_000.0, &c) < 0.0);
        assert!(at(16_000.0, &c) > 5.0, "{}", at(16_000.0, &c));
        assert!(c.iter().all(|v| (SENS_MIN as f32..=SENS_MAX as f32).contains(v)));
        // Out-of-range and NaN arguments are tamed.
        sensitivity_curve(f32::NAN, 9.0, -3.0, f32::INFINITY, 2.0, f32::NAN, -1.0, &mut c);
        assert!(c.iter().all(|v| v.is_finite()));
        assert_eq!(band_frequency(0).round(), 60.0);
        assert_eq!(band_frequency(BANDS - 1).round(), 16_500.0);
        assert!((low_cut_hz(0.0) - 20.0).abs() < 1e-3 && (low_cut_hz(1.0) - 500.0).abs() < 0.1);
        assert!((high_cut_hz(0.0) - 4_000.0).abs() < 1e-2 && (high_cut_hz(1.0) - 20_000.0).abs() < 1.0);
        assert!((gain_db(1.0) - 12.0).abs() < 1e-6 && gain_db(0.5).abs() < 1e-6);
    }

    #[test]
    fn the_telemetry_shows_where_it_cuts() {
        let mut s = hard();
        let mut r = [0.0f32; BANDS];
        s.band_reductions_db(&mut r);
        assert!(r.iter().all(|&v| v == 0.0));
        for x in sine(3_500.0, 0.2, 0.6) {
            s.process_frame(x, x);
        }
        s.band_reductions_db(&mut r);
        assert!(r.iter().all(|v| (0.0..=24.0).contains(v)), "{r:?}");
        let top = (0..BANDS).max_by(|&a, &b| r[a].total_cmp(&r[b])).unwrap();
        assert!(top == 19 || top == 20, "band {top}: {r:?}");
        assert!(r[top] > 4.0, "{}", r[top]);
        assert!(r[3] < 0.5 && r[10] < 0.5, "{r:?}");
    }

    #[test]
    fn attack_and_release_set_how_fast_the_cut_comes_and_goes() {
        let reduction_after = |release: f32| {
            let mut s = hard();
            s.set_release(release);
            s.reset();
            for x in sine(3_500.0, 0.2, 0.6) {
                s.process_frame(x, x);
            }
            for _ in 0..(0.1 * FS) as usize {
                s.process_frame(0.0, 0.0);
            }
            let mut r = [0.0f32; BANDS];
            s.band_reductions_db(&mut r);
            r.iter().fold(0.0f32, |m, &v| m.max(v))
        };
        let (fast, slow) = (reduction_after(0.0), reduction_after(1.0));
        assert!(fast < 1.0, "{fast}");
        assert!(slow > 4.0, "{slow}");
        // A slow attack lets the start of a tone through.
        let early = |attack: f32| {
            let mut s = hard();
            s.set_attack(attack);
            s.reset();
            let out: Vec<f32> = sine(3_500.0, 0.2, 0.3).iter().map(|&x| s.process_frame(x, x).0).collect();
            rms(&out[1_000..2_000])
        };
        assert!(early(1.0) > early(0.0) * 1.3, "{} {}", early(1.0), early(0.0));
    }

    #[test]
    fn soft_is_gentler_than_hard_and_depth_scales_it() {
        let tone = sine(3_500.0, 0.2, 1.0);
        let mut soft = hard();
        soft.set_mode(false);
        let (soft_db, hard_db) = (change_db(&mut soft, &tone), change_db(&mut hard(), &tone));
        assert!(soft_db > hard_db + 1.0, "soft {soft_db} hard {hard_db}");
        let mut shallow = hard();
        shallow.set_depth(0.3);
        shallow.reset();
        let shallow_db = change_db(&mut shallow, &tone);
        assert!(shallow_db > hard_db + 2.0 && shallow_db < -0.5, "{shallow_db} vs {hard_db}");
    }

    #[test]
    fn it_has_no_latency() {
        let mut s = hard();
        // The first output sample is the first input sample: nothing is delayed.
        assert_eq!(s.process_frame(0.5, -0.25), (0.5, -0.25));
        let mut s = hard();
        let (l, _) = s.process_frame(1.0, 1.0);
        assert!((l - 1.0).abs() < 1e-6);
    }

    #[test]
    fn nothing_blows_up_and_the_tail_ends_in_exact_zeros() {
        let mut seed = 0xACE1u32;
        for (hard_mode, delta, link) in [(true, false, 1.0), (true, true, 0.0), (false, false, 0.5)] {
            let mut s = DewSoothe::new(FS);
            s.set_mode(hard_mode);
            s.set_delta(delta);
            s.set_stereo_link(link);
            s.set_depth(1.0);
            s.set_selectivity(1.0);
            s.set_sharpness(1.0);
            s.set_attack(0.0);
            s.set_release(1.0);
            s.set_band1_gain(1.0);
            s.set_band2_gain(1.0);
            s.set_band3_gain(1.0);
            for i in 0..(3.0 * FS) as usize {
                let x = match (i / 4_000) % 4 {
                    0 => noise(&mut seed),
                    1 => 0.8 * (TAU * 3_500.0 * i as f32 / FS).sin(),
                    2 => 1.0,
                    _ => if i % 997 == 0 { 1.0 } else { 0.0 },
                };
                let (l, r) = s.process_frame(x, -x * 0.7);
                assert!(l.is_finite() && r.is_finite() && l.abs() < 8.0 && r.abs() < 8.0, "{l} {r}");
            }
        }
        // NaN and junk.
        let mut s = hard();
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let (l, r) = s.process_frame(bad, bad);
            assert!(l.is_finite() && r.is_finite());
        }
        s.set_depth(f32::NAN);
        s.set_attack(9.0);
        s.set_low_cut(-5.0);
        s.set_mix(f32::INFINITY);
        assert!(s.process_frame(0.3, 0.3).0.is_finite());
        // A loud tone, then silence: the tail ends exactly.
        let mut s = hard();
        for x in sine(3_500.0, 0.5, 0.5) {
            s.process_frame(x, x);
        }
        let mut last = (1.0, 1.0);
        for _ in 0..(10.0 * FS) as usize {
            last = s.process_frame(0.0, 0.0);
        }
        assert_eq!(last, (0.0, 0.0));
        assert!(s.states_are_normal());
    }

    #[test]
    fn it_works_at_any_sample_rate_and_switches_off_the_bands_it_cannot_hold() {
        for rate in [22_050.0, 44_100.0, 96_000.0, 192_000.0] {
            let mut s = DewSoothe::new(rate);
            s.set_mode(true);
            s.set_depth(1.0);
            let mut seed = 4u32;
            for i in 0..(0.5 * rate) as usize {
                let x = 0.2 * (TAU * 3_500.0 * i as f32 / rate).sin() + 0.05 * noise(&mut seed);
                let (l, r) = s.process_frame(x, x);
                assert!(l.is_finite() && r.is_finite() && l.abs() < 4.0, "{rate}");
            }
            let mut r = [0.0f32; BANDS];
            s.band_reductions_db(&mut r);
            for i in 0..BANDS {
                if band_frequency(i) > 0.45 * rate {
                    assert_eq!(r[i], 0.0, "{rate}: band {i}");
                }
            }
        }
        let mut s = DewSoothe::new(48_000.0);
        s.process_frame(1.0, 1.0);
        s.set_sample_rate(96_000.0);
        assert_eq!(s.sample_rate(), 96_000.0);
        assert_eq!(s.process_frame(0.0, 0.0), (0.0, 0.0));
        s.set_sample_rate(f32::NAN);
        assert_eq!(s.sample_rate(), 48_000.0);
    }
}
