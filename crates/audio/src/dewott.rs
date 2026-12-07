#![forbid(unsafe_code)]
//! DewOTT: a three-band upward/downward compressor in the manner of Xfer's OTT ("over the top"), in pure `std` Rust.
//!
//! This is a clean-room implementation of the *idea* (three bands, each compressed both down from above a threshold
//! and up from below another, so everything is pulled towards the middle) with OTT's control set. It is not a
//! bit-exact clone: Xfer's thresholds, ratios and ballistics are not public, and the constants below
//! ([`DOWN_THRESHOLD_DB`], [`UP_THRESHOLD_DB`], [`DOWN_RATIO`], [`UP_RATIO`], the times) are this module's own,
//! chosen to be in the same spirit, and are meant to be tuned by ear.
//!
//! # Crossover (the maths)
//!
//! Two Linkwitz-Riley 4th-order splits, at [`LOW_MID_HZ`] (88.3 Hz) and [`MID_HIGH_HZ`] (2.5 kHz). An LR4 is two
//! Butterworth 2nd-order sections in series (Q = 1/√2, `k = √2`), −6 dB at the crossover, and its low and high
//! outputs are in phase. Each section is a zero-delay-feedback state-variable filter (Cytomic/Simper) in `f64`:
//!
//! ```text
//! g = tan(π·f/fs)     a1 = 1/(1 + g(g + k))    a2 = g·a1    a3 = g·a2
//! v3 = x − ic2        v1 = a1·ic1 + a2·v3      v2 = ic2 + a2·ic1 + a3·v3
//! ic1 = 2·v1 − ic1    ic2 = 2·v2 − ic2         low = v2      high = x − k·v1 − v2     allpass = x − 2k·v1
//! ```
//!
//! The first section of a split feeds both the low and the high path, so a split is three sections, not four.
//! `low + high` of an LR4 is a 2nd-order allpass of the crossover frequency, so the *mid/high* split (done on the
//! high output of the first split) has an allpass the low band never saw. The low band therefore goes through the
//! same allpass at [`MID_HIGH_HZ`] (the "phase compensation"), and then `low + mid + high` is exactly an allpass:
//! flat in magnitude, with the bands' phases lined up.
//!
//! # Compression (per band)
//!
//! A feed-forward detector (the band's mean square over both channels, one pole, 10/4/2 ms for low/mid/high) gives the
//! level `L` in dB. Two gain computers act on it, each in dB:
//!
//! ```text
//! down = −(L − T_down)·(1 − 1/R_down)   if L > T_down, else 0          (≤ 0)
//! up   = +(T_up − L)·(1 − 1/R_up)       if L < T_up, else 0            (≥ 0, capped at +30 dB, faded out below −90 dB)
//! ```
//!
//! each smoothed with its own attack and release (`down` attacks on a rise of level and releases slowly; `up`
//! attacks, that is gives boost back, quickly and rises slowly), the times scaled by the `time` param. The applied
//! gain is `depth · (downward·down + upward·up)` dB, then the band gain. The detector is linked over both channels,
//! so the stereo image does not move.
//!
//! The thresholds are of the *band's* level, and `in_gain` (±24 dB) moves the whole signal, detectors and all,
//! against them; so, as in the original, the input gain is the main way of driving the effect, and the output gain
//! brings the level back.
//!
//! # Real-time safety
//!
//! After [`DewOtt::new`] nothing allocates (the meter tap's [`Arc`] is made there) or locks; there is no clock; every
//! recursive state goes through [`flush`]. Gains that change (input, output, band, bypass, solo) are smoothed once per
//! [`CONTROL_BLOCK`] frames and moved in a straight line per sample.

use std::f64::consts::{PI, SQRT_2};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

/// Bands: low, mid, high.
pub const BANDS: usize = 3;
/// Values of the meter snapshot: per band (low, mid, high) the input level, the downward and the upward gain change.
pub const METER_VALUES: usize = 9;
/// Frames between control updates.
pub const CONTROL_BLOCK: usize = 32;
/// The crossover frequencies, Hz.
pub const LOW_MID_HZ: f64 = 88.3;
pub const MID_HIGH_HZ: f64 = 2500.0;
/// The band levels (dBFS, mean square of the band) above which the downward and below which the upward compression
/// works, per band. The two are 8 dB apart, so there is little left in between.
pub const DOWN_THRESHOLD_DB: [f32; BANDS] = [-26.0, -30.0, -34.0];
pub const UP_THRESHOLD_DB: [f32; BANDS] = [-34.0, -38.0, -42.0];
pub const DOWN_RATIO: f32 = 4.0;
pub const UP_RATIO: f32 = 3.0;
/// The most the upward compression lifts, dB.
pub const MAX_UP_DB: f32 = 30.0;

/// Detector time constants (ms) and the base ballistics (ms) per band, before the `time` scale.
const DETECTOR_MS: [f32; BANDS] = [10.0, 4.0, 2.0];
const DOWN_ATTACK_MS: [f32; BANDS] = [10.0, 4.0, 1.0];
const DOWN_RELEASE_MS: [f32; BANDS] = [150.0, 90.0, 40.0];
const UP_ATTACK_MS: [f32; BANDS] = [20.0, 10.0, 4.0];
const UP_RELEASE_MS: [f32; BANDS] = [250.0, 150.0, 80.0];
/// ln(10)/20: dB to the natural exponent of a gain.
const DB_TO_NEPER: f32 = 0.115_129_25;
/// Meter scales: the level spans 60 dB below full scale, the gain changes 24 dB.
const LEVEL_SPAN_DB: f32 = 60.0;
const GAIN_SPAN_DB: f32 = 24.0;

/// Below 1e-30 a state is silence, stored as 0, so a tail ends instead of circling as subnormal floats.
#[inline]
fn flush(x: f64) -> f64 {
    if x.abs() < 1e-30 { 0.0 } else { x }
}

#[inline]
fn flush32(x: f32) -> f32 {
    if x.abs() < 1e-18 { 0.0 } else { x }
}

#[inline]
fn sanitize(x: f32) -> f64 {
    if x.is_finite() { f64::from(x) } else { 0.0 }
}

/// dB to a linear gain.
#[inline]
fn db_to_gain(db: f32) -> f32 {
    (db * DB_TO_NEPER).exp()
}

// ---------------------------------------------------------------------------------------------------------------------
// Meters
// ---------------------------------------------------------------------------------------------------------------------

/// The meters' values, 0..=1, shared between the audio thread (which writes them) and the UI (which reads them): nine
/// relaxed atomics, no lock. Order: low, mid, high, each as (input level, downward change, upward change).
pub struct OttMeters {
    values: [AtomicU32; METER_VALUES],
}

impl OttMeters {
    pub fn new() -> Self {
        Self {
            values: std::array::from_fn(|_| AtomicU32::new(0)),
        }
    }

    fn store(&self, i: usize, v: f32) {
        self.values[i].store(v.to_bits(), Ordering::Relaxed);
    }

    pub fn read(&self, out: &mut [f32; METER_VALUES]) {
        for (v, a) in out.iter_mut().zip(&self.values) {
            *v = f32::from_bits(a.load(Ordering::Relaxed));
        }
    }
}

impl Default for OttMeters {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Crossover
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct SvfCoef {
    a1: f64,
    a2: f64,
    a3: f64,
    k: f64,
}

impl SvfCoef {
    /// A Butterworth 2nd-order section (`k = √2`) at `freq`.
    fn butterworth(freq: f64, fs: f64) -> Self {
        let g = (PI * freq.min(0.45 * fs) / fs).tan();
        let a1 = 1.0 / (1.0 + g * (g + SQRT_2));
        Self {
            a1,
            a2: g * a1,
            a3: g * g * a1,
            k: SQRT_2,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Svf {
    ic1: f64,
    ic2: f64,
}

impl Svf {
    /// One sample: the band-pass `v1` and the low-pass `v2`.
    #[inline]
    fn tick(&mut self, c: &SvfCoef, x: f64) -> (f64, f64) {
        let v3 = x - self.ic2;
        let v1 = c.a1 * self.ic1 + c.a2 * v3;
        let v2 = self.ic2 + c.a2 * self.ic1 + c.a3 * v3;
        self.ic1 = flush(2.0 * v1 - self.ic1);
        self.ic2 = flush(2.0 * v2 - self.ic2);
        (v1, v2)
    }

    #[inline]
    fn allpass(&mut self, c: &SvfCoef, x: f64) -> f64 {
        let (v1, _) = self.tick(c, x);
        x - 2.0 * c.k * v1
    }
}

/// One Linkwitz-Riley 4th-order split: the first section feeds the low and the high path.
#[derive(Clone, Copy, Debug, Default)]
struct Split {
    first: Svf,
    low: Svf,
    high: Svf,
}

impl Split {
    #[inline]
    fn process(&mut self, c: &SvfCoef, x: f64) -> (f64, f64) {
        let (b1, l1) = self.first.tick(c, x);
        let h1 = x - c.k * b1 - l1;
        let (_, low) = self.low.tick(c, l1);
        let (b3, l3) = self.high.tick(c, h1);
        (low, h1 - c.k * b3 - l3)
    }
}

/// One channel's three-band split: low | mid | high, the low band phase-compensated.
#[derive(Clone, Copy, Debug, Default)]
struct Crossover {
    low_mid: Split,
    mid_high: Split,
    compensation: Svf,
}

impl Crossover {
    #[inline]
    fn process(&mut self, c1: &SvfCoef, c2: &SvfCoef, x: f64) -> [f64; BANDS] {
        let (low, rest) = self.low_mid.process(c1, x);
        let (mid, high) = self.mid_high.process(c2, rest);
        [self.compensation.allpass(c2, low), mid, high]
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Parameters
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

    fn step(&mut self, coef: f32) {
        let d = self.target - self.value;
        if d.abs() < 1e-6 {
            self.value = self.target;
        } else {
            self.value += d * coef;
        }
    }
}

/// A gain that moves in a straight line over one control block.
#[derive(Clone, Copy, Debug, Default)]
struct Ramp {
    value: f32,
    step: f32,
}

impl Ramp {
    fn snap(&mut self, v: f32) {
        self.value = v;
        self.step = 0.0;
    }

    fn retarget(&mut self, target: f32) {
        self.step = (target - self.value) / CONTROL_BLOCK as f32;
    }

    #[inline]
    fn next(&mut self) -> f32 {
        let v = self.value;
        self.value += self.step;
        v
    }
}

/// The per-sample smoothing coefficients that depend on the sample rate and the `time` scale.
#[derive(Clone, Copy, Debug, Default)]
struct Ballistics {
    detector: [f32; BANDS],
    down_attack: [f32; BANDS],
    down_release: [f32; BANDS],
    up_attack: [f32; BANDS],
    up_release: [f32; BANDS],
}

fn one_pole(ms: f32, fs: f32) -> f32 {
    1.0 - (-1.0 / (fs * ms * 0.001)).exp()
}

// ---------------------------------------------------------------------------------------------------------------------
// The effect
// ---------------------------------------------------------------------------------------------------------------------

pub struct DewOtt {
    sample_rate: f32,
    param_coef: f32,

    depth: Smoothed,
    time: Smoothed,
    in_gain: Smoothed,
    out_gain: Smoothed,
    upward: Smoothed,
    downward: Smoothed,
    /// Band gains and threshold shifts, [low, mid, high].
    gain: [Smoothed; BANDS],
    thresh: [Smoothed; BANDS],
    bypass: [bool; BANDS],
    solo: [bool; BANDS],

    c_low_mid: SvfCoef,
    c_mid_high: SvfCoef,
    crossover: [Crossover; 2],
    ballistics: Ballistics,

    /// The detectors' mean squares and the smoothed gain changes (dB), per band.
    mean_square: [f64; BANDS],
    g_down: [f32; BANDS],
    g_up: [f32; BANDS],

    in_ramp: Ramp,
    out_ramp: Ramp,
    band_ramp: [Ramp; BANDS],
    /// 1 when the band's compression works, 0 when it is bypassed.
    active_ramp: [Ramp; BANDS],
    /// 1 when the band is heard, 0 when another band is soloed.
    audible_ramp: [Ramp; BANDS],

    // What the meters show: the last level and the applied gain changes.
    last_level: [f32; BANDS],
    last_down: [f32; BANDS],
    last_up: [f32; BANDS],
    meters: Arc<OttMeters>,
    block_pos: usize,
}

impl DewOtt {
    /// A new OTT: depth 100 %, time 100 %, every gain and threshold shift at 0 dB, both compressions at 100 %.
    pub fn new(sample_rate: f32) -> Self {
        let sample_rate = Self::valid_rate(sample_rate);
        let mut ott = Self {
            sample_rate,
            param_coef: 0.0,
            depth: Smoothed::new(1.0),
            time: Smoothed::new(0.5),
            in_gain: Smoothed::new(0.5),
            out_gain: Smoothed::new(0.5),
            upward: Smoothed::new(0.5),
            downward: Smoothed::new(0.5),
            gain: [Smoothed::new(0.5); BANDS],
            thresh: [Smoothed::new(0.5); BANDS],
            bypass: [false; BANDS],
            solo: [false; BANDS],
            c_low_mid: SvfCoef::butterworth(LOW_MID_HZ, 48_000.0),
            c_mid_high: SvfCoef::butterworth(MID_HIGH_HZ, 48_000.0),
            crossover: [Crossover::default(); 2],
            ballistics: Ballistics::default(),
            mean_square: [0.0; BANDS],
            g_down: [0.0; BANDS],
            g_up: [0.0; BANDS],
            in_ramp: Ramp::default(),
            out_ramp: Ramp::default(),
            band_ramp: [Ramp::default(); BANDS],
            active_ramp: [Ramp::default(); BANDS],
            audible_ramp: [Ramp::default(); BANDS],
            last_level: [0.0; BANDS],
            last_down: [0.0; BANDS],
            last_up: [0.0; BANDS],
            meters: Arc::new(OttMeters::new()),
            block_pos: 0,
        };
        ott.set_rate_coefficients();
        ott.reset();
        ott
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

    /// Changes the sample rate: the crossover and the smoothers are recomputed, every state cleared.
    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = Self::valid_rate(sample_rate);
        self.set_rate_coefficients();
        self.reset();
    }

    fn set_rate_coefficients(&mut self) {
        let fs = f64::from(self.sample_rate);
        self.c_low_mid = SvfCoef::butterworth(LOW_MID_HZ, fs);
        self.c_mid_high = SvfCoef::butterworth(MID_HIGH_HZ, fs);
        self.param_coef = 1.0 - (-(CONTROL_BLOCK as f32) / (self.sample_rate * 0.020)).exp();
    }

    /// Clears the detectors, the crossover and the gain smoothing and jumps every smoothed value to its target; the
    /// params stay.
    pub fn reset(&mut self) {
        for p in [
            &mut self.depth,
            &mut self.time,
            &mut self.in_gain,
            &mut self.out_gain,
            &mut self.upward,
            &mut self.downward,
        ] {
            p.snap();
        }
        for p in self.gain.iter_mut().chain(self.thresh.iter_mut()) {
            p.snap();
        }
        self.crossover = [Crossover::default(); 2];
        self.mean_square = [0.0; BANDS];
        self.g_down = [0.0; BANDS];
        self.g_up = [0.0; BANDS];
        self.last_level = [0.0; BANDS];
        self.last_down = [0.0; BANDS];
        self.last_up = [0.0; BANDS];
        self.block_pos = 0;
        self.update_ballistics();
        self.in_ramp.snap(db_to_gain(self.in_db()));
        self.out_ramp.snap(db_to_gain(self.out_db()));
        let any_solo = self.solo.iter().any(|&s| s);
        for b in 0..BANDS {
            self.band_ramp[b].snap(db_to_gain(Self::band_db(self.gain[b].value)));
            self.active_ramp[b].snap(if self.bypass[b] { 0.0 } else { 1.0 });
            self.audible_ramp[b].snap(if any_solo && !self.solo[b] { 0.0 } else { 1.0 });
        }
        for i in 0..METER_VALUES {
            self.meters.store(i, 0.0);
        }
    }

    // ---- parameters --------------------------------------------------------------------------------------------

    /// Depth, 0..=1 → 0 … 100 %: how much of the compression is applied.
    pub fn set_depth(&mut self, v: f32) {
        self.depth.set(v);
    }

    /// Time, 0..=1 → 10 % … 1000 % (logarithmic, ½ = 100 %): scales every attack and release.
    pub fn set_time(&mut self, v: f32) {
        self.time.set(v);
    }

    /// Input gain, ½ = 0 dB, −24 … +24 dB. It moves the whole signal, so also the detectors, against the thresholds.
    pub fn set_in_gain(&mut self, v: f32) {
        self.in_gain.set(v);
    }

    /// Output gain, ½ = 0 dB, −24 … +24 dB.
    pub fn set_out_gain(&mut self, v: f32) {
        self.out_gain.set(v);
    }

    /// Upward compression, ½ = 100 %, 0 … 200 %: lifts what is quiet.
    pub fn set_upward(&mut self, v: f32) {
        self.upward.set(v);
    }

    /// Downward compression, ½ = 100 %, 0 … 200 %: pushes down what is loud.
    pub fn set_downward(&mut self, v: f32) {
        self.downward.set(v);
    }

    /// Band gains, ½ = 0 dB, −18 … +18 dB.
    pub fn set_low_gain(&mut self, v: f32) {
        self.gain[0].set(v);
    }

    pub fn set_mid_gain(&mut self, v: f32) {
        self.gain[1].set(v);
    }

    pub fn set_high_gain(&mut self, v: f32) {
        self.gain[2].set(v);
    }

    /// Threshold shifts of the bands, ½ = 0 dB, −18 … +18 dB (moves both thresholds of the band).
    pub fn set_low_thresh(&mut self, v: f32) {
        self.thresh[0].set(v);
    }

    pub fn set_mid_thresh(&mut self, v: f32) {
        self.thresh[1].set(v);
    }

    pub fn set_high_thresh(&mut self, v: f32) {
        self.thresh[2].set(v);
    }

    /// A bypassed band is not compressed (it still passes, with its gain).
    pub fn set_low_bypass(&mut self, on: bool) {
        self.bypass[0] = on;
    }

    pub fn set_mid_bypass(&mut self, on: bool) {
        self.bypass[1] = on;
    }

    pub fn set_high_bypass(&mut self, on: bool) {
        self.bypass[2] = on;
    }

    /// With any solo on, only the soloed bands are heard.
    pub fn set_low_solo(&mut self, on: bool) {
        self.solo[0] = on;
    }

    pub fn set_mid_solo(&mut self, on: bool) {
        self.solo[1] = on;
    }

    pub fn set_high_solo(&mut self, on: bool) {
        self.solo[2] = on;
    }

    fn in_db(&self) -> f32 {
        (self.in_gain.value - 0.5) * 48.0
    }

    fn out_db(&self) -> f32 {
        (self.out_gain.value - 0.5) * 48.0
    }

    fn band_db(v: f32) -> f32 {
        (v - 0.5) * 36.0
    }

    fn update_ballistics(&mut self) {
        let fs = self.sample_rate;
        // 10 % … 1000 %, 100 % at the middle.
        let scale = 0.1 * 100f32.powf(self.time.value);
        for b in 0..BANDS {
            self.ballistics.detector[b] = one_pole(DETECTOR_MS[b], fs);
            self.ballistics.down_attack[b] = one_pole(DOWN_ATTACK_MS[b] * scale, fs);
            self.ballistics.down_release[b] = one_pole(DOWN_RELEASE_MS[b] * scale, fs);
            self.ballistics.up_attack[b] = one_pole(UP_ATTACK_MS[b] * scale, fs);
            self.ballistics.up_release[b] = one_pole(UP_RELEASE_MS[b] * scale, fs);
        }
    }

    // ---- control rate -------------------------------------------------------------------------------------------

    fn control_update(&mut self) {
        let c = self.param_coef;
        for p in [
            &mut self.depth,
            &mut self.time,
            &mut self.in_gain,
            &mut self.out_gain,
            &mut self.upward,
            &mut self.downward,
        ] {
            p.step(c);
        }
        for p in self.gain.iter_mut().chain(self.thresh.iter_mut()) {
            p.step(c);
        }
        self.update_ballistics();
        self.in_ramp.retarget(db_to_gain(self.in_db()));
        self.out_ramp.retarget(db_to_gain(self.out_db()));
        let any_solo = self.solo.iter().any(|&s| s);
        for b in 0..BANDS {
            self.band_ramp[b].retarget(db_to_gain(Self::band_db(self.gain[b].value)));
            self.active_ramp[b].retarget(if self.bypass[b] { 0.0 } else { 1.0 });
            self.audible_ramp[b].retarget(if any_solo && !self.solo[b] { 0.0 } else { 1.0 });
        }
        // The meters, from the last block.
        for b in 0..BANDS {
            let level = ((self.last_level[b] + LEVEL_SPAN_DB) / LEVEL_SPAN_DB).clamp(0.0, 1.0);
            let down = (-self.last_down[b] / GAIN_SPAN_DB).clamp(0.0, 1.0);
            let up = (self.last_up[b] / GAIN_SPAN_DB).clamp(0.0, 1.0);
            self.meters.store(b * 3, level);
            self.meters.store(b * 3 + 1, down);
            self.meters.store(b * 3 + 2, up);
        }
    }

    // ---- audio rate ---------------------------------------------------------------------------------------------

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

        let gain_in = f64::from(self.in_ramp.next());
        let (l, r) = (sanitize(in_l) * gain_in, sanitize(in_r) * gain_in);
        let bands_l = self.crossover[0].process(&self.c_low_mid, &self.c_mid_high, l);
        let bands_r = self.crossover[1].process(&self.c_low_mid, &self.c_mid_high, r);

        let depth = self.depth.value;
        let down_strength = self.downward.value * 2.0;
        let up_strength = self.upward.value * 2.0;
        let (mut sum_l, mut sum_r) = (0.0f64, 0.0f64);
        for b in 0..BANDS {
            // The detector: the band's mean square over both channels.
            let power = 0.5 * (bands_l[b] * bands_l[b] + bands_r[b] * bands_r[b]);
            let rise = f64::from(self.ballistics.detector[b]);
            self.mean_square[b] = flush(self.mean_square[b] + (power - self.mean_square[b]) * rise);
            let level = (10.0 * (self.mean_square[b] + 1e-20).log10()) as f32;
            self.last_level[b] = level;

            // The gain computers, in dB, with the band's threshold shift.
            let shift = Self::band_db(self.thresh[b].value);
            let (down_t, up_t) = (DOWN_THRESHOLD_DB[b] + shift, UP_THRESHOLD_DB[b] + shift);
            let target_down = if level > down_t {
                -(level - down_t) * (1.0 - 1.0 / DOWN_RATIO)
            } else {
                0.0
            };
            // Below -90 dB there is nothing to lift, only noise: the boost fades out between -70 and -90.
            let floor = ((level + 90.0) / 20.0).clamp(0.0, 1.0);
            let target_up = if level < up_t {
                ((up_t - level) * (1.0 - 1.0 / UP_RATIO)).min(MAX_UP_DB) * floor
            } else {
                0.0
            };
            let bl = &self.ballistics;
            let c_down = if target_down < self.g_down[b] { bl.down_attack[b] } else { bl.down_release[b] };
            self.g_down[b] = flush32(self.g_down[b] + (target_down - self.g_down[b]) * c_down);
            let c_up = if target_up < self.g_up[b] { bl.up_attack[b] } else { bl.up_release[b] };
            self.g_up[b] = flush32(self.g_up[b] + (target_up - self.g_up[b]) * c_up);

            let active = self.active_ramp[b].next();
            let applied_down = self.g_down[b] * down_strength * depth * active;
            let applied_up = self.g_up[b] * up_strength * depth * active;
            self.last_down[b] = applied_down;
            self.last_up[b] = applied_up;
            let gain = f64::from(db_to_gain((applied_down + applied_up).clamp(-60.0, 40.0)))
                * f64::from(self.band_ramp[b].next() * self.audible_ramp[b].next());
            sum_l += bands_l[b] * gain;
            sum_r += bands_r[b] * gain;
        }
        let gain_out = f64::from(self.out_ramp.next());
        (
            flush32((sum_l * gain_out) as f32),
            flush32((sum_r * gain_out) as f32),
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

    /// The nine meters, 0..=1, as of the last control block: for low, mid and high in turn the band's input level (60 dB
    /// below full scale to full scale), the downward gain change that is applied (0 … 24 dB) and the upward one
    /// (0 … 24 dB). From the thread that owns the effect; another thread reads [`Self::meter_tap`].
    pub fn meter_snapshot(&self, out: &mut [f32; METER_VALUES]) {
        self.meters.read(out);
    }

    /// The shared meters: clone once, read from the UI thread while the audio thread runs.
    pub fn meter_tap(&self) -> Arc<OttMeters> {
        Arc::clone(&self.meters)
    }
}

#[cfg(test)]
impl DewOtt {
    fn states_are_normal(&self) -> bool {
        let normal = |x: f64| x == 0.0 || x.abs() >= 1e-30;
        let svfs = self.crossover.iter().flat_map(|c| {
            [c.low_mid.first, c.low_mid.low, c.low_mid.high, c.mid_high.first, c.mid_high.low, c.mid_high.high, c.compensation]
        });
        svfs.into_iter().all(|s| normal(s.ic1) && normal(s.ic2)) && self.mean_square.iter().all(|&x| normal(x))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    const FS: f32 = 48_000.0;

    /// The RMS of a sine of `freq` and peak `amp` through the effect, measured over the last `tail` seconds of `seconds`.
    fn sine_rms(ott: &mut DewOtt, freq: f32, amp: f32, seconds: f32, tail: f32) -> f32 {
        let n = (seconds * FS) as usize;
        let from = n - (tail * FS) as usize;
        let mut sum = 0.0f64;
        for i in 0..n {
            let x = amp * (TAU * freq * i as f32 / FS).sin();
            let (l, _) = ott.process_frame(x, x);
            if i >= from {
                sum += f64::from(l) * f64::from(l);
            }
        }
        (sum / (n - from) as f64).sqrt() as f32
    }

    fn rms_of(amp: f32) -> f32 {
        amp / std::f32::consts::SQRT_2
    }

    fn db(ratio: f32) -> f32 {
        20.0 * ratio.log10()
    }

    fn transparent() -> DewOtt {
        let mut ott = DewOtt::new(FS);
        ott.set_depth(0.0);
        ott.reset();
        ott
    }

    #[test]
    fn with_no_depth_the_bands_add_up_to_an_allpass() {
        // An impulse through the three bands: flat magnitude means the energy of the response is the impulse's.
        let mut ott = transparent();
        let mut energy = 0.0f64;
        for i in 0..(2.0 * FS) as usize {
            let x = if i == 0 { 1.0 } else { 0.0 };
            let (l, r) = ott.process_frame(x, x);
            energy += f64::from(l) * f64::from(l);
            assert_eq!(l, r);
        }
        assert!((energy - 1.0).abs() < 1e-3, "{energy}");
        // And noise keeps its level.
        let mut ott = transparent();
        let mut seed = 0x1234_5678u32;
        let (mut e_in, mut e_out) = (0.0f64, 0.0f64);
        for i in 0..(3.0 * FS) as usize {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let x = (seed as f32 / u32::MAX as f32 - 0.5) * 0.5;
            let (l, _) = ott.process_frame(x, x);
            if i > 48_000 {
                e_in += f64::from(x) * f64::from(x);
                e_out += f64::from(l) * f64::from(l);
            }
        }
        assert!((e_out / e_in - 1.0).abs() < 0.02, "{}", e_out / e_in);
    }

    #[test]
    fn the_bands_split_where_they_should() {
        // Solo one band and a tone far from it is gone, a tone inside it is not (depth 0 keeps it a plain split).
        let level = |solo: usize, freq: f32| {
            let mut ott = transparent();
            match solo {
                0 => ott.set_low_solo(true),
                1 => ott.set_mid_solo(true),
                _ => ott.set_high_solo(true),
            }
            ott.reset();
            sine_rms(&mut ott, freq, 0.5, 1.0, 0.3) / rms_of(0.5)
        };
        assert!(level(0, 40.0) > 0.95);
        assert!(level(0, 8_000.0) < 0.01);
        assert!(level(1, 700.0) > 0.95);
        assert!(level(1, 20.0) < 0.02 && level(1, 12_000.0) < 0.02);
        assert!(level(2, 10_000.0) > 0.95);
        assert!(level(2, 200.0) < 0.01);
        // At a crossover a band is 6 dB down (LR4).
        assert!((db(level(0, 88.3)) + 6.0).abs() < 0.5);
        assert!((db(level(2, 2_500.0)) + 6.0).abs() < 0.5);
    }

    #[test]
    fn solo_picks_bands_and_several_solos_add() {
        let mut ott = transparent();
        ott.set_low_solo(true);
        ott.set_high_solo(true);
        ott.reset();
        // A tone in the mid band is gone, those in the low and high are not.
        assert!(sine_rms(&mut ott, 700.0, 0.5, 1.0, 0.3) / rms_of(0.5) < 0.02);
        let mut ott = transparent();
        ott.set_low_solo(true);
        ott.set_high_solo(true);
        ott.reset();
        assert!(sine_rms(&mut ott, 10_000.0, 0.5, 1.0, 0.3) / rms_of(0.5) > 0.95);
    }

    #[test]
    fn the_gains_and_thresholds_are_in_decibels_around_the_middle() {
        let gain = |set: &dyn Fn(&mut DewOtt), freq: f32| {
            let mut ott = transparent();
            set(&mut ott);
            ott.reset();
            db(sine_rms(&mut ott, freq, 0.1, 1.0, 0.3) / rms_of(0.1))
        };
        assert!((gain(&|o: &mut DewOtt| o.set_in_gain(0.75), 1_000.0) - 12.0).abs() < 0.2);
        assert!((gain(&|o: &mut DewOtt| o.set_out_gain(0.25), 1_000.0) + 12.0).abs() < 0.2);
        assert!((gain(&|o: &mut DewOtt| o.set_mid_gain(0.75), 1_000.0) - 12.0).abs() < 0.3);
        assert!((gain(&|o: &mut DewOtt| o.set_low_gain(1.0), 40.0) - 18.0).abs() < 0.3);
        assert!((gain(&|o: &mut DewOtt| o.set_high_gain(0.0), 10_000.0) + 18.0).abs() < 0.3);
        // The other bands' gains leave a tone alone.
        assert!(gain(&|o: &mut DewOtt| o.set_low_gain(1.0), 10_000.0).abs() < 0.3);
        // A threshold shift only matters to the compression.
        assert!(gain(&|o: &mut DewOtt| o.set_mid_thresh(1.0), 1_000.0).abs() < 0.1);
    }

    #[test]
    fn it_pushes_the_loud_down_and_the_quiet_up() {
        let mut loud = DewOtt::new(FS);
        let loud_out = sine_rms(&mut loud, 1_000.0, 0.5, 2.0, 0.3);
        // -9 dBFS rms is 21 dB over the mid threshold (-30): about 15 dB of reduction at 4:1.
        assert!(db(loud_out / rms_of(0.5)) < -8.0, "{}", db(loud_out / rms_of(0.5)));
        let mut quiet = DewOtt::new(FS);
        let out = sine_rms(&mut quiet, 1_000.0, 0.005, 3.0, 0.3);
        assert!(db(out / rms_of(0.005)) > 3.0, "{}", db(out / rms_of(0.005)));
        // The two strengths work separately.
        let mut no_down = DewOtt::new(FS);
        no_down.set_downward(0.0);
        no_down.reset();
        assert!(db(sine_rms(&mut no_down, 1_000.0, 0.5, 2.0, 0.3) / rms_of(0.5)).abs() < 0.3);
        let mut no_up = DewOtt::new(FS);
        no_up.set_upward(0.0);
        no_up.reset();
        assert!(db(sine_rms(&mut no_up, 1_000.0, 0.005, 3.0, 0.3) / rms_of(0.005)).abs() < 0.3);
        // Double strength reduces more than single.
        let mut strong = DewOtt::new(FS);
        strong.set_downward(1.0);
        strong.reset();
        assert!(sine_rms(&mut strong, 1_000.0, 0.5, 2.0, 0.3) < 0.7 * loud_out);
    }

    #[test]
    fn depth_scales_the_compression_and_zero_is_transparent() {
        let reduction = |depth: f32| {
            let mut ott = DewOtt::new(FS);
            ott.set_depth(depth);
            ott.reset();
            db(sine_rms(&mut ott, 1_000.0, 0.5, 2.0, 0.3) / rms_of(0.5))
        };
        let (zero, half, full) = (reduction(0.0), reduction(0.5), reduction(1.0));
        assert!(zero.abs() < 0.1, "{zero}");
        assert!((half / full - 0.5).abs() < 0.1, "{half} {full}");
    }

    #[test]
    fn bypassed_bands_are_not_compressed() {
        let mut ott = DewOtt::new(FS);
        ott.set_mid_bypass(true);
        ott.reset();
        assert!(db(sine_rms(&mut ott, 1_000.0, 0.5, 2.0, 0.3) / rms_of(0.5)).abs() < 0.3);
        // The others still are.
        let mut ott = DewOtt::new(FS);
        ott.set_mid_bypass(true);
        ott.reset();
        assert!(db(sine_rms(&mut ott, 10_000.0, 0.5, 2.0, 0.3) / rms_of(0.5)) < -5.0);
        // Toggling in the middle of a note does not click.
        let mut ott = DewOtt::new(FS);
        let mut last = 0.0f32;
        let mut biggest = 0.0f32;
        for i in 0..(1.5 * FS) as usize {
            if i == FS as usize {
                ott.set_mid_bypass(true);
            }
            let x = 0.1 * (TAU * 1_000.0 * i as f32 / FS).sin();
            let (y, _) = ott.process_frame(x, x);
            if i > 24_000 {
                biggest = biggest.max((y - last).abs());
            }
            last = y;
        }
        assert!(biggest < 0.1, "{biggest}");
    }

    #[test]
    fn the_time_param_scales_the_release() {
        // A loud burst, then a steady quiet tone: with a long release the band is still ducked 150 ms later.
        let recovery = |time: f32| {
            let mut ott = DewOtt::new(FS);
            ott.set_time(time);
            ott.set_upward(0.0);
            ott.reset();
            for i in 0..(0.5 * FS) as usize {
                let x = 0.6 * (TAU * 1_000.0 * i as f32 / FS).sin();
                ott.process_frame(x, x);
            }
            let mut sum = 0.0f64;
            let n = (0.1 * FS) as usize;
            for i in 0..(0.25 * FS) as usize {
                let x = 0.05 * (TAU * 1_000.0 * i as f32 / FS).sin();
                let (l, _) = ott.process_frame(x, x);
                if i >= (0.15 * FS) as usize && i < (0.15 * FS) as usize + n {
                    sum += f64::from(l) * f64::from(l);
                }
            }
            (sum / n as f64).sqrt() as f32
        };
        assert!(recovery(0.0) > 1.5 * recovery(1.0), "{} {}", recovery(0.0), recovery(1.0));
    }

    #[test]
    fn the_meters_follow_the_signal() {
        let mut ott = DewOtt::new(FS);
        let mut m = [0.0f32; METER_VALUES];
        ott.meter_snapshot(&mut m);
        assert!(m.iter().all(|&v| v == 0.0));
        for i in 0..(1.5 * FS) as usize {
            let x = 0.5 * (TAU * 1_000.0 * i as f32 / FS).sin();
            ott.process_frame(x, x);
        }
        ott.meter_snapshot(&mut m);
        assert!(m.iter().all(|v| (0.0..=1.0).contains(v)));
        // The tone is in the mid band: its level and its downward change show, the low and high bands see next to nothing.
        assert!(m[3] > 0.5 && m[4] > 0.3, "{m:?}");
        assert!(m[0] < 0.1 && m[1] == 0.0 && m[2] == 0.0, "{m:?}");
        // The high band hears the tone 32 dB down, still under its downward threshold.
        assert!(m[7] == 0.0, "{m:?}");
        // The tap sees the same numbers.
        let mut again = [0.0f32; METER_VALUES];
        ott.meter_tap().read(&mut again);
        assert_eq!(m, again);
        // A quiet tone shows upward change.
        let mut quiet = DewOtt::new(FS);
        for i in 0..(2.0 * FS) as usize {
            let x = 0.004 * (TAU * 1_000.0 * i as f32 / FS).sin();
            quiet.process_frame(x, x);
        }
        quiet.meter_snapshot(&mut m);
        assert!(m[5] > 0.05 && m[4] == 0.0, "{m:?}");
    }

    #[test]
    fn changing_a_param_does_not_click() {
        let mut ott = transparent();
        let mut last = 0.0f32;
        let mut biggest = 0.0f32;
        for i in 0..(1.0 * FS) as usize {
            if i == 24_000 {
                ott.set_in_gain(0.75);
                ott.set_mid_gain(0.2);
                ott.set_out_gain(0.6);
            }
            let x = 0.1 * (TAU * 1_000.0 * i as f32 / FS).sin();
            let (y, _) = ott.process_frame(x, x);
            if i > 4_800 {
                biggest = biggest.max((y - last).abs());
            }
            last = y;
        }
        // 0.1·4·2π·1000/48000 is 0.052 per sample at most; a step would be a jump of the amplitude (0.3).
        assert!(biggest < 0.1, "{biggest}");
    }

    #[test]
    fn it_survives_nonsense_and_extremes() {
        let mut ott = DewOtt::new(FS);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let (l, r) = ott.process_frame(bad, bad);
            assert!(l.is_finite() && r.is_finite());
        }
        ott.set_depth(f32::NAN);
        ott.set_time(9.0);
        ott.set_in_gain(-3.0);
        ott.set_upward(1.0);
        ott.set_downward(1.0);
        ott.set_low_gain(1.0);
        ott.set_mid_gain(1.0);
        ott.set_high_gain(1.0);
        let mut seed = 77u32;
        for i in 0..(3.0 * FS) as usize {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let x = (seed as f32 / u32::MAX as f32 - 0.5) * if i % 20_000 < 400 { 2.0 } else { 0.001 };
            let (l, r) = ott.process_frame(x, -x);
            assert!(l.is_finite() && r.is_finite());
        }
        assert!(ott.states_are_normal());
    }

    #[test]
    fn the_tail_ends_in_exact_zeros_without_subnormals() {
        let mut ott = DewOtt::new(FS);
        for i in 0..(0.5 * FS) as usize {
            let x = 0.5 * (TAU * 120.0 * i as f32 / FS).sin();
            ott.process_frame(x, x);
        }
        let mut last = (1.0, 1.0);
        for _ in 0..8 {
            for _ in 0..FS as usize {
                last = ott.process_frame(0.0, 0.0);
            }
            assert!(ott.states_are_normal());
        }
        // The upward compression of silence stays silent: nothing is lifted out of nothing.
        assert_eq!(last, (0.0, 0.0));
    }

    #[test]
    fn it_works_at_any_sample_rate_and_can_change_it() {
        for rate in [22_050.0, 44_100.0, 48_000.0, 96_000.0, 192_000.0] {
            let mut ott = DewOtt::new(rate);
            let mut sum = 0.0f64;
            let n = (1.0 * rate) as usize;
            for i in 0..n {
                let x = 0.3 * (TAU * 1_000.0 * i as f32 / rate).sin();
                let (l, r) = ott.process_frame(x, x);
                assert!(l.is_finite() && r.is_finite(), "{rate}");
                if i > n / 2 {
                    sum += f64::from(l) * f64::from(l);
                }
            }
            assert!(sum > 0.0, "{rate}");
        }
        let mut ott = DewOtt::new(48_000.0);
        ott.process_frame(1.0, 1.0);
        ott.set_sample_rate(96_000.0);
        assert_eq!(ott.sample_rate(), 96_000.0);
        assert_eq!(ott.process_frame(0.0, 0.0), (0.0, 0.0));
        ott.set_sample_rate(f32::NAN);
        assert_eq!(ott.sample_rate(), 48_000.0);
    }

    #[test]
    fn a_block_is_the_same_as_its_frames() {
        let make = || {
            let mut o = DewOtt::new(FS);
            o.set_in_gain(0.7);
            o.set_low_gain(0.6);
            o.set_high_thresh(0.3);
            o.set_time(0.3);
            o.set_mid_bypass(true);
            o
        };
        let input: Vec<(f32, f32)> = (0..9_000)
            .map(|i| (0.4 * (i as f32 * 0.07).sin(), 0.3 * (i as f32 * 0.011).sin()))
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
