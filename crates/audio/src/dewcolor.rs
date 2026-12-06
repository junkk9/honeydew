#![forbid(unsafe_code)]
//! DewColor: a bank of up to 84 tuned resonators that colours a signal with the notes of a scale (the idea behind
//! Xfer's Chroma, for colour bass), in pure `std` Rust.
//!
//! # Signal flow
//!
//! ```text
//!            ┌──────────── transient / envelope followers (mid) ───────────┐
//!  in ──┬────┴─► body gain  cos(color·π/2) + (1 − cos)·transient ─┐        │
//!       │                                                         ▼        ▼
//!       └─► resonator bank (L, R) ─► DC block ─► gain ─► duck ─► soft clip ─► + ─► dry/wet ─► out
//!             ▲ tuned to the scale's notes, every octave, 55 Hz … 14 kHz
//! ```
//!
//! # The resonator (the maths)
//!
//! Each resonator is a zero-delay-feedback (topology-preserving transform) state-variable filter (Cytomic/Simper):
//!
//! ```text
//! g = tan(π·fc/fs)        k = 1/Q          a1 = 1/(1 + g(g + k))    a2 = g·a1    a3 = g·a2
//! v3 = x − ic2
//! v1 = a1·ic1 + a2·v3                       (band pass, peak gain 1/k at fc)
//! v2 = ic2 + a2·ic1 + a3·v3                 (low pass, DC gain 1, peak gain 1/k, 90° behind v1 at fc)
//! ic1 = 2·v1 − ic1        ic2 = 2·v2 − ic2
//! ```
//!
//! It stays stable and click-free when `g` and `k` change every block, which is why the resonators can glide in
//! pitch. `k·v1` is a unity-peak band pass and `k·v2` its quadrature twin; `cosφ·k·v1 + sinφ·k·v2` is the same
//! resonance with its phase at the centre rotated by φ (used for the stereo spread).
//!
//! ## Ring time
//!
//! The decay param sets the 60 dB ring time T60 of a resonator, 15 ms … 1.5 s (exponential). The poles of the bilinear
//! transformed filter have magnitude `r = √((1 + g² − g·k) / (1 + g² + g·k))` per sample, and `r^(T60·fs) = 10⁻³` gives
//!
//! ```text
//! k = tanh(ln 1000 / (T60·fs)) · (1 + g²) / g
//! ```
//!
//! exactly. The textbook `Q = π·f·T60 / ln 1000` is its small-`g` limit and rings up to 16 dB too long at 4 kHz and
//! above, where the warping of the bilinear transform is large; the formula above hits −60 dB over T60 from 20 Hz to
//! 14 kHz. `k` is limited to `[1/30000, 2]` (Q from 0.5 to 30000).
//!
//! ## Spectral tilt and damping
//!
//! With `spectral` s in 0..=1 a resonator at f Hz gets
//! * a gain `(f/1 kHz)^(2s − 1)`: ±6 dB per octave, bright at 1, dark at 0, flat at ½;
//! * a ring time `T60·(f/1 kHz)^(−0.9(1 − s))`: the higher resonators die sooner as `spectral` falls.
//!
//! ## Colour: morphing instead of stacking
//!
//! Dry body and resonators are cross-faded with complementary gains `cos(c·π/2)` and `sin(c·π/2)` (equal power), so the
//! two never pile up into mud. The dry *transients* are let through: a fast and a slow envelope follower on the mid
//! signal give `trans` ∈ 0..=1 (1 on an onset, 0 on sustained material) and the body gain is
//! `cos + (1 − cos)·trans`: at full colour only the attack of the dry signal remains, the body is the resonators'.
//! The resonators duck by up to 35 % × colour on the same onsets, so the attack stays in front.
//!
//! ## Level
//!
//! A bank's level depends on its note count, on the ring times and on how well the input matches its notes. The wet
//! signal's RMS is therefore matched to the input's by a slow auto-gain (250 ms), held while the input is silent so a
//! tail is not pumped up, limited to −14 … +21.6 dB, and the result passes a soft clip (knee at 0.75, asymptote at 1).
//!
//! ## Pitch shift
//!
//! `shift` 0..=1 is −24 … +24 semitones around ½. *Smooth*: every resonator is moved by the same ratio, continuously
//! (a formant-style shift that leaves the scale). *Quantized*: the whole bank moves by whole scale degrees (the shift
//! in octaves × the number of notes of the scale, rounded), so it stays in the scale. Resonators glide to a new
//! frequency over about 6 ms, so a jump is not a click.
//!
//! # Real-time safety
//!
//! Nothing here allocates or locks after [`DewColor::new`]: all state is in fixed arrays, [`DewColor::process_block`]
//! and [`DewColor::process_frame`] only do arithmetic. Every recursive state goes through [`flush`] (below 1e-30 is
//! 0), so a decaying tail never reaches subnormal floats, which cost up to 100× on ARM. When nothing rings and nothing
//! comes in (or colour or mix is 0) the bank sleeps and costs nothing; a first sample above −140 dB wakes it.
//!
//! The live spectrum is published through [`SpectrumTap`], 48 relaxed atomics the audio thread writes and any other
//! thread may read.

use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

/// Resonators in the bank, at most.
pub const MAX_RESONATORS: usize = 84;
/// Bands of the spectrum analyser, log-spaced over 55 Hz … 14 kHz (about two semitones each).
pub const SPECTRUM_BANDS: usize = 48;
/// Frames between control updates (parameter smoothing, retuning, gains): 0.67 ms at 48 kHz.
pub const CONTROL_BLOCK: usize = 32;
/// The lowest note of the bank: A1, 55 Hz.
pub const BANK_LOW_MIDI: i32 = 33;
/// The highest resonator frequency.
pub const BANK_HIGH_HZ: f32 = 14_000.0;

/// log2 of 440 Hz.
const LF_A4: f32 = 8.781_36;
/// log2 of 55 Hz: the analyser's lowest edge.
const LF_LO: f32 = 5.781_36;
/// log2(14000 / 55): the analyser's span in octaves.
const LF_SPAN: f32 = 7.991_78;
/// log2 of 1 kHz: the pivot of tilt and damping.
const LF_1K: f32 = 9.965_784;

/// Ring time at `decay` 0 and 1, seconds.
const T60_MIN: f32 = 0.015;
const T60_MAX: f32 = 1.5;
const LN_1000: f32 = 6.907_755;
/// The damping `k = 1/Q` of a resonator stays in this range.
const K_MIN: f32 = 1.0 / 30_000.0;
const K_MAX: f32 = 2.0;
/// Resonators below this and above 0.45·fs are silent.
const MIN_HZ: f32 = 20.0;
/// How far the left and right resonators are detuned at `spread` 1, in octaves (24 cents either way).
const MAX_DETUNE_OCT: f32 = 0.02;
/// How far their phase is rotated at `spread` 1.
const MAX_PHASE: f32 = FRAC_PI_4;

/// Below this input peak (−140 dB) the input counts as silence, above it wakes a sleeping bank.
const WAKE_LEVEL: f32 = 1e-7;
/// A bank whose resonators hold less power than this (−130 dB) has rung out.
const TAIL_POWER: f32 = 1e-13;
/// Silent control blocks before the bank sleeps.
const SLEEP_BLOCKS: u32 = 4;
/// Control blocks between spectrum updates (about 11 ms at 48 kHz).
const SPECTRUM_PERIOD: u32 = 16;
/// The analyser's fall per update: 0.85, about 65 ms.
const SPECTRUM_FALL: f32 = 0.85;

/// Below 1e-30 (−600 dB) a recursive state is silence, stored as 0, so a tail ends instead of circling as subnormal
/// floats.
#[inline]
fn flush(x: f32) -> f32 {
    if x.abs() < 1e-30 { 0.0 } else { x }
}

#[inline]
fn sanitize(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

/// tanh for x ≥ 0 (a Padé form, within 2 % and exactly 1 from x = 3).
#[inline]
fn tanh_pos(x: f32) -> f32 {
    if x >= 3.0 {
        1.0
    } else {
        x * (27.0 + x * x) / (27.0 + 9.0 * x * x)
    }
}

/// Passes up to ±0.75 untouched, then bends smoothly towards ±1.
#[inline]
fn soft_clip(x: f32) -> f32 {
    const KNEE: f32 = 0.75;
    let a = x.abs();
    if a <= KNEE {
        x
    } else {
        (KNEE + (1.0 - KNEE) * tanh_pos((a - KNEE) / (1.0 - KNEE))).copysign(x)
    }
}

/// `k = 1/Q` for a ring time: `tanh_delta` is tanh(ln 1000 / (T60·fs)), `g` is tan(π·fc/fs). See the module docs.
#[inline]
fn damping(tanh_delta: f32, g: f32) -> f32 {
    (tanh_delta * (1.0 + g * g) / g).clamp(K_MIN, K_MAX)
}

#[inline]
fn midi_to_hz(midi: i32) -> f32 {
    440.0 * ((midi - 69) as f32 / 12.0).exp2()
}

// ---------------------------------------------------------------------------------------------------------------------
// Scales
// ---------------------------------------------------------------------------------------------------------------------

/// The scales, as the `scale: u8` setter numbers them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Scale {
    Major = 0,
    Minor = 1,
    Dorian = 2,
    Phrygian = 3,
    Lydian = 4,
    Mixolydian = 5,
    PentatonicMinor = 6,
    WholeTone = 7,
    /// The notes of the custom mask, whatever the root.
    Custom = 8,
}

pub const SCALE_COUNT: usize = 9;

impl Scale {
    pub const NAMES: [&'static str; SCALE_COUNT] = [
        "Major",
        "Minor",
        "Dorian",
        "Phrygian",
        "Lydian",
        "Mixolydian",
        "Pentatonic Minor",
        "Whole Tone",
        "Custom",
    ];

    /// The scale numbered `index`; anything past the last is [`Scale::Custom`].
    pub fn from_index(index: u8) -> Self {
        match index {
            0 => Self::Major,
            1 => Self::Minor,
            2 => Self::Dorian,
            3 => Self::Phrygian,
            4 => Self::Lydian,
            5 => Self::Mixolydian,
            6 => Self::PentatonicMinor,
            7 => Self::WholeTone,
            _ => Self::Custom,
        }
    }

    /// The semitones above the root; none for the custom scale.
    fn intervals(self) -> &'static [u8] {
        match self {
            Self::Major => &[0, 2, 4, 5, 7, 9, 11],
            Self::Minor => &[0, 2, 3, 5, 7, 8, 10],
            Self::Dorian => &[0, 2, 3, 5, 7, 9, 10],
            Self::Phrygian => &[0, 1, 3, 5, 7, 8, 10],
            Self::Lydian => &[0, 2, 4, 6, 7, 9, 11],
            Self::Mixolydian => &[0, 2, 4, 5, 7, 9, 10],
            Self::PentatonicMinor => &[0, 3, 5, 7, 10],
            Self::WholeTone => &[0, 2, 4, 6, 8, 10],
            Self::Custom => &[],
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Spectrum tap
// ---------------------------------------------------------------------------------------------------------------------

/// The analyser's bands, 0..=1, shared between the audio thread (which writes them) and the UI (which reads them): 48
/// relaxed atomics, no lock, no allocation. A reader may see some bands of one update and some of the next, which an
/// analyser does not mind.
pub struct SpectrumTap {
    bands: [AtomicU32; SPECTRUM_BANDS],
}

impl SpectrumTap {
    pub fn new() -> Self {
        Self {
            bands: std::array::from_fn(|_| AtomicU32::new(0)),
        }
    }

    fn store(&self, band: usize, level: f32) {
        self.bands[band].store(level.to_bits(), Ordering::Relaxed);
    }

    /// The bands' levels, 0..=1.
    pub fn read(&self, out: &mut [f32; SPECTRUM_BANDS]) {
        for (level, band) in out.iter_mut().zip(&self.bands) {
            *level = f32::from_bits(band.load(Ordering::Relaxed));
        }
    }
}

impl Default for SpectrumTap {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Small building blocks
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

    /// One block's step towards the target; whether the value moved.
    fn step(&mut self, coef: f32) -> bool {
        let d = self.target - self.value;
        if d == 0.0 {
            return false;
        }
        if d.abs() < 1e-5 {
            self.value = self.target;
        } else {
            self.value += d * coef;
        }
        true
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

/// A one-pole DC blocker (about 20 Hz).
#[derive(Clone, Copy, Debug, Default)]
struct DcBlock {
    x1: f32,
    y1: f32,
}

impl DcBlock {
    #[inline]
    fn process(&mut self, x: f32, r: f32) -> f32 {
        let y = x - self.x1 + r * self.y1;
        self.x1 = flush(x);
        self.y1 = flush(y);
        y
    }
}

/// The smoothing coefficients, for one sample rate.
#[derive(Clone, Copy, Debug)]
struct Coefs {
    /// Per block: parameter smoothing (20 ms), resonator glide (6 ms), auto-gain (250 ms).
    param: f32,
    glide: f32,
    auto: f32,
    /// Per sample: the fast and slow envelope followers, the transient's release, the RMS followers, the resonator
    /// energy trackers.
    fast_att: f32,
    fast_rel: f32,
    slow_att: f32,
    slow_rel: f32,
    trans_rel: f32,
    power: f32,
    energy: f32,
    /// The DC blocker's pole.
    dc_r: f32,
}

impl Coefs {
    fn new(fs: f32) -> Self {
        let per_sample = |tau: f32| 1.0 - (-1.0 / (fs * tau)).exp();
        let per_block = |tau: f32| 1.0 - (-(CONTROL_BLOCK as f32) / (fs * tau)).exp();
        Self {
            param: per_block(0.020),
            glide: per_block(0.006),
            auto: per_block(0.25),
            fast_att: per_sample(0.0003),
            fast_rel: per_sample(0.006),
            slow_att: per_sample(0.008),
            slow_rel: per_sample(0.06),
            trans_rel: per_sample(0.012),
            power: per_sample(0.1),
            energy: per_sample(0.04),
            dc_r: 1.0 - TAU * 20.0 / fs,
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The bank
// ---------------------------------------------------------------------------------------------------------------------

/// The resonators, structure-of-arrays. Index `[channel][resonator]`, channel 0 left, 1 right.
struct Bank {
    count: usize,
    /// log2 of each resonator's frequency from the scale alone (and the scale-step shift), Hz.
    base_lf: [f32; MAX_RESONATORS],
    /// log2 of its frequency now: the target (base plus the smooth shift) after the glide.
    lf: [f32; MAX_RESONATORS],
    a1: [[f32; MAX_RESONATORS]; 2],
    a2: [[f32; MAX_RESONATORS]; 2],
    a3: [[f32; MAX_RESONATORS]; 2],
    /// The output weights of the band-pass and low-pass taps.
    c_bp: [[f32; MAX_RESONATORS]; 2],
    c_lp: [[f32; MAX_RESONATORS]; 2],
    ic1: [[f32; MAX_RESONATORS]; 2],
    ic2: [[f32; MAX_RESONATORS]; 2],
    /// Each resonator's output power, smoothed (for the analyser and the sleep test).
    energy: [f32; MAX_RESONATORS],
}

impl Bank {
    fn new() -> Self {
        Self {
            count: 0,
            base_lf: [0.0; MAX_RESONATORS],
            lf: [0.0; MAX_RESONATORS],
            a1: [[0.0; MAX_RESONATORS]; 2],
            a2: [[0.0; MAX_RESONATORS]; 2],
            a3: [[0.0; MAX_RESONATORS]; 2],
            c_bp: [[0.0; MAX_RESONATORS]; 2],
            c_lp: [[0.0; MAX_RESONATORS]; 2],
            ic1: [[0.0; MAX_RESONATORS]; 2],
            ic2: [[0.0; MAX_RESONATORS]; 2],
            energy: [0.0; MAX_RESONATORS],
        }
    }

    /// Silences every resonator.
    fn clear(&mut self) {
        self.ic1 = [[0.0; MAX_RESONATORS]; 2];
        self.ic2 = [[0.0; MAX_RESONATORS]; 2];
        self.energy = [0.0; MAX_RESONATORS];
    }

    /// Silences resonator `i`.
    fn clear_one(&mut self, i: usize) {
        for ch in 0..2 {
            self.ic1[ch][i] = 0.0;
            self.ic2[ch][i] = 0.0;
        }
        self.energy[i] = 0.0;
    }

    /// Runs one sample of channel `ch` through every resonator and returns their weighted sum.
    #[inline]
    fn tick(&mut self, ch: usize, x: f32, energy_coef: f32) -> f32 {
        let n = self.count;
        let (a1, a2, a3) = (&self.a1[ch][..n], &self.a2[ch][..n], &self.a3[ch][..n]);
        let (c_bp, c_lp) = (&self.c_bp[ch][..n], &self.c_lp[ch][..n]);
        let (ic1, ic2) = (&mut self.ic1[ch][..n], &mut self.ic2[ch][..n]);
        let energy = &mut self.energy[..n];
        let mut sum = 0.0f32;
        for i in 0..n {
            let v3 = x - ic2[i];
            let v1 = a1[i] * ic1[i] + a2[i] * v3;
            let v2 = ic2[i] + a2[i] * ic1[i] + a3[i] * v3;
            ic1[i] = flush(2.0 * v1 - ic1[i]);
            ic2[i] = flush(2.0 * v2 - ic2[i]);
            let y = c_bp[i] * v1 + c_lp[i] * v2;
            sum += y;
            energy[i] = flush(energy[i] + (y * y - energy[i]) * energy_coef);
        }
        sum
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The effect
// ---------------------------------------------------------------------------------------------------------------------

pub struct DewColor {
    sample_rate: f32,
    coef: Coefs,

    root: u8,
    scale: Scale,
    custom_mask: u16,
    quantize: bool,
    /// The (mask, scale steps) the bank was last laid out for.
    layout: Option<(u16, i32)>,

    color: Smoothed,
    decay: Smoothed,
    spectral: Smoothed,
    shift: Smoothed,
    spread: Smoothed,
    mix: Smoothed,

    bank: Bank,
    block_pos: usize,

    mix_ramp: Ramp,
    wet_ramp: Ramp,
    body_ramp: Ramp,

    env_fast: f32,
    env_slow: f32,
    trans: f32,
    block_peak: f32,
    e_in: f32,
    e_wet: f32,
    auto_gain: f32,
    dc: [DcBlock; 2],

    /// Colour or mix is 0: the bank is off.
    bypass: bool,
    /// Nothing rings and nothing comes in: the bank sleeps.
    idle: bool,
    idle_blocks: u32,
    /// The resonators' coefficients lag the params (they are only computed while the bank runs).
    coef_stale: bool,

    tap: Arc<SpectrumTap>,
    display: [f32; SPECTRUM_BANDS],
    spectrum_blocks: u32,
}

impl DewColor {
    /// A new effect: A minor, medium colour and decay, no shift, a little spread, half wet. The bank layout and the
    /// spectrum tap are allocated here, never in the audio path.
    pub fn new(sample_rate: f32) -> Self {
        let sample_rate = Self::valid_rate(sample_rate);
        let mut dew = Self {
            sample_rate,
            coef: Coefs::new(sample_rate),
            root: 9,
            scale: Scale::Minor,
            custom_mask: 0,
            quantize: false,
            layout: None,
            color: Smoothed::new(0.6),
            decay: Smoothed::new(0.5),
            spectral: Smoothed::new(0.5),
            shift: Smoothed::new(0.5),
            spread: Smoothed::new(0.25),
            mix: Smoothed::new(0.5),
            bank: Bank::new(),
            block_pos: 0,
            mix_ramp: Ramp::default(),
            wet_ramp: Ramp::default(),
            body_ramp: Ramp::default(),
            env_fast: 0.0,
            env_slow: 0.0,
            trans: 0.0,
            block_peak: 0.0,
            e_in: 0.0,
            e_wet: 0.0,
            auto_gain: 1.0,
            dc: [DcBlock::default(); 2],
            bypass: false,
            idle: false,
            idle_blocks: 0,
            coef_stale: true,
            tap: Arc::new(SpectrumTap::new()),
            display: [0.0; SPECTRUM_BANDS],
            spectrum_blocks: 0,
        };
        dew.sync_layout();
        dew.reset();
        dew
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

    /// Changes the sample rate: every coefficient is recomputed and the bank is cleared (its states mean nothing at
    /// another rate).
    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = Self::valid_rate(sample_rate);
        self.coef = Coefs::new(self.sample_rate);
        self.reset();
    }

    /// Silences everything and jumps every smoothed value to its target; the params, scale and tuning stay.
    pub fn reset(&mut self) {
        for p in [
            &mut self.color,
            &mut self.decay,
            &mut self.spectral,
            &mut self.shift,
            &mut self.spread,
            &mut self.mix,
        ] {
            p.snap();
        }
        self.sync_layout();
        let shift = self.shift_octaves();
        for i in 0..self.bank.count {
            self.bank.lf[i] = self.bank.base_lf[i] + shift;
        }
        self.bank.clear();
        self.block_pos = 0;
        self.env_fast = 0.0;
        self.env_slow = 0.0;
        self.trans = 0.0;
        self.block_peak = 0.0;
        self.e_in = 0.0;
        self.e_wet = 0.0;
        self.auto_gain = 1.0;
        self.dc = [DcBlock::default(); 2];
        self.bypass = false;
        self.idle = false;
        self.idle_blocks = 0;
        self.coef_stale = true;
        self.display = [0.0; SPECTRUM_BANDS];
        self.spectrum_blocks = 0;
        let a = self.color.value * FRAC_PI_2;
        self.body_ramp.snap(a.cos());
        self.wet_ramp.snap(a.sin());
        self.mix_ramp.snap(self.mix.value);
        for band in 0..SPECTRUM_BANDS {
            self.tap.store(band, 0.0);
        }
    }

    // ---- parameters --------------------------------------------------------------------------------------------

    /// The root note, 0 = C … 11 = B (any larger value wraps).
    pub fn set_root(&mut self, root: u8) {
        self.root = root % 12;
        self.sync_layout();
    }

    /// The scale: 0 Major, 1 Minor, 2 Dorian, 3 Phrygian, 4 Lydian, 5 Mixolydian, 6 Pentatonic Minor, 7 Whole Tone,
    /// 8 (or more) Custom.
    pub fn set_scale(&mut self, scale: u8) {
        self.scale = Scale::from_index(scale);
        self.sync_layout();
    }

    /// The custom scale's notes: bit 0 = C … bit 11 = B, absolute (the root does not move them). Used when the scale is
    /// [`Scale::Custom`]; an empty mask plays the root alone.
    pub fn set_custom_mask(&mut self, mask: u16) {
        self.custom_mask = mask & 0x0FFF;
        self.sync_layout();
    }

    /// Colour, 0..=1: from the dry signal to the resonators (transients stay dry).
    pub fn set_color(&mut self, v: f32) {
        self.color.set(v);
    }

    /// Decay, 0..=1: the ring time, 15 ms … 1.5 s.
    pub fn set_decay(&mut self, v: f32) {
        self.decay.set(v);
    }

    /// Spectral, 0..=1: the tilt and the damping of the high resonators (½ is flat in level, a little damped).
    pub fn set_spectral(&mut self, v: f32) {
        self.spectral.set(v);
    }

    /// Shift, 0..=1 → −24 … +24 semitones (½ is none). See [`Self::set_shift_quantized`].
    pub fn set_shift(&mut self, v: f32) {
        self.shift.set(v);
        self.sync_layout();
    }

    /// Whether the shift moves the bank by whole scale degrees (staying in the scale) or by a smooth ratio.
    pub fn set_shift_quantized(&mut self, quantized: bool) {
        self.quantize = quantized;
        self.sync_layout();
    }

    /// Spread, 0..=1: detunes and phase-rotates the resonators of the left and right channels in opposite senses
    /// (even and odd ones alternately), up to ±24 cents and ±45°.
    pub fn set_spread(&mut self, v: f32) {
        self.spread.set(v);
    }

    /// Dry/wet, 0..=1.
    pub fn set_mix(&mut self, v: f32) {
        self.mix.set(v);
    }

    // ---- the scale and the bank ---------------------------------------------------------------------------------

    /// The notes the bank plays as a mask of pitch classes (bit 0 = C … bit 11 = B): the scale from the root, or the
    /// custom mask. Never empty: no notes means the root.
    pub fn active_mask(&self) -> u16 {
        let root = u16::from(self.root % 12);
        let mask = match self.scale {
            Scale::Custom => self.custom_mask & 0x0FFF,
            scale => scale
                .intervals()
                .iter()
                .fold(0u16, |m, &i| m | (1u16 << ((root + u16::from(i)) % 12))),
        };
        if mask == 0 { 1 << root } else { mask }
    }

    /// Resonators in the bank.
    pub fn resonator_count(&self) -> usize {
        self.bank.count
    }

    /// Resonator `i`'s frequency in Hertz once it has settled (the shift's target included, the stereo detune not).
    pub fn resonator_frequency(&self, i: usize) -> f32 {
        if i >= self.bank.count {
            return 0.0;
        }
        (self.bank.base_lf[i] + self.target_shift_octaves()).exp2()
    }

    /// The smooth shift in octaves now (0 when the shift is quantized: that moves `base_lf`).
    fn shift_octaves(&self) -> f32 {
        if self.quantize {
            0.0
        } else {
            (self.shift.value - 0.5) * 4.0
        }
    }

    fn target_shift_octaves(&self) -> f32 {
        if self.quantize {
            0.0
        } else {
            (self.shift.target - 0.5) * 4.0
        }
    }

    /// The quantized shift in scale degrees, from the shift target: ±24 semitones is two octaves of `n` notes.
    fn scale_steps(&self, notes: i32) -> i32 {
        if self.quantize {
            ((self.shift.target - 0.5) * 4.0 * notes as f32).round() as i32
        } else {
            0
        }
    }

    /// Lays the bank out again if the notes or the scale-step shift changed.
    fn sync_layout(&mut self) {
        let mask = self.active_mask();
        let steps = self.scale_steps(mask.count_ones() as i32);
        if self.layout != Some((mask, steps)) {
            self.layout = Some((mask, steps));
            self.rebuild_layout(mask, steps);
        }
    }

    /// One resonator for every note of the scale, in every octave, from A1 (55 Hz) up to 14 kHz, but at most
    /// [`MAX_RESONATORS`] (a chromatic bank loses its top octave). `steps` moves the whole list along the scale.
    ///
    /// Note number `n` of the scale (counting up through the octaves) is MIDI `12·⌊n/m⌋ + pitch_class[n mod m]` for
    /// the `m` notes of the scale, which also works for negative `n`.
    fn rebuild_layout(&mut self, mask: u16, steps: i32) {
        let mut classes = [0i32; 12];
        let mut m = 0usize;
        for pc in 0..12 {
            if (mask >> pc) & 1 == 1 {
                classes[m] = pc;
                m += 1;
            }
        }
        let notes = m.max(1) as i32;
        let note = |n: i32| 12 * n.div_euclid(notes) + classes[n.rem_euclid(notes) as usize];
        // The first scale note at or above the bank's lowest.
        let mut first = (BANK_LOW_MIDI.div_euclid(12) - 1) * notes;
        while note(first) < BANK_LOW_MIDI {
            first += 1;
        }
        let old = self.bank.count;
        let mut count = 0usize;
        while count < MAX_RESONATORS && midi_to_hz(note(first + count as i32)) <= BANK_HIGH_HZ {
            count += 1;
        }
        let shift = self.shift_octaves();
        for j in 0..count {
            let midi = note(first + j as i32 + steps);
            let lf = LF_A4 + (midi - 69) as f32 / 12.0;
            self.bank.base_lf[j] = lf;
            if j >= old {
                self.bank.lf[j] = lf + shift;
            }
        }
        for j in count..old {
            self.bank.clear_one(j);
        }
        self.bank.count = count;
        self.coef_stale = true;
    }

    // ---- control rate -------------------------------------------------------------------------------------------

    /// Once per [`CONTROL_BLOCK`] frames: smoothing, retuning, power management, gains, the spectrum.
    fn control_update(&mut self) {
        let c = self.coef;
        let mut moved = false;
        moved |= self.color.step(c.param);
        moved |= self.decay.step(c.param);
        moved |= self.spectral.step(c.param);
        moved |= self.shift.step(c.param);
        moved |= self.spread.step(c.param);
        self.mix.step(c.param);
        self.sync_layout();

        // The resonators glide to their targets.
        let shift = self.shift_octaves();
        for i in 0..self.bank.count {
            let target = self.bank.base_lf[i] + shift;
            let d = target - self.bank.lf[i];
            if d != 0.0 {
                self.bank.lf[i] = if d.abs() < 1e-5 { target } else { self.bank.lf[i] + d * c.glide };
                moved = true;
            }
        }
        if moved {
            self.coef_stale = true;
        }

        // Power management.
        let bypass = self.color.value < 1e-4 || self.mix.value < 1e-4;
        if bypass != self.bypass {
            self.bypass = bypass;
            self.idle_blocks = 0;
            if bypass {
                self.bank.clear();
            } else {
                self.idle = false;
            }
        }
        let quiet = self.block_peak < WAKE_LEVEL;
        self.block_peak = 0.0;
        if !self.bypass && !self.idle {
            let tail: f32 = self.bank.energy[..self.bank.count].iter().sum();
            if quiet && tail < TAIL_POWER {
                self.idle_blocks += 1;
                if self.idle_blocks >= SLEEP_BLOCKS {
                    self.idle = true;
                    self.bank.clear();
                }
            } else {
                self.idle_blocks = 0;
            }
        }
        let running = !self.bypass && !self.idle;
        if running && self.coef_stale {
            self.update_coefficients();
            self.coef_stale = false;
        }

        // Level matching: hold while the input is silent.
        if running && self.e_in > 1e-5 && self.e_wet > 1e-12 {
            let target = (self.e_in / self.e_wet).sqrt().clamp(0.2, 12.0);
            self.auto_gain += (target - self.auto_gain) * c.auto;
        }

        // Gains for the coming block: equal-power morph between the dry body and the resonators.
        let a = self.color.value * FRAC_PI_2;
        self.body_ramp.retarget(a.cos());
        self.wet_ramp.retarget(a.sin() * self.auto_gain);
        self.mix_ramp.retarget(self.mix.value);

        self.spectrum_blocks += 1;
        if self.spectrum_blocks >= SPECTRUM_PERIOD {
            self.spectrum_blocks = 0;
            self.publish_spectrum();
        }
    }

    /// Every resonator's coefficients for both channels, from the smoothed params and the current frequencies.
    fn update_coefficients(&mut self) {
        let fs = self.sample_rate;
        let nyquist_limit = 0.45 * fs;
        let spectral = self.spectral.value;
        let slope = (spectral - 0.5) * 2.0;
        let damp = 0.9 * (1.0 - spectral);
        let t60_base = T60_MIN * (T60_MAX / T60_MIN).powf(self.decay.value);
        let spread = self.spread.value;
        let sharp = (spread * MAX_DETUNE_OCT).exp2();
        let flat = 1.0 / sharp;
        let (sin_phi, cos_phi) = (spread * MAX_PHASE).sin_cos();
        let norm = 1.0 / (self.bank.count.max(1) as f32).sqrt();
        let bank = &mut self.bank;
        for i in 0..bank.count {
            let lf = bank.lf[i];
            let f = lf.exp2();
            let rel = lf - LF_1K;
            let t60 = t60_base * (-damp * rel).exp2().clamp(0.04, 4.0);
            let tanh_delta = (LN_1000 / (t60 * fs)).tanh();
            let tilt = (slope * rel).exp2().clamp(1.0 / 32.0, 32.0);
            for ch in 0..2 {
                // Left: even resonators sharp and odd ones flat; right the other way round.
                let up = (i % 2 == 0) == (ch == 0);
                let raw = f * if up { sharp } else { flat };
                let live = (MIN_HZ..=nyquist_limit).contains(&raw);
                let g = (PI * raw.clamp(MIN_HZ, nyquist_limit) / fs).tan();
                let k = damping(tanh_delta, g);
                let a1 = 1.0 / (1.0 + g * (g + k));
                let a2 = g * a1;
                bank.a1[ch][i] = a1;
                bank.a2[ch][i] = a2;
                bank.a3[ch][i] = g * a2;
                // k scales the band pass to a peak gain of 1, whatever the ring time.
                let amp = if live { tilt * norm * k } else { 0.0 };
                bank.c_bp[ch][i] = amp * cos_phi;
                bank.c_lp[ch][i] = if up { amp * sin_phi } else { -amp * sin_phi };
            }
        }
    }

    /// The analyser: each resonator's power into the band of its frequency, in dB over 60 dB, with a falling peak.
    fn publish_spectrum(&mut self) {
        let mut power = [0.0f32; SPECTRUM_BANDS];
        for i in 0..self.bank.count {
            let position = (self.bank.lf[i] - LF_LO) * (SPECTRUM_BANDS as f32 / LF_SPAN);
            if (0.0..SPECTRUM_BANDS as f32).contains(&position) {
                power[position as usize] += self.bank.energy[i];
            }
        }
        let gain = self.wet_ramp.value * self.wet_ramp.value;
        for (band, &p) in power.iter().enumerate() {
            let db = 10.0 * (p * gain + 1e-12).log10();
            let level = ((db + 60.0) / 60.0).clamp(0.0, 1.0);
            let shown = level.max(self.display[band] * SPECTRUM_FALL);
            let shown = if shown < 1e-4 { 0.0 } else { shown };
            self.display[band] = shown;
            self.tap.store(band, shown);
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
        let c = self.coef;
        let (l, r) = (sanitize(in_l), sanitize(in_r));
        let peak = l.abs().max(r.abs());
        self.block_peak = self.block_peak.max(peak);

        // A sleeping bank wakes on the first sound.
        if self.idle && !self.bypass && peak > WAKE_LEVEL {
            self.idle = false;
            self.idle_blocks = 0;
            if self.coef_stale {
                self.update_coefficients();
                self.coef_stale = false;
            }
        }

        let mix = self.mix_ramp.next();
        let wet_gain = self.wet_ramp.next();
        let body_base = self.body_ramp.next();

        // Transients: a fast and a slow follower on the mid signal; a transient is the fast one standing well above
        // the slow one. It is 1 on an onset, 0 on sustained material, and falls away over about 12 ms.
        let mid = (0.5 * (l + r)).abs();
        let rise = if mid > self.env_fast { c.fast_att } else { c.fast_rel };
        self.env_fast = flush(self.env_fast + (mid - self.env_fast) * rise);
        let rise = if mid > self.env_slow { c.slow_att } else { c.slow_rel };
        self.env_slow = flush(self.env_slow + (mid - self.env_slow) * rise);
        let excess = (self.env_fast - 1.4 * self.env_slow).max(0.0) / (self.env_fast + 1e-4);
        let onset = (excess * 1.5).min(1.0);
        if onset > self.trans {
            self.trans = onset;
        } else {
            self.trans = flush(self.trans + (onset - self.trans) * c.trans_rel);
        }

        // The resonators.
        let (mut sum_l, mut sum_r) = (0.0f32, 0.0f32);
        if !self.bypass && !self.idle {
            sum_l = self.bank.tick(0, l, c.energy);
            sum_r = self.bank.tick(1, r, c.energy);
            if !(sum_l.is_finite() && sum_r.is_finite()) {
                // Cannot happen with finite input and these coefficients, but a bad state must not live on.
                self.bank.clear();
                sum_l = 0.0;
                sum_r = 0.0;
            }
        }
        self.e_in = flush(self.e_in + (0.5 * (l * l + r * r) - self.e_in) * c.power);
        self.e_wet = flush(self.e_wet + (0.5 * (sum_l * sum_l + sum_r * sum_r) - self.e_wet) * c.power);

        let body = body_base + (1.0 - body_base) * self.trans;
        let duck = 1.0 - 0.35 * self.color.value * self.trans;
        let wet_l = soft_clip(self.dc[0].process(sum_l, c.dc_r) * wet_gain * duck);
        let wet_r = soft_clip(self.dc[1].process(sum_r, c.dc_r) * wet_gain * duck);
        (
            l * (1.0 - mix) + (l * body + wet_l) * mix,
            r * (1.0 - mix) + (r * body + wet_r) * mix,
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

    /// The analyser's 48 bands, 0..=1 (power in dB over a 60 dB range, falling in about 65 ms), log-spaced from 55 Hz
    /// to 14 kHz, as of the last update (every 16 control blocks). From the thread that owns the effect; another thread
    /// reads [`Self::spectrum_tap`].
    pub fn spectrum_snapshot(&self, out: &mut [f32; SPECTRUM_BANDS]) {
        self.tap.read(out);
    }

    /// The analyser's shared bands: clone it once, read it from the UI thread while the audio thread runs.
    pub fn spectrum_tap(&self) -> Arc<SpectrumTap> {
        Arc::clone(&self.tap)
    }
}

#[cfg(test)]
impl DewColor {
    /// Whether every recursive state is zero or a normal float.
    fn states_are_normal(&self) -> bool {
        let normal = |x: f32| x == 0.0 || x.abs() >= f32::MIN_POSITIVE;
        self.bank.ic1.iter().flatten().all(|&x| normal(x))
            && self.bank.ic2.iter().flatten().all(|&x| normal(x))
            && self.bank.energy.iter().all(|&x| normal(x))
            && [self.env_fast, self.env_slow, self.trans, self.e_in, self.e_wet]
                .iter()
                .all(|&x| normal(x))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f32 = 48_000.0;

    fn sine(dew: &mut DewColor, freq: f32, seconds: f32, amp: f32) -> (Vec<f32>, Vec<f32>) {
        let n = (seconds * dew.sample_rate()) as usize;
        let (mut l, mut r) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for i in 0..n {
            let x = amp * (std::f64::consts::TAU * f64::from(freq) * i as f64 / f64::from(dew.sample_rate())).sin() as f32;
            let (a, b) = dew.process_frame(x, x);
            l.push(a);
            r.push(b);
        }
        (l, r)
    }

    fn silence(dew: &mut DewColor, seconds: f32) -> (Vec<f32>, Vec<f32>) {
        let n = (seconds * dew.sample_rate()) as usize;
        let (mut l, mut r) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for _ in 0..n {
            let (a, b) = dew.process_frame(0.0, 0.0);
            l.push(a);
            r.push(b);
        }
        (l, r)
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt()
    }

    #[test]
    fn the_scales_have_their_notes() {
        let mut dew = DewColor::new(FS);
        // C major and A minor are the same seven pitch classes.
        dew.set_root(0);
        dew.set_scale(0);
        assert_eq!(dew.active_mask(), 0xAB5);
        dew.set_root(9);
        dew.set_scale(1);
        assert_eq!(dew.active_mask(), 0xAB5);
        // D major: the C major set moved up two semitones (C# F# in, C F out).
        dew.set_root(2);
        dew.set_scale(0);
        assert_eq!(dew.active_mask(), 0b0100_1010_1101 << 0 | 0b1000_0000_0000 & 0);
        let d_major: u16 = [2, 4, 6, 7, 9, 11, 1].iter().fold(0, |m, &pc| m | 1 << pc);
        assert_eq!(dew.active_mask(), d_major);
        dew.set_scale(7);
        assert_eq!(dew.active_mask().count_ones(), 6);
        dew.set_scale(6);
        assert_eq!(dew.active_mask().count_ones(), 5);
        // Custom: the mask, whatever the root; nothing set plays the root; bits past 12 are ignored.
        dew.set_scale(8);
        dew.set_custom_mask(0b101);
        assert_eq!(dew.active_mask(), 0b101);
        dew.set_custom_mask(0);
        assert_eq!(dew.active_mask(), 1 << 2);
        dew.set_custom_mask(0xF001);
        assert_eq!(dew.active_mask(), 1);
        assert_eq!(Scale::from_index(200), Scale::Custom);
    }

    #[test]
    fn the_bank_covers_every_note_of_the_scale_from_55_hz_to_14_khz() {
        let mut dew = DewColor::new(FS);
        dew.set_root(9);
        dew.set_scale(1);
        assert!((dew.resonator_frequency(0) - 55.0).abs() < 0.01);
        let mask = dew.active_mask();
        let want = (BANK_LOW_MIDI..)
            .filter(|m| (mask >> (m % 12)) & 1 == 1)
            .map(midi_to_hz)
            .take_while(|&f| f <= BANK_HIGH_HZ)
            .count();
        assert_eq!(dew.resonator_count(), want.min(MAX_RESONATORS));
        // Ascending, every one in range.
        for i in 1..dew.resonator_count() {
            assert!(dew.resonator_frequency(i) > dew.resonator_frequency(i - 1));
        }
        assert!(dew.resonator_frequency(dew.resonator_count() - 1) <= BANK_HIGH_HZ);
        // A fully chromatic bank is capped and loses its top.
        dew.set_scale(8);
        dew.set_custom_mask(0xFFF);
        assert_eq!(dew.resonator_count(), MAX_RESONATORS);
        assert!(dew.resonator_frequency(MAX_RESONATORS - 1) <= BANK_HIGH_HZ);
        // The root alone: one resonator per octave.
        dew.set_custom_mask(0);
        assert!(dew.resonator_count() >= 7 && dew.resonator_count() <= 9);
    }

    #[test]
    fn the_shift_moves_the_bank_smoothly_or_by_scale_degrees() {
        let mut dew = DewColor::new(FS);
        dew.set_root(0);
        dew.set_scale(0);
        dew.set_shift(0.75);
        assert!((dew.resonator_frequency(0) - 110.0).abs() < 0.05);
        dew.set_shift(0.5);
        assert!((dew.resonator_frequency(0) - 55.0).abs() < 0.05);
        dew.set_shift(0.25);
        assert!((dew.resonator_frequency(0) - 27.5).abs() < 0.05);
        // Quantized: seven degrees of C major are an octave, one degree from A is B.
        dew.set_shift_quantized(true);
        dew.set_shift(0.75);
        assert!((dew.resonator_frequency(0) - 110.0).abs() < 0.05);
        dew.set_shift(0.54);
        assert!((dew.resonator_frequency(0) - midi_to_hz(35)).abs() < 0.05);
        dew.set_shift(0.5);
        assert!((dew.resonator_frequency(0) - 55.0).abs() < 0.05);
    }

    #[test]
    fn the_damping_formula_rings_for_exactly_the_ring_time() {
        // Run a resonator on its own, with the maths of the module docs, and measure 60 dB over T60.
        for (f, t60) in [(55.0f32, 1.5f32), (220.0, 0.5), (1000.0, 0.3), (4000.0, 0.1), (10_000.0, 1.5), (10_000.0, 0.015), (14_000.0, 0.5)] {
            let g = (PI * f / FS).tan();
            let k = damping((LN_1000 / (t60 * FS)).tanh(), g);
            let a1 = 1.0 / (1.0 + g * (g + k));
            let (a2, a3) = (g * a1, g * g * a1);
            let (mut ic1, mut ic2) = (0.0f32, 0.0f32);
            let n = (FS * t60 * 1.5) as usize + 200;
            let mut out = vec![0.0f32; n];
            for (i, y) in out.iter_mut().enumerate() {
                let v0 = if i == 0 { 1.0 } else { 0.0 };
                let v3 = v0 - ic2;
                let v1 = a1 * ic1 + a2 * v3;
                let v2 = ic2 + a2 * ic1 + a3 * v3;
                ic1 = 2.0 * v1 - ic1;
                ic2 = 2.0 * v2 - ic2;
                *y = k * v1;
            }
            let period = (FS / f) as usize + 1;
            let peak = |t: f32| {
                let start = (t * FS) as usize;
                out[start..start + period].iter().fold(0.0f32, |p, v| p.max(v.abs()))
            };
            let (t1, t2) = (0.05 * t60, 1.05 * t60);
            let db = 20.0 * (peak(t2) / peak(t1)).log10();
            assert!((db + 60.0).abs() < 1.5, "{f} Hz, T60 {t60}: {db} dB");
        }
    }

    #[test]
    fn a_longer_decay_rings_longer() {
        let tail = |decay: f32| {
            let mut dew = DewColor::new(FS);
            dew.set_mix(1.0);
            dew.set_color(1.0);
            dew.set_decay(decay);
            silence(&mut dew, 0.3);
            sine(&mut dew, 220.0, 0.2, 0.5);
            let (l, _) = silence(&mut dew, 0.5);
            rms(&l[(0.3 * FS) as usize..(0.4 * FS) as usize])
        };
        let (short, long) = (tail(0.0), tail(1.0));
        assert!(long > 30.0 * short.max(1e-9), "short {short} long {long}");
    }

    #[test]
    fn colour_zero_and_mix_zero_leave_the_signal_alone() {
        for (color, mix) in [(0.0, 1.0), (1.0, 0.0)] {
            let mut dew = DewColor::new(FS);
            dew.set_color(color);
            dew.set_mix(mix);
            silence(&mut dew, 1.0);
            let mut max_diff = 0.0f32;
            let n = (0.5 * FS) as usize;
            for i in 0..n {
                let x = 0.4 * (std::f32::consts::TAU * 330.0 * i as f32 / FS).sin();
                let (l, r) = dew.process_frame(x, -x);
                max_diff = max_diff.max((l - x).abs()).max((r + x).abs());
            }
            assert!(max_diff < 1e-5, "color {color} mix {mix}: {max_diff}");
        }
    }

    #[test]
    fn the_wet_signal_follows_the_scale() {
        // A tone on a scale note rings the bank; the same level on a note outside the scale rings it much less.
        let level = |freq: f32| {
            let mut dew = DewColor::new(FS);
            dew.set_root(9);
            dew.set_scale(1);
            dew.set_mix(1.0);
            dew.set_color(1.0);
            dew.set_decay(0.7);
            let (l, _) = sine(&mut dew, freq, 1.0, 0.3);
            let e = dew.e_wet;
            assert!(l.iter().all(|v| v.is_finite()));
            e
        };
        // A3 (220 Hz) is in A minor; A#3 (233 Hz) is not and sits between two resonators.
        assert!(level(220.0) > 4.0 * level(233.1));
    }

    #[test]
    fn the_spectrum_peaks_at_the_note_and_stays_in_range() {
        let mut dew = DewColor::new(FS);
        dew.set_root(9);
        dew.set_scale(1);
        dew.set_mix(1.0);
        dew.set_color(1.0);
        sine(&mut dew, 220.0, 1.5, 0.5);
        let mut bands = [0.0f32; SPECTRUM_BANDS];
        dew.spectrum_snapshot(&mut bands);
        assert!(bands.iter().all(|&b| (0.0..=1.0).contains(&b)));
        let peak = bands
            .iter()
            .enumerate()
            .fold((0, 0.0f32), |best, (i, &b)| if b > best.1 { (i, b) } else { best })
            .0;
        // 220 Hz is two octaves above 55 Hz: band 12 of 48 over eight octaves.
        assert!((11..=13).contains(&peak), "peak band {peak}: {bands:?}");
        assert!(bands[peak] > 0.3);
        // The tap sees the same numbers from another handle.
        let tap = dew.spectrum_tap();
        let mut again = [0.0f32; SPECTRUM_BANDS];
        tap.read(&mut again);
        assert_eq!(bands, again);
    }

    #[test]
    fn spread_widens_a_mono_signal_and_zero_spread_keeps_it_centred() {
        let diff = |spread: f32| {
            let mut dew = DewColor::new(FS);
            dew.set_mix(1.0);
            dew.set_color(1.0);
            dew.set_spread(spread);
            silence(&mut dew, 0.5);
            let (l, r) = sine(&mut dew, 220.0, 0.5, 0.4);
            l.iter().zip(&r).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max)
        };
        assert_eq!(diff(0.0), 0.0);
        assert!(diff(1.0) > 1e-3);
    }

    #[test]
    fn silence_after_sound_ends_in_exact_zeros_and_normal_floats() {
        let mut dew = DewColor::new(FS);
        dew.set_mix(1.0);
        dew.set_color(0.8);
        dew.set_decay(1.0);
        // A noise burst.
        let mut seed = 0x1234_5678u32;
        for _ in 0..(0.2 * FS) as usize {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let x = (seed as f32 / u32::MAX as f32 - 0.5) * 0.8;
            dew.process_frame(x, x);
        }
        // Check the states stay normal all the way down.
        for _ in 0..(6.0 * FS) as usize / 480 {
            for _ in 0..480 {
                dew.process_frame(0.0, 0.0);
            }
            assert!(dew.states_are_normal());
        }
        let (l, r) = silence(&mut dew, 0.1);
        assert!(l.iter().chain(&r).all(|&v| v == 0.0));
        assert!(dew.idle, "the bank should be asleep");
        // And it wakes on the next sound.
        let (l, _) = sine(&mut dew, 220.0, 0.3, 0.5);
        assert!(rms(&l[(0.1 * FS) as usize..]) > 0.01);
    }

    #[test]
    fn nonsense_input_cannot_poison_the_bank() {
        let mut dew = DewColor::new(FS);
        dew.set_mix(1.0);
        dew.set_color(1.0);
        sine(&mut dew, 220.0, 0.1, 0.5);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let (l, r) = dew.process_frame(bad, bad);
            assert!(l.is_finite() && r.is_finite());
        }
        let (l, r) = sine(&mut dew, 220.0, 0.2, 0.5);
        assert!(l.iter().chain(&r).all(|v| v.is_finite()));
        assert!(rms(&l) > 0.01);
        // Junk params are ignored.
        dew.set_color(f32::NAN);
        dew.set_decay(f32::INFINITY);
        dew.set_shift(-5.0);
        dew.set_mix(9.0);
        let (l, _) = sine(&mut dew, 220.0, 0.1, 0.5);
        assert!(l.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn it_works_at_any_sample_rate_and_can_change_it() {
        for rate in [22_050.0, 44_100.0, 48_000.0, 96_000.0, 192_000.0] {
            let mut dew = DewColor::new(rate);
            dew.set_mix(1.0);
            dew.set_color(1.0);
            let (l, r) = sine(&mut dew, 220.0, 0.3, 0.5);
            assert!(l.iter().chain(&r).all(|v| v.is_finite() && v.abs() <= 1.5), "{rate}");
            assert!(rms(&l[l.len() / 2..]) > 0.01, "{rate}");
        }
        let mut dew = DewColor::new(48_000.0);
        dew.set_mix(1.0);
        dew.set_color(1.0);
        sine(&mut dew, 220.0, 0.2, 0.5);
        dew.set_sample_rate(96_000.0);
        assert_eq!(dew.sample_rate(), 96_000.0);
        assert!(dew.states_are_normal());
        let (l, _) = silence(&mut dew, 0.05);
        assert!(l.iter().all(|&v| v == 0.0));
        let (l, _) = sine(&mut dew, 220.0, 0.3, 0.5);
        assert!(l.iter().all(|v| v.is_finite()));
        assert!(rms(&l[l.len() / 2..]) > 0.01);
        dew.set_sample_rate(f32::NAN);
        assert_eq!(dew.sample_rate(), 48_000.0);
    }

    #[test]
    fn a_block_is_the_same_as_its_frames() {
        let make = || {
            let mut dew = DewColor::new(FS);
            dew.set_root(2);
            dew.set_scale(2);
            dew.set_color(0.9);
            dew.set_spread(0.7);
            dew.set_shift(0.62);
            dew.set_mix(0.8);
            dew
        };
        let input: Vec<f32> = (0..9000)
            .map(|i| 0.5 * (i as f32 * 0.031).sin() * (1.0 + (i as f32 * 0.0007).sin()))
            .collect();
        let mut by_frame = make();
        let want: Vec<(f32, f32)> = input.iter().map(|&x| by_frame.process_frame(x, -0.5 * x)).collect();
        let mut by_block = make();
        let (mut l, mut r) = (input.clone(), input.iter().map(|x| -0.5 * x).collect::<Vec<_>>());
        for (lc, rc) in l.chunks_mut(37).zip(r.chunks_mut(37)) {
            by_block.process_block(lc, rc);
        }
        for (i, (a, b)) in want.iter().enumerate() {
            assert_eq!((l[i], r[i]), (*a, *b), "frame {i}");
        }
    }

    #[test]
    fn the_output_stays_bounded_whatever_the_settings() {
        let mut dew = DewColor::new(FS);
        dew.set_mix(1.0);
        dew.set_scale(8);
        dew.set_custom_mask(0xFFF);
        dew.set_color(1.0);
        dew.set_decay(1.0);
        dew.set_spectral(1.0);
        dew.set_spread(1.0);
        let mut seed = 0x9E37_79B9u32;
        let mut peak = 0.0f32;
        for i in 0..(2.0 * FS) as usize {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let x = (seed as f32 / u32::MAX as f32 - 0.5) * 2.0;
            // Sweep the shift while it runs, to exercise the glide.
            if i % 4800 == 0 {
                dew.set_shift((i / 4800 % 7) as f32 / 6.0);
            }
            let (l, r) = dew.process_frame(x, -x);
            assert!(l.is_finite() && r.is_finite());
            peak = peak.max(l.abs()).max(r.abs());
        }
        // Dry body at colour 1 is only the transients; the wet signal is soft-clipped to 1.
        assert!(peak <= 2.5, "{peak}");
    }
}
