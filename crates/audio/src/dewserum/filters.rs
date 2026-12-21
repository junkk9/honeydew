#![forbid(unsafe_code)]
//! DewSerum 2's filter section: 32 filter types in the manner of Xfer Serum's, a stereo [`SerumFilter`] that runs
//! them, and [`frequency_response`], which computes the curve the UI draws from the very same formulas.
//!
//! # One recipe, two readers
//!
//! Every filter is described once, by a few small functions (the *recipes*: [`recipe`], `machine_params`,
//! `comb_params`, `phaser_params`, `formant_params`) that turn `(kind, cutoff, resonance, morph, sample rate)` into
//! numbers. [`SerumFilter::set_params`] builds the coefficients from them and [`frequency_response`] builds the
//! transfer function from them, so the plotted curve is what the filter does (small-signal: the nonlinearities
//! are linear for a quiet signal) and cannot drift from it.
//!
//! # Zero-delay-feedback building blocks (the maths)
//!
//! Everything but the delay-line filters is a *topology-preserving transform* (zero-delay-feedback) structure: the
//! analogue prototype with the bilinear transform pre-warped at the filter's own frequency. Its transfer function is
//! the analogue one with `s = j·x`, `x = tan(ω/2)/g`, `g = tan(π·f/fs)`, exactly. The state-variable section
//! (Cytomic/Simper) is
//!
//! ```text
//! a1 = 1/(1 + g(g + k))   a2 = g·a1   a3 = g·a2          k = 1/Q
//! v3 = x − ic2   v1 = a1·ic1 + a2·v3   v2 = ic2 + a2·ic1 + a3·v3   ic1 = 2·v1 − ic1   ic2 = 2·v2 − ic2
//! low = v2   band = v1 (peak gain 1/k)   high = x − k·v1 − v2   notch = x − k·v1   allpass = x − 2k·v1
//! peak (gain G) = x + (G − 1)·k·v1
//! ```
//!
//! and with `den = 1 − x² + j·k·x` the responses are `low = 1/den`, `high = −x²/den`, `band = j·k·x/den`,
//! `notch = (1 − x²)/den`, `allpass = (1 − x² − j·k·x)/den`, `peak = (1 − x² + j·G·k·x)/den`.
//!
//! The ladders (Moog and the diode ladder) are linear state-space systems `ẏ = A·y + B·u`, `u = x − k·yₙ`, solved
//! exactly per sample with the trapezoidal rule, `(I − gA)·y[n] = (I + gA)·y[n−1] + g·B·(u[n] + u[n−1])`, whose 4×4
//! inverses are made once per parameter change. The saturation is applied to the loop signal after the linear
//! solve (`u ← tanh(a·u)/a`) and the stages are solved again with that `u`, so for small signals the result is
//! exactly the linear one. The Moog ladder has `A = [[−1, 0, ..], [1, −1, ..], ..]` and `H = 1/((1 + s)ⁿ + k)`; the
//! diode ladder couples neighbouring stages, `A = [[−2, 1, 0, 0], [1, −2, 1, 0], [0, 1, −2, 1], [0, 0, 1, −1]]`, and
//! `H = 1/(Δ(s) + k)` with Δ the determinant of `sI − A`. The Moog ladder oscillates at `k = 4`, the diode ladder at
//! `k = 18.39`.
//!
//! The phaser stages are first-order allpasses, `A(s) = (1 − s)/(1 + s)`, with the feedback `y = Aⁿ·(x + fb·y)` solved
//! in closed form per sample; the output is `½(x + y)`, so a stage count of `n` gives `n/2` notches.
//!
//! The delay-line filters (combs, flanger) read their line by cubic Hermite interpolation, whose four weights are
//! polynomials in the fractional delay; the loop has a one-pole damper, and its group delay `a/(1 − a)` is taken
//! out of the delay so the first peak lands on the cutoff. Their responses are written out with the same weights.
//!
//! # Drive and level
//!
//! `drive` 0..=1 is a `tanh` in front of the filter, `y = tanh(a·x)·0.25/tanh(0.25·a)`, `a = 10·drive`: calibrated so a
//! quarter-scale signal keeps its level at any drive (linear at 0, exactly the identity there), so switching drive or
//! filter does not change the loudness by much. Its small-signal gain `0.25·a/tanh(0.25·a)` (at most +8 dB) is part of
//! the plotted curve, as it is of what a quiet signal gets.
//!
//! # Real-time safety
//!
//! [`SerumFilter::process_frame`] only does arithmetic on fixed arrays (the comb lines are `[f32; 4096]` per
//! channel); [`SerumFilter::set_params`] does a few hundred operations and should be called at control rate (it
//! skips the work if nothing changed). Every recursive state goes through [`flush`]; non-finite input is silence.

use std::f64::consts::{PI, SQRT_2};
use std::ops::{Add, Div, Mul, Sub};

/// Number of filter types.
pub const FILTER_KIND_COUNT: usize = 32;
/// Samples of each channel's comb line.
pub const COMB_LEN: usize = 4096;
/// The range of the plotted response, dB.
pub const MIN_DB: f32 = -36.0;
pub const MAX_DB: f32 = 24.0;

// ---------------------------------------------------------------------------------------------------------------------
// The kinds
// ---------------------------------------------------------------------------------------------------------------------

/// The filter types. Indices 0 … 10 are fixed (old presets store them); the rest follow.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FilterKind {
    Lp12 = 0,
    Lp24 = 1,
    Hp12 = 2,
    Hp24 = 3,
    Bp12 = 4,
    Bp24 = 5,
    Notch = 6,
    Comb = 7,
    Formant = 8,
    Allpass = 9,
    Phaser = 10,
    MgLow12 = 11,
    MgLow24 = 12,
    AcidLp = 13,
    Lp36 = 14,
    Hp36 = 15,
    Peak12 = 16,
    Peak24 = 17,
    LpNotch = 18,
    LpPeak = 19,
    LpHp = 20,
    BpNotch = 21,
    BpPeak = 22,
    HpNotch = 23,
    HpPeak = 24,
    CombMinus = 25,
    CombLp = 26,
    Formant2 = 27,
    Formant3 = 28,
    FlangerPlus = 29,
    Phaser8 = 30,
    Diffusor = 31,
}

impl FilterKind {
    /// Every kind, in index order.
    pub const ALL: [FilterKind; FILTER_KIND_COUNT] = [
        Self::Lp12,
        Self::Lp24,
        Self::Hp12,
        Self::Hp24,
        Self::Bp12,
        Self::Bp24,
        Self::Notch,
        Self::Comb,
        Self::Formant,
        Self::Allpass,
        Self::Phaser,
        Self::MgLow12,
        Self::MgLow24,
        Self::AcidLp,
        Self::Lp36,
        Self::Hp36,
        Self::Peak12,
        Self::Peak24,
        Self::LpNotch,
        Self::LpPeak,
        Self::LpHp,
        Self::BpNotch,
        Self::BpPeak,
        Self::HpNotch,
        Self::HpPeak,
        Self::CombMinus,
        Self::CombLp,
        Self::Formant2,
        Self::Formant3,
        Self::FlangerPlus,
        Self::Phaser8,
        Self::Diffusor,
    ];

    /// The index a preset stores.
    pub const fn index(self) -> u8 {
        self as u8
    }

    /// The kind stored as `index`, or `None` past the last.
    pub fn from_index(index: u8) -> Option<Self> {
        Self::ALL.get(usize::from(index)).copied()
    }

    /// The name the UI shows.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Lp12 => "LP 12",
            Self::Lp24 => "LP 24",
            Self::Hp12 => "HP 12",
            Self::Hp24 => "HP 24",
            Self::Bp12 => "BP 12",
            Self::Bp24 => "BP 24",
            Self::Notch => "Notch",
            Self::Comb => "Comb+",
            Self::Formant => "Formant I",
            Self::Allpass => "Allpass",
            Self::Phaser => "Phaser 4",
            Self::MgLow12 => "MG Low 12",
            Self::MgLow24 => "MG Low 24",
            Self::AcidLp => "Acid LP",
            Self::Lp36 => "LP 36",
            Self::Hp36 => "HP 36",
            Self::Peak12 => "Peak 12",
            Self::Peak24 => "Peak 24",
            Self::LpNotch => "LP + Notch",
            Self::LpPeak => "LP + Peak",
            Self::LpHp => "LP + HP",
            Self::BpNotch => "BP + Notch",
            Self::BpPeak => "BP + Peak",
            Self::HpNotch => "HP + Notch",
            Self::HpPeak => "HP + Peak",
            Self::CombMinus => "Comb-",
            Self::CombLp => "Comb + LP",
            Self::Formant2 => "Formant II",
            Self::Formant3 => "Formant III",
            Self::FlangerPlus => "Flanger+",
            Self::Phaser8 => "Phaser 8",
            Self::Diffusor => "Diffusor",
        }
    }

    /// Whether `morph` sets a second frequency Fc2 (−24 … +36 semitones from the cutoff): the dual filters and
    /// Comb + LP. The UI shows the Fc2 knob for these.
    pub const fn has_fc2(self) -> bool {
        matches!(
            self,
            Self::LpNotch
                | Self::LpPeak
                | Self::LpHp
                | Self::BpNotch
                | Self::BpPeak
                | Self::HpNotch
                | Self::HpPeak
                | Self::CombLp
        )
    }

    /// Whether `morph` morphs the vowel A → E → I → O → U (Formant II and III; Formant I takes the vowel from the
    /// cutoff).
    pub const fn has_vowel(self) -> bool {
        matches!(self, Self::Formant2 | Self::Formant3)
    }
}

/// The cascading menu: every kind in exactly one group.
pub const FILTER_CATEGORIES: &[(&str, &[FilterKind])] = &[
    (
        "Standard",
        &[
            FilterKind::Lp12,
            FilterKind::Lp24,
            FilterKind::Lp36,
            FilterKind::Hp12,
            FilterKind::Hp24,
            FilterKind::Hp36,
            FilterKind::Bp12,
            FilterKind::Bp24,
            FilterKind::Notch,
            FilterKind::Peak12,
            FilterKind::Peak24,
        ],
    ),
    (
        "Ladder / Acid",
        &[FilterKind::MgLow12, FilterKind::MgLow24, FilterKind::AcidLp],
    ),
    (
        "Multi (Dual)",
        &[
            FilterKind::LpNotch,
            FilterKind::LpPeak,
            FilterKind::LpHp,
            FilterKind::BpNotch,
            FilterKind::BpPeak,
            FilterKind::HpNotch,
            FilterKind::HpPeak,
        ],
    ),
    (
        "Comb / Formant",
        &[
            FilterKind::Comb,
            FilterKind::CombMinus,
            FilterKind::CombLp,
            FilterKind::Formant,
            FilterKind::Formant2,
            FilterKind::Formant3,
        ],
    ),
    (
        "Phaser / Misc",
        &[
            FilterKind::Allpass,
            FilterKind::Phaser,
            FilterKind::Phaser8,
            FilterKind::FlangerPlus,
            FilterKind::Diffusor,
        ],
    ),
];

/// The second frequency Fc2 for a morph as an offset from the cutoff: −24 semitones at 0, +36 at 1.
pub fn fc2_hz(cutoff_hz: f32, morph: f32, sample_rate: f32) -> f32 {
    resolve(cutoff_hz, 0.0, morph, sample_rate).fc2 as f32
}

/// The absolute form of the same control: `20·2^(10·morph)` Hz.
pub fn fc2_absolute_hz(morph: f32) -> f32 {
    let m = if morph.is_finite() { morph.clamp(0.0, 1.0) } else { 0.5 };
    20.0 * 2f32.powf(10.0 * m)
}

/// The frequency of point `index` of an `n`-point response curve: 20 Hz … 20 kHz, logarithmic.
pub fn curve_frequency(index: usize, n: usize) -> f32 {
    if n < 2 {
        return 20.0;
    }
    20.0 * 1000f32.powf(index.min(n - 1) as f32 / (n - 1) as f32)
}

// ---------------------------------------------------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------------------------------------------------

/// Below 1e-30 a state is silence, stored as 0, so a tail ends instead of circling as subnormal floats.
#[inline]
fn flush(x: f64) -> f64 {
    if x.abs() < 1e-30 { 0.0 } else { x }
}

#[inline]
fn flush32(x: f32) -> f32 {
    if x.abs() < 1e-30 { 0.0 } else { x }
}

/// A complex number, just enough for the responses.
#[derive(Clone, Copy, Debug)]
struct C {
    re: f64,
    im: f64,
}

impl C {
    const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }

    /// e^(j·phase)
    fn polar(phase: f64) -> Self {
        Self::new(phase.cos(), phase.sin())
    }
}

impl Add for C {
    type Output = C;
    fn add(self, o: C) -> C {
        C::new(self.re + o.re, self.im + o.im)
    }
}

impl Sub for C {
    type Output = C;
    fn sub(self, o: C) -> C {
        C::new(self.re - o.re, self.im - o.im)
    }
}

impl Mul for C {
    type Output = C;
    fn mul(self, o: C) -> C {
        C::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
}

impl Div for C {
    type Output = C;
    fn div(self, o: C) -> C {
        let m = (o.re * o.re + o.im * o.im).max(1e-300);
        C::new((self.re * o.re + self.im * o.im) / m, (self.im * o.re - self.re * o.im) / m)
    }
}

/// The parameters, sanitised and with the second frequency worked out.
#[derive(Clone, Copy, Debug)]
struct Resolved {
    fc: f64,
    fc2: f64,
    res: f64,
    morph: f64,
    fs: f64,
}

fn resolve(cutoff: f32, res: f32, morph: f32, fs: f32) -> Resolved {
    let fs = if fs.is_finite() { f64::from(fs).clamp(8_000.0, 384_000.0) } else { 48_000.0 };
    let limit = 0.46 * fs;
    let unit = |v: f32, default: f64| if v.is_finite() { f64::from(v).clamp(0.0, 1.0) } else { default };
    let fc = if cutoff.is_finite() { f64::from(cutoff).clamp(5.0, limit) } else { 1_000.0 };
    let morph = unit(morph, 0.5);
    let fc2 = (fc * ((-24.0 + 60.0 * morph) / 12.0).exp2()).clamp(5.0, limit);
    Resolved {
        fc,
        fc2,
        res: unit(res, 0.0),
        morph,
        fs,
    }
}

/// g = tan(π·f/fs) for a frequency kept below 0.46·fs.
fn prewarp(freq: f64, fs: f64) -> f64 {
    (PI * freq.clamp(5.0, 0.46 * fs) / fs).tan()
}

// ---------------------------------------------------------------------------------------------------------------------
// Recipes
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SecType {
    Lp,
    Hp,
    Bp,
    Notch,
    Peak,
    Allpass,
}

/// One state-variable section: its type, frequency, damping `k = 1/Q` and (for a peak) its gain.
#[derive(Clone, Copy, Debug)]
struct Section {
    ty: SecType,
    freq: f64,
    k: f64,
    gain: f64,
}

#[derive(Clone, Copy, Debug)]
struct Recipe {
    sections: [Section; 4],
    count: usize,
}

impl Recipe {
    fn new() -> Self {
        Self {
            sections: [Section {
                ty: SecType::Lp,
                freq: 1_000.0,
                k: 1.0,
                gain: 1.0,
            }; 4],
            count: 0,
        }
    }

    fn push(&mut self, ty: SecType, freq: f64, k: f64, gain: f64) {
        if self.count < 4 {
            self.sections[self.count] = Section { ty, freq, k, gain };
            self.count += 1;
        }
    }
}

/// The damping of the 12 dB sections: Q 0.71 at resonance 0 (Butterworth), 47 at 1.
fn k12(res: f64) -> f64 {
    SQRT_2 * 0.015f64.powf(res)
}

/// The chain of state-variable sections of a kind (and Comb + LP's low pass after its comb), or `None` for a kind
/// that is not one.
fn recipe(kind: FilterKind, r: &Resolved) -> Option<Recipe> {
    use SecType::*;
    let (fc, fc2, res) = (r.fc, r.fc2, r.res);
    let notch_k = 0.4;
    let (peak_k, peak_gain) = (0.35, 3.981_071_7);
    let mut rec = Recipe::new();
    match kind {
        FilterKind::Lp12 => rec.push(Lp, fc, k12(res), 1.0),
        FilterKind::Hp12 => rec.push(Hp, fc, k12(res), 1.0),
        FilterKind::Bp12 => rec.push(Bp, fc, k12(res), 1.0),
        FilterKind::Lp24 | FilterKind::Hp24 => {
            let ty = if kind == FilterKind::Lp24 { Lp } else { Hp };
            rec.push(ty, fc, 1.847_759, 1.0);
            rec.push(ty, fc, 0.765_367 * 0.02f64.powf(res), 1.0);
        }
        FilterKind::Lp36 | FilterKind::Hp36 => {
            let ty = if kind == FilterKind::Lp36 { Lp } else { Hp };
            rec.push(ty, fc, 1.931_852, 1.0);
            rec.push(ty, fc, SQRT_2, 1.0);
            rec.push(ty, fc, 0.517_638 * 0.02f64.powf(res), 1.0);
        }
        FilterKind::Bp24 => {
            rec.push(Bp, fc, k12(res), 1.0);
            rec.push(Bp, fc, k12(res), 1.0);
        }
        FilterKind::Notch => rec.push(Notch, fc, k12(res), 1.0),
        FilterKind::Allpass => rec.push(Allpass, fc, k12(res), 1.0),
        FilterKind::Peak12 => rec.push(Peak, fc, 0.5 * 0.25f64.powf(res), 10f64.powf(24.0 * res / 20.0)),
        FilterKind::Peak24 => {
            for _ in 0..2 {
                rec.push(Peak, fc, 0.5 * 0.25f64.powf(res), 10f64.powf(12.0 * res / 20.0));
            }
        }
        FilterKind::LpNotch => {
            rec.push(Lp, fc, k12(res), 1.0);
            rec.push(Notch, fc2, notch_k, 1.0);
        }
        FilterKind::LpPeak => {
            rec.push(Lp, fc, k12(res), 1.0);
            rec.push(Peak, fc2, peak_k, peak_gain);
        }
        FilterKind::LpHp => {
            rec.push(Lp, fc, k12(res), 1.0);
            rec.push(Hp, fc2, SQRT_2, 1.0);
        }
        FilterKind::BpNotch => {
            rec.push(Bp, fc, k12(res), 1.0);
            rec.push(Notch, fc2, notch_k, 1.0);
        }
        FilterKind::BpPeak => {
            rec.push(Bp, fc, k12(res), 1.0);
            rec.push(Peak, fc2, peak_k, peak_gain);
        }
        FilterKind::HpNotch => {
            rec.push(Hp, fc, k12(res), 1.0);
            rec.push(Notch, fc2, notch_k, 1.0);
        }
        FilterKind::HpPeak => {
            rec.push(Hp, fc, k12(res), 1.0);
            rec.push(Peak, fc2, peak_k, peak_gain);
        }
        FilterKind::Diffusor => {
            for ratio in [0.55, 0.9, 1.45, 2.3] {
                rec.push(Allpass, fc * ratio, k12(res), 1.0);
            }
        }
        FilterKind::CombLp => rec.push(Lp, fc2, 0.7, 1.0),
        _ => return None,
    }
    Some(rec)
}

/// The response of one section at `x_t = tan(ω/2)`.
fn section_response(sec: &Section, x_t: f64, fs: f64) -> C {
    let x = x_t / prewarp(sec.freq, fs);
    let k = sec.k;
    let den = C::new(1.0 - x * x, k * x);
    let num = match sec.ty {
        SecType::Lp => C::new(1.0, 0.0),
        SecType::Hp => C::new(-x * x, 0.0),
        SecType::Bp => C::new(0.0, k * x),
        SecType::Notch => C::new(1.0 - x * x, 0.0),
        SecType::Allpass => C::new(1.0 - x * x, -k * x),
        SecType::Peak => C::new(1.0 - x * x, sec.gain * k * x),
    };
    num / den
}

/// A ladder filter: `n` stages of the Moog or the diode type, a feedback `k`, the frequency the stages run at, the
/// output gain that makes up part of the bass the feedback takes away, and the saturation of the loop.
#[derive(Clone, Copy, Debug)]
struct MachineParams {
    n: usize,
    diode: bool,
    k: f64,
    f_eff: f64,
    out_gain: f64,
    sat: f64,
}

fn machine_params(kind: FilterKind, r: &Resolved) -> Option<MachineParams> {
    match kind {
        FilterKind::MgLow12 => {
            let k = 24.0 * r.res * r.res;
            // The 2-pole ladder's peak sits at √(k − 1) times its stage frequency: bring it back to the cutoff.
            Some(MachineParams {
                n: 2,
                diode: false,
                k,
                f_eff: (r.fc / (1.0 + k).sqrt()).max(5.0),
                out_gain: 1.0 + 0.5 * k,
                sat: 1.0,
            })
        }
        FilterKind::MgLow24 => {
            let k = 4.05 * r.res;
            Some(MachineParams {
                n: 4,
                diode: false,
                k,
                f_eff: r.fc,
                out_gain: 1.0 + 0.5 * k,
                sat: 1.0,
            })
        }
        FilterKind::AcidLp => {
            let k = 17.0 * r.res;
            Some(MachineParams {
                n: 4,
                diode: true,
                k,
                f_eff: r.fc,
                out_gain: 1.0 + 0.3 * k,
                sat: 2.0,
            })
        }
        _ => None,
    }
}

/// The determinant Δ(s) of `sI − A` of the diode ladder.
fn diode_det(s: C) -> C {
    let two = C::new(2.0, 0.0);
    let one = C::new(1.0, 0.0);
    let d1 = s + two;
    let d2 = (s + two) * d1 - one;
    let d3 = (s + two) * d2 - d1;
    (s + one) * d3 - d2
}

/// A delay-line filter: Comb+, Comb−, Comb + LP, Flanger+.
#[derive(Clone, Copy, Debug)]
struct CombParams {
    /// The damper's pole, the loop delay in samples (damper lag taken out), the feedback, its sign, the loudness
    /// compensation, and whether this is the flanger (output `½(x + delayed)`).
    a: f64,
    d: f64,
    fb: f64,
    sign: f64,
    gain: f64,
    flanger: bool,
}

fn comb_params(kind: FilterKind, r: &Resolved) -> Option<CombParams> {
    let (raw, damp_hz, fb_scale, sign, flanger): (f32, f32, f32, f32, bool) = match kind {
        FilterKind::Comb | FilterKind::CombLp => (r.fs / r.fc, 6_000.0, 0.95, 1.0, false),
        FilterKind::CombMinus => (r.fs / (2.0 * r.fc), 4_000.0, 0.95, -1.0, false),
        FilterKind::FlangerPlus => (r.fs / (2.0 * r.fc), 8_000.0, 0.9, 1.0, true),
        _ => return None,
    };
    let a = (-2.0 * PI * damp_hz.min(0.45_f32 * r.fs) / r.fs).exp();
    let lag = a / (1.0 - a);
    let fb = fb_scale * r.res;
    Some(CombParams {
        a,
        d: (raw - lag).clamp(2.0, (COMB_LEN - 6) as f64),
        fb,
        sign,
        gain: if flanger { 1.0 } else { (1.0 - fb * fb).sqrt() },
        flanger,
    })
}

/// The weights of the delays m − 1, m, m + 1, m + 2 of a cubic Hermite (Catmull-Rom) read at m + t.
fn hermite_weights(t: f64) -> [f64; 4] {
    [
        -0.5 * t + t * t - 0.5 * t * t * t,
        1.0 - 2.5 * t * t + 1.5 * t * t * t,
        0.5 * t + 2.0 * t * t - 1.5 * t * t * t,
        -0.5 * t * t + 0.5 * t * t * t,
    ]
}

/// A phaser: `n` first-order allpass stages and a feedback.
fn phaser_params(kind: FilterKind, r: &Resolved) -> Option<(usize, f64)> {
    match kind {
        FilterKind::Phaser => Some((4, 0.9 * r.res)),
        FilterKind::Phaser8 => Some((8, 0.9 * r.res)),
        _ => None,
    }
}

/// The first three formants (Hz, dB below F1) of A, E, I, O, U (Csound manual, tenor).
const VOWELS: [[(f64, f64); 3]; 5] = [
    [(650.0, 0.0), (1080.0, -6.0), (2650.0, -7.0)],
    [(400.0, 0.0), (1700.0, -14.0), (2600.0, -12.0)],
    [(290.0, 0.0), (1870.0, -15.0), (2800.0, -18.0)],
    [(400.0, 0.0), (800.0, -10.0), (2600.0, -12.0)],
    [(350.0, 0.0), (600.0, -20.0), (2700.0, -17.0)],
];

/// Three band-pass formants: frequencies, linear amplitudes (already with the level normalisation) and dampings.
#[derive(Clone, Copy, Debug)]
struct FormantParams {
    freq: [f64; 3],
    amp: [f64; 3],
    k: [f64; 3],
}

fn formant_params(kind: FilterKind, r: &Resolved) -> Option<FormantParams> {
    // (vowel position 0..1, frequency ratio, Q scale, boost of the upper formants)
    let (vowel, shift, q_scale, boost) = match kind {
        // Formant I: the cutoff walks the vowels, 20 Hz = A … 20 kHz = U.
        FilterKind::Formant => (((r.fc / 20.0).log2() / 10.0).clamp(0.0, 1.0), 1.0, 1.0, 1.0),
        // Formant II: morph is the vowel, the cutoff scales the formants (1 kHz = unity).
        FilterKind::Formant2 => (r.morph, (r.fc / 1_000.0).clamp(0.25, 4.0), 1.0, 1.0),
        // Formant III: the same with narrower, metallic resonances.
        FilterKind::Formant3 => (r.morph, (r.fc / 1_000.0).clamp(0.25, 4.0), 2.5, 2.0),
        _ => return None,
    };
    let x = vowel * 4.0;
    let i = (x as usize).min(3);
    let t = x - i as f64;
    let q = q_scale * 3.0 * 7f64.powf(r.res);
    let limit = 0.46 * r.fs;
    let mut p = FormantParams {
        freq: [0.0; 3],
        amp: [0.0; 3],
        k: [1.0 / q; 3],
    };
    for n in 0..3 {
        let (fa, da) = VOWELS[i][n];
        let (fb, db) = VOWELS[i + 1][n];
        let f = ((1.0 - t) * fa.ln() + t * fb.ln()).exp() * shift;
        let db = (1.0 - t) * da + t * db;
        if f <= limit {
            p.freq[n] = f;
            p.amp[n] = 10f64.powf(db / 20.0) * if n > 0 { boost } else { 1.0 };
        } else {
            p.freq[n] = limit;
        }
    }
    // Level: the power of a unity-peak band pass over the log-frequency axis is π·k/2; matching the mean over
    // 100 Hz … 8 kHz (4.38 e-folds) to 1 keeps the loudness of pink noise.
    let power: f64 = (0..3).map(|n| p.amp[n] * p.amp[n] * PI * p.k[n] / 2.0).sum::<f64>() / 4.382;
    let norm = if power > 1e-12 { (1.0 / power.sqrt()).clamp(0.05, 50.0) } else { 1.0 };
    for n in 0..3 {
        p.amp[n] *= norm;
    }
    Some(p)
}

// ---------------------------------------------------------------------------------------------------------------------
// The response curve
// ---------------------------------------------------------------------------------------------------------------------

/// The small-signal gain of the drive stage.
fn drive_gain(drive: f32) -> f64 {
    let a = drive_a(drive);
    if a < 1e-6 { 1.0 } else { a * 0.25 / (0.25 * a).tanh() }
}

fn drive_a(drive: f32) -> f64 {
    if drive.is_finite() { 10.0 * f64::from(drive.clamp(0.0, 1.0)) } else { 0.0 }
}

/// The complex response of `kind` at `tan(ω/2) = x_t` (the drive's gain not included).
fn kind_response(kind: FilterKind, r: &Resolved, x_t: f64, w: f64) -> C {
    let one = C::new(1.0, 0.0);
    let mut h = one;
    if let Some(m) = machine_params(kind, r) {
        let x = x_t / prewarp(m.f_eff, r.fs);
        let s = C::new(0.0, x);
        let den = if m.diode {
            diode_det(s) + C::new(m.k, 0.0)
        } else {
            let mut p = one;
            for _ in 0..m.n {
                p = p * (one + s);
            }
            p + C::new(m.k, 0.0)
        };
        return C::new(m.out_gain, 0.0) / den;
    }
    if let Some(c) = comb_params(kind, r) {
        let m = c.d.floor();
        let weights = hermite_weights(c.d - m);
        let mut hd = C::new(0.0, 0.0);
        for (i, wt) in weights.iter().enumerate() {
            hd = hd + C::polar(-w * (m - 1.0 + i as f64)).scale(*wt);
        }
        let lowpass = C::new(1.0 - c.a, 0.0) / (one - C::polar(-w).scale(c.a));
        let loop_gain = (lowpass * hd).scale(c.fb);
        h = if c.flanger {
            (one + hd / (one - loop_gain)).scale(0.5)
        } else {
            C::new(c.gain, 0.0) / (one - loop_gain.scale(c.sign))
        };
    }
    if let Some((n, fb)) = phaser_params(kind, r) {
        let x = x_t / prewarp(r.fc, r.fs);
        let stage = C::new(1.0, -x) / C::new(1.0, x);
        let mut a = one;
        for _ in 0..n {
            a = a * stage;
        }
        return (one + a / (one - a.scale(fb))).scale(0.5);
    }
    if let Some(f) = formant_params(kind, r) {
        let mut sum = C::new(0.0, 0.0);
        for n in 0..3 {
            if f.amp[n] > 0.0 {
                let x = x_t / prewarp(f.freq[n], r.fs);
                let band = C::new(0.0, f.k[n] * x) / C::new(1.0 - x * x, f.k[n] * x);
                sum = sum + band.scale(f.amp[n]);
            }
        }
        return sum;
    }
    if let Some(rec) = recipe(kind, r) {
        for sec in &rec.sections[..rec.count] {
            h = h * section_response(sec, x_t, r.fs);
        }
    }
    h
}

/// The magnitude response of a filter in dB at `out_db.len()` points, 20 Hz … 20 kHz, logarithmic
/// ([`curve_frequency`]), limited to −36 … +24 dB. It is the small-signal response, computed from the formulas the
/// filter is built from, including the second peak of LP + Peak, the notch of LP + Notch, the three formants, the
/// teeth of the combs and phasers, and the gain of the drive stage. `morph` is Fc2 or the vowel
/// ([`FilterKind::has_fc2`], [`FilterKind::has_vowel`]).
pub fn frequency_response(
    kind: FilterKind,
    cutoff_hz: f32,
    resonance: f32,
    drive: f32,
    morph: f32,
    sample_rate: f32,
    out_db: &mut [f32],
) {
    let r = resolve(cutoff_hz, resonance, morph, sample_rate);
    let gain = drive_gain(drive);
    let n = out_db.len();
    for (i, y) in out_db.iter_mut().enumerate() {
        let hz = f64::from(curve_frequency(i, n));
        let w = (2.0 * PI * hz / r.fs).min(PI - 1e-6);
        let h = kind_response(kind, &r, (0.5 * w).tan(), w);
        let db = 20.0 * (h.abs() * gain + 1e-12).log10();
        *y = if db.is_finite() { (db as f32).clamp(MIN_DB, MAX_DB) } else { MIN_DB };
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The filter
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
    k: f64,
}

impl SvfCoef {
    fn new(freq: f64, k: f64, fs: f64) -> Self {
        let g = prewarp(freq, fs);
        let a1 = 1.0 / (1.0 + g * (g + k));
        Self {
            a1,
            a2: g * a1,
            a3: g * g * a1,
            k,
        }
    }
}

impl Svf {
    /// One sample: the band-pass `v1` (peak gain 1/k) and the low-pass `v2`.
    #[inline]
    fn tick(&mut self, c: &SvfCoef, x: f64) -> (f64, f64) {
        let v3 = x - self.ic2;
        let v1 = c.a1 * self.ic1 + c.a2 * v3;
        let v2 = self.ic2 + c.a2 * self.ic1 + c.a3 * v3;
        self.ic1 = flush(2.0 * v1 - self.ic1);
        self.ic2 = flush(2.0 * v2 - self.ic2);
        (v1, v2)
    }
}

#[derive(Clone, Copy, Debug)]
struct SecPlan {
    ty: SecType,
    coef: SvfCoef,
    peak_m1: f64,
}

#[derive(Clone, Copy, Debug)]
struct Drive {
    a: f64,
    norm: f64,
}

impl Drive {
    fn new(drive: f32) -> Self {
        let a = drive_a(drive);
        if a < 1e-6 {
            Self { a: 0.0, norm: 1.0 }
        } else {
            Self {
                a,
                norm: 0.25 / (0.25 * a).tanh(),
            }
        }
    }

    #[inline]
    fn apply(&self, x: f64) -> f64 {
        if self.a == 0.0 { x } else { (self.a * x).tanh() * self.norm }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    Sections,
    Ladder,
    Comb,
    Phaser,
    Formant,
}

fn family(kind: FilterKind) -> Family {
    match kind {
        FilterKind::MgLow12 | FilterKind::MgLow24 | FilterKind::AcidLp => Family::Ladder,
        FilterKind::Comb | FilterKind::CombMinus | FilterKind::CombLp | FilterKind::FlangerPlus => Family::Comb,
        FilterKind::Phaser | FilterKind::Phaser8 => Family::Phaser,
        FilterKind::Formant | FilterKind::Formant2 | FilterKind::Formant3 => Family::Formant,
        _ => Family::Sections,
    }
}

type Mat = [[f64; 4]; 4];

/// The inverse of the top-left `n × n` block of `m` (Gauss-Jordan with partial pivoting); the identity if it is
/// singular.
fn invert(m: &Mat, n: usize) -> Mat {
    let mut identity = [[0.0; 4]; 4];
    for (i, row) in identity.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let mut a = [[0.0f64; 8]; 4];
    for i in 0..n {
        for j in 0..n {
            a[i][j] = m[i][j];
        }
        a[i][n + i] = 1.0;
    }
    for col in 0..n {
        let mut pivot = col;
        for row in col + 1..n {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        a.swap(col, pivot);
        let d = a[col][col];
        if d.abs() < 1e-300 {
            return identity;
        }
        for j in 0..2 * n {
            a[col][j] /= d;
        }
        for row in 0..n {
            if row != col {
                let f = a[row][col];
                if f != 0.0 {
                    for j in 0..2 * n {
                        a[row][j] -= f * a[col][j];
                    }
                }
            }
        }
    }
    let mut out = identity;
    for i in 0..n {
        for j in 0..n {
            out[i][j] = a[i][n + j];
        }
    }
    out
}

/// A ladder's solved matrices (see the module docs).
#[derive(Clone, Copy, Debug)]
struct MachinePlan {
    n: usize,
    g: f64,
    k: f64,
    sat: f64,
    out_gain: f64,
    /// I + gA, and the inverses of I − gA + g·k·B·Cᵀ (closed loop) and of I − gA (loop opened).
    p: Mat,
    closed: Mat,
    open: Mat,
}

fn build_machine(m: &MachineParams, fs: f64) -> MachinePlan {
    let g = prewarp(m.f_eff, fs);
    let n = m.n;
    let mut a: Mat = [[0.0; 4]; 4];
    if m.diode {
        a = [[-2.0, 1.0, 0.0, 0.0], [1.0, -2.0, 1.0, 0.0], [0.0, 1.0, -2.0, 1.0], [0.0, 0.0, 1.0, -1.0]];
    } else {
        for i in 0..n {
            a[i][i] = -1.0;
            if i > 0 {
                a[i][i - 1] = 1.0;
            }
        }
    }
    let (mut p, mut open_m, mut closed_m) = ([[0.0; 4]; 4], [[0.0; 4]; 4], [[0.0; 4]; 4]);
    for i in 0..n {
        for j in 0..n {
            let id = if i == j { 1.0 } else { 0.0 };
            p[i][j] = id + g * a[i][j];
            open_m[i][j] = id - g * a[i][j];
            closed_m[i][j] = open_m[i][j];
        }
    }
    closed_m[0][n - 1] += g * m.k;
    MachinePlan {
        n,
        g,
        k: m.k,
        sat: m.sat,
        out_gain: m.out_gain,
        p,
        closed: invert(&closed_m, n),
        open: invert(&open_m, n),
    }
}

#[derive(Clone, Copy, Debug)]
struct CombPlan {
    a: f64,
    m: usize,
    weights: [f64; 4],
    fb: f64,
    sign: f64,
    gain: f64,
    flanger: bool,
}

#[derive(Clone, Copy, Debug)]
struct PhaserPlan {
    n: usize,
    /// The stage's one-pole gain G = g/(1 + g), and the closed-form feedback terms (module docs).
    big_g: f64,
    ga: f64,
    state_weights: [f64; 8],
    fb: f64,
}

#[derive(Clone, Copy, Debug)]
struct Plan {
    kind: FilterKind,
    family: Family,
    drive: Drive,
    secs: [SecPlan; 4],
    n_secs: usize,
    machine: MachinePlan,
    comb: CombPlan,
    phaser: PhaserPlan,
    form_coef: [SvfCoef; 3],
    form_out: [f64; 3],
}

impl Plan {
    fn build(kind: FilterKind, r: &Resolved, drive: f32) -> Self {
        let blank_sec = SecPlan {
            ty: SecType::Lp,
            coef: SvfCoef::default(),
            peak_m1: 0.0,
        };
        let mut plan = Self {
            kind,
            family: family(kind),
            drive: Drive::new(drive),
            secs: [blank_sec; 4],
            n_secs: 0,
            machine: build_machine(
                &MachineParams {
                    n: 1,
                    diode: false,
                    k: 0.0,
                    f_eff: 1_000.0,
                    out_gain: 1.0,
                    sat: 1.0,
                },
                r.fs,
            ),
            comb: CombPlan {
                a: 0.0,
                m: 2,
                weights: [0.0, 1.0, 0.0, 0.0],
                fb: 0.0,
                sign: 1.0,
                gain: 1.0,
                flanger: false,
            },
            phaser: PhaserPlan {
                n: 4,
                big_g: 0.5,
                ga: 0.0,
                state_weights: [0.0; 8],
                fb: 0.0,
            },
            form_coef: [SvfCoef::default(); 3],
            form_out: [0.0; 3],
        };
        if let Some(rec) = recipe(kind, r) {
            plan.n_secs = rec.count;
            for (i, s) in rec.sections[..rec.count].iter().enumerate() {
                plan.secs[i] = SecPlan {
                    ty: s.ty,
                    coef: SvfCoef::new(s.freq, s.k, r.fs),
                    peak_m1: s.gain - 1.0,
                };
            }
        }
        if let Some(m) = machine_params(kind, r) {
            plan.machine = build_machine(&m, r.fs);
        }
        if let Some(c) = comb_params(kind, r) {
            let m = c.d.floor();
            plan.comb = CombPlan {
                a: c.a,
                m: m as usize,
                weights: hermite_weights(c.d - m),
                fb: c.fb,
                sign: c.sign,
                gain: c.gain,
                flanger: c.flanger,
            };
        }
        if let Some((n, fb)) = phaser_params(kind, r) {
            let g = prewarp(r.fc, r.fs);
            let big_g = g / (1.0 + g);
            let alpha = 2.0 * big_g - 1.0;
            let beta = 2.0 * (1.0 - big_g);
            let mut weights = [0.0; 8];
            for (j, w) in weights.iter_mut().enumerate().take(n) {
                *w = beta * alpha.powi((n - 1 - j) as i32);
            }
            plan.phaser = PhaserPlan {
                n,
                big_g,
                ga: alpha.powi(n as i32),
                state_weights: weights,
                fb,
            };
        }
        if let Some(f) = formant_params(kind, r) {
            for n in 0..3 {
                plan.form_coef[n] = SvfCoef::new(f.freq[n], f.k[n], r.fs);
                plan.form_out[n] = f.amp[n] * f.k[n];
            }
        }
        plan
    }
}

/// One channel's states.
struct Channel {
    sv: [Svf; 4],
    y: [f64; 4],
    u_prev: f64,
    ap: [f64; 8],
    damp: f64,
    buf: [f32; COMB_LEN],
    write: usize,
}

impl Channel {
    fn new() -> Self {
        Self {
            sv: [Svf::default(); 4],
            y: [0.0; 4],
            u_prev: 0.0,
            ap: [0.0; 8],
            damp: 0.0,
            buf: [0.0; COMB_LEN],
            write: 0,
        }
    }

    fn clear(&mut self) {
        self.sv = [Svf::default(); 4];
        self.y = [0.0; 4];
        self.u_prev = 0.0;
        self.ap = [0.0; 8];
        self.damp = 0.0;
        self.buf.fill(0.0);
        self.write = 0;
    }

    #[inline]
    fn sections(&mut self, p: &Plan, x: f64) -> f64 {
        let mut v = x;
        for i in 0..p.n_secs {
            let s = &p.secs[i];
            let (band, low) = self.sv[i].tick(&s.coef, v);
            let k = s.coef.k;
            v = match s.ty {
                SecType::Lp => low,
                SecType::Hp => v - k * band - low,
                SecType::Bp => k * band,
                SecType::Notch => v - k * band,
                SecType::Peak => v + s.peak_m1 * k * band,
                SecType::Allpass => v - 2.0 * k * band,
            };
        }
        v
    }

    #[inline]
    fn ladder(&mut self, p: &Plan, x: f64) -> f64 {
        let m = &p.machine;
        let n = m.n;
        let mut rhs = [0.0f64; 4];
        for i in 0..n {
            let mut s = 0.0;
            for j in 0..n {
                s += m.p[i][j] * self.y[j];
            }
            rhs[i] = s;
        }
        rhs[0] += m.g * (x + self.u_prev);
        // The loop closed, linear: what the feedback would be.
        let mut yn = 0.0;
        for j in 0..n {
            yn += m.closed[n - 1][j] * rhs[j];
        }
        let u_lin = x - m.k * yn;
        // The loop signal saturates; the stages are solved again with it.
        let u = (m.sat * u_lin).tanh() / m.sat;
        rhs[0] += m.g * (u - x);
        let mut y = [0.0f64; 4];
        for i in 0..n {
            let mut s = 0.0;
            for j in 0..n {
                s += m.open[i][j] * rhs[j];
            }
            y[i] = flush(s);
        }
        self.y = y;
        self.u_prev = u;
        y[n - 1] * m.out_gain
    }

    #[inline]
    fn comb(&mut self, p: &Plan, x: f64) -> f64 {
        let c = &p.comb;
        let at = |buf: &[f32; COMB_LEN], write: usize, k: usize| f64::from(buf[(write + COMB_LEN - k) % COMB_LEN]);
        let d = c.weights[0] * at(&self.buf, self.write, c.m - 1)
            + c.weights[1] * at(&self.buf, self.write, c.m)
            + c.weights[2] * at(&self.buf, self.write, c.m + 1)
            + c.weights[3] * at(&self.buf, self.write, c.m + 2);
        self.damp = flush((1.0 - c.a) * d + c.a * self.damp);
        let line = x + c.sign * c.fb * self.damp;
        self.buf[self.write] = flush32(line as f32);
        self.write = (self.write + 1) % COMB_LEN;
        if c.flanger { 0.5 * (x + d) } else { line * c.gain }
    }

    #[inline]
    fn phaser(&mut self, p: &Plan, x: f64) -> f64 {
        let ph = &p.phaser;
        let n = ph.n;
        let mut state_part = 0.0;
        for j in 0..n {
            state_part += ph.state_weights[j] * self.ap[j];
        }
        let y_n = (ph.ga * x + state_part) / (1.0 - ph.fb * ph.ga);
        let mut u = x + ph.fb * y_n;
        for j in 0..n {
            let v = (u - self.ap[j]) * ph.big_g;
            let low = v + self.ap[j];
            self.ap[j] = flush(low + v);
            u = 2.0 * low - u;
        }
        0.5 * (x + u)
    }

    #[inline]
    fn formants(&mut self, p: &Plan, x: f64) -> f64 {
        let mut sum = 0.0;
        for n in 0..3 {
            let (band, _) = self.sv[n].tick(&p.form_coef[n], x);
            sum += p.form_out[n] * band;
        }
        sum
    }

    #[inline]
    fn tick(&mut self, p: &Plan, input: f64) -> f64 {
        let x = p.drive.apply(input);
        let y = match p.family {
            Family::Sections => self.sections(p, x),
            Family::Ladder => self.ladder(p, x),
            Family::Comb => {
                let c = self.comb(p, x);
                if p.n_secs > 0 { self.sections(p, c) } else { c }
            }
            Family::Phaser => self.phaser(p, x),
            Family::Formant => self.formants(p, x),
        };
        flush(y)
    }
}

/// The stereo filter: one of the 32 kinds, two channels.
pub struct SerumFilter {
    sample_rate: f32,
    plan: Plan,
    ch: [Channel; 2],
    /// The arguments of the last `set_params`, to skip the work when nothing changed.
    key: [u32; 6],
}

impl SerumFilter {
    /// A filter at `sample_rate`: LP 12 at 1 kHz, no resonance, no drive.
    pub fn new(sample_rate: f32) -> Self {
        let r = resolve(1_000.0, 0.0, 0.5, sample_rate);
        Self {
            sample_rate: r.fs as f32,
            plan: Plan::build(FilterKind::Lp12, &r, 0.0),
            ch: [Channel::new(), Channel::new()],
            key: [u32::MAX; 6],
        }
    }

    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    pub fn kind(&self) -> FilterKind {
        self.plan.kind
    }

    /// Clears every state.
    pub fn reset(&mut self) {
        self.ch[0].clear();
        self.ch[1].clear();
    }

    /// Sets the filter: its `kind`, the cutoff in Hz (kept below 0.46·fs), `resonance`, `drive` and `morph` in 0..=1
    /// (Fc2 or the vowel: [`FilterKind::has_fc2`], [`FilterKind::has_vowel`]), and the sample rate. Changing the
    /// kind clears the states. Call it at control rate with smoothed values; it does nothing when called again with
    /// the same arguments.
    pub fn set_params(
        &mut self,
        kind: FilterKind,
        cutoff_hz: f32,
        resonance: f32,
        drive: f32,
        morph: f32,
        sample_rate: f32,
    ) {
        let key = [
            u32::from(kind.index()),
            cutoff_hz.to_bits(),
            resonance.to_bits(),
            drive.to_bits() ^ morph.to_bits().rotate_left(7),
            sample_rate.to_bits(),
            morph.to_bits(),
        ];
        if key == self.key {
            return;
        }
        self.key = key;
        let r = resolve(cutoff_hz, resonance, morph, sample_rate);
        if kind != self.plan.kind {
            self.reset();
        }
        self.sample_rate = r.fs as f32;
        self.plan = Plan::build(kind, &r, drive);
    }

    /// One stereo frame through the filter. No allocation, no lock.
    #[inline]
    pub fn process_frame(&mut self, left: f32, right: f32) -> (f32, f32) {
        let clean = |x: f32| if x.is_finite() { f64::from(x) } else { 0.0 };
        let l = self.ch[0].tick(&self.plan, clean(left));
        let r = self.ch[1].tick(&self.plan, clean(right));
        if !(l.is_finite() && r.is_finite()) {
            // A bad state must not live on.
            self.reset();
            return (0.0, 0.0);
        }
        (flush32(l as f32), flush32(r as f32))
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

    /// The measured gain in dB of a sine through the filter (a small amplitude keeps every stage linear).
    fn measured_db(kind: FilterKind, fc: f32, res: f32, morph: f32, hz: f32) -> f32 {
        let mut f = SerumFilter::new(FS);
        f.set_params(kind, fc, res, 0.0, morph, FS);
        let amp = 1e-3f32;
        let n = (0.8 * FS) as usize;
        let from = n - (0.1 * FS) as usize;
        let mut sum = 0.0f64;
        for i in 0..n {
            let x = amp * (TAU * hz * i as f32 / FS).sin();
            let (l, _) = f.process_frame(x, x);
            if i >= from {
                sum += f64::from(l) * f64::from(l);
            }
        }
        let rms = (sum / (n - from) as f64).sqrt() * std::f64::consts::SQRT_2;
        20.0 * (rms / f64::from(amp)).log10() as f32
    }

    fn curve(kind: FilterKind, fc: f32, res: f32, drive: f32, morph: f32) -> Vec<f32> {
        let mut out = vec![0.0f32; 960];
        frequency_response(kind, fc, res, drive, morph, FS, &mut out);
        out
    }

    fn nearest(hz: f32, n: usize) -> usize {
        (0..n)
            .min_by(|&a, &b| (curve_frequency(a, n) - hz).abs().total_cmp(&(curve_frequency(b, n) - hz).abs()))
            .unwrap()
    }

    #[test]
    fn the_first_eleven_indices_are_fixed_and_there_are_thirty_two() {
        let old = [
            "LP 12", "LP 24", "HP 12", "HP 24", "BP 12", "BP 24", "Notch", "Comb+", "Formant I", "Allpass", "Phaser 4",
        ];
        for (i, name) in old.iter().enumerate() {
            assert_eq!(FilterKind::ALL[i].index() as usize, i);
            assert_eq!(FilterKind::ALL[i].name(), *name);
        }
        let new = [
            (11, "MG Low 12"),
            (12, "MG Low 24"),
            (13, "Acid LP"),
            (14, "LP 36"),
            (15, "HP 36"),
            (16, "Peak 12"),
            (17, "Peak 24"),
            (18, "LP + Notch"),
            (19, "LP + Peak"),
            (20, "LP + HP"),
            (21, "BP + Notch"),
            (22, "BP + Peak"),
            (23, "HP + Notch"),
            (24, "HP + Peak"),
            (25, "Comb-"),
            (26, "Comb + LP"),
            (27, "Formant II"),
            (28, "Formant III"),
            (29, "Flanger+"),
            (30, "Phaser 8"),
            (31, "Diffusor"),
        ];
        for (i, name) in new {
            assert_eq!(FilterKind::ALL[i].index() as usize, i);
            assert_eq!(FilterKind::ALL[i].name(), name);
        }
        assert_eq!(FilterKind::ALL.len(), FILTER_KIND_COUNT);
        for (i, k) in FilterKind::ALL.iter().enumerate() {
            assert_eq!(FilterKind::from_index(i as u8), Some(*k));
        }
        assert_eq!(FilterKind::from_index(32), None);
        let mut names: Vec<&str> = FilterKind::ALL.iter().map(|k| k.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), FILTER_KIND_COUNT);
    }

    #[test]
    fn every_kind_is_in_exactly_one_category() {
        let mut seen = [0u8; FILTER_KIND_COUNT];
        for (_, kinds) in FILTER_CATEGORIES {
            for k in *kinds {
                seen[k.index() as usize] += 1;
            }
        }
        assert!(seen.iter().all(|&c| c == 1), "{seen:?}");
        let names: Vec<&str> = FILTER_CATEGORIES.iter().map(|(n, _)| *n).collect();
        assert_eq!(names, ["Standard", "Ladder / Acid", "Multi (Dual)", "Comb / Formant", "Phaser / Misc"]);
    }

    #[test]
    fn fc2_belongs_to_the_dual_filters_and_comb_lp() {
        let with: Vec<u8> = FilterKind::ALL.iter().filter(|k| k.has_fc2()).map(|k| k.index()).collect();
        assert_eq!(with, [18, 19, 20, 21, 22, 23, 24, 26]);
        let vowels: Vec<u8> = FilterKind::ALL.iter().filter(|k| k.has_vowel()).map(|k| k.index()).collect();
        assert_eq!(vowels, [27, 28]);
        // −24 … +36 semitones from the cutoff; the absolute form is 20·2^(10·morph).
        assert!((fc2_hz(1_000.0, 0.0, FS) - 250.0).abs() < 0.5);
        assert!((fc2_hz(1_000.0, 0.4, FS) - 1_000.0).abs() < 0.5);
        assert!((fc2_hz(500.0, 1.0, FS) - 4_000.0).abs() < 1.0);
        assert!((fc2_absolute_hz(0.0) - 20.0).abs() < 1e-3 && (fc2_absolute_hz(1.0) - 20_480.0).abs() < 1.0);
        // It never goes past 0.46·fs.
        assert!(fc2_hz(15_000.0, 1.0, FS) <= 0.46 * FS + 1.0);
    }

    #[test]
    fn nothing_blows_up_at_maximum_resonance_and_drive() {
        let mut seed = 0xC0FFEE_u32;
        for kind in FilterKind::ALL {
            for cutoff in [20.0, 100.0, 1_000.0, 5_000.0, 12_000.0, 18_000.0] {
                for morph in [0.0, 1.0] {
                    for rate in [44_100.0, 96_000.0] {
                        let mut f = SerumFilter::new(rate);
                        f.set_params(kind, cutoff, 1.0, 1.0, morph, rate);
                        for i in 0..3_000 {
                            let burst = if (i / 500) % 2 == 0 { 1.0 } else { 0.05 };
                            let x = noise(&mut seed) * burst;
                            let (l, r) = f.process_frame(x, -x);
                            assert!(
                                l.is_finite() && r.is_finite() && l.abs() < 1_000.0 && r.abs() < 1_000.0,
                                "{kind:?} fc {cutoff} morph {morph} at {rate}: {l} {r}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_self_oscillating_ladder_stays_bounded_and_the_tail_of_the_others_dies() {
        for kind in [FilterKind::MgLow24, FilterKind::AcidLp, FilterKind::MgLow12] {
            let mut f = SerumFilter::new(FS);
            f.set_params(kind, 800.0, 1.0, 0.0, 0.5, FS);
            let mut seed = 5u32;
            for _ in 0..4_800 {
                f.process_frame(noise(&mut seed), 0.0);
            }
            let mut peak = 0.0f32;
            for _ in 0..48_000 {
                let (l, _) = f.process_frame(0.0, 0.0);
                peak = peak.max(l.abs());
            }
            assert!(peak < 20.0, "{kind:?}: {peak}");
        }
        for kind in [FilterKind::Lp24, FilterKind::Comb, FilterKind::Phaser8, FilterKind::Formant2] {
            let mut f = SerumFilter::new(FS);
            f.set_params(kind, 1_000.0, 0.8, 0.0, 0.5, FS);
            let mut seed = 6u32;
            for _ in 0..4_800 {
                f.process_frame(noise(&mut seed), 0.0);
            }
            let mut last = (1.0, 1.0);
            for _ in 0..(8.0 * FS) as usize {
                last = f.process_frame(0.0, 0.0);
            }
            assert_eq!(last, (0.0, 0.0), "{kind:?}");
        }
    }

    #[test]
    fn the_plotted_curve_is_what_the_filter_does() {
        // Every kind, a small sine at several frequencies, against the analytic curve.
        let fc = 1_200.0;
        for kind in FilterKind::ALL {
            let freqs = [150.0, 400.0, 900.0, 1_200.0, 1_700.0, 3_000.0, 7_000.0];
            let mut db = [0.0f32; 7];
            // The curve at exactly these frequencies: ask for a one-point curve at each by building it by hand.
            for (i, &hz) in freqs.iter().enumerate() {
                let r = resolve(fc, 0.5, 0.5, FS);
                let w = (2.0 * PI * f64::from(hz) / r.fs).min(PI - 1e-6);
                let h = kind_response(kind, &r, (0.5 * w).tan(), w);
                db[i] = (20.0 * (h.abs() + 1e-12).log10()) as f32;
            }
            for (i, &hz) in freqs.iter().enumerate() {
                if db[i] < -30.0 || db[i] > 24.0 {
                    continue;
                }
                let got = measured_db(kind, fc, 0.5, 0.5, hz);
                assert!((got - db[i]).abs() < 0.3, "{kind:?} at {hz} Hz: measured {got:.2} dB, curve {:.2} dB", db[i]);
            }
        }
    }

    #[test]
    fn the_curve_function_samples_that_response_on_a_log_axis() {
        let out = curve(FilterKind::Lp12, 1_000.0, 0.3, 0.0, 0.5);
        assert_eq!(out.len(), 960);
        assert!(out.iter().all(|v| (MIN_DB..=MAX_DB).contains(v)));
        // Flat below the cutoff, down far above it.
        assert!(out[nearest(100.0, 960)].abs() < 0.5);
        assert!(out[nearest(15_000.0, 960)] < -30.0);
        // Ends and sizes: a 96-point curve and a one-point curve work too.
        let mut short = [0.0f32; 96];
        frequency_response(FilterKind::Hp12, 2_000.0, 0.0, 0.0, 0.5, FS, &mut short);
        assert!(short[0] < -30.0 && short[95].abs() < 1.0);
        let mut one = [0.0f32; 1];
        frequency_response(FilterKind::Notch, 1_000.0, 0.0, 0.0, 0.5, FS, &mut one);
        assert!(one[0].is_finite());
        frequency_response(FilterKind::Notch, 1_000.0, 0.0, 0.0, 0.5, FS, &mut []);
        assert_eq!(curve_frequency(0, 96), 20.0);
        assert!((curve_frequency(95, 96) - 20_000.0).abs() < 1.0);
    }

    #[test]
    fn the_curves_show_what_the_names_promise() {
        let n = 960;
        // LP + Notch: a deep notch at Fc2 (cutoff 5 kHz, morph 0.1 is 18 semitones down: 1.77 kHz).
        let c = curve(FilterKind::LpNotch, 5_000.0, 0.0, 0.0, 0.1);
        let fc2 = fc2_hz(5_000.0, 0.1, FS);
        assert!(c[nearest(fc2, n)] < -20.0, "{}", c[nearest(fc2, n)]);
        assert!(c[nearest(300.0, n)].abs() < 1.0);
        // LP + Peak: a second hump at Fc2 (cutoff 2 kHz, morph 0.6 is 12 semitones up: 4 kHz) that the plain low pass lacks.
        let (dual, plain) = (curve(FilterKind::LpPeak, 2_000.0, 0.6, 0.0, 0.6), curve(FilterKind::Lp12, 2_000.0, 0.6, 0.0, 0.6));
        let i = nearest(4_000.0, n);
        assert!(dual[i] - plain[i] > 8.0, "{} vs {}", dual[i], plain[i]);
        // Peak 12 at res 0.5 is +12 dB at its centre; flat far away.
        let c = curve(FilterKind::Peak12, 1_000.0, 0.5, 0.0, 0.5);
        assert!((c[nearest(1_000.0, n)] - 12.0).abs() < 0.5);
        assert!(c[nearest(40.0, n)].abs() < 0.5);
        // Allpasses are flat.
        for kind in [FilterKind::Allpass, FilterKind::Diffusor] {
            let c = curve(kind, 1_000.0, 0.8, 0.0, 0.5);
            assert!(c.iter().all(|v| v.abs() < 0.05), "{kind:?}");
        }
        // The three formants of Formant II (vowel A at 1 kHz) are three humps.
        let c = curve(FilterKind::Formant2, 1_000.0, 0.9, 0.0, 0.0);
        let humps = (1..n - 1).filter(|&i| c[i] > c[i - 1] && c[i] >= c[i + 1] && curve_frequency(i, n) > 200.0 && curve_frequency(i, n) < 5_000.0 && c[i] > MIN_DB + 3.0).count();
        assert!(humps >= 3, "{humps}");
        // A phaser has teeth: Phaser 8 has four notches.
        let c = curve(FilterKind::Phaser8, 1_000.0, 0.0, 0.0, 0.5);
        let notches = (1..n - 1).filter(|&i| c[i] < c[i - 1] && c[i] <= c[i + 1] && c[i] < -15.0).count();
        assert!(notches >= 3, "{notches}");
        // A comb at high feedback swings by more than 20 dB.
        let c = curve(FilterKind::Comb, 1_000.0, 1.0, 0.0, 0.5);
        let (lo, hi) = c.iter().fold((f32::MAX, f32::MIN), |(l, h), &v| (l.min(v), h.max(v)));
        assert!(hi - lo > 20.0, "{lo} {hi}");
        // The drive stage's gain is in the curve: up by at most 8 dB.
        let (a, b) = (curve(FilterKind::Lp12, 8_000.0, 0.0, 0.0, 0.5), curve(FilterKind::Lp12, 8_000.0, 0.0, 1.0, 0.5));
        let rise = b[nearest(100.0, n)] - a[nearest(100.0, n)];
        assert!(rise > 6.0 && rise < 8.5, "{rise}");
    }

    #[test]
    fn the_drive_keeps_a_quarter_scale_signal_at_its_level() {
        let level = |drive: f32, kind: FilterKind| {
            let mut f = SerumFilter::new(FS);
            f.set_params(kind, 8_000.0, 0.0, drive, 0.5, FS);
            let mut sum = 0.0f64;
            for i in 0..48_000 {
                let x = 0.25 * (TAU * 100.0 * i as f32 / FS).sin();
                let (l, _) = f.process_frame(x, x);
                if i > 4_800 {
                    sum += f64::from(l) * f64::from(l);
                }
            }
            10.0 * (sum / 43_200.0).log10() as f32
        };
        let clean = level(0.0, FilterKind::Lp12);
        for drive in [0.2, 0.5, 1.0] {
            assert!((level(drive, FilterKind::Lp12) - clean).abs() < 3.0, "drive {drive}");
        }
        // And a loud signal is held down by it: no level of 4× at the output.
        let mut f = SerumFilter::new(FS);
        f.set_params(FilterKind::Lp12, 8_000.0, 0.0, 1.0, 0.5, FS);
        let peak = (0..9_600)
            .map(|i| f.process_frame(4.0 * (TAU * 100.0 * i as f32 / FS).sin(), 0.0).0.abs())
            .fold(0.0f32, f32::max);
        assert!(peak < 0.5, "{peak}");
    }

    #[test]
    fn switching_kinds_clears_the_state_and_junk_is_safe() {
        let mut f = SerumFilter::new(FS);
        f.set_params(FilterKind::Comb, 200.0, 0.9, 0.0, 0.5, FS);
        let mut seed = 3u32;
        for _ in 0..4_000 {
            f.process_frame(noise(&mut seed), 0.0);
        }
        f.set_params(FilterKind::Lp12, 1_000.0, 0.0, 0.0, 0.5, FS);
        assert_eq!(f.kind(), FilterKind::Lp12);
        assert_eq!(f.process_frame(0.0, 0.0), (0.0, 0.0));
        // Same arguments again do nothing; junk arguments are clamped; NaN input is silence.
        f.set_params(FilterKind::Lp12, 1_000.0, 0.0, 0.0, 0.5, FS);
        f.set_params(FilterKind::Lp24, f32::NAN, f32::INFINITY, -4.0, f32::NAN, f32::NAN);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let (l, r) = f.process_frame(bad, bad);
            assert!(l.is_finite() && r.is_finite());
        }
        f.set_params(FilterKind::Lp24, 1e9, 9.0, 9.0, 9.0, 1.0);
        assert!(f.process_frame(0.5, 0.5).0.is_finite());
        assert!(f.sample_rate() >= 8_000.0);
    }

    #[test]
    fn the_comb_line_fits_the_lowest_cutoffs_at_any_rate() {
        for rate in [44_100.0, 96_000.0, 192_000.0] {
            for kind in [FilterKind::Comb, FilterKind::CombMinus, FilterKind::CombLp, FilterKind::FlangerPlus] {
                let mut f = SerumFilter::new(rate);
                f.set_params(kind, 20.0, 1.0, 0.0, 0.5, rate);
                let mut seed = 8u32;
                for _ in 0..20_000 {
                    let (l, r) = f.process_frame(noise(&mut seed), 0.0);
                    assert!(l.is_finite() && r.is_finite() && l.abs() < 100.0);
                }
                let mut c = [0.0f32; 96];
                frequency_response(kind, 20.0, 1.0, 0.0, 0.5, rate, &mut c);
                assert!(c.iter().all(|v| v.is_finite()));
            }
        }
    }

    #[test]
    fn the_two_channels_are_independent() {
        for kind in FilterKind::ALL {
            let mut f = SerumFilter::new(FS);
            f.set_params(kind, 900.0, 0.4, 0.2, 0.3, FS);
            let mut seed = 2u32;
            let mut worst = 0.0f32;
            for _ in 0..4_000 {
                let x = noise(&mut seed);
                let (_, r) = f.process_frame(x, 0.0);
                worst = worst.max(r.abs());
            }
            assert_eq!(worst, 0.0, "{kind:?}: the right channel moved with only the left fed");
        }
    }
}
