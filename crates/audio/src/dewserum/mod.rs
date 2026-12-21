//! DewSerum 2: three-oscillator wavetable & DewWarp sampler synth with dual Warp (FM/PD/RM), Phase, 32-type Dual Filters, 4 ADSR, 8 LFO, 4 Macros & 16-slot Matrix.

pub mod filters;
pub mod fx;
pub mod modulation;
pub mod wavetable;

use std::sync::Arc;

use crate::ProcessContext;
use crate::dewwarp::{DewWarp, WarpMode as TimeWarpMode};
use crate::instrument::Instrument;
use crate::voice::{LFO_SYNC_BEATS, lfo_rate_hz, tempo_step};

pub use filters::{FILTER_KIND_COUNT, FilterKind, SerumFilter};
use fx::{
    FX_KIND, FX_MIX, FX_ON, FX_P1, FX_P2, FX_P3, FX_P4, FX_P5, FX_P6, FX_P7, FX_SLOTS, FX_SUB,
    FxKind, FxRack, SlotInputs,
};
use modulation::{
    AdsrParams, CurvePreset, Envelope, Lfo, LfoCurve, LfoSettings, LfoTable, LfoTrig, ModDest,
    ModInputs, ModMatrix, SLOT_PARAMS, choice,
};
use wavetable::{
    CUSTOM_MENU_INDEX, CustomTable, Reader, SamplerData, TABLE_MENU_COUNT, WavetableBank, bank,
    set_preview_custom, set_preview_sample,
};

pub const TICK: usize = 32;
pub const MAX_VOICES: usize = 8;
pub const MAX_UNISON: usize = 12;
pub const OSC_COUNT: usize = 3;
pub const LFO_COUNT: usize = 8;
pub const ENV_COUNT: usize = 4;
pub const MACRO_COUNT: usize = 4;

pub const SCOPE_SAMPLES: usize = 128;
pub const ANALYSIS_LEN: usize = 144;

const MAX_DETUNE_SEMITONES: f32 = 1.0;
const LFO_SMOOTH_SECONDS: f32 = 0.002;
const PITCH_BEND: usize = 4;
const MOD_WHEEL: usize = 8;

/// Oscillator warp modes (indices 0..=10 fixed for backwards compatibility).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarpMode {
    Off = 0,
    BendPlus = 1,
    BendMinus = 2,
    BendBipolar = 3,
    Pwm = 4,
    Mirror = 5,
    Pd = 6,
    Quantize = 7,
    Remap1 = 8,
    Remap2 = 9,
    FmSub = 10,
    FmOscA = 11,
    FmOscB = 12,
    FmOscC = 13,
    FmNoise = 14,
    PdOscA = 15,
    PdOscB = 16,
    PdOscC = 17,
    PdSub = 18,
    RmOscA = 19,
    RmOscB = 20,
    RmOscC = 21,
    RmSub = 22,
}

pub const WARP_MODE_COUNT: usize = 23;

impl WarpMode {
    pub const ALL: [WarpMode; WARP_MODE_COUNT] = [
        Self::Off,
        Self::BendPlus,
        Self::BendMinus,
        Self::BendBipolar,
        Self::Pwm,
        Self::Mirror,
        Self::Pd,
        Self::Quantize,
        Self::Remap1,
        Self::Remap2,
        Self::FmSub,
        Self::FmOscA,
        Self::FmOscB,
        Self::FmOscC,
        Self::FmNoise,
        Self::PdOscA,
        Self::PdOscB,
        Self::PdOscC,
        Self::PdSub,
        Self::RmOscA,
        Self::RmOscB,
        Self::RmOscC,
        Self::RmSub,
    ];

    pub const NAMES: [&'static str; WARP_MODE_COUNT] = [
        "Off",
        "Bend+",
        "Bend-",
        "Bend+/-",
        "PWM",
        "Mirror",
        "PD",
        "Quantize",
        "Remap 1",
        "Remap 2",
        "FM <- Sub",
        "FM <- A",
        "FM <- B",
        "FM <- C",
        "FM <- Noise",
        "PD <- A",
        "PD <- B",
        "PD <- C",
        "PD <- Sub",
        "RM <- A",
        "RM <- B",
        "RM <- C",
        "RM <- Sub",
    ];

    pub fn from_param(v: f32) -> Self {
        Self::ALL[choice(v, WARP_MODE_COUNT)]
    }
}

pub const WARP_CATEGORIES: &[(&str, &[WarpMode])] = &[
    ("Off", &[WarpMode::Off]),
    (
        "Bend / PWM",
        &[
            WarpMode::BendPlus,
            WarpMode::BendMinus,
            WarpMode::BendBipolar,
            WarpMode::Pwm,
            WarpMode::Mirror,
        ],
    ),
    (
        "Phase / Dist",
        &[
            WarpMode::Pd,
            WarpMode::Quantize,
            WarpMode::Remap1,
            WarpMode::Remap2,
        ],
    ),
    (
        "FM (Freq Mod)",
        &[
            WarpMode::FmOscA,
            WarpMode::FmOscB,
            WarpMode::FmOscC,
            WarpMode::FmSub,
            WarpMode::FmNoise,
        ],
    ),
    (
        "PD (Phase Dist)",
        &[
            WarpMode::PdOscA,
            WarpMode::PdOscB,
            WarpMode::PdOscC,
            WarpMode::PdSub,
        ],
    ),
    (
        "RM (Ring Mod)",
        &[
            WarpMode::RmOscA,
            WarpMode::RmOscB,
            WarpMode::RmOscC,
            WarpMode::RmSub,
        ],
    ),
];

#[inline]
pub fn apply_warp(phase: u32, mode: WarpMode, amount: f32) -> u32 {
    if amount <= 1e-4 {
        return phase;
    }
    let p = (phase as f32) * (1.0 / 4_294_967_296.0);
    let a = amount.clamp(0.0, 0.98);
    let warped = match mode {
        WarpMode::BendPlus => {
            let pivot = 0.5 * (1.0 - 0.85 * a);
            if p < pivot { 0.5 * (p / pivot.max(1e-4)) } else { 0.5 + 0.5 * ((p - pivot) / (1.0 - pivot).max(1e-4)) }
        }
        WarpMode::BendMinus => {
            let pivot = 0.5 * (1.0 + 0.85 * a);
            if p < pivot { 0.5 * (p / pivot.max(1e-4)) } else { 0.5 + 0.5 * ((p - pivot) / (1.0 - pivot).max(1e-4)) }
        }
        WarpMode::BendBipolar => {
            let k = 1.0 + 3.0 * a;
            let s = (p * std::f32::consts::TAU).sin() * (0.14 * a);
            (p + s * k * 0.35).rem_euclid(1.0)
        }
        WarpMode::Pwm => {
            let duty = (0.5 * (1.0 - 0.9 * a)).max(0.02);
            if p < duty { 0.5 * (p / duty) } else { 0.5 + 0.5 * ((p - duty) / (1.0 - duty)) }
        }
        WarpMode::Mirror => {
            let fold = 1.0 + 3.0 * a;
            let x = (p * fold) % 2.0;
            if x <= 1.0 { x } else { 2.0 - x }
        }
        WarpMode::Pd => {
            let knee = (0.5 * (1.0 - 0.92 * a)).max(0.01);
            if p < knee { 0.5 * (p / knee) } else { 0.5 + 0.5 * ((p - knee) / (1.0 - knee)) }
        }
        WarpMode::Quantize => {
            let steps = (64.0 * (1.0 - 0.92 * a)).max(3.0);
            (p * steps).floor() / steps
        }
        WarpMode::Remap1 => {
            let m = 1.0 + 4.0 * a;
            (p + 0.12 * a * (p * std::f32::consts::TAU * m).sin()).rem_euclid(1.0)
        }
        WarpMode::Remap2 => {
            let p2 = (p * 2.0) % 1.0;
            let shape = if p < 0.5 { p2 * p2 } else { 1.0 - (1.0 - p2) * (1.0 - p2) };
            p * (1.0 - a) + shape * a
        }
        _ => return phase,
    };
    (warped.clamp(0.0, 0.999_999) * 4_294_967_296.0) as u32
}

/// Applies phase-domain warp (FM, PD, Bend, PWM, Mirror, Quantize, Remap) given modulation sources [A, B, C, Sub, Noise].
#[inline]
pub fn apply_warp_sources(phase: u32, mode: WarpMode, amount: f32, src: [f32; 5]) -> u32 {
    if matches!(mode, WarpMode::Off) || amount <= 1e-4 {
        return phase;
    }
    let a = amount.clamp(0.0, 1.0);
    let mod_sig = match mode {
        WarpMode::FmOscA | WarpMode::PdOscA => Some(src[0]),
        WarpMode::FmOscB | WarpMode::PdOscB => Some(src[1]),
        WarpMode::FmOscC | WarpMode::PdOscC => Some(src[2]),
        WarpMode::FmSub | WarpMode::PdSub => Some(src[3]),
        WarpMode::FmNoise => Some(src[4]),
        _ => None,
    };
    if let Some(sig) = mod_sig {
        let is_pd = matches!(
            mode,
            WarpMode::PdOscA | WarpMode::PdOscB | WarpMode::PdOscC | WarpMode::PdSub
        );
        let depth = if is_pd { a * 0.45 } else { a * a * 0.5 };
        let offset = ((sig * depth) * 4_294_967_296.0) as i64 as u32;
        return phase.wrapping_add(offset);
    }
    apply_warp(phase, mode, amount)
}

#[inline]
pub fn apply_rm_gain(mode: WarpMode, amount: f32, src: [f32; 5]) -> f32 {
    if amount <= 1e-4 {
        return 1.0;
    }
    let m = match mode {
        WarpMode::RmOscA => src[0],
        WarpMode::RmOscB => src[1],
        WarpMode::RmOscC => src[2],
        WarpMode::RmSub => src[3],
        _ => return 1.0,
    };
    let a = amount.clamp(0.0, 1.0);
    (1.0 - a) + a * m
}

pub mod param {
    use super::ENV_COUNT;
    use super::modulation::{CURVE_PARAMS, SLOT_PARAMS};

    pub const ENABLE: usize = 0;
    pub const OSC_BASE: [usize; 3] = [1usize, 9usize, 562usize];
    pub const OSC_PARAMS: usize = 8;
    pub const LEVEL: usize = 0;
    pub const WT_POS: usize = 1;
    pub const PITCH: usize = 2;
    pub const FINE: usize = 3;
    pub const UNISON: usize = 4;
    pub const DETUNE: usize = 5;
    pub const BLEND: usize = 6;
    pub const WIDTH: usize = 7;

    pub const FILTER_TYPE: usize = 17;
    pub const CUTOFF: usize = 18;
    pub const RESONANCE: usize = 19;
    pub const KEY_TRACK: usize = 20;

    pub const ENV_BASE: usize = 21;
    pub const ENV_PARAMS: usize = 4;

    pub const LFO_BASE: usize = ENV_BASE + ENV_COUNT * ENV_PARAMS;
    pub const LFO_PARAMS: usize = 4;
    pub const LFO_RATE: usize = 0;
    pub const LFO_MODE: usize = 1;
    pub const LFO_BEAT: usize = 2;
    pub const LFO_TRIG: usize = 3;

    pub const MATRIX: usize = LFO_BASE + 4 * LFO_PARAMS;
    pub const MASTER: usize = MATRIX + 8 * SLOT_PARAMS; // 77
    pub const VOICES: usize = MASTER + 1; // 78

    pub const LFO_CURVE: usize = VOICES + 1;
    pub const FILTER_DRIVE: usize = LFO_CURVE + 4 * CURVE_PARAMS; // 223
    pub const OSC_A_TABLE: usize = FILTER_DRIVE + 1; // 224
    pub const OSC_B_TABLE: usize = OSC_A_TABLE + 1; // 225
    pub const OSC_A_SYNC: usize = OSC_B_TABLE + 1; // 226
    pub const OSC_B_SYNC: usize = OSC_A_SYNC + 1; // 227
    pub const OSC_A_FM: usize = OSC_B_SYNC + 1; // 228

    pub const OSC_A_WARP_MODE: usize = 229;
    pub const OSC_A_WARP: usize = 230;
    pub const OSC_B_WARP_MODE: usize = 231;
    pub const OSC_B_WARP: usize = 232;

    pub const SUB_SHAPE: usize = 233;
    pub const SUB_OCTAVE: usize = 234;
    pub const SUB_LEVEL: usize = 235;
    pub const SUB_DIRECT: usize = 236;

    pub const NOISE_KIND: usize = 237;
    pub const NOISE_COLOR: usize = 238;
    pub const NOISE_LEVEL: usize = 239;

    pub const VOICE_MODE: usize = 240;
    pub const GLIDE_TIME: usize = 241;

    pub const LFO_EXT_BASE: usize = 242;
    pub const LFO_EXT_CURVE: usize = LFO_EXT_BASE + 4 * LFO_PARAMS;
    pub const MATRIX_EXT: usize = LFO_EXT_CURVE + 4 * CURVE_PARAMS;
    pub const MACRO_BASE: usize = MATRIX_EXT + 8 * SLOT_PARAMS; // 426..=429
    pub const FX_BASE: usize = MACRO_BASE + 4; // 430..=561

    pub const OSC_C_BASE: usize = 562;
    pub const OSC_C_TABLE: usize = 570;
    pub const OSC_C_SYNC: usize = 571;
    pub const OSC_C_WARP_MODE: usize = 572;
    pub const OSC_C_WARP: usize = 573;
    pub const OSC_C_FM: usize = 574;

    pub const OSC_A_PHASE: usize = 575;
    pub const OSC_A_PHASE_RAND: usize = 576;
    pub const OSC_A_UNI_PHASE: usize = 577;
    pub const OSC_B_PHASE: usize = 578;
    pub const OSC_B_PHASE_RAND: usize = 579;
    pub const OSC_B_UNI_PHASE: usize = 580;
    pub const OSC_C_PHASE: usize = 581;
    pub const OSC_C_PHASE_RAND: usize = 582;
    pub const OSC_C_UNI_PHASE: usize = 583;

    pub const OSC_A_MODE: usize = 584;
    pub const OSC_A_SAMPLE_START: usize = 585;
    pub const OSC_A_SAMPLE_LOOP: usize = 586;
    pub const OSC_A_SAMPLE_REV: usize = 587;
    pub const OSC_A_PITCH_TRACK: usize = 588;

    pub const OSC_B_MODE: usize = 589;
    pub const OSC_B_SAMPLE_START: usize = 590;
    pub const OSC_B_SAMPLE_LOOP: usize = 591;
    pub const OSC_B_SAMPLE_REV: usize = 592;
    pub const OSC_B_PITCH_TRACK: usize = 593;

    pub const OSC_C_MODE: usize = 594;
    pub const OSC_C_SAMPLE_START: usize = 595;
    pub const OSC_C_SAMPLE_LOOP: usize = 596;
    pub const OSC_C_SAMPLE_REV: usize = 597;
    pub const OSC_C_PITCH_TRACK: usize = 598;

    pub const FILTER2_ENABLE: usize = 599;
    pub const FILTER2_TYPE: usize = 600;
    pub const FILTER2_CUTOFF: usize = 601;
    pub const FILTER2_RESONANCE: usize = 602;
    pub const FILTER2_DRIVE: usize = 603;
    pub const FILTER2_KEY_TRACK: usize = 604;
    pub const FILTER_ROUTING: usize = 605;

    pub const OSC_A_WARP2_MODE: usize = 606;
    pub const OSC_A_WARP2: usize = 607;
    pub const OSC_B_WARP2_MODE: usize = 608;
    pub const OSC_B_WARP2: usize = 609;
    pub const OSC_C_WARP2_MODE: usize = 610;
    pub const OSC_C_WARP2: usize = 611;

    pub const OSC_A_PAN: usize = 612;
    pub const OSC_B_PAN: usize = 613;
    pub const OSC_C_PAN: usize = 614;

    pub const OSC_A_TIME_WARP: usize = 615;
    pub const OSC_A_STRETCH: usize = 616;
    pub const OSC_A_XFADE: usize = 617;

    pub const OSC_B_TIME_WARP: usize = 618;
    pub const OSC_B_STRETCH: usize = 619;
    pub const OSC_B_XFADE: usize = 620;

    pub const OSC_C_TIME_WARP: usize = 621;
    pub const OSC_C_STRETCH: usize = 622;
    pub const OSC_C_XFADE: usize = 623;

    pub const FILTER1_MORPH: usize = 624;
    pub const FILTER2_MORPH: usize = 625;

    pub const COUNT: usize = 626;

    pub const fn env_at(index: usize) -> usize { ENV_BASE + index * ENV_PARAMS }
    pub const fn lfo_at(index: usize) -> usize { if index < 4 { LFO_BASE + index * LFO_PARAMS } else { LFO_EXT_BASE + (index - 4) * LFO_PARAMS } }
    pub const fn curve_at(index: usize) -> usize { if index < 4 { LFO_CURVE + index * CURVE_PARAMS } else { LFO_EXT_CURVE + (index - 4) * CURVE_PARAMS } }
    pub const fn slot_at(index: usize) -> usize { if index < 8 { MATRIX + index * SLOT_PARAMS } else { MATRIX_EXT + (index - 8) * SLOT_PARAMS } }
    pub const fn macro_at(index: usize) -> usize { MACRO_BASE + index }
    pub const fn fx_at(slot: usize) -> usize { FX_BASE + slot * 11 }
}

pub use param::COUNT as PARAM_COUNT;

pub fn defaults() -> [f32; PARAM_COUNT] {
    use param::*;
    let mut p = [0.5; COUNT];
    p[ENABLE] = 1.0;
    let oscs = [
        [0.85, 2.0 / 3.0, 0.5, 0.5, 4.0 / 11.0, 0.35, 0.75, 0.6],
        [0.0, 0.0, 0.5, 0.5, 0.0, 0.25, 1.0, 0.5],
        [0.0, 0.0, 0.5, 0.5, 0.0, 0.25, 1.0, 0.5],
    ];
    for (base, values) in OSC_BASE.into_iter().zip(oscs) {
        p[base..base + OSC_PARAMS].copy_from_slice(&values);
    }
    p[FILTER_TYPE] = 0.0;
    p[CUTOFF] = 0.85;
    p[RESONANCE] = 0.15;
    p[KEY_TRACK] = 0.0;
    p[FILTER_DRIVE] = 0.0;
    p[FILTER1_MORPH] = 0.5;

    for idx in [
        OSC_A_TABLE, OSC_B_TABLE, OSC_C_TABLE,
        OSC_A_SYNC, OSC_B_SYNC, OSC_C_SYNC,
        OSC_A_FM, OSC_C_FM,
        OSC_A_WARP_MODE, OSC_A_WARP, OSC_B_WARP_MODE, OSC_B_WARP, OSC_C_WARP_MODE, OSC_C_WARP,
        OSC_A_WARP2_MODE, OSC_A_WARP2, OSC_B_WARP2_MODE, OSC_B_WARP2, OSC_C_WARP2_MODE, OSC_C_WARP2,
    ] {
        p[idx] = 0.0;
    }

    p[OSC_A_PAN] = 0.5;
    p[OSC_B_PAN] = 0.5;
    p[OSC_C_PAN] = 0.5;

    for (ph, pr, upr) in [
        (OSC_A_PHASE, OSC_A_PHASE_RAND, OSC_A_UNI_PHASE),
        (OSC_B_PHASE, OSC_B_PHASE_RAND, OSC_B_UNI_PHASE),
        (OSC_C_PHASE, OSC_C_PHASE_RAND, OSC_C_UNI_PHASE),
    ] {
        p[ph] = 0.0;
        p[pr] = 0.0;
        p[upr] = 1.0;
    }

    for (mode, start, lp, rev, trk, tw, st, xf) in [
        (OSC_A_MODE, OSC_A_SAMPLE_START, OSC_A_SAMPLE_LOOP, OSC_A_SAMPLE_REV, OSC_A_PITCH_TRACK, OSC_A_TIME_WARP, OSC_A_STRETCH, OSC_A_XFADE),
        (OSC_B_MODE, OSC_B_SAMPLE_START, OSC_B_SAMPLE_LOOP, OSC_B_SAMPLE_REV, OSC_B_PITCH_TRACK, OSC_B_TIME_WARP, OSC_B_STRETCH, OSC_B_XFADE),
        (OSC_C_MODE, OSC_C_SAMPLE_START, OSC_C_SAMPLE_LOOP, OSC_C_SAMPLE_REV, OSC_C_PITCH_TRACK, OSC_C_TIME_WARP, OSC_C_STRETCH, OSC_C_XFADE),
    ] {
        p[mode] = 0.0;
        p[start] = 0.0;
        p[lp] = 1.0;
        p[rev] = 0.0;
        p[trk] = 1.0;
        p[tw] = 0.0;
        p[st] = 0.5;
        p[xf] = 0.1;
    }

    p[FILTER2_ENABLE] = 0.0;
    p[FILTER2_TYPE] = 0.0;
    p[FILTER2_CUTOFF] = 0.85;
    p[FILTER2_RESONANCE] = 0.15;
    p[FILTER2_DRIVE] = 0.0;
    p[FILTER2_KEY_TRACK] = 0.0;
    p[FILTER2_MORPH] = 0.5;
    p[FILTER_ROUTING] = 0.0;

    p[SUB_SHAPE] = 0.0;
    p[SUB_OCTAVE] = 0.5;
    p[SUB_LEVEL] = 0.0;
    p[SUB_DIRECT] = 0.0;
    p[NOISE_KIND] = 0.0;
    p[NOISE_COLOR] = 0.5;
    p[NOISE_LEVEL] = 0.0;
    p[VOICE_MODE] = 0.0;
    p[GLIDE_TIME] = 0.0;

    p[env_at(0usize)..env_at(0usize) + 4].copy_from_slice(&[0.2, 0.5, 0.8, 0.4]);
    for e in 1..ENV_COUNT {
        p[env_at(e)..env_at(e) + 4].copy_from_slice(&[0.0, 0.5, 0.0, 0.5]);
    }
    for l in 0..LFO_COUNT {
        let at = lfo_at(l);
        p[at..at + 4].copy_from_slice(&[0.5, 0.0, 4.0 / 9.0, 0.0]);
    }
    for slot in 0..16 {
        let at = slot_at(slot);
        p[at..at + SLOT_PARAMS].copy_from_slice(&[0.0, 0.0, 0.5]);
    }
    for m in 0..MACRO_COUNT {
        p[macro_at(m)] = 0.0;
    }
    for slot in 0..12 {
        let at = fx_at(slot);
        p[at..at + 11].copy_from_slice(&[0.0, 1.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.25, 0.5]);
    }
    p[MASTER] = 0.7;
    p[VOICES] = 1.0;
    let default_curve = CurvePreset::Triangle.curve().to_params();
    for l in 0..LFO_COUNT {
        let at = curve_at(l);
        p[at..at + modulation::CURVE_PARAMS].copy_from_slice(&default_curve);
    }
    p
}

fn semitones(v: f32) -> f32 { (v.clamp(0.0, 1.0) * 48.0).round() - 24.0 }
fn unison_position(n: usize, k: usize) -> f32 { if n <= 1 { 0.0 } else { 2.0 * k as f32 / (n - 1) as f32 - 1.0 } }
fn unison_weights(n: usize, blend: f32, width: f32) -> ([f32; MAX_UNISON], [f32; MAX_UNISON]) {
    let (blend, width) = (blend.clamp(0.0, 1.0), width.clamp(0.0, 1.0));
    let mut weight = [0.0f32; MAX_UNISON];
    for (k, w) in weight.iter_mut().enumerate().take(n) {
        *w = blend + (1.0 - blend) * (1.0 - unison_position(n, k).abs());
    }
    let top = weight[..n].iter().fold(0.0f32, |top, &w| top.max(w));
    for w in &mut weight[..n] { *w = if top > 1e-6 { *w / top } else { 1.0 }; }
    let power: f32 = weight[..n].iter().map(|w| w * w).sum();
    let norm = 1.0 / power.sqrt();
    let (mut left, mut right) = ([0.0; MAX_UNISON], [0.0; MAX_UNISON]);
    for k in 0..n {
        let pan = 0.5 + 0.5 * width * unison_position(n, k);
        left[k] = weight[k] * norm * (2.0 - 2.0 * pan).min(1.0);
        right[k] = weight[k] * norm * (2.0 * pan).min(1.0);
    }
    (left, right)
}

#[derive(Clone, Copy, Default)]
struct VoiceTelemetry {
    f1_cutoff_norm: f32,
    f1_resonance: f32,
    f2_cutoff_norm: f32,
    f2_resonance: f32,
    wt_pos: [f32; 3],
    pitch_mod: [f32; 3],
    sync: [f32; 3],
    fm_depth: f32,
    warp: [f32; 3],
    detune: [f32; 3],
    level: [f32; 3],
}

#[derive(Clone, Copy)]
struct OscControl {
    sampler_mode: bool,
    table: usize,
    level: f32,
    wt_pos: f32,
    semitones: f32,
    unison: usize,
    detune: f32,
    sync: f32,
    warp_mode: WarpMode,
    warp: f32,
    warp2_mode: WarpMode,
    warp2: f32,
    legacy_fm: f32,
    pan: f32,
    phase_offset: f32,
    phase_rand: f32,
    unison_phase_rand: f32,
    sample_start: f32,
    sample_loop: bool,
    sample_reverse: bool,
    sample_pitch_track: bool,
    time_warp_mode: TimeWarpMode,
    stretch: f32,
    xfade: f32,
    left: [f32; MAX_UNISON],
    right: [f32; MAX_UNISON],
}

#[derive(Clone, Copy)]
struct LfoBaseCtrl {
    rate: f32,
    sync: bool,
    beat: f32,
    trig: LfoTrig,
}

#[derive(Clone, Copy)]
struct Control {
    osc: [OscControl; OSC_COUNT],
    sub_shape: SubShape,
    sub_octave: f32,
    sub_level: f32,
    sub_direct: bool,
    noise_kind: NoiseKind,
    noise_color: f32,
    noise_level: f32,
    voice_mode: VoiceMode,
    glide_time: f32,
    macros: [f32; MACRO_COUNT],
    lfo_ctrl: [LfoBaseCtrl; LFO_COUNT],
    env1: AdsrParams,
    env_mod: [AdsrParams; 3],
    matrix: ModMatrix,
    f1_kind: FilterKind,
    f1_cutoff_oct: f32,
    f1_resonance: f32,
    f1_key_track: f32,
    f1_drive: f32,
    f1_morph: f32,
    f2_enabled: bool,
    f2_kind: FilterKind,
    f2_cutoff_oct: f32,
    f2_resonance: f32,
    f2_key_track: f32,
    f2_drive: f32,
    f2_morph: f32,
    f_parallel: bool,
    max_cutoff: f32,
    lfo_coef: f32,
    master: f32,
    voice_limit: usize,
    bend: f32,
    wheel: f32,
    fx_slots: [SlotInputs; FX_SLOTS],
}

impl Control {
    fn build(p: &[f32; PARAM_COUNT], sample_rate: f32, bend: f32, wheel: f32) -> Self {
        let table_params = [param::OSC_A_TABLE, param::OSC_B_TABLE, param::OSC_C_TABLE];
        let sync_params = [param::OSC_A_SYNC, param::OSC_B_SYNC, param::OSC_C_SYNC];
        let warp_mode_params = [param::OSC_A_WARP_MODE, param::OSC_B_WARP_MODE, param::OSC_C_WARP_MODE];
        let warp_params = [param::OSC_A_WARP, param::OSC_B_WARP, param::OSC_C_WARP];
        let warp2_mode_params = [param::OSC_A_WARP2_MODE, param::OSC_B_WARP2_MODE, param::OSC_C_WARP2_MODE];
        let warp2_params = [param::OSC_A_WARP2, param::OSC_B_WARP2, param::OSC_C_WARP2];
        let fm_params = [Some(param::OSC_A_FM), None, Some(param::OSC_C_FM)];
        let pan_params = [param::OSC_A_PAN, param::OSC_B_PAN, param::OSC_C_PAN];
        let phase_params = [
            (param::OSC_A_PHASE, param::OSC_A_PHASE_RAND, param::OSC_A_UNI_PHASE),
            (param::OSC_B_PHASE, param::OSC_B_PHASE_RAND, param::OSC_B_UNI_PHASE),
            (param::OSC_C_PHASE, param::OSC_C_PHASE_RAND, param::OSC_C_UNI_PHASE),
        ];
        let smp_params = [
            (param::OSC_A_MODE, param::OSC_A_SAMPLE_START, param::OSC_A_SAMPLE_LOOP, param::OSC_A_SAMPLE_REV, param::OSC_A_PITCH_TRACK, param::OSC_A_TIME_WARP, param::OSC_A_STRETCH, param::OSC_A_XFADE),
            (param::OSC_B_MODE, param::OSC_B_SAMPLE_START, param::OSC_B_SAMPLE_LOOP, param::OSC_B_SAMPLE_REV, param::OSC_B_PITCH_TRACK, param::OSC_B_TIME_WARP, param::OSC_B_STRETCH, param::OSC_B_XFADE),
            (param::OSC_C_MODE, param::OSC_C_SAMPLE_START, param::OSC_C_SAMPLE_LOOP, param::OSC_C_SAMPLE_REV, param::OSC_C_PITCH_TRACK, param::OSC_C_TIME_WARP, param::OSC_C_STRETCH, param::OSC_C_XFADE),
        ];
        let osc = std::array::from_fn(|o| {
            let at = param::OSC_BASE[o];
            let unison = 1 + choice(p[at + param::UNISON], MAX_UNISON);
            let (left, right) = unison_weights(unison, p[at + param::BLEND], p[at + param::WIDTH]);
            let (ph_p, pr_p, upr_p) = phase_params[o];
            let (md_p, st_p, lp_p, rv_p, tr_p, tw_p, str_p, xf_p) = smp_params[o];
            let tw_mode = match choice(p[tw_p], 5) {
                0 => TimeWarpMode::RePitch,
                1 => TimeWarpMode::Beats,
                2 => TimeWarpMode::Tones,
                3 => TimeWarpMode::Complex,
                _ => TimeWarpMode::ComplexPro,
            };
            OscControl {
                sampler_mode: p[md_p] >= 0.5,
                table: choice(p[table_params[o]], TABLE_MENU_COUNT),
                level: p[at + param::LEVEL],
                wt_pos: p[at + param::WT_POS],
                semitones: semitones(p[at + param::PITCH]) + (2.0 * p[at + param::FINE] - 1.0),
                unison,
                detune: p[at + param::DETUNE],
                sync: p[sync_params[o]].clamp(0.0, 1.0),
                warp_mode: WarpMode::from_param(p[warp_mode_params[o]]),
                warp: p[warp_params[o]].clamp(0.0, 1.0),
                warp2_mode: WarpMode::from_param(p[warp2_mode_params[o]]),
                warp2: p[warp2_params[o]].clamp(0.0, 1.0),
                legacy_fm: fm_params[o].map_or(0.0, |fp| p[fp].clamp(0.0, 1.0)),
                pan: p[pan_params[o]].clamp(0.0, 1.0),
                phase_offset: p[ph_p].clamp(0.0, 1.0),
                phase_rand: p[pr_p].clamp(0.0, 1.0),
                unison_phase_rand: p[upr_p].clamp(0.0, 1.0),
                sample_start: p[st_p].clamp(0.0, 1.0),
                sample_loop: p[lp_p] >= 0.5,
                sample_reverse: p[rv_p] >= 0.5,
                sample_pitch_track: p[tr_p] >= 0.5,
                time_warp_mode: tw_mode,
                stretch: p[str_p].clamp(0.0, 1.0),
                xfade: p[xf_p].clamp(0.0, 1.0),
                left,
                right,
            }
        });
        let adsr = |idx: usize, rate: f32| {
            let at = param::env_at(idx);
            AdsrParams::new(p[at], p[at + 1], p[at + 2], p[at + 3], rate)
        };
        let tick_rate = sample_rate / TICK as f32;
        let master = p[param::MASTER];
        let sub_oct = match choice(p[param::SUB_OCTAVE], 3) { 0 => -24.0, 1 => -12.0, _ => 0.0 };
        let mut slot_buf = [0.0f32; 16 * SLOT_PARAMS];
        for s in 0..16 {
            let at = param::slot_at(s);
            slot_buf[s * SLOT_PARAMS..(s + 1) * SLOT_PARAMS].copy_from_slice(&p[at..at + SLOT_PARAMS]);
        }
        let lfo_ctrl = std::array::from_fn(|l| {
            let at = param::lfo_at(l);
            LfoBaseCtrl {
                rate: p[at + param::LFO_RATE].clamp(0.0, 1.0),
                sync: p[at + param::LFO_MODE] >= 0.5,
                beat: p[at + param::LFO_BEAT].clamp(0.0, 1.0),
                trig: LfoTrig::from_param(p[at + param::LFO_TRIG]),
            }
        });
        let macros = std::array::from_fn(|m| p[param::macro_at(m)].clamp(0.0, 1.0));
        let fx_slots = std::array::from_fn(|s| {
            let at = param::fx_at(s);
            SlotInputs {
                kind: FxKind::from_param(p[at + FX_KIND]),
                active: p[at + FX_ON] >= 0.5,
                sub: p[at + FX_SUB].clamp(0.0, 1.0),
                p1: p[at + FX_P1].clamp(0.0, 1.0),
                p2: p[at + FX_P2].clamp(0.0, 1.0),
                p3: p[at + FX_P3].clamp(0.0, 1.0),
                p4: p[at + FX_P4].clamp(0.0, 1.0),
                p5: p[at + FX_P5].clamp(0.0, 1.0),
                p6: p[at + FX_P6].clamp(0.0, 1.0),
                p7: p[at + FX_P7].clamp(0.0, 1.0),
                mix: p[at + FX_MIX].clamp(0.0, 1.0),
            }
        });
        Self {
            osc,
            sub_shape: SubShape::from_param(p[param::SUB_SHAPE]),
            sub_octave: sub_oct,
            sub_level: p[param::SUB_LEVEL].clamp(0.0, 1.0),
            sub_direct: p[param::SUB_DIRECT] >= 0.5,
            noise_kind: NoiseKind::from_param(p[param::NOISE_KIND]),
            noise_color: p[param::NOISE_COLOR].clamp(0.0, 1.0),
            noise_level: p[param::NOISE_LEVEL].clamp(0.0, 1.0),
            voice_mode: VoiceMode::from_param(p[param::VOICE_MODE]),
            glide_time: p[param::GLIDE_TIME].clamp(0.0, 1.0),
            macros,
            fx_slots,
            lfo_ctrl,
            env1: adsr(0usize, sample_rate),
            env_mod: [adsr(1usize, tick_rate), adsr(2usize, tick_rate), adsr(3usize, tick_rate)],
            matrix: ModMatrix::from_params(&slot_buf),
            f1_kind: FilterKind::from_index(choice(p[param::FILTER_TYPE], FILTER_KIND_COUNT) as u8).unwrap_or(FilterKind::Lp12),
            f1_cutoff_oct: 20f32.log2() + 10.0 * p[param::CUTOFF],
            f1_resonance: p[param::RESONANCE],
            f1_key_track: p[param::KEY_TRACK],
            f1_drive: p[param::FILTER_DRIVE].clamp(0.0, 1.0),
            f1_morph: p[param::FILTER1_MORPH].clamp(0.0, 1.0),
            f2_enabled: p[param::FILTER2_ENABLE] >= 0.5,
            f2_kind: FilterKind::from_index(choice(p[param::FILTER2_TYPE], FILTER_KIND_COUNT) as u8).unwrap_or(FilterKind::Lp12),
            f2_cutoff_oct: 20f32.log2() + 10.0 * p[param::FILTER2_CUTOFF],
            f2_resonance: p[param::FILTER2_RESONANCE],
            f2_key_track: p[param::FILTER2_KEY_TRACK],
            f2_drive: p[param::FILTER2_DRIVE].clamp(0.0, 1.0),
            f2_morph: p[param::FILTER2_MORPH].clamp(0.0, 1.0),
            f_parallel: p[param::FILTER_ROUTING] >= 0.5,
            max_cutoff: (0.45 * sample_rate).clamp(20.0, 20_000.0),
            lfo_coef: 1.0 - (-(TICK as f32) / (sample_rate * LFO_SMOOTH_SECONDS)).exp(),
            master: master * master,
            voice_limit: 1 + choice(p[param::VOICES], MAX_VOICES),
            bend,
            wheel,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubShape {
    Sine,
    Triangle,
    Saw,
    Square,
}

pub const SUB_SHAPE_COUNT: usize = 4;

impl SubShape {
    pub const NAMES: [&'static str; SUB_SHAPE_COUNT] = ["Sine", "Triangle", "Saw", "Square"];

    pub fn from_param(v: f32) -> Self {
        match choice(v, SUB_SHAPE_COUNT) {
            0 => Self::Sine,
            1 => Self::Triangle,
            2 => Self::Saw,
            _ => Self::Square,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoiseKind {
    White,
    Pink,
    Metallic,
}

pub const NOISE_KIND_COUNT: usize = 3;

impl NoiseKind {
    pub const NAMES: [&'static str; NOISE_KIND_COUNT] = ["White", "Pink", "Metallic"];

    pub fn from_param(v: f32) -> Self {
        match choice(v, NOISE_KIND_COUNT) {
            0 => Self::White,
            1 => Self::Pink,
            _ => Self::Metallic,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoiceMode {
    Poly,
    Mono,
    Legato,
}

pub const VOICE_MODE_COUNT: usize = 3;

impl VoiceMode {
    pub const NAMES: [&'static str; VOICE_MODE_COUNT] = ["Poly", "Mono", "Legato"];

    pub fn from_param(v: f32) -> Self {
        match choice(v, VOICE_MODE_COUNT) {
            0 => Self::Poly,
            1 => Self::Mono,
            _ => Self::Legato,
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Voices
// ---------------------------------------------------------------------------------------------------------------------

const WT_DEST: [ModDest; 3] = [ModDest::OscAWtPos, ModDest::OscBWtPos, ModDest::OscCWtPos];
const PITCH_DEST: [ModDest; 3] = [ModDest::OscAPitch, ModDest::OscBPitch, ModDest::OscCPitch];
const LEVEL_DEST: [ModDest; 3] = [ModDest::OscALevel, ModDest::OscBLevel, ModDest::OscCLevel];
const DETUNE_DEST: [ModDest; 3] = [ModDest::OscADetune, ModDest::OscBDetune, ModDest::OscCDetune];
const SYNC_DEST: [ModDest; 3] = [ModDest::OscASync, ModDest::OscBSync, ModDest::OscCSync];
const WARP_DEST: [ModDest; 3] = [ModDest::OscAWarp, ModDest::OscBWarp, ModDest::OscCWarp];
const WARP2_DEST: [ModDest; 3] = [ModDest::OscAWarp2, ModDest::OscBWarp2, ModDest::OscCWarp2];
const PAN_DEST: [ModDest; 3] = [ModDest::OscAPan, ModDest::OscBPan, ModDest::OscCPan];
const STRETCH_DEST: [ModDest; 3] = [ModDest::OscAStretch, ModDest::OscBStretch, ModDest::OscCStretch];
const PHASE_DEST: [ModDest; 3] = [ModDest::OscAPhase, ModDest::OscBPhase, ModDest::OscCPhase];
const SAMPLE_START_DEST: [ModDest; 3] = [
    ModDest::OscASampleStart,
    ModDest::OscBSampleStart,
    ModDest::OscCSampleStart,
];
const LFO_RATE_DEST: [ModDest; LFO_COUNT] = [
    ModDest::Lfo1Rate,
    ModDest::Lfo2Rate,
    ModDest::Lfo3Rate,
    ModDest::Lfo4Rate,
    ModDest::Lfo5Rate,
    ModDest::Lfo6Rate,
    ModDest::Lfo7Rate,
    ModDest::Lfo8Rate,
];

struct Rng(u32);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        (self.next_u32() as i32 as f32) * (1.0 / 2_147_483_648.0)
    }
}

struct Voice {
    note: u8,
    current_pitch: f32,
    target_pitch: f32,
    velocity: f32,
    pan: f32,
    slide: [f32; 3],
    per_note_pitch: f32,
    age: u64,
    env1: Envelope,
    env_mod: [Envelope; 3],
    lfo: [Lfo; LFO_COUNT],
    lfo_smooth: [f32; LFO_COUNT],
    f1: SerumFilter,
    f2: SerumFilter,
    phase: [[u32; MAX_UNISON]; 3],
    inc: [[u32; MAX_UNISON]; 3],
    phase_mod_offset: [u32; 3],
    sync_mult: [u64; 3],
    warp_amt: [f32; 3],
    warp2_amt: [f32; 3],
    legacy_fm_amt: [f32; 3],
    osc_pan_l: [f32; 3],
    osc_pan_r: [f32; 3],
    warper: [DewWarp; 3],
    smp_buf_l: [[f32; TICK]; 3],
    smp_buf_r: [[f32; TICK]; 3],
    sub_phase: u32,
    sub_inc: u32,
    sub_gain: f32,
    noise_gain: f32,
    noise_lp: f32,
    noise_hp: f32,
    noise_alpha: f32,
    pink_b: [f32; 3],
    mip_level: [[usize; MAX_UNISON]; 3],
    morph_pos: [f32; 3],
    gain: [f32; 3],
    gain_step: [f32; 3],
    vel_gain: f32,
    pan_gain: [f32; 2],
    telemetry: VoiceTelemetry,
    fresh: bool,
}

impl Voice {
    fn new(sample_rate: f32) -> Self {
        Self {
            note: 0,
            current_pitch: 60.0,
            target_pitch: 60.0,
            velocity: 0.0,
            pan: 0.5,
            slide: [0.0; 3],
            per_note_pitch: 0.0,
            age: 0,
            env1: Envelope::default(),
            env_mod: [Envelope::default(); 3],
            lfo: [Lfo::default(); LFO_COUNT],
            lfo_smooth: [0.0; LFO_COUNT],
            f1: SerumFilter::new(sample_rate),
            f2: SerumFilter::new(sample_rate),
            phase: [[0; MAX_UNISON]; 3],
            inc: [[0; MAX_UNISON]; 3],
            phase_mod_offset: [0; 3],
            sync_mult: [65536; 3],
            warp_amt: [0.0; 3],
            warp2_amt: [0.0; 3],
            legacy_fm_amt: [0.0; 3],
            osc_pan_l: [1.0; 3],
            osc_pan_r: [1.0; 3],
            warper: [
                DewWarp::new(sample_rate),
                DewWarp::new(sample_rate),
                DewWarp::new(sample_rate),
            ],
            smp_buf_l: [[0.0; TICK]; 3],
            smp_buf_r: [[0.0; TICK]; 3],
            sub_phase: 0,
            sub_inc: 0,
            sub_gain: 0.0,
            noise_gain: 0.0,
            noise_lp: 0.0,
            noise_hp: 0.0,
            noise_alpha: 0.5,
            pink_b: [0.0; 3],
            mip_level: [[0; MAX_UNISON]; 3],
            morph_pos: [0.0; 3],
            gain: [0.0; 3],
            gain_step: [0.0; 3],
            vel_gain: 0.0,
            pan_gain: [1.0; 2],
            telemetry: VoiceTelemetry::default(),
            fresh: true,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn start(
        &mut self,
        note: u8,
        velocity: f32,
        pan: f32,
        age: u64,
        prev_pitch: Option<f32>,
        legato_retrig_skip: bool,
        c: &Control,
        samples: &[Option<Arc<SamplerData>>; 3],
        lfo_settings: &[LfoSettings; LFO_COUNT],
        rng: &mut Rng,
    ) {
        let was_idle = self.env1.is_idle();
        if was_idle {
            self.env1.reset();
            self.f1.reset();
            self.f2.reset();
            self.sub_phase = 0;
            self.noise_lp = 0.0;
            self.noise_hp = 0.0;
            self.pink_b = [0.0; 3];
            for o in 0..3 {
                let osc = &c.osc[o];
                let base_offset = osc.phase_offset + (rng.next_f32() * 0.5 + 0.5) * osc.phase_rand;
                let base_u32 = (base_offset.rem_euclid(1.0) * 4_294_967_296.0) as u32;
                for k in 0..MAX_UNISON {
                    if k == 0 {
                        self.phase[o][k] = base_u32;
                    } else {
                        let spread = (rng.next_f32() * 0.5 + 0.5) * osc.unison_phase_rand;
                        let u_off = (spread * 4_294_967_296.0) as u32;
                        self.phase[o][k] = base_u32.wrapping_add(u_off);
                    }
                }
            }
        }
        if was_idle || !legato_retrig_skip {
            for o in 0..3 {
                let osc = &c.osc[o];
                self.warper[o].reset();
                if let Some(smp) = samples[o].as_deref() {
                    let len = smp.len();
                    if len > 1 {
                        let s_norm = f64::from(osc.sample_start.clamp(0.0, 0.999));
                        let start_frame = (s_norm * (len - 1) as f64) as usize;
                        self.warper[o].set_loop(osc.sample_loop, start_frame, len);
                        let seek_pos = if osc.sample_reverse {
                            (len - 1) as f64
                        } else {
                            start_frame as f64
                        };
                        self.warper[o].seek(seek_pos);
                    }
                }
            }
        }
        self.note = note;
        self.target_pitch = f32::from(note);
        self.current_pitch = prev_pitch.unwrap_or(self.target_pitch);
        self.velocity = velocity;
        self.pan = pan;
        self.slide = [0.0; 3];
        self.per_note_pitch = 0.0;
        self.age = age;
        if was_idle || !legato_retrig_skip {
            self.env1.gate_on();
            for env in &mut self.env_mod {
                env.reset();
                env.gate_on();
            }
            for l in 0..LFO_COUNT {
                self.lfo[l].start(lfo_settings[l].start_phase);
            }
        }
        self.fresh = true;
    }

    fn release(&mut self) {
        if self.env1.is_held() {
            self.env1.gate_off();
            for env in &mut self.env_mod {
                env.gate_off();
            }
        }
    }

      #[allow(clippy::too_many_arguments)]
    fn update(
        &mut self,
        c: &Control,
        samples: &[Option<Arc<SamplerData>>; 3],
        tables: &[LfoTable; LFO_COUNT],
        lfos: &[LfoSettings; LFO_COUNT],
        tempo_bpm: f32,
        sample_rate: f32,
        advance: bool,
    ) {
        for l in 0..LFO_COUNT {
            let raw = self.lfo[l].value(&tables[l]);
            if self.fresh {
                self.lfo_smooth[l] = raw;
            } else {
                self.lfo_smooth[l] += (raw - self.lfo_smooth[l]) * c.lfo_coef;
            }
        }

        let pre_pitch = self.current_pitch + self.slide[0usize] + self.per_note_pitch + c.bend;
        let inputs = ModInputs {
            lfo: self.lfo_smooth,
            env: [
                self.env1.level(),
                self.env_mod[0usize].level(),
                self.env_mod[1usize].level(),
                self.env_mod[2usize].level(),
            ],
            macros: c.macros,
            velocity: self.velocity,
            key: ModInputs::key_value(pre_pitch),
            wheel: c.wheel,
        };
        let m = c.matrix.evaluate(&inputs);

        if advance {
            for (env, params) in self.env_mod.iter_mut().zip(&c.env_mod) {
                env.advance(params);
            }
            let tick_sec = (TICK as f64) / f64::from(sample_rate.max(1.0));
            for l in 0..LFO_COUNT {
                let one_shot = lfos[l].trig == LfoTrig::Env;
                let rate_mod = m.get(LFO_RATE_DEST[l]);
                let step = if rate_mod.abs() > 1e-5 {
                    if c.lfo_ctrl[l].sync {
                        let bpm = if tempo_bpm.is_finite() && tempo_bpm > 0.0 {
                            tempo_bpm
                        } else {
                            120.0
                        };
                        let beat_v = (c.lfo_ctrl[l].beat + rate_mod).clamp(0.0, 1.0);
                        let beats = f64::from(tempo_step(&LFO_SYNC_BEATS, beat_v));
                        (f64::from(bpm) / (60.0 * beats) * tick_sec).min(0.5)
                    } else {
                        let rate_v = (c.lfo_ctrl[l].rate + rate_mod).clamp(0.0, 1.0);
                        (f64::from(lfo_rate_hz(rate_v)) * tick_sec).min(0.5)
                    }
                } else {
                    lfos[l].step
                };
                self.lfo[l].advance(step, one_shot);
            }
        }

        let glide_norm = (c.glide_time + m.get(ModDest::GlideTime)).clamp(0.0, 1.0);
        if glide_norm <= 1e-4 {
            self.current_pitch = self.target_pitch;
        } else if advance {
            let glide_sec = 0.002 + glide_norm * glide_norm * 0.998;
            let tick_sec = TICK as f32 / sample_rate;
            let alpha = 1.0 - (-tick_sec / glide_sec).exp();
            self.current_pitch += (self.target_pitch - self.current_pitch) * alpha;
        }

        let pitch = self.current_pitch + self.slide[0usize] + self.per_note_pitch + c.bend;
        let legacy_fm_dests = [ModDest::OscAFm, ModDest::None, ModDest::OscCFm];

        for o in 0..3 {
            let osc = &c.osc[o];
            let sync_val = (osc.sync + m.get(SYNC_DEST[o])).clamp(0.0, 1.0);
            let ratio = 1.0 + 15.0 * sync_val * sync_val;
            self.sync_mult[o] = (ratio * 65536.0) as u64;
            let warp1_val = (osc.warp + m.get(WARP_DEST[o])).clamp(0.0, 1.0);
            let warp2_val = (osc.warp2 + m.get(WARP2_DEST[o])).clamp(0.0, 1.0);
            self.warp_amt[o] = warp1_val;
            self.warp2_amt[o] = warp2_val;
            self.legacy_fm_amt[o] = (osc.legacy_fm + m.get(legacy_fm_dests[o])).clamp(0.0, 1.0);

            let ph_mod = m.get(PHASE_DEST[o]).rem_euclid(1.0);
            self.phase_mod_offset[o] = (ph_mod * 4_294_967_296.0) as u32;

            let pan_val = (osc.pan + m.get(PAN_DEST[o])).clamp(0.0, 1.0);
            self.osc_pan_l[o] = (2.0 - 2.0 * pan_val).min(1.0);
            self.osc_pan_r[o] = (2.0 * pan_val).min(1.0);

            let morph_pos = (osc.wt_pos + m.get(WT_DEST[o])).clamp(0.0, 1.0);
            let pitch_mod = m.get(PITCH_DEST[o]);
            let note = (pitch + osc.semitones + pitch_mod).clamp(-48.0, 160.0);
            let detune = (osc.detune + m.get(DETUNE_DEST[o])).clamp(0.0, 1.0);
            let spread = detune * detune * MAX_DETUNE_SEMITONES;
            let level = (osc.level + m.get(LEVEL_DEST[o])).clamp(0.0, 1.0);

            self.morph_pos[o] = morph_pos;
            self.telemetry.wt_pos[o] = morph_pos;
            self.telemetry.pitch_mod[o] = pitch_mod;
            self.telemetry.sync[o] = sync_val;
            self.telemetry.warp[o] = warp1_val;
            self.telemetry.detune[o] = detune;
            self.telemetry.level[o] = level;

            for k in 0..osc.unison {
                let semitone = note + spread * unison_position(osc.unison, k);
                let freq = (440.0 * ((semitone - 69.0) / 12.0).exp2()).min(0.49 * sample_rate);
                self.inc[o][k] =
                    (f64::from(freq) / f64::from(sample_rate) * 4_294_967_296.0) as u32;
                let effective_freq = (freq * ratio).min(0.49 * sample_rate);
                self.mip_level[o][k] = WavetableBank::level_for(effective_freq, sample_rate);
            }

            if osc.sampler_mode {
                self.warper[o].set_mode(osc.time_warp_mode);
                self.warper[o].set_formant_preserve(matches!(
                    osc.time_warp_mode,
                    TimeWarpMode::ComplexPro
                ));
                let stretch_norm = (osc.stretch + m.get(STRETCH_DEST[o])).clamp(0.0, 1.0);
                // 0.0 -> 0.25x, 0.5 -> 1.0x, 1.0 -> 4.0x
                let speed = 2.0_f64.powf(f64::from(stretch_norm * 4.0 - 2.0));
                self.warper[o].set_speed(if osc.sample_reverse { -speed } else { speed });
                let pitch_semi = if osc.sample_pitch_track {
                    f64::from(note - 60.0)
                } else {
                    f64::from(osc.semitones + pitch_mod)
                };
                self.warper[o].set_pitch_semitones(pitch_semi);
                if let Some(smp) = samples[o].as_deref() {
                    let len = smp.len();
                    if len > 1 {
                        let s_start = (osc.sample_start + m.get(SAMPLE_START_DEST[o])).clamp(0.0, 0.999);
                        let start_frame = (f64::from(s_start) * (len - 1) as f64) as usize;
                        self.warper[o].set_loop(osc.sample_loop, start_frame, len);
                    }
                }
            }

            let target = level * level;
            if self.fresh {
                self.gain[o] = target;
                self.gain_step[o] = 0.0;
            } else {
                self.gain_step[o] = (target - self.gain[o]) / TICK as f32;
            }
        }

        let sub_lvl = (c.sub_level + m.get(ModDest::SubLevel)).clamp(0.0, 1.0);
        self.sub_gain = sub_lvl * sub_lvl;
        let sub_note = (pitch + c.sub_octave).clamp(-48.0, 160.0);
        let sub_freq = (440.0 * ((sub_note - 69.0) / 12.0).exp2()).min(0.49 * sample_rate);
        self.sub_inc = (f64::from(sub_freq) / f64::from(sample_rate) * 4_294_967_296.0) as u32;

        let noise_lvl = (c.noise_level + m.get(ModDest::NoiseLevel)).clamp(0.0, 1.0);
        self.noise_gain = noise_lvl * noise_lvl * 0.65;
        let color = (c.noise_color + m.get(ModDest::NoiseColor)).clamp(0.0, 1.0);
        let cutoff_n = 80.0 * 2.0f32.powf(7.8 * color);
        self.noise_alpha =
            (1.0 - (-std::f32::consts::TAU * cutoff_n / sample_rate).exp()).clamp(0.005, 0.995);

        // Filter 1 (SerumFilter)
        let f1_oct = c.f1_cutoff_oct
            + m.get(ModDest::Cutoff)
            + c.f1_key_track * (pitch - 60.0) / 12.0;
        let f1_cut = f1_oct.exp2().clamp(20.0, c.max_cutoff);
        let f1_res = (c.f1_resonance + m.get(ModDest::Resonance)).clamp(0.0, 1.0);
        let f1_drv = (c.f1_drive + m.get(ModDest::Filter1Drive)).clamp(0.0, 1.0);
        let f1_mrp = (c.f1_morph + m.get(ModDest::Filter1Fc2)).clamp(0.0, 1.0);
        self.telemetry.f1_cutoff_norm = ((f1_cut.log2() - 20f32.log2()) / 10.0).clamp(0.0, 1.0);
        self.telemetry.f1_resonance = f1_res;
        self.f1.set_params(c.f1_kind, f1_cut, f1_res, f1_drv, f1_mrp, sample_rate);

        // Filter 2 (SerumFilter)
        let f2_oct = c.f2_cutoff_oct
            + m.get(ModDest::Filter2Cutoff)
            + c.f2_key_track * (pitch - 60.0) / 12.0;
        let f2_cut = f2_oct.exp2().clamp(20.0, c.max_cutoff);
        let f2_res = (c.f2_resonance + m.get(ModDest::Filter2Resonance)).clamp(0.0, 1.0);
        let f2_drv = (c.f2_drive + m.get(ModDest::Filter2Drive)).clamp(0.0, 1.0);
        let f2_mrp = (c.f2_morph + m.get(ModDest::Filter2Fc2)).clamp(0.0, 1.0);
        self.telemetry.f2_cutoff_norm = ((f2_cut.log2() - 20f32.log2()) / 10.0).clamp(0.0, 1.0);
        self.telemetry.f2_resonance = f2_res;
        if c.f2_enabled {
            self.f2.set_params(c.f2_kind, f2_cut, f2_res, f2_drv, f2_mrp, sample_rate);
        }

        self.vel_gain = (self.velocity + self.slide[2usize]).clamp(0.0, 1.0);
        let pan = (self.pan + self.slide[1usize]).clamp(0.0, 1.0);
        self.pan_gain = [(2.0 - 2.0 * pan).min(1.0), (2.0 * pan).min(1.0)];
        self.fresh = false;
    }

      #[inline]
    fn sub_sample(&mut self, shape: SubShape) -> f32 {
        self.sub_phase = self.sub_phase.wrapping_add(self.sub_inc);
        let p = (self.sub_phase as f32) * (1.0 / 4_294_967_296.0);
        match shape {
            SubShape::Sine => (p * std::f32::consts::TAU).sin(),
            SubShape::Triangle => 1.0 - 4.0 * (p - 0.5).abs(),
            SubShape::Saw => 2.0 * p - 1.0,
            SubShape::Square => if p < 0.5 { 1.0 } else { -1.0 },
        }
    }

    #[inline]
    fn noise_sample(&mut self, kind: NoiseKind, rng: &mut Rng) -> f32 {
        let white = rng.next_f32();
        let raw = match kind {
            NoiseKind::White => white,
            NoiseKind::Pink => {
                self.pink_b[0usize] = 0.997_65 * self.pink_b[0usize] + white * 0.099_046;
                self.pink_b[1usize] = 0.963_00 * self.pink_b[1usize] + white * 0.296_516;
                self.pink_b[2usize] = 0.570_00 * self.pink_b[2usize] + white * 1.052_691;
                (self.pink_b[0usize] + self.pink_b[1usize] + self.pink_b[2usize] + white * 0.1848)
                    * 0.22
            }
            NoiseKind::Metallic => {
                let s = rng.next_u32();
                let bit = ((s >> 7) ^ (s >> 13) ^ (s >> 19)) & 1;
                if bit == 1 { 0.85 } else { -0.85 }
            }
        };
        self.noise_lp += (raw - self.noise_lp) * self.noise_alpha;
        self.noise_hp += (self.noise_lp - self.noise_hp) * (self.noise_alpha * 0.25);
        self.noise_lp - self.noise_hp * 0.45
    }

    #[allow(clippy::too_many_arguments)]
    fn render(
        &mut self,
        n: usize,
        c: &Control,
        custom: &[Option<Arc<CustomTable>>; 3],
        samples: &[Option<Arc<SamplerData>>; 3],
        rng: &mut Rng,
        mix: &mut [[f32; TICK]; 2],
    ) {
        let use_sub = self.sub_gain > 1e-6;
        let use_noise = self.noise_gain > 1e-6;
        let wt = bank();

        for o in 0..3 {
            let osc = &c.osc[o];
            let active = self.gain[o] != 0.0 || self.gain_step[o] != 0.0;
            if osc.sampler_mode && active {
                if let Some(smp) = samples[o].as_deref() {
                    let written = self.warper[o].process_block(
                        &smp.left,
                        &smp.right,
                        &mut self.smp_buf_l[o][..n],
                        &mut self.smp_buf_r[o][..n],
                    );
                    if written < n {
                        self.smp_buf_l[o][written..n].fill(0.0);
                        self.smp_buf_r[o][written..n].fill(0.0);
                    }
                } else {
                    self.smp_buf_l[o][..n].fill(0.0);
                    self.smp_buf_r[o][..n].fill(0.0);
                }
            }
        }

        let readers: [[Reader<'_>; MAX_UNISON]; 3] = std::array::from_fn(|o| {
            let osc = &c.osc[o];
            let pos = self.morph_pos[o];
            std::array::from_fn(|k| {
                let lvl = self.mip_level[o][k];
                if osc.table == CUSTOM_MENU_INDEX {
                    wt.reader_custom(custom[o].as_deref(), lvl, pos)
                } else {
                    wt.reader(osc.table, lvl, pos)
                }
            })
        });

        #[allow(clippy::needless_range_loop)]
        for i in 0..n {
            let sub_raw = if use_sub { self.sub_sample(c.sub_shape) } else { 0.0 };
            let sub = sub_raw * self.sub_gain;
            let noise_raw = if use_noise { self.noise_sample(c.noise_kind, rng) } else { 0.0 };
            let noise = noise_raw * self.noise_gain;

            let mut osc_l = [0.0f32; 3];
            let mut osc_r = [0.0f32; 3];
            let mut osc_mono = [0.0f32; 3];

            for o in [2usize, 1usize, 0usize] {
                let g = self.gain[o];
                let osc = &c.osc[o];
                let is_mod_src = (0..3).any(|other| {
                    other != o
                        && (matches!(c.osc[other].warp_mode, WarpMode::FmOscA | WarpMode::FmOscB | WarpMode::FmOscC | WarpMode::PdOscA | WarpMode::PdOscB | WarpMode::PdOscC | WarpMode::RmOscA | WarpMode::RmOscB | WarpMode::RmOscC)
                            || matches!(c.osc[other].warp2_mode, WarpMode::FmOscA | WarpMode::FmOscB | WarpMode::FmOscC | WarpMode::PdOscA | WarpMode::PdOscB | WarpMode::PdOscC | WarpMode::RmOscA | WarpMode::RmOscB | WarpMode::RmOscC)
                            || self.legacy_fm_amt[other] > 1e-6)
                });
                if g != 0.0 || self.gain_step[o] != 0.0 || is_mod_src {
                    if osc.sampler_mode {
                        osc_l[o] = self.smp_buf_l[o][i] * self.osc_pan_l[o];
                        osc_r[o] = self.smp_buf_r[o][i] * self.osc_pan_r[o];
                    } else {
                        let mult = self.sync_mult[o];
                        let sources = [osc_mono[0usize], osc_mono[1usize], osc_mono[2usize], sub_raw, noise_raw];
                        let w1_mode = osc.warp_mode;
                        let w1_amt = self.warp_amt[o];
                        let w2_mode = osc.warp2_mode;
                        let w2_amt = self.warp2_amt[o];
                        let rm_gain = apply_rm_gain(w1_mode, w1_amt, sources)
                            * apply_rm_gain(w2_mode, w2_amt, sources);
                        let legacy_mod = match o {
                            0 => osc_mono[1usize],
                            1 => osc_mono[2usize],
                            _ => 0.0,
                        };
                        let legacy_offset = if self.legacy_fm_amt[o] > 1e-6 {
                            let d = self.legacy_fm_amt[o] * self.legacy_fm_amt[o] * 0.5;
                            ((legacy_mod * d) * 4_294_967_296.0) as i64 as u32
                        } else {
                            0
                        };
                        let ph_off = self.phase_mod_offset[o];
                        for k in 0..osc.unison {
                            let phase = self.phase[o][k].wrapping_add(self.inc[o][k]);
                            self.phase[o][k] = phase;
                            let synced = ((u64::from(phase.wrapping_add(ph_off)) * mult) >> 16) as u32;
                            let w1 = apply_warp_sources(synced, w1_mode, w1_amt, sources);
                            let w2 = apply_warp_sources(w1, w2_mode, w2_amt, sources);
                            let s = readers[o][k].read(w2.wrapping_add(legacy_offset)) * rm_gain;
                            osc_l[o] += s * osc.left[k] * self.osc_pan_l[o];
                            osc_r[o] += s * osc.right[k] * self.osc_pan_r[o];
                        }
                    }
                    osc_mono[o] = 0.5 * (osc_l[o] + osc_r[o]);
                }
                self.gain[o] = g + self.gain_step[o];
            }

            let mut l = osc_l[0] * self.gain[0] + osc_l[1] * self.gain[1] + osc_l[2] * self.gain[2] + noise;
            let mut r = osc_r[0] * self.gain[0] + osc_r[1] * self.gain[1] + osc_r[2] * self.gain[2] + noise;
            if !c.sub_direct {
                l += sub;
                r += sub;
            }

            let (f1_l, f1_r) = self.f1.process_frame(l, r);
            let (mut out_l, mut out_r) = if c.f2_enabled {
                let (in2_l, in2_r) = if c.f_parallel { (l, r) } else { (f1_l, f1_r) };
                let (f2_l, f2_r) = self.f2.process_frame(in2_l, in2_r);
                if c.f_parallel {
                    (0.5 * (f1_l + f2_l), 0.5 * (f1_r + f2_r))
                } else {
                    (f2_l, f2_r)
                }
            } else {
                (f1_l, f1_r)
            };

            if c.sub_direct {
                out_l += sub;
                out_r += sub;
            }
            let amp = self.env1.advance(&c.env1) * self.vel_gain;
            mix[0usize][i] += out_l * amp * self.pan_gain[0usize];
            mix[1usize][i] += out_r * amp * self.pan_gain[1usize];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The instrument
// ---------------------------------------------------------------------------------------------------------------------

pub struct DewSerum {
    sample_rate: f32,
    params: [f32; PARAM_COUNT],
    control: Control,
    custom_tables: [Option<Arc<CustomTable>>; 3],
    custom_samples: [Option<Arc<SamplerData>>; 3],
    dirty: bool,
    lfo_tables: [LfoTable; LFO_COUNT],
    curve_dirty: [bool; LFO_COUNT],
    lfo_settings: [LfoSettings; LFO_COUNT],
    free_phases: [f64; LFO_COUNT],
    voices: [Voice; MAX_VOICES],
    last_voice: usize,
    rng: Rng,
    note_count: u64,
    tempo_bpm: f32,
    song_beat: f64,
    tick_pos: usize,
    master_now: f32,
    master_step: f32,
    scope_ring: [f32; SCOPE_SAMPLES],
    scope_pos: usize,
    analysis_buf: [f32; ANALYSIS_LEN],
    fx_rack: FxRack,
    fx_mod_inputs: [SlotInputs; FX_SLOTS],
}

impl DewSerum {
    pub fn new(sample_rate: f32) -> Self {
        let sample_rate = if sample_rate.is_finite() && sample_rate >= 8_000.0 {
            sample_rate
        } else {
            48_000.0
        };
        let _ = bank();
        let params = defaults();
        let control = Control::build(&params, sample_rate, 0.0, 0.0);
        let lfo_tables = std::array::from_fn(|l| {
            let at = param::curve_at(l);
            LfoTable::from_curve(&LfoCurve::from_params(
                &params[at..at + modulation::CURVE_PARAMS],
            ))
        });
        let lfo_settings = std::array::from_fn(|l| {
            let at = param::lfo_at(l);
            LfoSettings::new(
                params[at + param::LFO_RATE],
                params[at + param::LFO_MODE],
                params[at + param::LFO_BEAT],
                params[at + param::LFO_TRIG],
                120.0,
                0.0,
                0.0,
                sample_rate,
                TICK,
            )
        });
        Self {
            sample_rate,
            params,
            master_now: control.master,
            control,
            custom_tables: [None, None, None],
            custom_samples: [None, None, None],
            dirty: false,
            lfo_tables,
            curve_dirty: [false; LFO_COUNT],
            lfo_settings,
            free_phases: [0.0; LFO_COUNT],
            voices: std::array::from_fn(|_| Voice::new(sample_rate)),
            last_voice: 0,
            rng: Rng(0x9E37_79B9),
            note_count: 0,
            tempo_bpm: 120.0,
            song_beat: 0.0,
            tick_pos: 0,
            master_step: 0.0,
            scope_ring: [0.0; SCOPE_SAMPLES],
            scope_pos: 0,
            analysis_buf: [0.0; ANALYSIS_LEN],
            fx_rack: FxRack::new(sample_rate),
            fx_mod_inputs: control.fx_slots,
        }
    }

    pub fn set_custom_wavetable(&mut self, osc: usize, table: Option<Arc<CustomTable>>) {
        let idx = osc.min(2);
        set_preview_custom(idx, table.clone());
        self.custom_tables[idx] = table;
    }

    pub fn set_custom_sample(&mut self, osc: usize, sample: Option<Arc<SamplerData>>) {
        let idx = osc.min(2);
        set_preview_sample(idx, sample.clone());
        self.custom_samples[idx] = sample;
    }

       fn refresh(&mut self) {
        for l in 0..LFO_COUNT {
            if self.curve_dirty[l] {
                let at = param::curve_at(l);
                let curve = LfoCurve::from_params(
                    &self.params[at..at + modulation::CURVE_PARAMS],
                );
                self.lfo_tables[l].rebuild(&curve);
                self.curve_dirty[l] = false;
            }
        }
        if self.dirty {
            self.control = Control::build(
                &self.params,
                self.sample_rate,
                self.control.bend,
                self.control.wheel,
            );
            self.dirty = false;
        }
    }

    fn lfo_settings_now(&self) -> [LfoSettings; LFO_COUNT] {
        std::array::from_fn(|l| {
            let at = param::lfo_at(l);
            LfoSettings::new(
                self.params[at + param::LFO_RATE],
                self.params[at + param::LFO_MODE],
                self.params[at + param::LFO_BEAT],
                self.params[at + param::LFO_TRIG],
                self.tempo_bpm,
                self.song_beat,
                self.free_phases[l],
                self.sample_rate,
                TICK,
            )
        })
    }

    fn tick(&mut self) {
        self.refresh();
        self.lfo_settings = self.lfo_settings_now();
        for l in 0..LFO_COUNT {
            self.free_phases[l] = (self.free_phases[l] + self.lfo_settings[l].step).rem_euclid(1.0);
        }
        let (control, samples, tables, lfos, bpm, rate) = (
            &self.control,
            &self.custom_samples,
            &self.lfo_tables,
            &self.lfo_settings,
            self.tempo_bpm,
            self.sample_rate,
        );
        for voice in &mut self.voices {
            if !voice.env1.is_idle() {
                voice.update(control, samples, tables, lfos, bpm, rate, true);
            }
        }
        self.master_step = (self.control.master - self.master_now) / TICK as f32;
        let mut fx_now = self.control.fx_slots;
        let active_v = if !self.voices[self.last_voice].env1.is_idle() {
            Some(self.last_voice)
        } else {
            self.voices.iter().position(|v| !v.env1.is_idle())
        };
        let inputs = if let Some(idx) = active_v {
            let v = &self.voices[idx];
            ModInputs {
                lfo: v.lfo_smooth,
                env: [
                    v.env1.level(),
                    v.env_mod[0usize].level(),
                    v.env_mod[1usize].level(),
                    v.env_mod[2usize].level(),
                ],
                macros: self.control.macros,
                velocity: v.velocity,
                key: ModInputs::key_value(v.current_pitch),
                wheel: self.control.wheel,
            }
        } else {
            ModInputs {
                macros: self.control.macros,
                wheel: self.control.wheel,
                ..ModInputs::default()
            }
        };
        let fx_m = self.control.matrix.evaluate(&inputs);
        for (s, slot) in fx_now.iter_mut().enumerate() {
            if !slot.active || matches!(slot.kind, FxKind::Empty) {
                continue;
            }
            slot.p1 = (slot.p1 + fx_m.get(ModDest::fx_param(s, 0))).clamp(0.0, 1.0);
            slot.p2 = (slot.p2 + fx_m.get(ModDest::fx_param(s, 1))).clamp(0.0, 1.0);
            slot.p3 = (slot.p3 + fx_m.get(ModDest::fx_param(s, 2))).clamp(0.0, 1.0);
            slot.p4 = (slot.p4 + fx_m.get(ModDest::fx_param(s, 3))).clamp(0.0, 1.0);
            slot.p5 = (slot.p5 + fx_m.get(ModDest::fx_param(s, 4))).clamp(0.0, 1.0);
            slot.p6 = (slot.p6 + fx_m.get(ModDest::fx_param(s, 5))).clamp(0.0, 1.0);
            slot.p7 = (slot.p7 + fx_m.get(ModDest::fx_param(s, 6))).clamp(0.0, 1.0);
            slot.mix = (slot.mix + fx_m.get(ModDest::fx_param(s, 7))).clamp(0.0, 1.0);
        }
        self.fx_mod_inputs = fx_now;
    }

        fn pick_voice(&self, limit: usize) -> usize {
        if !matches!(self.control.voice_mode, VoiceMode::Poly) {
            return 0;
        }
        let limit = limit.clamp(1, MAX_VOICES);
        if let Some(free) = (0..limit).find(|&i| self.voices[i].env1.is_idle()) {
            return free;
        }
        (0..limit)
            .min_by_key(|&i| (self.voices[i].env1.is_held(), self.voices[i].age))
            .unwrap_or(0)
    }

    fn start_note(&mut self, key: u8, velocity: f32, pan: f32) {
        self.refresh();
        let lfos = self.lfo_settings_now();
        self.lfo_settings = lfos;
        let mono_mode = !matches!(self.control.voice_mode, VoiceMode::Poly);
        let index = self.pick_voice(self.control.voice_limit);
        let prev_pitch = if mono_mode && !self.voices[index].env1.is_idle() {
            Some(self.voices[index].current_pitch)
        } else if self.control.glide_time > 1e-4 && !self.voices[self.last_voice].env1.is_idle() {
            Some(self.voices[self.last_voice].current_pitch)
        } else {
            None
        };
        let legato_skip = matches!(self.control.voice_mode, VoiceMode::Legato)
            && self.voices[index].env1.is_held();
        self.last_voice = index;
        self.note_count += 1;
        let voice = &mut self.voices[index];
        voice.start(
            key,
            velocity,
            pan,
            self.note_count,
            prev_pitch,
            legato_skip,
            &self.control,
            &self.custom_samples,
            &lfos,
            &mut self.rng,
        );
        voice.update(
            &self.control,
            &self.custom_samples,
            &self.lfo_tables,
            &lfos,
            self.tempo_bpm,
            self.sample_rate,
            false,
        );
    }

    fn update_analysis(&mut self) {
        for i in 0..SCOPE_SAMPLES {
            self.analysis_buf[i] = self.scope_ring[(self.scope_pos + i) % SCOPE_SAMPLES];
        }
        let active_idx = if !self.voices[self.last_voice].env1.is_idle() {
            Some(self.last_voice)
        } else {
            self.voices.iter().position(|v| !v.env1.is_idle())
        };
        if let Some(idx) = active_idx {
            let t = self.voices[idx].telemetry;
            let base = SCOPE_SAMPLES;
            let vals = [
                t.f1_cutoff_norm,
                t.f1_resonance,
                t.wt_pos[0usize],
                t.wt_pos[1usize],
                t.pitch_mod[0usize],
                t.pitch_mod[1usize],
                t.sync[0usize],
                t.sync[1usize],
                t.fm_depth,
                t.warp[0usize],
                t.warp[1usize],
                t.f2_cutoff_norm,
                t.f2_resonance,
                1.0,
                t.wt_pos[2usize],
                t.warp[2usize],
            ];
            self.analysis_buf[base..base + vals.len()].copy_from_slice(&vals);
        } else {
            self.analysis_buf[SCOPE_SAMPLES..ANALYSIS_LEN].fill(0.0);
        }
    }
}

impl Instrument for DewSerum {
    fn set_parameter(&mut self, index: usize, value: f32) {
        if index >= PARAM_COUNT || !value.is_finite() {
            return;
        }
        self.params[index] = value.clamp(0.0, 1.0);
        if (index >= param::LFO_CURVE && index < param::FILTER_DRIVE)
            || (index >= param::LFO_EXT_CURVE && index < param::MATRIX_EXT)
        {
            let lfo_idx = if index < param::FILTER_DRIVE {
                (index - param::LFO_CURVE) / modulation::CURVE_PARAMS
            } else {
                4 + (index - param::LFO_EXT_CURVE) / modulation::CURVE_PARAMS
            };
            if lfo_idx < LFO_COUNT {
                self.curve_dirty[lfo_idx] = true;
            }
        } else {
            self.dirty = true;
        }
    }

    fn note_on(&mut self, key: u8, velocity: f32, pan: f32) {
        let velocity = if velocity.is_finite() { velocity.clamp(0.0, 1.0) } else { 1.0 };
        let pan = if pan.is_finite() { pan.clamp(0.0, 1.0) } else { 0.5 };
        self.start_note(key.min(127), velocity, pan);
    }

    fn note_off(&mut self, key: u8) {
        let key = key.min(127);
        for voice in &mut self.voices {
            if voice.note == key {
                voice.release();
            }
        }
    }

    fn all_notes_off(&mut self) {
        for voice in &mut self.voices {
            voice.release();
        }
    }

    fn reset(&mut self) {
        let sr = self.sample_rate;
        self.voices = std::array::from_fn(|_| Voice::new(sr));
        self.tick_pos = 0;
        self.master_now = self.control.master;
        self.master_step = 0.0;
        self.scope_ring.fill(0.0);
        self.analysis_buf.fill(0.0);
        self.fx_rack.reset();
    }

        fn process(&mut self, left: &mut [f32], right: &mut [f32], context: ProcessContext) {
        if context.tempo_bpm.is_finite() && context.tempo_bpm > 0.0 {
            self.tempo_bpm = context.tempo_bpm;
        }
        if context.playing {
            self.song_beat = context.start_beat;
        }
        let beats_per_frame = f64::from(self.tempo_bpm) / (60.0 * f64::from(self.sample_rate));
        let frames = left.len().min(right.len());
        let mut done = 0;
        while done < frames {
            if self.tick_pos == 0 {
                self.tick();
            }
            let n = (TICK - self.tick_pos).min(frames - done);
            let mut mix = [[0.0f32; TICK]; 2];
            for voice in &mut self.voices {
                if !voice.env1.is_idle() {
                    voice.render(
                        n,
                        &self.control,
                        &self.custom_tables,
                        &self.custom_samples,
                        &mut self.rng,
                        &mut mix,
                    );
                }
            }
            for i in 0..n {
                let (fx_l, fx_r) = self.fx_rack.process_frame(
                    mix[0usize][i],
                    mix[1usize][i],
                    &self.fx_mod_inputs,
                    self.tempo_bpm,
                );
                self.master_now += self.master_step;
                let out_l = fx_l * self.master_now;
                let out_r = fx_r * self.master_now;
                left[done + i] += out_l;
                right[done + i] += out_r;
                if (done + i) & 1 == 0 {
                    self.scope_ring[self.scope_pos] = 0.5 * (out_l + out_r);
                    self.scope_pos = (self.scope_pos + 1) % SCOPE_SAMPLES;
                }
            }
            self.tick_pos = (self.tick_pos + n) % TICK;
            self.song_beat += n as f64 * beats_per_frame;
            done += n;
        }
        self.update_analysis();
    }

    fn set_tempo_bpm(&mut self, bpm: f32) {
        if bpm.is_finite() && bpm > 0.0 {
            self.tempo_bpm = bpm;
        }
    }

    fn set_controller(&mut self, index: usize, value: f32) {
        if !value.is_finite() {
            return;
        }
        let value = value.clamp(0.0, 1.0);
        match index {
            PITCH_BEND => self.control.bend = 4.0 * value - 2.0,
            MOD_WHEEL => self.control.wheel = value,
            _ => {}
        }
    }

    fn set_slide(&mut self, pitch: f32, pan: f32, velocity: f32) {
        let finite = |value: f32| if value.is_finite() { value } else { 0.0 };
        for voice in &mut self.voices {
            voice.slide = [finite(pitch), finite(pan), finite(velocity)];
        }
    }

    fn set_note_pitch(&mut self, key: u8, semitones: f32) {
        let semitones = if semitones.is_finite() { semitones } else { 0.0 };
        for voice in &mut self.voices {
            if voice.note == key && !voice.env1.is_idle() {
                voice.per_note_pitch = semitones;
            }
        }
    }

    fn analysis(&self) -> &[f32] {
        &self.analysis_buf
    }
}
