use honeydew_audio::dewcolor::Scale;

use super::{Display, ModuleSpec, ParamSpec as P};

pub const DEWCOLOR: u16 = 1009;

pub const ROOT: usize = 1;
pub const SCALE: usize = 2;
pub const COLOR: usize = 3;
pub const DECAY: usize = 4;
pub const SPECTRAL: usize = 5;
pub const SHIFT: usize = 6;
pub const QUANTIZE: usize = 7;
pub const SPREAD: usize = 8;
pub const MIX: usize = 9;
pub const NOTE_BASE: usize = 10;
pub const PARAMS: usize = 22;

pub const ROOTS: [&str; 12] = [
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
];

static PARAM_SPECS: [P; PARAMS] = [
    P::ENABLE,
    P::menu("Root", 9.0 / 11.0, &ROOTS),
    P::menu("Scale", 1.0 / 8.0, &Scale::NAMES),
    P::cont("Color", 0.6, Display::linear(0.0, 100.0, 0, " %")),
    P::cont("Decay", 0.5, Display::exp(15.0, 1500.0, 0, " ms")),
    P::cont("Spectral", 0.5, Display::linear(-100.0, 100.0, 0, " %")).with_reset(0.5),
    P::cont("Shift", 0.5, Display::linear(-24.0, 24.0, 1, " st")).with_reset(0.5),
    P::toggle("Quantize", 0.0),
    P::cont("Spread", 0.25, Display::linear(0.0, 100.0, 0, " %")),
    P::cont("Mix", 0.5, Display::linear(0.0, 100.0, 0, " %")),
    P::toggle("C", 1.0),
    P::toggle("C#", 0.0),
    P::toggle("D", 1.0),
    P::toggle("D#", 0.0),
    P::toggle("E", 1.0),
    P::toggle("F", 1.0),
    P::toggle("F#", 0.0),
    P::toggle("G", 1.0),
    P::toggle("G#", 0.0),
    P::toggle("A", 1.0),
    P::toggle("A#", 0.0),
    P::toggle("B", 1.0),
];

pub static MODULE: ModuleSpec = ModuleSpec::effect(
    DEWCOLOR,
    "DewColor",
    "DewColor",
    false,
    &PARAM_SPECS,
    &[],
);
