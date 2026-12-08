use super::{Display, ModuleSpec, ParamSpec as P};

pub const DEWFORMANT: u16 = 1013;

pub const VOWEL: usize = 1;
pub const SHIFT: usize = 2;
pub const RESONANCE: usize = 3;
pub const DRIVE: usize = 4;
pub const MIX: usize = 5;
pub const PARAMS: usize = 6;

static PARAM_SPECS: [P; PARAMS] = [
    P::ENABLE,
    P::cont("Vowel", 0.0, Display::linear(0.0, 100.0, 0, " %")),
    P::cont("Shift", 0.5, Display::linear(-12.0, 12.0, 1, " st")).with_reset(0.5),
    P::cont("Resonance", 0.5, Display::exp(2.0, 18.0, 2, " Q")),
    P::cont("Drive", 0.0, Display::linear(0.0, 100.0, 0, " %")),
    P::cont("Mix", 1.0, Display::linear(0.0, 100.0, 0, " %")),
];

pub static MODULE: ModuleSpec = ModuleSpec::effect(
    DEWFORMANT,
    "DewFormant",
    "DewFormant",
    false,
    &PARAM_SPECS,
    &[],
);
