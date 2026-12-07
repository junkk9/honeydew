use super::{Display, ModuleSpec, ParamSpec as P};

pub const DEWGRAIN: u16 = 1012;

pub const SIZE: usize = 1;
pub const PITCH: usize = 2;
pub const REVERSE: usize = 3;
pub const FEEDBACK: usize = 4;
pub const SPREAD: usize = 5;
pub const MIX: usize = 6;
pub const PARAMS: usize = 7;

static PARAM_SPECS: [P; PARAMS] = [
    P::ENABLE,
    P::cont("Size", 0.537, Display::exp(20.0, 400.0, 0, " ms")),
    P::cont("Pitch", 0.5, Display::linear(-24.0, 24.0, 1, " st")).with_reset(0.5),
    P::cont("Reverse", 0.0, Display::linear(0.0, 100.0, 0, " %")),
    P::cont("Feedback", 0.0, Display::linear(0.0, 88.0, 0, " %")),
    P::cont("Spread", 0.3, Display::linear(0.0, 100.0, 0, " %")),
    P::cont("Mix", 0.5, Display::linear(0.0, 100.0, 0, " %")),
];

pub static MODULE: ModuleSpec = ModuleSpec::effect(
    DEWGRAIN,
    "DewGrain",
    "DewGrain",
    false,
    &PARAM_SPECS,
    &[],
);
