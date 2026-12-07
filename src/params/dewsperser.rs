use super::{Display, ModuleSpec, ParamSpec as P};

pub const DEWSPERSER: u16 = 1010;

pub const FREQUENCY: usize = 1;
pub const AMOUNT: usize = 2;
pub const PINCH: usize = 3;
pub const SPREAD: usize = 4;
pub const MIX: usize = 5;
pub const PARAMS: usize = 6;

static PARAM_SPECS: [P; PARAMS] = [
    P::ENABLE,
    P::cont("Frequency", 0.49, Display::exp(20.0, 20_000.0, 0, " Hz")),
    P::cont("Amount", 0.25, Display::linear(0.0, 64.0, 1, " stg")),
    P::cont("Pinch", 0.5, Display::exp(0.4, 12.0, 2, " Q")),
    P::cont("Spread", 0.0, Display::linear(0.0, 100.0, 0, " %")),
    P::cont("Mix", 1.0, Display::linear(0.0, 100.0, 0, " %")),
];

pub static MODULE: ModuleSpec = ModuleSpec::effect(
    DEWSPERSER,
    "DewSperser",
    "DewSperser",
    false,
    &PARAM_SPECS,
    &[],
);
