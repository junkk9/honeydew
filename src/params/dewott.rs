use super::{Display, ModuleSpec, ParamSpec as P};

pub const DEWOTT: u16 = 1011;

pub const DEPTH: usize = 1;
pub const TIME: usize = 2;
pub const IN_GAIN: usize = 3;
pub const OUT_GAIN: usize = 4;
pub const UPWARD: usize = 5;
pub const DOWNWARD: usize = 6;
pub const LOW_GAIN: usize = 7;
pub const MID_GAIN: usize = 8;
pub const HIGH_GAIN: usize = 9;
pub const LOW_THRESH: usize = 10;
pub const MID_THRESH: usize = 11;
pub const HIGH_THRESH: usize = 12;
pub const LOW_BYPASS: usize = 13;
pub const MID_BYPASS: usize = 14;
pub const HIGH_BYPASS: usize = 15;
pub const LOW_SOLO: usize = 16;
pub const MID_SOLO: usize = 17;
pub const HIGH_SOLO: usize = 18;
pub const PARAMS: usize = 19;

static PARAM_SPECS: [P; PARAMS] = [
    P::ENABLE,
    P::cont("Depth", 1.0, Display::linear(0.0, 100.0, 0, " %")),
    P::cont("Time", 0.5, Display::exp(10.0, 1000.0, 0, " %")).with_reset(0.5),
    P::cont("In Gain", 0.5, Display::linear(-24.0, 24.0, 1, " dB")).with_reset(0.5),
    P::cont("Out Gain", 0.5, Display::linear(-24.0, 24.0, 1, " dB")).with_reset(0.5),
    P::cont("Upwd %", 0.5, Display::linear(0.0, 200.0, 0, " %")).with_reset(0.5),
    P::cont("Dnwd %", 0.5, Display::linear(0.0, 200.0, 0, " %")).with_reset(0.5),
    P::cont("Low Gain", 0.5, Display::linear(-18.0, 18.0, 1, " dB")).with_reset(0.5),
    P::cont("Mid Gain", 0.5, Display::linear(-18.0, 18.0, 1, " dB")).with_reset(0.5),
    P::cont("High Gain", 0.5, Display::linear(-18.0, 18.0, 1, " dB")).with_reset(0.5),
    P::cont("Low Thresh", 0.5, Display::linear(-18.0, 18.0, 1, " dB")).with_reset(0.5),
    P::cont("Mid Thresh", 0.5, Display::linear(-18.0, 18.0, 1, " dB")).with_reset(0.5),
    P::cont("High Thresh", 0.5, Display::linear(-18.0, 18.0, 1, " dB")).with_reset(0.5),
    P::toggle("Low Byp", 0.0),
    P::toggle("Mid Byp", 0.0),
    P::toggle("High Byp", 0.0),
    P::toggle("Low Solo", 0.0),
    P::toggle("Mid Solo", 0.0),
    P::toggle("High Solo", 0.0),
];

pub static MODULE: ModuleSpec = ModuleSpec::effect(
    DEWOTT,
    "DewOTT",
    "DewOTT",
    false,
    &PARAM_SPECS,
    &[],
);
