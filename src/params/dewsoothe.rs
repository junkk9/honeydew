//! DewSoothe (type 1014): 16 parameters (Enable + 15 controls).

use super::{Display, ModuleSpec, ParamSpec as P};

pub const TYPE_ID: u16 = 1014;

const PARAMS: &[P] = &[
    P::ENABLE,                                                                // 0
    P::cont("Depth", 0.5, Display::GenericUnit("%")),                         // 1
    P::cont("Sharpness", 0.5, Display::GenericUnit("%")),                     // 2
    P::cont("Selectivity", 0.5, Display::GenericUnit("%")),                   // 3
    P::cont("Attack", 0.35, Display::exp(0.5, 80.0, 1, " ms")),               // 4
    P::cont("Release", 0.35, Display::exp(10.0, 400.0, 0, " ms")),            // 5
    P::menu("Mode", 0.0, &["Soft", "Hard"]),                                  // 6
    P::toggle("Delta", 0.0),                                                  // 7
    P::cont("Stereo Link", 1.0, Display::GenericUnit("%")),                   // 8
    P::cont("Low Cut", 0.0, Display::exp(20.0, 500.0, 0, " Hz")),            // 9
    P::cont("High Cut", 1.0, Display::exp(4000.0, 20000.0, 0, " Hz")),        // 10
    P::cont("Band 1 Freq", 0.5, Display::exp(100.0, 1500.0, 0, " Hz")),       // 11
    P::cont("Band 1 Sens", 0.5, Display::linear(-12.0, 12.0, 1, " dB")),      // 12
    P::cont("Band 2 Freq", 0.5, Display::exp(800.0, 6000.0, 0, " Hz")),       // 13
    P::cont("Band 2 Sens", 0.5, Display::linear(-12.0, 12.0, 1, " dB")),      // 14
    P::cont("High Shelf", 0.5, Display::linear(-12.0, 12.0, 1, " dB")),       // 15
];

pub static MODULE: ModuleSpec = ModuleSpec::effect(
    TYPE_ID,
    "DewSoothe",
    "DewSoothe",
    false,
    PARAMS,
    &[],
);
