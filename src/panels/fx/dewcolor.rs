//! DewColor panel (type 1009), card 10 U.

use eframe::egui::{Align2, Color32, Id, Rect, Sense, Stroke, StrokeKind, Ui, pos2};
use honeydew_audio::dewcolor::{SPECTRUM_BANDS, Scale};

use crate::metrics::FontSize;
use crate::panels::build::*;
use crate::panels::live_analysis;
use crate::ui::UiCtx;

pub const TYPE_ID: u16 = 1009;

const ROOT: usize = 1;
const SCALE: usize = 2;
const COLOR: usize = 3;
const DECAY: usize = 4;
const SPECTRAL: usize = 5;
const SHIFT: usize = 6;
const QUANTIZE: usize = 7;
const SPREAD: usize = 8;
const MIX: usize = 9;
const NOTE_BASE: usize = 10;

pub fn panel() -> Panel {
    Panel::new(vstack([
        display(100)
            .margins(0.18, 0.2, 0.18, 0.2)
            .h(Size::U(3.2))
            .draw(draw_spectrum),
        display(101)
            .margins(0.08, 0.2, 0.08, 0.2)
            .h(Size::U(1.8))
            .draw(draw_keyboard),
        hstack([
            spinner(1, "Root").p(ROOT).items_per_column(4).w(Size::U(2.6)),
            spinner(2, "Scale").p(SCALE).items_per_column(5).w(Size::U(3.8)),
            toggle(7, "Quantize").p(QUANTIZE).w(Size::U(2.2)),
            knob(3, "Color").p(COLOR),
            knob(4, "Decay").p(DECAY),
        ])
        .h(Size::U(2.4)),
        hstack([
            knob(5, "Spectral").p(SPECTRAL),
            knob(6, "Shift").p(SHIFT),
            knob(8, "Spread").p(SPREAD),
            knob(9, "Mix").p(MIX),
        ])
        .h(Size::U(2.4)),
    ]))
}

fn scale_mask(scale: Scale, root: u8) -> u16 {
    let base: u16 = match scale {
        Scale::Major => 0b1010_1011_0101,
        Scale::Minor => 0b0101_1010_1101,
        Scale::Dorian => 0b0110_1010_1101,
        Scale::Phrygian => 0b0101_1010_1011,
        Scale::Lydian => 0b1010_1101_0101,
        Scale::Mixolydian => 0b0110_1011_0101,
        Scale::PentatonicMinor => 0b0100_1010_1001,
        Scale::WholeTone => 0b0101_0101_0101,
        Scale::Custom => 0,
    };
    let r = (root % 12) as u32;
    ((base << r) | (base >> (12 - r))) & 0x0FFF
}

fn active_mask(params: &[f32]) -> u16 {
    let root = ((params.get(ROOT).copied().unwrap_or(0.0) * 11.0).round() as usize).min(11) as u8;
    let scale_idx =
        ((params.get(SCALE).copied().unwrap_or(0.0) * 8.0).round() as usize).min(8) as u8;
    let scale = Scale::from_index(scale_idx);
    if scale == Scale::Custom {
        let mut mask = 0u16;
        for pc in 0..12 {
            if params.get(NOTE_BASE + pc).copied().unwrap_or(0.0) >= 0.5 {
                mask |= 1 << pc;
            }
        }
        mask
    } else {
        scale_mask(scale, root)
    }
}

fn draw_spectrum(
    ui: &mut Ui,
    cx: &UiCtx,
    _id: Id,
    r: Rect,
    module: &mut ModuleInstance,
    _state: &mut PanelState,
    ink: Color32,
) -> Vec<usize> {
    let colors = &cx.theme.colors;
    let px = 1.0 / cx.m.ppp();
    let painter = ui.painter();
    painter.rect_filled(r, 5.0 * px, colors.control_fill.to_color32());

    let inner = r.shrink(6.0 * px);
    if inner.width() <= 8.0 || inner.height() <= 8.0 {
        return Vec::new();
    }

    let grid = Stroke::new(px, colors.background.to_color32());
    for g in [0.25, 0.5, 0.75] {
        painter.hline(inner.x_range(), inner.top() + g * inner.height(), grid);
    }

    let slab = live_analysis(ui, module.instance_id);
    let bins: &[f32] = slab.as_deref().unwrap_or(&[]);
    let step_w = inner.width() / SPECTRUM_BANDS as f32;
    let bar_w = (step_w - 1.5 * px).max(1.5 * px);

    for i in 0..SPECTRUM_BANDS {
        let energy = bins.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
        let h = (energy.powf(0.65) * inner.height()).max(2.0 * px);
        let x0 = inner.left() + i as f32 * step_w + (step_w - bar_w) * 0.5;
        let bar = Rect::from_min_max(pos2(x0, inner.bottom() - h), pos2(x0 + bar_w, inner.bottom()));
        let alpha = 0.22 + 0.78 * energy.powf(0.5);
        painter.rect_filled(bar, 1.5 * px, ink.gamma_multiply(alpha));
    }

    Vec::new()
}

fn draw_keyboard(
    ui: &mut Ui,
    cx: &UiCtx,
    _id: Id,
    r: Rect,
    module: &mut ModuleInstance,
    _state: &mut PanelState,
    ink: Color32,
) -> Vec<usize> {
    const NAMES: [&str; 12] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
    const BLACK: [bool; 12] = [false, true, false, true, false, false, true, false, true, false, true, false];

    let colors = &cx.theme.colors;
    let px = 1.0 / cx.m.ppp();
    let painter = ui.painter();
    let mask = active_mask(&module.params);
    let font = cx.m.font_id(FontSize::Pt8);

    let key_w = r.width() / 12.0;
    let mut changed = Vec::new();

    for pc in 0..12 {
        let x0 = r.left() + pc as f32 * key_w;
        let kr = Rect::from_min_max(pos2(x0, r.top()), pos2(x0 + key_w, r.bottom())).shrink(1.5 * px);
        let active = (mask & (1 << pc)) != 0;

        let fill = if active {
            ink
        } else if BLACK[pc] {
            colors.background.to_color32().gamma_multiply(0.85)
        } else {
            colors.control_fill.to_color32()
        };
        let label_col = if active {
            colors.background.to_color32()
        } else {
            colors.text.to_color32().gamma_multiply(0.75)
        };

        painter.rect(
            kr,
            3.5 * px,
            fill,
            Stroke::new(px, colors.text.to_color32().gamma_multiply(0.25)),
            StrokeKind::Inside,
        );
        painter.text(kr.center(), Align2::CENTER_CENTER, NAMES[pc], font.clone(), label_col);

        let resp = ui.interact(kr, ui.id().with(("dc_key", pc)), Sense::click());
        if resp.clicked() {
            let current_scale =
                ((module.params.get(SCALE).copied().unwrap_or(0.0) * 8.0).round() as usize).min(8);
            if current_scale != 8 {
                for i in 0..12 {
                    let bit = if (mask & (1 << i)) != 0 { 1.0 } else { 0.0 };
                    module.params[NOTE_BASE + i] = bit;
                    changed.push(NOTE_BASE + i);
                }
                module.params[SCALE] = 1.0;
                changed.push(SCALE);
            }
            let next = if module.params[NOTE_BASE + pc] >= 0.5 { 0.0 } else { 1.0 };
            module.params[NOTE_BASE + pc] = next;
            changed.push(NOTE_BASE + pc);
        }
    }

    changed
}

#[cfg(test)]
pub const REFERENCE: Reference = Reference {
    size: [16.96, 10.0],
    settings: &[],
    cases: &[],
};
