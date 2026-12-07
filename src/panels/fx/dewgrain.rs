//! DewGrain panel (type 1012), card height 8.5 U (body 6.5 U).

use eframe::egui::{Color32, Id, Rect, Stroke, Ui, pos2};
use honeydew_audio::dewgrain::{GRAIN_FIELDS, MAX_GRAINS};

use crate::panels::build::*;
use crate::panels::live_analysis;
use crate::ui::UiCtx;

pub const TYPE_ID: u16 = 1012;

const SIZE: usize = 1;
const PITCH: usize = 2;
const REVERSE: usize = 3;
const FEEDBACK: usize = 4;
const SPREAD: usize = 5;
const MIX: usize = 6;

pub fn panel() -> Panel {
    Panel::new(vstack([
        display(100)
            .margins(0.18, 0.2, 0.18, 0.2)
            .h(Size::U(3.7))
            .draw(draw_grains),
        hstack([
            knob(1, "Size").p(SIZE),
            knob(2, "Pitch").p(PITCH),
            knob(3, "Reverse").p(REVERSE),
            knob(4, "Feedback").p(FEEDBACK),
            knob(5, "Spread").p(SPREAD),
            knob(6, "Mix").p(MIX),
        ])
        .h(Size::U(2.8)),
    ]))
}

fn draw_grains(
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
        painter.vline(inner.left() + g * inner.width(), inner.y_range(), grid);
    }

    let slab = live_analysis(ui, module.instance_id);
    let snap: &[f32] = slab.as_deref().unwrap_or(&[]);
    let lane_h = inner.height() / MAX_GRAINS as f32;

    for g in 0..MAX_GRAINS {
        let base = g * GRAIN_FIELDS;
        let pos = snap.get(base).copied().unwrap_or(0.0).clamp(0.0, 1.0);
        let amp = snap.get(base + 1).copied().unwrap_or(0.0).clamp(0.0, 1.0);
        let rev = snap.get(base + 2).copied().unwrap_or(0.0) >= 0.5;
        if amp <= 0.001 {
            continue;
        }
        let cy = inner.top() + (g as f32 + 0.5) * lane_h;
        let cx_pos = inner.left() + pos * inner.width();
        let radius = (2.5 + amp * (lane_h * 0.42)) * px.max(1.0);
        let col = if rev {
            Color32::from_rgb(245, 135, 95).gamma_multiply(0.35 + 0.65 * amp)
        } else {
            ink.gamma_multiply(0.35 + 0.65 * amp)
        };
        painter.circle_filled(pos2(cx_pos, cy), radius, col);
    }

    Vec::new()
}

#[cfg(test)]
pub const REFERENCE: Reference = Reference {
    size: [16.96, 6.5],
    settings: &[],
    cases: &[],
};
