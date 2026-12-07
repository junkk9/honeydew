//! DewSperser panel (type 1010), card height 8.5 U (body 6.5 U).

use eframe::egui::{Color32, Id, Rect, Shape, Stroke, Ui, pos2};
use honeydew_audio::dewsperser::CURVE_POINTS;

use crate::panels::build::*;
use crate::panels::live_analysis;
use crate::ui::UiCtx;

pub const TYPE_ID: u16 = 1010;

const FREQUENCY: usize = 1;
const AMOUNT: usize = 2;
const PINCH: usize = 3;
const SPREAD: usize = 4;
const MIX: usize = 5;

pub fn panel() -> Panel {
    Panel::new(vstack([
        display(100)
            .margins(0.18, 0.2, 0.18, 0.2)
            .h(Size::U(3.7))
            .draw(draw_curve),
        hstack([
            knob(1, "Frequency").p(FREQUENCY),
            knob(2, "Amount").p(AMOUNT),
            knob(3, "Pinch").p(PINCH),
            knob(4, "Spread").p(SPREAD),
            knob(5, "Mix").p(MIX),
        ])
        .h(Size::U(2.8)),
    ]))
}

fn draw_curve(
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
        painter.vline(inner.left() + g * inner.width(), inner.y_range(), grid);
    }

    let slab = live_analysis(ui, module.instance_id);
    let pts: &[f32] = slab.as_deref().unwrap_or(&[]);
    let mut line = Vec::with_capacity(CURVE_POINTS);
    for i in 0..CURVE_POINTS {
        let t = i as f32 / (CURVE_POINTS - 1) as f32;
        let v = pts.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
        line.push(pos2(
            inner.left() + t * inner.width(),
            inner.bottom() - v * inner.height(),
        ));
    }
    if line.len() >= 2 {
        painter.add(Shape::line(line, Stroke::new(2.0 * px, ink)));
    }

    Vec::new()
}

#[cfg(test)]
pub const REFERENCE: Reference = Reference {
    size: [16.96, 6.5],
    settings: &[],
    cases: &[],
};
