//! DewOTT panel (type 1011), card height 13.5 U (body 11.5 U) — full Xfer OTT desktop layout.

use eframe::egui::{Align2, Color32, Id, Rect, Stroke, StrokeKind, Ui, pos2};
use honeydew_audio::dewott::METER_VALUES;

use crate::metrics::FontSize;
use crate::panels::build::*;
use crate::panels::live_analysis;
use crate::ui::UiCtx;

pub const TYPE_ID: u16 = 1011;

const DEPTH: usize = 1;
const TIME: usize = 2;
const IN_GAIN: usize = 3;
const OUT_GAIN: usize = 4;
const UPWARD: usize = 5;
const DOWNWARD: usize = 6;
const LOW_GAIN: usize = 7;
const MID_GAIN: usize = 8;
const HIGH_GAIN: usize = 9;
const LOW_THRESH: usize = 10;
const MID_THRESH: usize = 11;
const HIGH_THRESH: usize = 12;
const LOW_BYPASS: usize = 13;
const MID_BYPASS: usize = 14;
const HIGH_BYPASS: usize = 15;
const LOW_SOLO: usize = 16;
const MID_SOLO: usize = 17;
const HIGH_SOLO: usize = 18;

pub fn panel() -> Panel {
    let band_row = |b_id: u32, band_idx: usize, gain_p: usize, thresh_p: usize, byp_p: usize, solo_p: usize, draw_fn: Draw| {
        let _ = band_idx;
        hstack([
            toggle(b_id + 1, "B").p(byp_p).w(Size::U(1.3)),
            toggle(b_id + 2, "S").p(solo_p).w(Size::U(1.3)),
            display(b_id + 3).margins(0.1, 0.16, 0.1, 0.16).draw(draw_fn),
            knob(b_id + 4, "Gain").p(gain_p).w(Size::U(2.3)),
            knob(b_id + 5, "Thresh").p(thresh_p).w(Size::U(2.3)),
        ])
        .h(Size::U(2.9))
    };

    Panel::new(vstack([
        hstack([
            knob(1, "Depth").p(DEPTH),
            knob(2, "Time").p(TIME),
            knob(3, "In Gain").p(IN_GAIN),
            knob(4, "Out Gain").p(OUT_GAIN),
            knob(5, "Upwd %").p(UPWARD),
            knob(6, "Dnwd %").p(DOWNWARD),
        ])
        .h(Size::U(2.8)),
        band_row(100, 2, HIGH_GAIN, HIGH_THRESH, HIGH_BYPASS, HIGH_SOLO, draw_band_high),
        band_row(200, 1, MID_GAIN, MID_THRESH, MID_BYPASS, MID_SOLO, draw_band_mid),
        band_row(300, 0, LOW_GAIN, LOW_THRESH, LOW_BYPASS, LOW_SOLO, draw_band_low),
    ]))
}

fn draw_band_high(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> {
    draw_band_meter(ui, cx, r, m, 2, "HIGH", ink)
}
fn draw_band_mid(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> {
    draw_band_meter(ui, cx, r, m, 1, "MID", ink)
}
fn draw_band_low(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> {
    draw_band_meter(ui, cx, r, m, 0, "LOW", ink)
}

fn draw_band_meter(
    ui: &mut Ui,
    cx: &UiCtx,
    r: Rect,
    module: &ModuleInstance,
    band: usize,
    label: &str,
    ink: Color32,
) -> Vec<usize> {
    let colors = &cx.theme.colors;
    let px = 1.0 / cx.m.ppp();
    let painter = ui.painter();
    painter.rect(
        r,
        4.0 * px,
        colors.control_fill.to_color32(),
        Stroke::new(px, colors.text.to_color32().gamma_multiply(0.2)),
        StrokeKind::Inside,
    );

    let inner = r.shrink(5.0 * px);
    if inner.width() <= 8.0 || inner.height() <= 8.0 {
        return Vec::new();
    }

    let slab = live_analysis(ui, module.instance_id);
    let vals: &[f32] = slab.as_deref().unwrap_or(&[]);
    let level = vals.get(band * 3).copied().unwrap_or(0.0).clamp(0.0, 1.0);
    let down = vals.get(band * 3 + 1).copied().unwrap_or(0.0).clamp(0.0, 1.0);
    let up = vals.get(band * 3 + 2).copied().unwrap_or(0.0).clamp(0.0, 1.0);

    let (top_r, bot_r) = inner.split_top_bottom_at_fraction(0.5);
    let lvl_bar = top_r.shrink2(eframe::egui::vec2(0.0, 2.0 * px));
    let gr_bar = bot_r.shrink2(eframe::egui::vec2(0.0, 2.0 * px));

    // Input RMS level bar (top half)
    painter.rect_filled(lvl_bar, 2.0 * px, colors.background.to_color32());
    if level > 0.002 {
        let fill = lvl_bar.with_max_x(lvl_bar.left() + lvl_bar.width() * level);
        painter.rect_filled(fill, 2.0 * px, ink.gamma_multiply(0.85));
    }

    // Bidirectional Upward / Downward GR bar from center (bottom half, Xfer OTT style)
    painter.rect_filled(gr_bar, 2.0 * px, colors.background.to_color32());
    let mid_x = gr_bar.center().x;
    let half_w = gr_bar.width() * 0.5;
    if down > 0.002 {
        let d_rect = Rect::from_min_max(pos2(mid_x - half_w * down, gr_bar.top()), pos2(mid_x, gr_bar.bottom()));
        painter.rect_filled(d_rect, 2.0 * px, Color32::from_rgb(235, 110, 85));
    }
    if up > 0.002 {
        let u_rect = Rect::from_min_max(pos2(mid_x, gr_bar.top()), pos2(mid_x + half_w * up, gr_bar.bottom()));
        painter.rect_filled(u_rect, 2.0 * px, Color32::from_rgb(95, 215, 155));
    }
    painter.vline(mid_x, gr_bar.y_range(), Stroke::new(px, colors.text.to_color32().gamma_multiply(0.45)));

    let font = cx.m.font_id(FontSize::Pt8);
    painter.text(
        pos2(lvl_bar.left() + 4.0 * px, lvl_bar.center().y),
        Align2::LEFT_CENTER,
        label,
        font,
        colors.text.to_color32(),
    );

    let _ = METER_VALUES;
    Vec::new()
}

#[cfg(test)]
pub const REFERENCE: Reference = Reference {
    size: [16.96, 11.5],
    settings: &[],
    cases: &[],
};
