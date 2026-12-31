//! DewSoothe panel (type 1014): interactive Soothe2-style resonance reduction & sensitivity curve display + 15 controls.

use eframe::egui::{Align2, Color32, Id, Pos2, Rect, Sense, Shape, Stroke, Ui, pos2, vec2};
use honeydew_audio::dewsoothe::{BANDS, CURVE_POINTS, band_frequency, curve_frequency, sensitivity_curve};

use crate::metrics::FontSize;
use crate::panels::build::*;
use crate::panels::live_analysis;
use crate::ui::UiCtx;

pub const TYPE_ID: u16 = 1014;

pub fn panel() -> Option<Panel> {
    Some(Panel::new(vstack([
        hstack([
            list(10, "Soft · Hard", Bar::Bottom).p(6).w(Size::U(4.2)),
            toggle(11, "Delta").p(7).w(Size::U(2.5)),
            knob(12, "Link").p(8),
            spacer(13),
        ])
        .h(Size::U(2.2)),
        display(20)
            .margins(0.15, 0.15, 0.15, 0.15)
            .h(Size::U(5.4))
            .draw(draw_soothe_display),
        hstack([
            knob(30, "Depth").p(1),
            knob(31, "Sharpness").p(2),
            knob(32, "Selectivity").p(3),
            knob(33, "Attack").p(4),
            knob(34, "Release").p(5),
        ])
        .h(Size::U(3.8)),
        hstack([
            knob(40, "Low Cut").p(9),
            knob(41, "Band 1 Hz").p(11),
            knob(42, "Band 1 dB").p(12),
            knob(43, "Band 2 Hz").p(13),
            knob(44, "Band 2 dB").p(14),
            knob(45, "Hi Shelf").p(15),
            knob(46, "High Cut").p(10),
        ])
        .h(Size::U(3.8)),
    ])))
}

fn hz_to_x(hz: f32, left: f32, width: f32) -> f32 {
    let t = (hz.clamp(20.0, 20_000.0) / 20.0).log10() / 3.0;
    left + t.clamp(0.0, 1.0) * width
}

fn x_to_hz(x: f32, left: f32, width: f32) -> f32 {
    let t = ((x - left) / width.max(1.0)).clamp(0.0, 1.0);
    20.0 * 1000.0_f32.powf(t)
}

fn draw_soothe_display(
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
    painter.rect_filled(r, 4.0 * px, colors.control_fill.to_color32());

    let inner = r.shrink(6.0 * px);
    if inner.width() <= 6.0 || inner.height() <= 6.0 {
        return Vec::new();
    }

    let grid = Stroke::new(px, colors.background.to_color32());
    for g in [0.25, 0.5, 0.75] {
        painter.hline(inner.x_range(), inner.top() + g * inner.height(), grid);
    }
    for f in [100.0, 500.0, 2000.0, 8000.0] {
        painter.vline(hz_to_x(f, inner.left(), inner.width()), inner.y_range(), grid);
    }

    let low_cut = module.params.get(9).copied().unwrap_or(0.0);
    let high_cut = module.params.get(10).copied().unwrap_or(1.0);
    let b1_freq = module.params.get(11).copied().unwrap_or(0.5);
    let b1_gain = module.params.get(12).copied().unwrap_or(0.5);
    let b2_freq = module.params.get(13).copied().unwrap_or(0.5);
    let b2_gain = module.params.get(14).copied().unwrap_or(0.5);
    let hi_gain = module.params.get(15).copied().unwrap_or(0.5);

    let mut changed = Vec::new();
    let handle_r = 10.0 * px;

    // Interactive Node 1 (Band 1: 100..1500 Hz) & Node 2 (Band 2: 800..6000 Hz)
    let nodes = [
        (0usize, 11usize, 12usize, 100.0 * 15.0_f32.powf(b1_freq), (b1_gain - 0.5) * 24.0, 100.0, 1500.0),
        (1usize, 13usize, 14usize, 800.0 * 7.5_f32.powf(b2_freq), (b2_gain - 0.5) * 24.0, 800.0, 6000.0),
    ];
    for (idx, fp, gp, hz, db, f_min, f_max) in nodes {
        let nx = hz_to_x(hz, inner.left(), inner.width());
        let ny = inner.center().y - (db / 24.0) * (inner.height() * 0.45);
        let pt = pos2(nx, ny);
        let resp = ui.interact(
            Rect::from_center_size(pt, vec2(handle_r * 2.0, handle_r * 2.0)),
            ui.id().with(("soothe_node", idx)),
            Sense::click_and_drag(),
        );
        if resp.double_clicked() {
            module.params[gp] = 0.5;
            changed.push(gp);
        } else if resp.dragged() {
            let pos = resp.interact_pointer_pos().unwrap_or(pt);
            let new_hz = x_to_hz(pos.x, inner.left(), inner.width()).clamp(f_min, f_max);
            let new_f = (new_hz / f_min).ln() / (f_max / f_min).ln();
            let new_db = ((inner.center().y - pos.y) / (inner.height() * 0.45) * 24.0).clamp(-12.0, 12.0);
            module.params[fp] = new_f.clamp(0.0, 1.0);
            module.params[gp] = (new_db / 24.0 + 0.5).clamp(0.0, 1.0);
            changed.push(fp);
            changed.push(gp);
        }
    }

    // 1. Live resonance reduction curve (top-down orange/ink ribbon like Soothe2)
    if let Some(slab) = live_analysis(ui, module.instance_id)
        && slab.len() >= BANDS
    {
        let mut red_pts = Vec::with_capacity(BANDS + 2);
        red_pts.push(pos2(inner.left(), inner.top()));
        for i in 0..BANDS {
            let f = band_frequency(i);
            let x = hz_to_x(f, inner.left(), inner.width());
            let red_db = slab[i].clamp(0.0, 24.0);
            let y = inner.top() + (red_db / 24.0) * inner.height();
            red_pts.push(pos2(x, y));
        }
        red_pts.push(pos2(inner.right(), inner.top()));
        painter.add(Shape::line(red_pts, Stroke::new(2.2 * px, ink)));
    }

    // 2. Sensitivity EQ curve
    let mut sens_db = [0.0f32; CURVE_POINTS];
    sensitivity_curve(
        module.params[9],
        module.params[10],
        module.params[11],
        module.params[12],
        module.params[13],
        module.params[14],
        module.params[15],
        &mut sens_db,
    );
    let sens_pts: Vec<Pos2> = (0..CURVE_POINTS)
        .map(|i| {
            let x = hz_to_x(curve_frequency(i), inner.left(), inner.width());
            let y = (inner.center().y - (sens_db[i] / 24.0) * (inner.height() * 0.45))
                .clamp(inner.top(), inner.bottom());
            pos2(x, y)
        })
        .collect();
    painter.add(Shape::line(
        sens_pts,
        Stroke::new(1.5 * px, colors.text.to_color32().gamma_multiply(0.75)),
    ));

    // Draw interactive handles
    for (fp, gp, f_min, f_max) in [
        (11usize, 12usize, 100.0f32, 1500.0f32),
        (13usize, 14usize, 800.0f32, 6000.0f32),
    ] {
        let hz = f_min * (f_max / f_min).powf(module.params[fp]);
        let db = (module.params[gp] - 0.5) * 24.0;
        let pt = pos2(
            hz_to_x(hz, inner.left(), inner.width()),
            inner.center().y - (db / 24.0) * (inner.height() * 0.45),
        );
        painter.circle_filled(pt, 4.5 * px, ink);
        painter.circle_stroke(pt, 4.5 * px, Stroke::new(1.5 * px, colors.text.to_color32()));
    }

    let delta = module.params.get(7).copied().unwrap_or(0.0) >= 0.5;
    let mode_txt = if module.params.get(6).copied().unwrap_or(0.0) >= 0.5 { "Hard" } else { "Soft" };
    let hud = if delta {
        format!("DewSoothe · {mode_txt} · DELTA SOLO")
    } else {
        format!("DewSoothe · {mode_txt} · 28-Band Peak Tracker")
    };
    painter.text(
        pos2(inner.left() + 4.0 * px, inner.top() + 2.0 * px),
        Align2::LEFT_TOP,
        hud,
        cx.m.font_id(FontSize::Pt8),
        colors.text.to_color32().gamma_multiply(0.85),
    );

    changed
}

#[cfg(test)]
pub const REFERENCE: Reference = Reference {
    size: [16.96, 15.2],
    settings: &[],
    cases: &[],
};
