//! Per-note pitch envelope editor & overlay inside the piano roll (`PITCH` mode).

use eframe::egui::{self, Align2, Color32, Id, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, pos2, vec2};

use crate::metrics::FontSize;
use crate::song::note_pitch::{PITCH_SYNC_LABELS, PitchNode, PitchWave};
use crate::song::{Clip, Event, NotePitch, PPQ};
use crate::ui::UiCtx;

use super::notes::{Geom, note};

const BEAT: f64 = PPQ as f64;
const PITCH_RANGE_ST: f32 = 24.0;

#[derive(Clone, Debug, Default)]
pub struct PitchEditState {
    pub active: bool,
    pub target: Option<(u32, u8)>,
    pub drag: Option<PitchDrag>,
    pub last_node_tap: Option<(usize, f64)>,
pub last_empty_tap: Option<(Pos2, f64)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PitchDrag {
    Node(usize),
    Tension(usize),
}

impl PitchEditState {
    pub fn reset_gesture(&mut self) {
        self.drag = None;
    }
}

pub fn ensure_pitch(clip: &mut Clip, pos: u32, key: u8) -> &mut NotePitch {
    if let Some(idx) = clip
        .file
        .note_pitches
        .iter()
        .position(|(p, k, _)| *p == pos && *k == key)
    {
        return &mut clip.file.note_pitches[idx].2;
    }
    clip.file.note_pitches.push((pos, key, NotePitch::default()));
    let last = clip.file.note_pitches.len() - 1;
    &mut clip.file.note_pitches[last].2
}

pub fn prune_pitches(clip: &mut Clip) {
    clip.file.note_pitches.retain(|(p, k, curve)| {
        !curve.is_flat()
            && clip.events.iter().any(|e| {
                matches!(*e, Event::Note { pos, key, slide: false, .. } if pos == *p && key == *k)
            })
    });
}

#[allow(clippy::too_many_arguments)]
pub fn show_overlay(
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    grid: Rect,
    g: &Geom,
    clip: Option<&mut Clip>,
    state: &mut PitchEditState,
    cx: &UiCtx,
) -> Option<bool> {
    let Some(clip) = clip else {
        state.target = None;
        state.drag = None;
        return None;
    };

    let m = cx.m;
    let px = 1.0 / m.ppp();
    let u = m.u(1.0);
    let mut edited: Option<bool> = None;

    for event in &clip.events {
        let Event::Note {
            pos,
            len_beats,
            key,
            slide: false,
            ..
        } = *event
        else {
            continue;
        };
        let Some((_, _, curve)) = clip
            .file
            .note_pitches
            .iter()
            .find(|(p, k, _)| *p == pos && *k == key)
        else {
            continue;
        };
        if curve.is_flat() {
            continue;
        }
        let Some(r) = g.note_rect(event) else {
            continue;
        };
        if !grid.intersects(r) {
            continue;
        }
        let is_selected = state.active && state.target == Some((pos, key));
        let alpha = if state.active {
            if is_selected { 0.95 } else { 0.45 }
        } else {
            0.78
        };
        let stroke = Stroke::new(
            (if is_selected { 2.0 } else { 1.4 }) * px,
            Color32::WHITE.gamma_multiply(alpha),
        );
        draw_curve_line(painter, r, g.row_h, len_beats as f32, curve, stroke);
    }

    if !state.active {
        state.drag = None;
        return None;
    }

    let pointer_pos = ui.input(|i| i.pointer.interact_pos());
    let pressed = ui.input(|i| i.pointer.primary_pressed());
    let down = ui.input(|i| i.pointer.primary_down());
    let released = ui.input(|i| i.pointer.primary_released());
    let now = ui.input(|i| i.time);

    if let Some((tp, tk)) = state.target {
        let exists = clip.events.iter().any(|e| {
            matches!(*e, Event::Note { pos, key, slide: false, .. } if pos == tp && key == tk)
        });
        if !exists {
            state.target = None;
            state.drag = None;
        }
    }
    if state.target.is_none() {
        state.target = clip.events.iter().find_map(|e| match *e {
            Event::Note {
                pos,
                key,
                slide: false,
                ..
            } => Some((pos, key)),
            _ => None,
        });
    }

    let Some((target_pos, target_key)) = state.target else {
        return None;
    };

    let target_event = clip
        .events
        .iter()
        .find(|e| matches!(**e, Event::Note { pos, key, slide: false, .. } if pos == target_pos && key == target_key))
        .copied();
    let Some(target_event) = target_event else {
        return None;
    };
    let Some(note_rect) = g.note_rect(&target_event) else {
        return None;
    };
    let len_beats = note(&target_event).map_or(1.0, |n| (n.1 / BEAT) as f32);

    painter.rect_stroke(
        note_rect,
        2.0 * px,
        Stroke::new(1.5 * px, Color32::WHITE.gamma_multiply(0.85)),
        StrokeKind::Inside,
    );

    let curve_snapshot = clip
        .file
        .note_pitches
        .iter()
        .find(|(p, k, _)| *p == target_pos && *k == target_key)
        .map(|(_, _, c)| c.clone())
        .unwrap_or_default();

    let node_to_screen = |n: PitchNode| -> Pos2 {
        let x = note_rect.left() + n.t.clamp(0.0, 1.0) * note_rect.width();
        let y = note_rect.center().y - (n.semitones / PITCH_RANGE_ST) * (g.row_h * 6.0);
        pos2(x, y)
    };

    let node_pts: Vec<Pos2> = curve_snapshot.nodes.iter().copied().map(node_to_screen).collect();
    let mut tension_pts: Vec<Pos2> = Vec::new();
    for i in 0..curve_snapshot.nodes.len().saturating_sub(1) {
        let a = curve_snapshot.nodes[i];
        let b = curve_snapshot.nodes[i + 1];
        let mid_t = 0.5 * (a.t + b.t);
        let mid_st = a.semitones
            + (b.semitones - a.semitones) * crate::song::note_pitch::bend(0.5, a.tension);
        tension_pts.push(node_to_screen(PitchNode {
            t: mid_t,
            semitones: mid_st,
            tension: 0.0,
        }));
    }

    let hit_r = 0.42 * u;

    if pressed && let Some(p) = pointer_pos && grid.contains(p) {
        let hit_node = node_pts
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.distance(p).total_cmp(&b.1.distance(p)))
            .filter(|(_, pt)| pt.distance(p) <= hit_r)
            .map(|(i, _)| i);

        if let Some(idx) = hit_node {
            state.last_empty_tap = None;
            if let Some((last_idx, last_t)) = state.last_node_tap
                && last_idx == idx
                && (now - last_t) < 0.32
                && idx > 0
                && idx + 1 < curve_snapshot.nodes.len()
            {
                let c = ensure_pitch(clip, target_pos, target_key);
                if c.remove_node(idx) {
                    edited = Some(true);
                }
                                state.last_node_tap = None;
                state.drag = None;
            } else {
                state.last_node_tap = Some((idx, now));
                state.drag = Some(PitchDrag::Node(idx));
            }
        } else if let Some((seg_idx, _)) = tension_pts
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.distance(p).total_cmp(&b.1.distance(p)))
            .filter(|(_, pt)| pt.distance(p) <= hit_r)
        {
            state.drag = Some(PitchDrag::Tension(seg_idx));
                } else if note_rect.expand2(vec2(0.0, g.row_h * 4.0)).contains(p)
            && p.x >= note_rect.left()
            && p.x <= note_rect.right()
        {
            state.last_node_tap = None;
            if let Some((last_p, last_t)) = state.last_empty_tap
                && last_p.distance(p) <= hit_r * 1.4
                && (now - last_t) < 0.35
            {
                let t = ((p.x - note_rect.left()) / note_rect.width().max(1.0)).clamp(0.03, 0.97);
                let st = (((note_rect.center().y - p.y) / (g.row_h * 6.0)) * PITCH_RANGE_ST)
                    .clamp(-PITCH_RANGE_ST, PITCH_RANGE_ST);
                let c = ensure_pitch(clip, target_pos, target_key);
                if let Some(new_idx) = c.add_node(t, st) {
                    state.drag = Some(PitchDrag::Node(new_idx));
                    edited = Some(false);
                }
                state.last_empty_tap = None;
            } else {
                state.last_empty_tap = Some((p, now));
            }
        } else {
            for ev in &clip.events {
                if let Event::Note {
                    pos,
                    key,
                    slide: false,
                    ..
                } = *ev
                    && let Some(r) = g.note_rect(ev)
                    && r.expand2(vec2(0.0, 0.2 * g.row_h)).contains(p)
                {
                    state.target = Some((pos, key));
                    state.drag = None;
                    break;
                }
            }
        }
    }

           if down && let Some(drag) = state.drag && let Some(p) = pointer_pos {
        let c = ensure_pitch(clip, target_pos, target_key);
        match drag {
            PitchDrag::Node(idx) if idx < c.nodes.len() => {
                let last = c.nodes.len() - 1;
                if idx > 0 && idx < last {
                    let min_t = c.nodes[idx - 1].t + 0.02;
                    let max_t = c.nodes[idx + 1].t - 0.02;
                    let raw_t = (p.x - note_rect.left()) / note_rect.width().max(1.0);
                    c.nodes[idx].t = raw_t.clamp(min_t, max_t);
                }
                let raw_st = ((note_rect.center().y - p.y) / (g.row_h * 6.0)) * PITCH_RANGE_ST;
                c.nodes[idx].semitones = raw_st.clamp(-PITCH_RANGE_ST, PITCH_RANGE_ST);
                edited = Some(false);
            }
            PitchDrag::Tension(seg) if seg + 1 < c.nodes.len() => {
                let a = c.nodes[seg];
                let b = c.nodes[seg + 1];
                let mid_y = 0.5 * (node_to_screen(a).y + node_to_screen(b).y);
                let dy = (mid_y - p.y) / (g.row_h * 2.5);
                let dir = if b.semitones >= a.semitones { 1.0 } else { -1.0 };
                c.nodes[seg].tension = (dy * dir).clamp(-1.0, 1.0);
                edited = Some(false);
            }
            _ => {}
        }
    }

    if released && state.drag.is_some() {
        state.drag = None;
        prune_pitches(clip);
        edited = Some(true);
    }

    let curve_now = clip
        .file
        .note_pitches
        .iter()
        .find(|(p, k, _)| *p == target_pos && *k == target_key)
        .map(|(_, _, c)| c.clone())
        .unwrap_or_default();

    draw_curve_line(
        painter,
        note_rect,
        g.row_h,
        len_beats,
        &curve_now,
        Stroke::new(2.0 * px, Color32::WHITE),
    );

    for i in 0..curve_now.nodes.len().saturating_sub(1) {
        let a = curve_now.nodes[i];
        let b = curve_now.nodes[i + 1];
        let mid_t = 0.5 * (a.t + b.t);
        let mid_st = a.semitones
            + (b.semitones - a.semitones) * crate::song::note_pitch::bend(0.5, a.tension);
        let pt = node_to_screen(PitchNode {
            t: mid_t,
            semitones: mid_st,
            tension: 0.0,
        });
        painter.circle_filled(pt, 4.0 * px, Color32::WHITE.gamma_multiply(0.45));
    }

    for (idx, n) in curve_now.nodes.iter().enumerate() {
        let pt = node_to_screen(*n);
        let r = if idx == 0 || idx + 1 == curve_now.nodes.len() {
            5.5 * px
        } else {
            5.0 * px
        };
        painter.circle_filled(pt, r, Color32::WHITE);
        painter.circle_stroke(pt, r + 1.5 * px, Stroke::new(px, Color32::BLACK.gamma_multiply(0.6)));
    }

    if show_shape_bar(ui, grid, note_rect, clip, (target_pos, target_key), cx) {
        prune_pitches(clip);
        edited = Some(true);
    }

    edited
}

fn draw_curve_line(
    painter: &egui::Painter,
    note_rect: Rect,
    row_h: f32,
    len_beats: f32,
    curve: &NotePitch,
    stroke: Stroke,
) {
    let steps = ((note_rect.width() / 2.5).ceil() as usize).clamp(16, 160);
    let mut pts = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let u = i as f32 / steps as f32;
        let st = curve.evaluate(u, u * len_beats);
        let x = note_rect.left() + u * note_rect.width();
        let y = note_rect.center().y - (st / PITCH_RANGE_ST) * (row_h * 6.0);
        pts.push(pos2(x, y));
    }
    if pts.len() >= 2 {
        painter.add(Shape::line(pts, stroke));
    }
}

fn show_shape_bar(
    ui: &mut egui::Ui,
    grid: Rect,
    note_rect: Rect,
    clip: &mut Clip,
    (pos, key): (u32, u8),
    cx: &UiCtx,
) -> bool {
    let m = cx.m;
    let c = &cx.theme.colors;
    let px = 1.0 / m.ppp();
    let bar_w = m.u(13.5).min(grid.width() - m.u(0.5));
    let bar_h = m.u(1.45);
    let y = if note_rect.top() - bar_h - m.u(0.4) >= grid.top() {
        note_rect.top() - bar_h - m.u(0.3)
    } else {
        (note_rect.bottom() + m.u(0.3)).min(grid.bottom() - bar_h - m.u(0.2))
    };
    let x = note_rect
        .center()
        .x
        .clamp(grid.left() + bar_w * 0.5 + m.u(0.2), grid.right() - bar_w * 0.5 - m.u(0.2));
    let bar = Rect::from_center_size(pos2(x, y + bar_h * 0.5), vec2(bar_w, bar_h));

    let painter = ui.painter();
    painter.rect(
        bar,
        4.0 * px,
        c.menu_fill.to_color32().gamma_multiply(0.95),
        Stroke::new(px, c.text.to_color32().gamma_multiply(0.25)),
        StrokeKind::Inside,
    );

    let curve = ensure_pitch(clip, pos, key);
    let mut changed = false;
    let font = m.font_id(FontSize::Pt8);
    let text_col = c.text.to_color32();
    let cols = 6;
    let cell_w = bar.width() / cols as f32;

    let cell = |i: usize| {
        Rect::from_min_max(
            pos2(bar.left() + i as f32 * cell_w, bar.top()),
            pos2(bar.left() + (i + 1) as f32 * cell_w, bar.bottom()),
        )
        .shrink(2.0 * px)
    };

    let r0 = cell(0);
    painter.text(r0.center(), Align2::CENTER_CENTER, curve.wave.label(), font.clone(), text_col);
    if ui.interact(r0, Id::new("pitch_wave_btn"), Sense::click()).clicked() {
        curve.wave = curve.wave.next();
        changed = true;
    }

    let r1 = cell(1);
    let sync_lbl = PITCH_SYNC_LABELS[curve.sync_idx.min(PITCH_SYNC_LABELS.len() - 1)];
    painter.text(r1.center(), Align2::CENTER_CENTER, sync_lbl, font.clone(), text_col);
    if ui.interact(r1, Id::new("pitch_sync_btn"), Sense::click()).clicked() {
        curve.sync_idx = (curve.sync_idx + 1) % PITCH_SYNC_LABELS.len();
        changed = true;
    }

    let r2 = cell(2);
    painter.text(
        r2.center(),
        Align2::CENTER_CENTER,
        format!("{:+.1}st", curve.depth),
        font.clone(),
        text_col,
    );
    let d2 = ui.interact(r2, Id::new("pitch_depth_drag"), Sense::drag());
    if d2.dragged() {
        curve.depth = (curve.depth - d2.drag_delta().y * 0.15).clamp(-24.0, 24.0);
        changed = true;
    }

    let r3 = cell(3);
    painter.text(
        r3.center(),
        Align2::CENTER_CENTER,
        format!("Ramp {:.0}%", curve.ramp * 100.0),
        font.clone(),
        text_col,
    );
    let d3 = ui.interact(r3, Id::new("pitch_ramp_drag"), Sense::drag());
    if d3.dragged() {
        curve.ramp = (curve.ramp - d3.drag_delta().y * 0.008).clamp(0.0, 1.0);
        changed = true;
    }

    let r4 = cell(4);
    painter.text(
        r4.center(),
        Align2::CENTER_CENTER,
        format!("Crv {:+.0}%", curve.ramp_curve * 100.0),
        font.clone(),
        text_col,
    );
    let d4 = ui.interact(r4, Id::new("pitch_curve_drag"), Sense::drag());
    if d4.dragged() {
        curve.ramp_curve = (curve.ramp_curve - d4.drag_delta().y * 0.01).clamp(-1.0, 1.0);
        changed = true;
    }

    let r5 = cell(5);
    painter.text(r5.center(), Align2::CENTER_CENTER, "Reset", font, text_col);
    if ui.interact(r5, Id::new("pitch_reset_btn"), Sense::click()).clicked() {
        *curve = NotePitch::default();
        changed = true;
    }

    changed
}
                           
