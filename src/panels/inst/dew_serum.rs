//! DewSerum 2 panel (type 53), card 19.5 U: 3 OSC (Wavetable / DewWarp Sampler), Dual Warp (FM/PD/RM), 32-type Dual Filters & Cascading Menus.

use std::borrow::Cow;
use std::path::Path;

use eframe::egui::{Align2, Color32, Id, Pos2, Rect, Sense, Shape, Stroke, Ui, pos2, vec2};
use honeydew_audio::dewserum::filters::{
    FILTER_CATEGORIES, FILTER_KIND_COUNT, FilterKind, MAX_DB, MIN_DB, 
    frequency_response,
};
use honeydew_audio::dewserum::fx::{
    FX_KIND, FX_MIX, FX_ON, FX_P1, FX_P2, FX_P3, FX_P4, FX_P5, FX_P6, FX_P7, FX_SUB, FxKind,
};
use honeydew_audio::dewserum::modulation::{
    CURVE_PARAMS, CurvePreset, DEST_COUNT, LfoCurve, MAX_POINTS, ModDest, choice,
};
use honeydew_audio::dewserum::wavetable::{
    CUSTOM_MENU_INDEX, TABLE_MENU_COUNT, bank, sample_preview,
};
use honeydew_audio::dewserum::{
    ANALYSIS_LEN, ENV_COUNT, MACRO_COUNT, WARP_CATEGORIES, WARP_MODE_COUNT, WarpMode,
    apply_rm_gain, apply_warp_sources, param,
};

use crate::flm::chunk::{ChunkIter, ChunkWriter, ContentPath};
use crate::metrics::FontSize;
use crate::panels::build::*;
use crate::panels::live_analysis;
use crate::ui::UiCtx;
use crate::ui::popup::{self, PopupItem};

pub const TYPE_ID: u16 = 53;

const TABS: &str = "OSCs · SUB/NOISE · FILTER · ENV · LFO · MATRIX · FX · MASTER";
const OSC_SUB_TABS: &str = "OSC A · OSC B · OSC C";
const FILTER_SUB_TABS: &str = "FILTER 1 · FILTER 2";
const ENV_TABS: &str = "ENV 1 · ENV 2 · ENV 3 · ENV 4";
const LFO_PAGE_TABS: &str = "LFO 1–4 · LFO 5–8";
const LFO_TABS_A: &str = "LFO 1 · LFO 2 · LFO 3 · LFO 4";
const LFO_TABS_B: &str = "LFO 5 · LFO 6 · LFO 7 · LFO 8";
const MATRIX_TABS: &str = "Slots 1–4 · Slots 5–8 · Slots 9–12 · Slots 13–16";
const FX_TABS: &str = "FX 1–2 · FX 3–4 · FX 5–6 · FX 7–8 · FX 9–10 · FX 11–12";

const T_F1_CUT: usize = 128;
const T_F1_RES: usize = 129;
const T_WT_A: usize = 130;
const T_WT_B: usize = 131;
const T_SYNC_A: usize = 134;
const T_SYNC_B: usize = 135;
const T_FM: usize = 136;
const T_WARP_A: usize = 137;
const T_WARP_B: usize = 138;
const T_F2_CUT: usize = 139;
const T_F2_RES: usize = 140;
const T_ACTIVE: usize = 141;
const T_WT_C: usize = 142;
const T_WARP_C: usize = 143;

const OSC_TABLE_P: [usize; 3] = [param::OSC_A_TABLE, param::OSC_B_TABLE, param::OSC_C_TABLE];
const OSC_SYNC_P: [usize; 3] = [param::OSC_A_SYNC, param::OSC_B_SYNC, param::OSC_C_SYNC];
const OSC_WARP_MODE_P: [usize; 3] = [
    param::OSC_A_WARP_MODE,
    param::OSC_B_WARP_MODE,
    param::OSC_C_WARP_MODE,
];
const OSC_WARP_P: [usize; 3] = [param::OSC_A_WARP, param::OSC_B_WARP, param::OSC_C_WARP];
const OSC_WARP2_MODE_P: [usize; 3] = [
    param::OSC_A_WARP2_MODE,
    param::OSC_B_WARP2_MODE,
    param::OSC_C_WARP2_MODE,
];
const OSC_WARP2_P: [usize; 3] = [param::OSC_A_WARP2, param::OSC_B_WARP2, param::OSC_C_WARP2];
const OSC_PAN_P: [usize; 3] = [param::OSC_A_PAN, param::OSC_B_PAN, param::OSC_C_PAN];
const OSC_PHASE_P: [usize; 3] = [param::OSC_A_PHASE, param::OSC_B_PHASE, param::OSC_C_PHASE];
const OSC_PHASE_RAND_P: [usize; 3] = [
    param::OSC_A_PHASE_RAND,
    param::OSC_B_PHASE_RAND,
    param::OSC_C_PHASE_RAND,
];
const OSC_UNI_PHASE_P: [usize; 3] = [
    param::OSC_A_UNI_PHASE,
    param::OSC_B_UNI_PHASE,
    param::OSC_C_UNI_PHASE,
];
const OSC_MODE_P: [usize; 3] = [param::OSC_A_MODE, param::OSC_B_MODE, param::OSC_C_MODE];
const OSC_SMP_START_P: [usize; 3] = [
    param::OSC_A_SAMPLE_START,
    param::OSC_B_SAMPLE_START,
    param::OSC_C_SAMPLE_START,
];
const OSC_SMP_LOOP_P: [usize; 3] = [
    param::OSC_A_SAMPLE_LOOP,
    param::OSC_B_SAMPLE_LOOP,
    param::OSC_C_SAMPLE_LOOP,
];
const OSC_SMP_REV_P: [usize; 3] = [
    param::OSC_A_SAMPLE_REV,
    param::OSC_B_SAMPLE_REV,
    param::OSC_C_SAMPLE_REV,
];
const OSC_SMP_TRACK_P: [usize; 3] = [
    param::OSC_A_PITCH_TRACK,
    param::OSC_B_PITCH_TRACK,
    param::OSC_C_PITCH_TRACK,
];
const OSC_TIME_WARP_P: [usize; 3] = [
    param::OSC_A_TIME_WARP,
    param::OSC_B_TIME_WARP,
    param::OSC_C_TIME_WARP,
];
const OSC_STRETCH_P: [usize; 3] = [
    param::OSC_A_STRETCH,
    param::OSC_B_STRETCH,
    param::OSC_C_STRETCH,
];
const OSC_XFADE_P: [usize; 3] = [
    param::OSC_A_XFADE,
    param::OSC_B_XFADE,
    param::OSC_C_XFADE,
];

pub fn wire(module: &mut ModuleInstance, state: &mut PanelState) {
    for osc in 0..3 {
        let base_id = 10000 + (osc as u32) * 10000;
        let wt_name = crate::audio_engine::samples::dewserum_table_path(module, osc).and_then(|p| {
            let (ContentPath::Shorthand { relative: text, .. } | ContentPath::Plain(text)) = p;
            Some(Path::new(&text).file_stem()?.to_string_lossy().into_owned())
        });
        state.texts.insert(base_id + 51, wt_name.unwrap_or_default());

        let smp_name =
            crate::audio_engine::samples::dewserum_sample_path(module, osc).and_then(|p| {
                let (ContentPath::Shorthand { relative: text, .. } | ContentPath::Plain(text)) = p;
                Some(Path::new(&text).file_stem()?.to_string_lossy().into_owned())
            });
        state.texts.insert(base_id + 53, smp_name.unwrap_or_default());
    }

    if state.tab == 0 {
        let osc_idx = (state.settings.get(&1005).copied().unwrap_or(0.0).round() as usize).min(2);
        let is_sampler = module
            .params
            .get(OSC_MODE_P[osc_idx])
            .copied()
            .unwrap_or(0.0)
            >= 0.5;
        let mode_byte = u8::from(is_sampler);
        let previous = module.file.custom_data.as_deref().unwrap_or_default();
        let current_tag = ChunkIter::new(previous, "CSTM")
            .map_while(Result::ok)
            .find(|c| c.id == *b"WTOS")
            .map(|c| c.payload.to_vec());
        let wanted = vec![osc_idx as u8, mode_byte, 0, 0];
        if current_tag.as_ref() != Some(&wanted) {
            let kept: Vec<_> = ChunkIter::new(previous, "CSTM")
                .map_while(Result::ok)
                .filter(|c| c.id != *b"WTOS")
                .collect();
            let mut writer = ChunkWriter::default();
            let _ = writer.chunk(*b"WTOS", |w| w.raw(&wanted));
            for c in kept {
                let _ = writer.chunk(c.id, |w| w.raw(c.payload));
            }
            module.file.custom_data = Some(writer.into_bytes());
        }
    }
}

pub fn custom_picked(module: &ModuleInstance, changed: &[i32]) -> bool {
    if module.type_id != TYPE_ID {
        return false;
    }
    for osc in 0..3 {
        let p = OSC_TABLE_P[osc];
        if changed.contains(&(p as i32))
            && choice(module.params.get(p).copied().unwrap_or(0.0), TABLE_MENU_COUNT)
                == CUSTOM_MENU_INDEX
        {
            return true;
        }
    }
    false
}

pub fn sample_picked(ui: &Ui, module: &ModuleInstance) -> bool {
    module.type_id == TYPE_ID
        && ui.data_mut(|d| d.remove_temp::<bool>(Id::new(("ds_smp_clicked", module.instance_id))))
            .unwrap_or(false)
}

pub fn panel() -> Option<Panel> {
    Some(Panel::new(
        vstack([
            tabs(100, TABS).h(Size::U(1.3)),
            vstack([
                list(1005, OSC_SUB_TABS, Bar::Bottom).h(Size::U(1.15)),
                osc_page(0, 10000, draw_wave_a).show(Show::Setting(1005, 0)),
                osc_page(1, 20000, draw_wave_b).show(Show::Setting(1005, 1)),
                osc_page(2, 30000, draw_wave_c).show(Show::Setting(1005, 2)),
            ])
            .show(Show::Tab(0)),
            sub_noise_page().show(Show::Tab(1)),
            filter_page().show(Show::Tab(2)),
            env_page().show(Show::Tab(3)),
            lfo_page().show(Show::Tab(4)),
            matrix_page().show(Show::Tab(5)),
            fx_page().show(Show::Tab(6)),
            master_page().show(Show::Tab(7)),
        ])
        .h(Size::U(17.5)),
    ))
}

fn osc_page(osc: usize, id_base: u32, draw_fn: Draw) -> Part {
    let base = param::OSC_BASE[osc];
    let mode_p = OSC_MODE_P[osc];

    let top_bar = hstack([
        list(id_base + 40, "Wavetable · Sampler", Bar::Bottom)
            .p(mode_p)
            .w(Size::U(4.6)),
        spinner(id_base + 50, "Table")
            .p(OSC_TABLE_P[osc])
            .items_per_column(5)
            .show(Show::Item(mode_p, 0)),
        text(id_base + 51, "")
            .font(FontSize::Pt10)
            .align(Align2::LEFT_CENTER)
            .ink(Ink::Channel)
            .show(Show::Item(mode_p, 0)),
        text(id_base + 53, "")
            .font(FontSize::Pt10)
            .align(Align2::LEFT_CENTER)
            .ink(Ink::Channel)
            .show(Show::Item(mode_p, 1)),
    ])
    .h(Size::U(1.4));

    // WAVETABLE MODE
    let wt_mid = hstack([
        display(id_base + 100)
            .margins(0.15, 0.15, 0.15, 0.15)
            .w(Size::Flex(1.6))
            .draw(draw_fn),
        knob(id_base + 200, "WT Pos").p(base + param::WT_POS),
        knob(id_base + 300, "Level").p(base + param::LEVEL),
    ])
    .h(Size::U(4.3))
    .show(Show::Item(mode_p, 0));

    let wt_row1 = hstack([
        knob(id_base + 400, "Pitch").p(base + param::PITCH),
        knob(id_base + 500, "Fine").p(base + param::FINE),
        spinner(id_base + 600, "Unison").p(base + param::UNISON),
        knob(id_base + 610, "Phase").p(OSC_PHASE_P[osc]),
        knob(id_base + 620, "Ph Rand").p(OSC_PHASE_RAND_P[osc]),
        knob(id_base + 630, "Uni Ph").p(OSC_UNI_PHASE_P[osc]),
    ])
    .h(Size::U(4.2))
    .show(Show::Item(mode_p, 0));

    let warp1_draw: Draw = match osc {
        0 => draw_warp1_a,
        1 => draw_warp1_b,
        _ => draw_warp1_c,
    };
    let warp2_draw: Draw = match osc {
        0 => draw_warp2_a,
        1 => draw_warp2_b,
        _ => draw_warp2_c,
    };

    let wt_row2 = hstack([
        knob(id_base + 650, "Sync").p(OSC_SYNC_P[osc]),
        vstack([
            display(id_base + 660).h(Size::U(1.25)).draw(warp1_draw),
            knob(id_base + 670, "Warp 1").p(OSC_WARP_P[osc]),
        ])
        .w(Size::U(2.6)),
        vstack([
            display(id_base + 665).h(Size::U(1.25)).draw(warp2_draw),
            knob(id_base + 675, "Warp 2").p(OSC_WARP2_P[osc]),
        ])
        .w(Size::U(2.6)),
        v_slider(id_base + 700, "Detune").p(base + param::DETUNE),
        v_slider(id_base + 800, "Blend").p(base + param::BLEND),
        v_slider(id_base + 900, "Width").p(base + param::WIDTH),
    ])
    .h(Size::U(4.7))
    .show(Show::Item(mode_p, 0));

    // SAMPLER + DEWWARP MODE (no unison, no phase, no wt buttons)
    let smp_mid = hstack([
        display(id_base + 101)
            .margins(0.15, 0.15, 0.15, 0.15)
            .w(Size::Flex(1.6))
            .draw(draw_fn),
        knob(id_base + 201, "Start").p(OSC_SMP_START_P[osc]),
        knob(id_base + 301, "Level").p(base + param::LEVEL),
    ])
    .h(Size::U(4.5))
    .show(Show::Item(mode_p, 1));

    let smp_row1 = hstack([
        knob(id_base + 401, "Pitch").p(base + param::PITCH),
        knob(id_base + 501, "Fine").p(base + param::FINE),
        knob(id_base + 551, "Pan").p(OSC_PAN_P[osc]),
        spinner(id_base + 681, "Warp Mode").p(OSC_TIME_WARP_P[osc]),
        knob(id_base + 682, "Stretch").p(OSC_STRETCH_P[osc]),
        knob(id_base + 683, "X-Fade").p(OSC_XFADE_P[osc]),
    ])
    .h(Size::U(4.5))
    .show(Show::Item(mode_p, 1));

    let smp_row2 = hstack([
        toggle(id_base + 690, "Loop").p(OSC_SMP_LOOP_P[osc]),
        toggle(id_base + 691, "Reverse").p(OSC_SMP_REV_P[osc]),
        toggle(id_base + 692, "Pitch Track").p(OSC_SMP_TRACK_P[osc]),
    ])
    .h(Size::U(2.6))
    .show(Show::Item(mode_p, 1));

    vstack([top_bar, wt_mid, wt_row1, wt_row2, smp_mid, smp_row1, smp_row2])
}

fn sub_noise_page() -> Part {
    vstack([
        hstack([
            spinner(25100, "Sub Shape").p(param::SUB_SHAPE),
            spinner(25200, "Sub Oct").p(param::SUB_OCTAVE),
            toggle(25300, "Direct Out").p(param::SUB_DIRECT),
            knob(25400, "Sub Level").p(param::SUB_LEVEL),
        ])
        .h(Size::U(5.0)),
        hstack([
            spinner(26100, "Noise Type").p(param::NOISE_KIND),
            knob(26200, "Color").p(param::NOISE_COLOR),
            knob(26300, "Noise Level").p(param::NOISE_LEVEL),
        ])
        .h(Size::U(5.0)),
    ])
}

fn filter_page() -> Part {
    let f1 = vstack([
        hstack([
            display(35100).w(Size::U(4.6)).draw(draw_filter1_selector),
            spacer(35105),
        ])
        .h(Size::U(1.4)),
        display(35200)
            .margins(0.15, 0.15, 0.15, 0.15)
            .h(Size::U(6.2))
            .draw(draw_filter1_curve),
        hstack([
            knob(35300, "Cutoff").p(param::CUTOFF),
            knob(35400, "Resonance").p(param::RESONANCE),
            knob(35500, "Drive").p(param::FILTER_DRIVE),
            knob(35600, "Key Track").p(param::KEY_TRACK),
            knob(35700, "Fc2 / Vowel").p(param::FILTER1_MORPH),
        ])
        .h(Size::U(4.8)),
    ])
    .show(Show::Setting(35050, 0));

    let f2 = vstack([
        hstack([
            toggle(36050, "Enable").p(param::FILTER2_ENABLE).w(Size::U(2.6)),
            display(36100).w(Size::U(4.6)).draw(draw_filter2_selector),
            spacer(36105),
        ])
        .h(Size::U(1.4)),
        display(36200)
            .margins(0.15, 0.15, 0.15, 0.15)
            .h(Size::U(6.2))
            .draw(draw_filter2_curve),
        hstack([
            knob(36300, "Cutoff").p(param::FILTER2_CUTOFF),
            knob(36400, "Resonance").p(param::FILTER2_RESONANCE),
            knob(36500, "Drive").p(param::FILTER2_DRIVE),
            knob(36600, "Key Track").p(param::FILTER2_KEY_TRACK),
            knob(36700, "Fc2 / Vowel").p(param::FILTER2_MORPH),
        ])
        .h(Size::U(4.8)),
    ])
    .show(Show::Setting(35050, 1));

    vstack([
        hstack([
            list(35050, FILTER_SUB_TABS, Bar::Bottom).w(Size::Flex(1.4)),
            list(35060, "Serial · Parallel", Bar::Bottom)
                .p(param::FILTER_ROUTING)
                .w(Size::Flex(1.0)),
        ])
        .h(Size::U(1.15)),
        f1,
        f2,
    ])
}

fn env_page() -> Part {
    let sub_pages: Vec<Part> = (0..ENV_COUNT)
        .map(|e| {
            let at = param::env_at(e);
            let b = 41000 + (e as u32) * 100;
            vstack([
                display(b + 50)
                    .margins(0.2, 0.2, 0.2, 0.2)
                    .h(Size::U(6.2))
                    .draw(match e {
                        0 => draw_env_0,
                        1 => draw_env_1,
                        2 => draw_env_2,
                        _ => draw_env_3,
                    }),
                hstack([
                    knob(b + 1, "Attack").p(at),
                    knob(b + 2, "Decay").p(at + 1),
                    knob(b + 3, "Sustain").p(at + 2),
                    knob(b + 4, "Release").p(at + 3),
                ])
                .h(Size::U(4.8)),
            ])
            .show(Show::Setting(40100, e))
        })
        .collect();

    let mut children = vec![list(40100, ENV_TABS, Bar::Bottom).h(Size::U(1.15))];
    children.extend(sub_pages);
    vstack(children)
}

fn lfo_page() -> Part {
    let make_group = |group_idx: usize, start_lfo: usize, list_id: u32, tabs_str: &'static str| {
        let sub_pages: Vec<Part> = (0..4)
            .map(|offset| {
                let l = start_lfo + offset;
                let at = param::lfo_at(l);
                let b = 51000 + (l as u32) * 100;
                let draw_fn: Draw = match l {
                    0 => draw_lfo_0,
                    1 => draw_lfo_1,
                    2 => draw_lfo_2,
                    3 => draw_lfo_3,
                    4 => draw_lfo_4,
                    5 => draw_lfo_5,
                    6 => draw_lfo_6,
                    _ => draw_lfo_7,
                };
                vstack([
                    display(b + 50)
                        .margins(0.2, 0.2, 0.2, 0.2)
                        .h(Size::U(5.6))
                        .draw(draw_fn),
                    hstack([
                        knob(b + 1, "Rate").p(at + param::LFO_RATE),
                        spinner(b + 2, "Mode").p(at + param::LFO_MODE),
                        spinner(b + 3, "Beat").p(at + param::LFO_BEAT),
                        spinner(b + 4, "Trig").p(at + param::LFO_TRIG),
                    ])
                    .h(Size::U(4.6)),
                ])
                .show(Show::Setting(list_id, offset))
            })
            .collect();

        let mut children = vec![list(list_id, tabs_str, Bar::Bottom).h(Size::U(1.05))];
        children.extend(sub_pages);
        vstack(children).show(Show::Setting(50050, group_idx))
    };

    vstack([
        list(50050, LFO_PAGE_TABS, Bar::Bottom).h(Size::U(1.05)),
        make_group(0, 0, 50100, LFO_TABS_A),
        make_group(1, 4, 50200, LFO_TABS_B),
    ])
}

const MATRIX_DEST_DRAW: [Draw; 16] = [
    draw_dest_0, draw_dest_1, draw_dest_2, draw_dest_3,
    draw_dest_4, draw_dest_5, draw_dest_6, draw_dest_7,
    draw_dest_8, draw_dest_9, draw_dest_10, draw_dest_11,
    draw_dest_12, draw_dest_13, draw_dest_14, draw_dest_15,
];

fn matrix_page() -> Part {
    let slot_row = |slot: usize| {
        let at = param::slot_at(slot);
        let b = 61000 + (slot as u32) * 10;
        hstack([
            spinner(b + 1, "Source").p(at),
            display(b + 2).w(Size::Flex(1.3)).draw(MATRIX_DEST_DRAW[slot]),
            h_slider(b + 3, "Depth").p(at + 2),
        ])
        .h(Size::U(2.8))
    };

    vstack([
        list(60100, MATRIX_TABS, Bar::Bottom).h(Size::U(1.15)),
        vstack([slot_row(0), slot_row(1), slot_row(2), slot_row(3)])
            .show(Show::Setting(60100, 0)),
        vstack([slot_row(4), slot_row(5), slot_row(6), slot_row(7)])
            .show(Show::Setting(60100, 1)),
        vstack([slot_row(8), slot_row(9), slot_row(10), slot_row(11)])
            .show(Show::Setting(60100, 2)),
        vstack([slot_row(12), slot_row(13), slot_row(14), slot_row(15)])
            .show(Show::Setting(60100, 3)),
    ])
}

fn fx_knob_label(params: &[f32], slot: usize, knob: usize) -> String {
    let at = param::fx_at(slot);
    let kind = FxKind::from_param(params.get(at + FX_KIND).copied().unwrap_or(0.0));
    let sub = params.get(at + FX_SUB).copied().unwrap_or(0.0);
    let name = match (kind, knob) {
        (FxKind::Empty, _) => "—",
        (_, 7) => "Mix",
        (FxKind::HyperDim, 0) => "Rate",
        (FxKind::HyperDim, 1) => "Detune",
        (FxKind::HyperDim, 2) => "Size",
        (FxKind::Distortion, 0) => "Drive",
        (FxKind::Distortion, 1) => "Tone",
        (FxKind::Distortion, 2) => "Post",
        (FxKind::Filter, 0) => "Cutoff",
        (FxKind::Filter, 1) => "Res",
        (FxKind::Filter, 2) => "Drive",
        (FxKind::ChorusFlanger, 0) => "Rate",
        (FxKind::ChorusFlanger, 1) => "Depth",
        (FxKind::ChorusFlanger, 2) => "Fdbk",
        (FxKind::Delay, 0) => "Time",
        (FxKind::Delay, 1) => "Fdbk",
        (FxKind::Delay, 2) => "Tone",
        (FxKind::Reverb, 0) => "Size",
        (FxKind::Reverb, 1) => "Decay",
        (FxKind::Reverb, 2) => "Damp",
        (FxKind::Eq3, 0) => "Freq 1",
        (FxKind::Eq3, 1) => "Freq 2",
        (FxKind::Eq3, 2) => "Freq 3",
        (FxKind::Eq3, 3) => "Gain 1",
        (FxKind::Eq3, 4) => "Gain 2",
        (FxKind::Eq3, 5) => "Gain 3",
        (FxKind::Eq3, 6) => "Res",
        (FxKind::CompOtt, 0) => if choice(sub, 2) == 1 { "Depth" } else { "Thresh" },
        (FxKind::CompOtt, 1) => if choice(sub, 2) == 1 { "Time" } else { "Ratio" },
        (FxKind::CompOtt, 2) => "Gain",
        (FxKind::CompOtt, 3) => "Low",
        (FxKind::CompOtt, 4) => "Mid",
        (FxKind::CompOtt, 5) => "High",
        (FxKind::Convolver, 0) => "Size",
        (FxKind::Convolver, 1) => "Tone",
        (FxKind::Convolver, 2) => "Damp",
        _ => "—",
    };
    name.to_owned()
}

macro_rules! fx_label_fns {
    ($slot:expr, $f0:ident, $f1:ident, $f2:ident, $f3:ident, $f4:ident, $f5:ident, $f6:ident, $f7:ident) => {
        fn $f0(p: &[f32]) -> String { fx_knob_label(p, $slot, 0) }
        fn $f1(p: &[f32]) -> String { fx_knob_label(p, $slot, 1) }
        fn $f2(p: &[f32]) -> String { fx_knob_label(p, $slot, 2) }
        fn $f3(p: &[f32]) -> String { fx_knob_label(p, $slot, 3) }
        fn $f4(p: &[f32]) -> String { fx_knob_label(p, $slot, 4) }
        fn $f5(p: &[f32]) -> String { fx_knob_label(p, $slot, 5) }
        fn $f6(p: &[f32]) -> String { fx_knob_label(p, $slot, 6) }
        fn $f7(p: &[f32]) -> String { fx_knob_label(p, $slot, 7) }
    };
}

fx_label_fns!(0, fx0_l0, fx0_l1, fx0_l2, fx0_l3, fx0_l4, fx0_l5, fx0_l6, fx0_l7);
fx_label_fns!(1, fx1_l0, fx1_l1, fx1_l2, fx1_l3, fx1_l4, fx1_l5, fx1_l6, fx1_l7);
fx_label_fns!(2, fx2_l0, fx2_l1, fx2_l2, fx2_l3, fx2_l4, fx2_l5, fx2_l6, fx2_l7);
fx_label_fns!(3, fx3_l0, fx3_l1, fx3_l2, fx3_l3, fx3_l4, fx3_l5, fx3_l6, fx3_l7);
fx_label_fns!(4, fx4_l0, fx4_l1, fx4_l2, fx4_l3, fx4_l4, fx4_l5, fx4_l6, fx4_l7);
fx_label_fns!(5, fx5_l0, fx5_l1, fx5_l2, fx5_l3, fx5_l4, fx5_l5, fx5_l6, fx5_l7);
fx_label_fns!(6, fx6_l0, fx6_l1, fx6_l2, fx6_l3, fx6_l4, fx6_l5, fx6_l6, fx6_l7);
fx_label_fns!(7, fx7_l0, fx7_l1, fx7_l2, fx7_l3, fx7_l4, fx7_l5, fx7_l6, fx7_l7);
fx_label_fns!(8, fx8_l0, fx8_l1, fx8_l2, fx8_l3, fx8_l4, fx8_l5, fx8_l6, fx8_l7);
fx_label_fns!(9, fx9_l0, fx9_l1, fx9_l2, fx9_l3, fx9_l4, fx9_l5, fx9_l6, fx9_l7);
fx_label_fns!(10, fx10_l0, fx10_l1, fx10_l2, fx10_l3, fx10_l4, fx10_l5, fx10_l6, fx10_l7);
fx_label_fns!(11, fx11_l0, fx11_l1, fx11_l2, fx11_l3, fx11_l4, fx11_l5, fx11_l6, fx11_l7);

const FX_LABEL_FNS: [[fn(&[f32]) -> String; 8]; 12] = [
    [fx0_l0, fx0_l1, fx0_l2, fx0_l3, fx0_l4, fx0_l5, fx0_l6, fx0_l7],
    [fx1_l0, fx1_l1, fx1_l2, fx1_l3, fx1_l4, fx1_l5, fx1_l6, fx1_l7],
    [fx2_l0, fx2_l1, fx2_l2, fx2_l3, fx2_l4, fx2_l5, fx2_l6, fx2_l7],
    [fx3_l0, fx3_l1, fx3_l2, fx3_l3, fx3_l4, fx3_l5, fx3_l6, fx3_l7],
    [fx4_l0, fx4_l1, fx4_l2, fx4_l3, fx4_l4, fx4_l5, fx4_l6, fx4_l7],
    [fx5_l0, fx5_l1, fx5_l2, fx5_l3, fx5_l4, fx5_l5, fx5_l6, fx5_l7],
    [fx6_l0, fx6_l1, fx6_l2, fx6_l3, fx6_l4, fx6_l5, fx6_l6, fx6_l7],
    [fx7_l0, fx7_l1, fx7_l2, fx7_l3, fx7_l4, fx7_l5, fx7_l6, fx7_l7],
    [fx8_l0, fx8_l1, fx8_l2, fx8_l3, fx8_l4, fx8_l5, fx8_l6, fx8_l7],
    [fx9_l0, fx9_l1, fx9_l2, fx9_l3, fx9_l4, fx9_l5, fx9_l6, fx9_l7],
    [fx10_l0, fx10_l1, fx10_l2, fx10_l3, fx10_l4, fx10_l5, fx10_l6, fx10_l7],
    [fx11_l0, fx11_l1, fx11_l2, fx11_l3, fx11_l4, fx11_l5, fx11_l6, fx11_l7],
];

fn fx_mode_text(params: &[f32], slot: usize) -> String {
    let at = param::fx_at(slot);
    let kind = FxKind::from_param(params.get(at + FX_KIND).copied().unwrap_or(0.0));
    let sub = params.get(at + FX_SUB).copied().unwrap_or(0.0);
    let list: &[&str] = match kind {
        FxKind::Distortion => &["Tube", "Hard", "Fold", "Crush"],
        FxKind::Filter => &["LP 12", "LP 24", "HP 12", "HP 24", "BP 12", "BP 24", "Notch", "Comb", "Formant", "Allpass", "Phaser"],
        FxKind::ChorusFlanger => &["Chorus", "Flanger"],
        FxKind::Delay => &["Stereo", "Ping-Pong"],
        FxKind::Eq3 => &[
            "LowSh+Pk+HiSh", "HP+Pk+LP", "HP+Pk+HiSh", "LowSh+Pk+LP", "3x Peak",
            "LowSh+2xPk", "2xPk+LP", "2xPk+HiSh", "HP+2xPk",
        ],
        FxKind::CompOtt => &["Comp", "OTT"],
        FxKind::Convolver => &["Room", "Hall", "Metal", "Cab", "Spring"],
        _ => &["—"],
    };
    list[choice(sub, list.len())].to_owned()
}

macro_rules! fx_mode_fns {
    ($($slot:expr => $fn_name:ident),* $(,)?) => {
        $(fn $fn_name(p: &[f32]) -> String { fx_mode_text(p, $slot) })*
    };
}

fx_mode_fns!(
    0 => fx0_mode, 1 => fx1_mode, 2 => fx2_mode, 3 => fx3_mode,
    4 => fx4_mode, 5 => fx5_mode, 6 => fx6_mode, 7 => fx7_mode,
    8 => fx8_mode, 9 => fx9_mode, 10 => fx10_mode, 11 => fx11_mode,
);

const FX_MODE_FNS: [fn(&[f32]) -> String; 12] = [
    fx0_mode, fx1_mode, fx2_mode, fx3_mode, fx4_mode, fx5_mode,
    fx6_mode, fx7_mode, fx8_mode, fx9_mode, fx10_mode, fx11_mode,
];

fn fx_page() -> Part {
    let slot_box = |slot: usize| {
        let at = param::fx_at(slot);
        let b = 65000 + (slot as u32) * 30;
        let label = match slot {
            0 => "FX 1", 1 => "FX 2", 2 => "FX 3", 3 => "FX 4",
            4 => "FX 5", 5 => "FX 6", 6 => "FX 7", 7 => "FX 8",
            8 => "FX 9", 9 => "FX 10", 10 => "FX 11", _ => "FX 12",
        };
        let fns = FX_LABEL_FNS[slot];
        let swap_fn: Draw = match slot {
            0 => draw_fx_swap_0, 1 => draw_fx_swap_1, 2 => draw_fx_swap_2, 3 => draw_fx_swap_3,
            4 => draw_fx_swap_4, 5 => draw_fx_swap_5, 6 => draw_fx_swap_6, 7 => draw_fx_swap_7,
            8 => draw_fx_swap_8, 9 => draw_fx_swap_9, 10 => draw_fx_swap_10, _ => draw_fx_swap_11,
        };
        let frame_fn: Draw = match slot {
            0 => draw_fx_frame_0, 1 => draw_fx_frame_1, 2 => draw_fx_frame_2, 3 => draw_fx_frame_3,
            4 => draw_fx_frame_4, 5 => draw_fx_frame_5, 6 => draw_fx_frame_6, 7 => draw_fx_frame_7,
            8 => draw_fx_frame_8, 9 => draw_fx_frame_9, 10 => draw_fx_frame_10, _ => draw_fx_frame_11,
        };

        let top_row = hstack([
            display(b + 15).w(Size::U(1.1)).draw(swap_fn),
            toggle(b + 1, "On").p(at + FX_ON).w(Size::U(1.15)),
            spinner(b + 2, label).p(at + FX_KIND).items_per_column(5).w(Size::U(2.8)),
            spinner(b + 20, "—").p(at + FX_SUB).label_fn(FX_MODE_FNS[slot]).w(Size::U(2.9)),
            knob(b + 4, "—").p(at + FX_P1).label_fn(fns[0usize]),
            knob(b + 5, "—").p(at + FX_P2).label_fn(fns[1usize]),
            knob(b + 6, "—").p(at + FX_P3).label_fn(fns[2usize]),
            knob(b + 7, "—").p(at + FX_MIX).label_fn(fns[7usize]),
        ])
        .h(Size::U(1.75));

        let eq_bottom = hstack([
            spacer(b + 16).w(Size::U(7.95)),
            knob(b + 8, "Gain 1").p(at + FX_P4).label_fn(fns[3usize]),
            knob(b + 9, "Gain 2").p(at + FX_P5).label_fn(fns[4usize]),
            knob(b + 10, "Gain 3").p(at + FX_P6).label_fn(fns[5usize]),
            knob(b + 11, "Res").p(at + FX_P7).label_fn(fns[6usize]),
        ])
        .h(Size::U(1.75))
        .show(Show::Item(at + FX_KIND, 7));

        let ott_bottom = hstack([
            spacer(b + 17).w(Size::U(7.95)),
            knob(b + 12, "Low").p(at + FX_P4).label_fn(fns[3usize]),
            knob(b + 13, "Mid").p(at + FX_P5).label_fn(fns[4usize]),
            knob(b + 14, "High").p(at + FX_P6).label_fn(fns[5usize]),
            spacer(b + 19),
        ])
        .h(Size::U(1.75))
        .show(Show::Item(at + FX_KIND, 8));

        layer([
            display(b + 18).draw(frame_fn),
            vstack([top_row, eq_bottom, ott_bottom]).margins(0.12, 0.16, 0.12, 0.16),
        ])
        .margins(0.08, 0.12, 0.08, 0.12)
    };

    vstack([
        list(64100, FX_TABS, Bar::Bottom).h(Size::U(1.1)),
        display(64200)
            .margins(0.14, 0.2, 0.14, 0.2)
            .h(Size::U(2.4))
            .draw(draw_fx_graph),
        vstack([slot_box(0), slot_box(1)]).show(Show::Setting(64100, 0)),
        vstack([slot_box(2), slot_box(3)]).show(Show::Setting(64100, 1)),
        vstack([slot_box(4), slot_box(5)]).show(Show::Setting(64100, 2)),
        vstack([slot_box(6), slot_box(7)]).show(Show::Setting(64100, 3)),
        vstack([slot_box(8), slot_box(9)]).show(Show::Setting(64100, 4)),
        vstack([slot_box(10), slot_box(11)]).show(Show::Setting(64100, 5)),
    ])
}

fn master_page() -> Part {
    let macro_knobs: Vec<Part> = (0..MACRO_COUNT)
        .map(|m| {
            let label = match m {
                0 => "Macro 1",
                1 => "Macro 2",
                2 => "Macro 3",
                _ => "Macro 4",
            };
            knob(70500 + m as u32, label).p(param::macro_at(m))
        })
        .collect();

    vstack([
        hstack([
            spinner(70100, "Mode").p(param::VOICE_MODE),
            knob(70150, "Glide").p(param::GLIDE_TIME),
            spinner(70200, "Voices").p(param::VOICES),
            knob(70300, "Master").p(param::MASTER),
        ])
        .h(Size::U(5.0)),
        hstack(macro_knobs).h(Size::U(5.0)),
    ])
}

fn norm_for_index(idx: usize, count: usize) -> f32 {
    if count <= 1 {
        0.0
    } else {
        (idx as f32 + 0.5) / count as f32
    }
}

fn cascading_selector(
    ui: &mut Ui,
    cx: &UiCtx,
    id: Id,
    r: Rect,
    current_label: &str,
    categories: &[(&'static str, Vec<(&'static str, usize)>)],
    current_idx: usize,
    total_count: usize,
    ink: Color32,
) -> Option<(usize, f32)> {
    let colors = &cx.theme.colors;
    let px = 1.0 / cx.m.ppp();
    let inner = r.shrink(2.0 * px);
    let painter = ui.painter();
    painter.rect_filled(inner, 3.0 * px, colors.control_fill.to_color32());
    let font = cx.m.font_id(FontSize::Pt8);
    painter.text(
        inner.center(),
        Align2::CENTER_CENTER,
        format!("{current_label} ▾"),
        font,
        ink,
    );

    let open_key = id.with("casc_open");
    let cat_key = id.with("casc_cat");
    let mut is_open: bool = ui.data(|d| d.get_temp(open_key)).unwrap_or(false);
    let resp = ui.interact(inner, id, Sense::click());
    if resp.clicked() {
        is_open = !is_open;
        ui.data_mut(|d| {
            d.insert_temp(open_key, is_open);
            d.remove::<usize>(cat_key);
        });
    }

    if !is_open {
        return None;
    }

    let bounds = ui.ctx().content_rect();
    let active_cat: Option<usize> = ui.data(|d| d.get_temp(cat_key));
    let mut picked: Option<(usize, f32)> = None;

    if let Some(cat_idx) = active_cat
        && let Some((cat_name, items_list)) = categories.get(cat_idx)
    {
        let mut sub_items = Vec::with_capacity(items_list.len() + 1);
        sub_items.push(PopupItem::header(0, 0, *cat_name));
        for (row, &(lbl, val_idx)) in items_list.iter().enumerate() {
            sub_items.push(PopupItem {
                current: val_idx == current_idx,
                ..PopupItem::new(val_idx, 0, row + 1, lbl)
            });
        }
        let sub_res = popup::show(
            ui.ctx(),
            id.with(("sub", cat_idx)),
            pos2(inner.center().x + cx.m.u(3.2), inner.center().y),
            bounds,
            &sub_items,
            cx,
        );
        if let Some(chosen_idx) = sub_res.selected {
            picked = Some((chosen_idx, norm_for_index(chosen_idx, total_count)));
            ui.data_mut(|d| {
                d.insert_temp(open_key, false);
                d.remove::<usize>(cat_key);
            });
            return picked;
        }
        if sub_res.close {
            ui.data_mut(|d| d.remove::<usize>(cat_key));
        }
    }

    let mut root_items = Vec::with_capacity(categories.len());
    for (row, (cat_name, items_list)) in categories.iter().enumerate() {
        let has_current = items_list.iter().any(|&(_, idx)| idx == current_idx);
        let label: Cow<'static, str> = if items_list.len() == 1 {
            Cow::Borrowed(items_list.first().unwrap().0)
        } else {
            Cow::Owned(format!("{cat_name}  ▸"))
        };
        root_items.push(PopupItem {
            current: has_current,
            keep_open: items_list.len() > 1,
            ..PopupItem::new(row, 0, row, label)
        });
    }

    let root_res = popup::show(
        ui.ctx(),
        id.with("root"),
        inner.center(),
        bounds,
        &root_items,
        cx,
    );
    if let Some(sel_cat) = root_res.selected {
        if categories[sel_cat].1.len() == 1 {
            let val_idx = categories[sel_cat].1.first().unwrap().1;
            picked = Some((val_idx, norm_for_index(val_idx, total_count)));
            ui.data_mut(|d| {
                d.insert_temp(open_key, false);
                d.remove::<usize>(cat_key);
            });
        } else {
            ui.data_mut(|d| d.insert_temp(cat_key, sel_cat));
        }
    } else if root_res.close {
        ui.data_mut(|d| {
            d.insert_temp(open_key, false);
            d.remove::<usize>(cat_key);
        });
    }

    picked
}

fn draw_warp_sel(ui: &mut Ui, cx: &UiCtx, id: Id, r: Rect, m: &mut ModuleInstance, p_idx: usize, ink: Color32) -> Vec<usize> {
    let cur = WarpMode::from_param(m.params.get(p_idx).copied().unwrap_or(0.0));
    let cats: Vec<(&'static str, Vec<(&'static str, usize)>)> = WARP_CATEGORIES
        .iter()
        .map(|&(cat, modes)| {
            let list = modes.iter().map(|&wm| (WarpMode::NAMES[wm as usize], wm as usize)).collect();
            (cat, list)
        })
        .collect();
    if let Some((_, norm)) = cascading_selector(ui, cx, id, r, WarpMode::NAMES[cur as usize], &cats, cur as usize, WARP_MODE_COUNT, ink) {
        if p_idx < m.params.len() {
            m.params[p_idx] = norm;
            return vec![p_idx];
        }
    }
    Vec::new()
}

fn draw_warp1_a(ui: &mut Ui, cx: &UiCtx, id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_warp_sel(ui, cx, id, r, m, param::OSC_A_WARP_MODE, ink) }
fn draw_warp2_a(ui: &mut Ui, cx: &UiCtx, id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_warp_sel(ui, cx, id, r, m, param::OSC_A_WARP2_MODE, ink) }
fn draw_warp1_b(ui: &mut Ui, cx: &UiCtx, id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_warp_sel(ui, cx, id, r, m, param::OSC_B_WARP_MODE, ink) }
fn draw_warp2_b(ui: &mut Ui, cx: &UiCtx, id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_warp_sel(ui, cx, id, r, m, param::OSC_B_WARP2_MODE, ink) }
fn draw_warp1_c(ui: &mut Ui, cx: &UiCtx, id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_warp_sel(ui, cx, id, r, m, param::OSC_C_WARP_MODE, ink) }
fn draw_warp2_c(ui: &mut Ui, cx: &UiCtx, id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_warp_sel(ui, cx, id, r, m, param::OSC_C_WARP2_MODE, ink) }

fn draw_filter_sel(ui: &mut Ui, cx: &UiCtx, id: Id, r: Rect, m: &mut ModuleInstance, p_idx: usize, ink: Color32) -> Vec<usize> {
    let idx = choice(m.params.get(p_idx).copied().unwrap_or(0.0), FILTER_KIND_COUNT);
    let cur = FilterKind::from_index(idx as u8).unwrap_or(FilterKind::Lp12);
    let cats: Vec<(&'static str, Vec<(&'static str, usize)>)> = FILTER_CATEGORIES
        .iter()
        .map(|&(cat, kinds)| {
            let list = kinds.iter().map(|&fk| (fk.name(), fk.index() as usize)).collect();
            (cat, list)
        })
        .collect();
    if let Some((_, norm)) = cascading_selector(ui, cx, id, r, cur.name(), &cats, idx, FILTER_KIND_COUNT, ink) {
        if p_idx < m.params.len() {
            m.params[p_idx] = norm;
            return vec![p_idx];
        }
    }
    Vec::new()
}

fn draw_filter1_selector(ui: &mut Ui, cx: &UiCtx, id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_filter_sel(ui, cx, id, r, m, param::FILTER_TYPE, ink) }
fn draw_filter2_selector(ui: &mut Ui, cx: &UiCtx, id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_filter_sel(ui, cx, id, r, m, param::FILTER2_TYPE, ink) }

fn dest_categories() -> Vec<(&'static str, Vec<(&'static str, usize)>)> {
    use ModDest::*;
    let map_list = |arr: &[ModDest]| -> Vec<(&'static str, usize)> {
        arr.iter().map(|&d| (ModDest::NAMES[d as usize], d as usize)).collect()
    };
    vec![
        ("None", map_list(&[None])),
        ("OSC A", map_list(&[OscALevel, OscAWtPos, OscAPitch, OscADetune, OscASync, OscAWarp, OscAWarp2, OscAFm, OscAPhase, OscAPan, OscASampleStart, OscAStretch])),
        ("OSC B", map_list(&[OscBLevel, OscBWtPos, OscBPitch, OscBDetune, OscBSync, OscBWarp, OscBWarp2, OscBPhase, OscBPan, OscBSampleStart, OscBStretch])),
        ("OSC C", map_list(&[OscCLevel, OscCWtPos, OscCPitch, OscCDetune, OscCSync, OscCWarp, OscCWarp2, OscCFm, OscCPhase, OscCPan, OscCSampleStart, OscCStretch])),
        ("Sub / Noise", map_list(&[SubLevel, NoiseColor, NoiseLevel])),
        ("Filters", map_list(&[Cutoff, Resonance, Filter1Drive, Filter1Fc2, Filter2Cutoff, Filter2Resonance, Filter2Drive, Filter2Fc2])),
        ("LFO Rates", map_list(&[Lfo1Rate, Lfo2Rate, Lfo3Rate, Lfo4Rate, Lfo5Rate, Lfo6Rate, Lfo7Rate, Lfo8Rate])),
        ("FX 1–4", (0..4).flat_map(|s| (0..8).map(move |k| { let d = ModDest::fx_param(s, k); (ModDest::NAMES[d as usize], d as usize) })).collect()),
        ("FX 5–8", (4..8).flat_map(|s| (0..8).map(move |k| { let d = ModDest::fx_param(s, k); (ModDest::NAMES[d as usize], d as usize) })).collect()),
        ("FX 9–12", (8..12).flat_map(|s| (0..8).map(move |k| { let d = ModDest::fx_param(s, k); (ModDest::NAMES[d as usize], d as usize) })).collect()),
        ("Global", map_list(&[GlideTime])),
    ]
}

fn draw_dest_slot(ui: &mut Ui, cx: &UiCtx, id: Id, r: Rect, m: &mut ModuleInstance, slot: usize, ink: Color32) -> Vec<usize> {
    let p_idx = param::slot_at(slot) + 1;
    let cur_idx = choice(m.params.get(p_idx).copied().unwrap_or(0.0), DEST_COUNT);
    let cats = dest_categories();
    if let Some((_, norm)) = cascading_selector(ui, cx, id, r, ModDest::NAMES[cur_idx], &cats, cur_idx, DEST_COUNT, ink) {
        if p_idx < m.params.len() {
            m.params[p_idx] = norm;
            return vec![p_idx];
        }
    }
    Vec::new()
}

macro_rules! dest_draw_fns {
    ($($slot:expr => $fn_name:ident),* $(,)?) => {
        $(fn $fn_name(ui: &mut Ui, cx: &UiCtx, id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> {
            draw_dest_slot(ui, cx, id, r, m, $slot, ink)
        })*
    };
}

dest_draw_fns!(
    0 => draw_dest_0, 1 => draw_dest_1, 2 => draw_dest_2, 3 => draw_dest_3,
    4 => draw_dest_4, 5 => draw_dest_5, 6 => draw_dest_6, 7 => draw_dest_7,
    8 => draw_dest_8, 9 => draw_dest_9, 10 => draw_dest_10, 11 => draw_dest_11,
    12 => draw_dest_12, 13 => draw_dest_13, 14 => draw_dest_14, 15 => draw_dest_15,
);

fn format_hz(hz: f32) -> String {
    if hz >= 1000.0 {
        format!("{:.1} kHz", hz / 1000.0)
    } else {
        format!("{:.0} Hz", hz)
    }
}

fn draw_wave_a(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_wave_for(ui, cx, r, m, 0, ink); Vec::new() }
fn draw_wave_b(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_wave_for(ui, cx, r, m, 1, ink); Vec::new() }
fn draw_wave_c(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_wave_for(ui, cx, r, m, 2, ink); Vec::new() }

fn draw_wave_for(ui: &mut Ui, cx: &UiCtx, r: Rect, module: &ModuleInstance, osc: usize, ink: Color32) {
    let colors = &cx.theme.colors;
    let px = 1.0 / cx.m.ppp();
    let painter = ui.painter();
    painter.rect_filled(r, 4.0 * px, colors.control_fill.to_color32());
    painter.hline(r.x_range(), r.center().y, Stroke::new(px, colors.background.to_color32()));

    let inner = r.shrink(6.0 * px);
    if inner.width() <= 2.0 || inner.height() <= 2.0 {
        return;
    }

    let is_sampler = module.params.get(OSC_MODE_P[osc]).copied().unwrap_or(0.0) >= 0.5;
    if is_sampler {
        let mut samples = [0.0f32; 160];
        let has_smp = sample_preview(osc, &mut samples);
        let points: Vec<Pos2> = samples
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                let t = i as f32 / (samples.len() - 1) as f32;
                pos2(inner.left() + t * inner.width(), inner.center().y - s.clamp(-1.0, 1.0) * (inner.height() * 0.46))
            })
            .collect();
        painter.add(Shape::line(points, Stroke::new(1.8 * px, ink)));
        let start = module.params.get(OSC_SMP_START_P[osc]).copied().unwrap_or(0.0).clamp(0.0, 1.0);
        let sx = inner.left() + start * inner.width();
        painter.vline(sx, inner.y_range(), Stroke::new(1.5 * px, Color32::WHITE.gamma_multiply(0.85)));
        let font = cx.m.font_id(FontSize::Pt8);
        let lbl = if has_smp {
            format!("DewWarp Sampler · Start {:.0}% (tap to change)", start * 100.0)
        } else {
            "DewWarp Sampler · Tap here to Load Sample".to_owned()
        };
        painter.text(pos2(inner.left() + 2.0 * px, inner.top()), Align2::LEFT_TOP, lbl, font, colors.text.to_color32().gamma_multiply(0.85));
        if ui.interact(r, ui.id().with(("ds_smp_pick", osc)), Sense::click()).clicked() {
            ui.data_mut(|d| d.insert_temp(Id::new(("ds_smp_clicked", module.instance_id)), true));
        }
        return;
    }

    let slab_arc = live_analysis(ui, module.instance_id);
    let slab = slab_arc.as_deref().unwrap_or(&[]);
    let active = slab.len() >= ANALYSIS_LEN && slab[T_ACTIVE] > 0.5;

    let wt = bank();
    let osc_readers = [0usize, 1, 2].map(|idx| {
        let tbl = choice(module.params.get(OSC_TABLE_P[idx]).copied().unwrap_or(0.0), TABLE_MENU_COUNT);
        let base_pos = module.params.get(param::OSC_BASE[idx] + param::WT_POS).copied().unwrap_or(0.0);
        let pos = if active {
            match idx { 0 => slab[T_WT_A], 1 => slab[T_WT_B], _ => slab[T_WT_C] }
        } else {
            base_pos
        };
        wt.reader(tbl, 0, pos)
    });

    let sync_val = if active && osc < 2 {
        slab[if osc == 0 { T_SYNC_A } else { T_SYNC_B }]
    } else {
        module.params.get(OSC_SYNC_P[osc]).copied().unwrap_or(0.0)
    };
    let ratio = 1.0 + 15.0 * sync_val * sync_val;
    let mult = (ratio * 65536.0) as u64;

    let w1_mode = WarpMode::from_param(module.params.get(OSC_WARP_MODE_P[osc]).copied().unwrap_or(0.0));
    let w1_amt = if active {
        match osc { 0 => slab[T_WARP_A], 1 => slab[T_WARP_B], _ => slab[T_WARP_C] }
    } else {
        module.params.get(OSC_WARP_P[osc]).copied().unwrap_or(0.0)
    };
    let w2_mode = WarpMode::from_param(module.params.get(OSC_WARP2_MODE_P[osc]).copied().unwrap_or(0.0));
    let w2_amt = module.params.get(OSC_WARP2_P[osc]).copied().unwrap_or(0.0);
    let ph_off = (module.params.get(OSC_PHASE_P[osc]).copied().unwrap_or(0.0).rem_euclid(1.0) * 4_294_967_296.0) as u32;

    let steps = 160usize;
    let mut points = Vec::with_capacity(steps);
    for i in 0..steps {
        let t = i as f32 / (steps - 1) as f32;
        let base_phase = (t * 4_294_967_296.0) as u32;
        let mod_src = [
            osc_readers[0usize].read(base_phase),
            osc_readers[1usize].read(base_phase),
            osc_readers[2usize].read(base_phase),
            (t * std::f32::consts::TAU).sin(),
            ((i.wrapping_mul(1103515245).wrapping_add(12345) >> 16) & 0x7fff) as f32 / 16384.0 - 1.0,
        ];
        let synced = ((u64::from(base_phase.wrapping_add(ph_off)) * mult) >> 16) as u32;
        let w1 = apply_warp_sources(synced, w1_mode, w1_amt, mod_src);
        let w2 = apply_warp_sources(w1, w2_mode, w2_amt, mod_src);
        let rm = apply_rm_gain(w1_mode, w1_amt, mod_src) * apply_rm_gain(w2_mode, w2_amt, mod_src);
        let s = osc_readers[osc].read(w2) * rm;
        points.push(pos2(inner.left() + t * inner.width(), inner.center().y - s.clamp(-1.0, 1.0) * (inner.height() * 0.46)));
    }

    painter.add(Shape::line(points, Stroke::new(2.0 * px, ink)));
    let wt_pos = module.params.get(param::OSC_BASE[osc] + param::WT_POS).copied().unwrap_or(0.0);
    let hud = format!("WT {:.0}%  Sync {:.2}x", wt_pos * 100.0, ratio);
    let font = cx.m.font_id(FontSize::Pt8);
    painter.text(pos2(inner.left() + 2.0 * px, inner.top()), Align2::LEFT_TOP, hud, font, colors.text.to_color32().gamma_multiply(0.85));
    if active {
        ui.ctx().request_repaint();
    }
}

fn draw_filter1_curve(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_filter_curve_for(ui, cx, r, m, true, ink); Vec::new() }
fn draw_filter2_curve(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_filter_curve_for(ui, cx, r, m, false, ink); Vec::new() }

fn draw_filter_curve_for(ui: &mut Ui, cx: &UiCtx, r: Rect, module: &ModuleInstance, is_f1: bool, ink: Color32) {
    let colors = &cx.theme.colors;
    let px = 1.0 / cx.m.ppp();
    let painter = ui.painter();
    painter.rect_filled(r, 4.0 * px, colors.control_fill.to_color32());

    let inner = r.shrink(6.0 * px);
    if inner.width() <= 4.0 || inner.height() <= 4.0 {
        return;
    }

    let grid = Stroke::new(px, colors.background.to_color32());
    for g in [0.25_f32, 0.5, 0.75] {
        painter.hline(inner.x_range(), inner.top() + g * inner.height(), grid);
        painter.vline(inner.left() + g * inner.width(), inner.y_range(), grid);
    }

    let slab_arc = live_analysis(ui, module.instance_id);
    let slab: &[f32] = slab_arc.as_deref().unwrap_or(&[0.0; 0]);
    let active = slab.len() >= ANALYSIS_LEN && slab[T_ACTIVE] > 0.5;

    let (type_p, cut_p, res_p, drv_p, morph_p, live_c, live_r) = if is_f1 {
        (param::FILTER_TYPE, param::CUTOFF, param::RESONANCE, param::FILTER_DRIVE, param::FILTER1_MORPH, T_F1_CUT, T_F1_RES)
    } else {
        (param::FILTER2_TYPE, param::FILTER2_CUTOFF, param::FILTER2_RESONANCE, param::FILTER2_DRIVE, param::FILTER2_MORPH, T_F2_CUT, T_F2_RES)
    };

    let idx = choice(module.params.get(type_p).copied().unwrap_or(0.0), FILTER_KIND_COUNT);
    let kind = FilterKind::from_index(idx as u8).unwrap_or(FilterKind::Lp12);
    let base_cut = module.params.get(cut_p).copied().unwrap_or(0.85);
    let base_res = module.params.get(res_p).copied().unwrap_or(0.15);
    let cut = if active { slab[live_c] } else { base_cut };
    let res = if active { slab[live_r] } else { base_res };
    let drive = module.params.get(drv_p).copied().unwrap_or(0.0);
    let morph = module.params.get(morph_p).copied().unwrap_or(0.5);

    let fc = 20.0 * 2.0f32.powf(10.0 * cut);
    let mut db_buf = [0.0f32; 96];
    frequency_response(kind, fc, res, drive, morph, 48_000.0, &mut db_buf);

    let points: Vec<Pos2> = db_buf
        .iter()
        .enumerate()
        .map(|(i, &db)| {
            let t = i as f32 / (db_buf.len() - 1) as f32;
            let norm_y = ((db - MIN_DB) / (MAX_DB - MIN_DB)).clamp(0.0, 1.0);
            pos2(inner.left() + t * inner.width(), inner.bottom() - norm_y * inner.height())
        })
        .collect();

    painter.add(Shape::line(points, Stroke::new(2.0 * px, ink)));
    let dot_x = inner.left() + cut.clamp(0.0, 1.0) * inner.width();
    let dot_y = inner.center().y - res * inner.height() * 0.35;
    painter.circle_filled(pos2(dot_x, dot_y), 4.5 * px, ink);

    let label = if kind.has_fc2() {
        format!("{} · {}  Res {:.0}%  Fc2 {:.0}%", kind.name(), format_hz(fc), res * 100.0, morph * 100.0)
    } else if kind.has_vowel() {
        format!("{} · {}  Res {:.0}%  Vowel {:.0}%", kind.name(), format_hz(fc), res * 100.0, morph * 100.0)
    } else {
        format!("{} · {}  Res {:.0}%", kind.name(), format_hz(fc), res * 100.0)
    };
    let font = cx.m.font_id(FontSize::Pt8);
    let (align, text_pos) = if cut > 0.68 {
        (Align2::RIGHT_CENTER, pos2(dot_x - 8.0 * px, dot_y))
    } else {
        (Align2::LEFT_CENTER, pos2(dot_x + 8.0 * px, dot_y))
    };
    painter.text(text_pos, align, label, font, colors.text.to_color32());
    if active {
        ui.ctx().request_repaint();
    }
}
fn draw_env_0(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> {
    draw_env_idx(ui, cx, r, m, 0, ink)
}
fn draw_env_1(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> {
    draw_env_idx(ui, cx, r, m, 1, ink)
}
fn draw_env_2(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> {
    draw_env_idx(ui, cx, r, m, 2, ink)
}
fn draw_env_3(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> {
    draw_env_idx(ui, cx, r, m, 3, ink)
}

fn draw_env_idx(
    ui: &mut Ui,
    cx: &UiCtx,
    r: Rect,
    module: &mut ModuleInstance,
    env_idx: usize,
    ink: Color32,
) -> Vec<usize> {
    let colors = &cx.theme.colors;
    let px = 1.0 / cx.m.ppp();
    let painter = ui.painter();
    painter.rect_filled(r, 4.0 * px, colors.control_fill.to_color32());

    let inner = r.shrink(8.0 * px);
    if inner.width() <= 6.0 || inner.height() <= 6.0 {
        return Vec::new();
    }

    let at = param::env_at(env_idx);
    let mut a = module.params.get(at).copied().unwrap_or(0.2);
    let mut d = module.params.get(at + 1).copied().unwrap_or(0.5);
    let mut s = module.params.get(at + 2).copied().unwrap_or(0.8);
    let mut rel = module.params.get(at + 3).copied().unwrap_or(0.4);

    let seg = inner.width() * 0.28;
    let p0 = pos2(inner.left(), inner.bottom());
    let mut p1 = pos2(p0.x + a * seg, inner.top());
    let mut p2 = pos2(p1.x + d * seg, inner.bottom() - s * inner.height());
    let hold_w = inner.width() * 0.16;
    let p3 = pos2(p2.x + hold_w, p2.y);
    let mut p4 = pos2(p3.x + rel * seg, inner.bottom());

    let mut changed = Vec::new();
    let handle_r = 12.0 * px;

    let r1 = ui.interact(
        Rect::from_center_size(p1, vec2(handle_r * 2.0, handle_r * 2.0)),
        ui.id().with(("ds_env_a", env_idx)),
        Sense::drag(),
    );
    if r1.dragged() {
        a = ((r1.interact_pointer_pos().unwrap_or(p1).x - p0.x) / seg).clamp(0.0, 1.0);
        module.params[at] = a;
        changed.push(at);
        p1.x = p0.x + a * seg;
    }

    let r2 = ui.interact(
        Rect::from_center_size(p2, vec2(handle_r * 2.0, handle_r * 2.0)),
        ui.id().with(("ds_env_ds", env_idx)),
        Sense::drag(),
    );
    if r2.dragged() {
        let pos = r2.interact_pointer_pos().unwrap_or(p2);
        d = ((pos.x - p1.x) / seg).clamp(0.0, 1.0);
        s = ((inner.bottom() - pos.y) / inner.height()).clamp(0.0, 1.0);
        module.params[at + 1] = d;
        module.params[at + 2] = s;
        changed.push(at + 1);
        changed.push(at + 2);
        p2 = pos2(p1.x + d * seg, inner.bottom() - s * inner.height());
    }

    let p3_new = pos2(p2.x + hold_w, p2.y);
    let r4 = ui.interact(
        Rect::from_center_size(p4, vec2(handle_r * 2.0, handle_r * 2.0)),
        ui.id().with(("ds_env_r", env_idx)),
        Sense::drag(),
    );
    if r4.dragged() {
        rel = ((r4.interact_pointer_pos().unwrap_or(p4).x - p3_new.x) / seg).clamp(0.0, 1.0);
        module.params[at + 3] = rel;
        changed.push(at + 3);
        p4.x = p3_new.x + rel * seg;
    }

    painter.add(Shape::line(
        vec![p0, p1, p2, p3_new, p4],
        Stroke::new(2.0 * px, ink),
    ));
    for pt in [p1, p2, p4] {
        painter.circle_filled(pt, 5.0 * px, ink);
        painter.circle_stroke(pt, 5.0 * px, Stroke::new(1.5 * px, colors.text.to_color32()));
    }
    changed
}
fn draw_lfo_0(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_lfo_idx(ui, cx, r, m, 0, ink) }
fn draw_lfo_1(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_lfo_idx(ui, cx, r, m, 1, ink) }
fn draw_lfo_2(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_lfo_idx(ui, cx, r, m, 2, ink) }
fn draw_lfo_3(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_lfo_idx(ui, cx, r, m, 3, ink) }
fn draw_lfo_4(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_lfo_idx(ui, cx, r, m, 4, ink) }
fn draw_lfo_5(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_lfo_idx(ui, cx, r, m, 5, ink) }
fn draw_lfo_6(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_lfo_idx(ui, cx, r, m, 6, ink) }
fn draw_lfo_7(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_lfo_idx(ui, cx, r, m, 7, ink) }

fn draw_lfo_idx(
    ui: &mut Ui,
    cx: &UiCtx,
    r: Rect,
    module: &mut ModuleInstance,
    lfo_idx: usize,
    ink: Color32,
) -> Vec<usize> {
    let colors = &cx.theme.colors;
    let px = 1.0 / cx.m.ppp();
    let painter = ui.painter();
    painter.rect_filled(r, 4.0 * px, colors.control_fill.to_color32());

    let inner = r.shrink(8.0 * px);
    if inner.width() <= 6.0 || inner.height() <= 6.0 {
        return Vec::new();
    }

    let grid = Stroke::new(px, colors.background.to_color32());
    for i in 1..4 {
        let f = i as f32 / 4.0;
        painter.vline(inner.left() + f * inner.width(), inner.y_range(), grid);
        painter.hline(inner.x_range(), inner.top() + f * inner.height(), grid);
    }

    let base = param::curve_at(lfo_idx);
    let end = (base + CURVE_PARAMS).min(module.params.len());
    let mut curve = if end > base {
        LfoCurve::from_params(&module.params[base..end])
    } else {
        CurvePreset::Triangle.curve()
    };

    let mut changed = Vec::new();
    let handle_r = 11.0 * px;
    let mut dragged_any = false;
    let count = curve.len();

    for i in 0..count {
        let (px_norm, py_norm) = curve.point(i);
        let pt_pos = pos2(
            inner.left() + px_norm * inner.width(),
            inner.bottom() - py_norm * inner.height(),
        );
        let resp = ui.interact(
            Rect::from_center_size(pt_pos, vec2(handle_r * 2.0, handle_r * 2.0)),
            ui.id().with(("ds_lfo_pt", lfo_idx, i)),
            Sense::click_and_drag(),
        );
        if resp.double_clicked() && curve.remove(i) {
            dragged_any = true;
            break;
        }
        if resp.dragged() {
            let pos = resp.interact_pointer_pos().unwrap_or(pt_pos);
            let nx = ((pos.x - inner.left()) / inner.width()).clamp(0.0, 1.0);
            let ny = ((inner.bottom() - pos.y) / inner.height()).clamp(0.0, 1.0);
            curve.move_point(i, nx, ny);
            dragged_any = true;
        }
    }

    let bend_r = 9.0 * px;
    for i in 0..curve.len().saturating_sub(1) {
        let (x0, y0) = curve.point(i);
        let (x1, y1) = curve.point(i + 1);
        if (x1 - x0).abs() < 0.02 {
            continue;
        }
        let mid_x = 0.5 * (x0 + x1);
        let mid_y = curve.value(mid_x);
        let mid_pos = pos2(
            inner.left() + mid_x * inner.width(),
            inner.bottom() - mid_y * inner.height(),
        );
        let resp = ui.interact(
            Rect::from_center_size(mid_pos, vec2(bend_r * 2.0, bend_r * 2.0)),
            ui.id().with(("ds_lfo_bend", lfo_idx, i)),
            Sense::click_and_drag(),
        );
        if resp.double_clicked() {
            curve.set_bend(i, 0.0);
            dragged_any = true;
        } else if resp.dragged() {
            let dy = -resp.drag_delta().y / (inner.height() * 0.35);
            let dir = if y1 >= y0 { 1.0 } else { -1.0 };
            curve.set_bend(i, curve.bend(i) + dy * dir);
            dragged_any = true;
        }
    }

    let bg_resp = ui.interact(inner, ui.id().with(("ds_lfo_bg", lfo_idx)), Sense::click());
    if bg_resp.double_clicked()
        && curve.len() < MAX_POINTS
        && let Some(pos) = bg_resp.interact_pointer_pos()
    {
        let nx = ((pos.x - inner.left()) / inner.width()).clamp(0.02, 0.98);
        let ny = ((inner.bottom() - pos.y) / inner.height()).clamp(0.0, 1.0);
        if curve.insert(nx, ny).is_some() {
            dragged_any = true;
        }
    }

    if dragged_any {
        let encoded = curve.to_params();
        for (offset, &val) in encoded.iter().enumerate() {
            let idx = base + offset;
            if idx < module.params.len() {
                module.params[idx] = val;
                changed.push(idx);
            }
        }
    }

    let steps = 96usize;
    let pts: Vec<Pos2> = (0..steps)
        .map(|s| {
            let t = s as f32 / (steps - 1) as f32;
            let y = curve.value(t);
            pos2(inner.left() + t * inner.width(), inner.bottom() - y * inner.height())
        })
        .collect();
    painter.add(Shape::line(pts, Stroke::new(2.0 * px, ink)));

    let ghost_fill = ink.gamma_multiply(0.35);
    let ghost_stroke = Stroke::new(1.2 * px, colors.text.to_color32().gamma_multiply(0.55));
    for i in 0..curve.len().saturating_sub(1) {
        let (x0, _) = curve.point(i);
        let (x1, _) = curve.point(i + 1);
        if (x1 - x0).abs() < 0.02 {
            continue;
        }
        let mid_x = 0.5 * (x0 + x1);
        let mid_y = curve.value(mid_x);
        let mid_pos = pos2(
            inner.left() + mid_x * inner.width(),
            inner.bottom() - mid_y * inner.height(),
        );
        painter.circle_filled(mid_pos, 3.8 * px, ghost_fill);
        painter.circle_stroke(mid_pos, 3.8 * px, ghost_stroke);
    }

    for i in 0..curve.len() {
        let (px_norm, py_norm) = curve.point(i);
        let pt = pos2(
            inner.left() + px_norm * inner.width(),
            inner.bottom() - py_norm * inner.height(),
        );
        painter.circle_filled(pt, 4.5 * px, ink);
        painter.circle_stroke(pt, 4.5 * px, Stroke::new(1.5 * px, colors.text.to_color32()));
    }

    changed
}
fn draw_fx_frame_0(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_fx_frame(ui, cx, r, m, 0, ink) }
fn draw_fx_frame_1(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_fx_frame(ui, cx, r, m, 1, ink) }
fn draw_fx_frame_2(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_fx_frame(ui, cx, r, m, 2, ink) }
fn draw_fx_frame_3(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_fx_frame(ui, cx, r, m, 3, ink) }
fn draw_fx_frame_4(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_fx_frame(ui, cx, r, m, 4, ink) }
fn draw_fx_frame_5(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_fx_frame(ui, cx, r, m, 5, ink) }
fn draw_fx_frame_6(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_fx_frame(ui, cx, r, m, 6, ink) }
fn draw_fx_frame_7(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_fx_frame(ui, cx, r, m, 7, ink) }
fn draw_fx_frame_8(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_fx_frame(ui, cx, r, m, 8, ink) }
fn draw_fx_frame_9(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_fx_frame(ui, cx, r, m, 9, ink) }
fn draw_fx_frame_10(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_fx_frame(ui, cx, r, m, 10, ink) }
fn draw_fx_frame_11(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_fx_frame(ui, cx, r, m, 11, ink) }

fn draw_fx_frame(ui: &mut Ui, cx: &UiCtx, r: Rect, module: &ModuleInstance, slot: usize, ink: Color32) -> Vec<usize> {
    let colors = &cx.theme.colors;
    let px = 1.0 / cx.m.ppp();
    let painter = ui.painter();
    let at = param::fx_at(slot);
    let on = module.params.get(at + FX_ON).copied().unwrap_or(1.0) >= 0.5;
    let kind = FxKind::from_param(module.params.get(at + FX_KIND).copied().unwrap_or(0.0));
    let lit = on && !matches!(kind, FxKind::Empty);
    let bg = if lit { colors.control_fill.to_color32() } else { colors.control_fill.to_color32().gamma_multiply(0.55) };
    let border = if lit { Stroke::new(1.5 * px, ink) } else { Stroke::new(px, colors.text.to_color32().gamma_multiply(0.22)) };
    painter.rect(r, 5.0 * px, bg, border, eframe::egui::StrokeKind::Inside);
    Vec::new()
}

fn draw_fx_swap_0(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_fx_swap(ui, cx, r, m, 0, ink) }
fn draw_fx_swap_1(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_fx_swap(ui, cx, r, m, 1, ink) }
fn draw_fx_swap_2(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_fx_swap(ui, cx, r, m, 2, ink) }
fn draw_fx_swap_3(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_fx_swap(ui, cx, r, m, 3, ink) }
fn draw_fx_swap_4(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_fx_swap(ui, cx, r, m, 4, ink) }
fn draw_fx_swap_5(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_fx_swap(ui, cx, r, m, 5, ink) }
fn draw_fx_swap_6(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_fx_swap(ui, cx, r, m, 6, ink) }
fn draw_fx_swap_7(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_fx_swap(ui, cx, r, m, 7, ink) }
fn draw_fx_swap_8(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_fx_swap(ui, cx, r, m, 8, ink) }
fn draw_fx_swap_9(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_fx_swap(ui, cx, r, m, 9, ink) }
fn draw_fx_swap_10(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_fx_swap(ui, cx, r, m, 10, ink) }
fn draw_fx_swap_11(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, m: &mut ModuleInstance, _s: &mut PanelState, ink: Color32) -> Vec<usize> { draw_fx_swap(ui, cx, r, m, 11, ink) }

fn draw_fx_swap(ui: &mut Ui, cx: &UiCtx, r: Rect, module: &mut ModuleInstance, slot: usize, ink: Color32) -> Vec<usize> {
    let colors = &cx.theme.colors;
    let px = 1.0 / cx.m.ppp();
    let painter = ui.painter();
    let half_h = r.height() * 0.5;
    let up_r = Rect::from_min_max(r.min, pos2(r.max.x, r.min.y + half_h)).shrink(1.5 * px);
    let dn_r = Rect::from_min_max(pos2(r.min.x, r.min.y + half_h), r.max).shrink(1.5 * px);
    let fill = colors.background.to_color32().gamma_multiply(0.65);
    let tri = 4.0 * px;
    let mut changed = Vec::new();
    if slot > 0 {
        painter.rect_filled(up_r, 3.0 * px, fill);
        let c = up_r.center();
        painter.add(Shape::convex_polygon(vec![pos2(c.x, c.y - tri), pos2(c.x - tri, c.y + tri * 0.7), pos2(c.x + tri, c.y + tri * 0.7)], ink, Stroke::NONE));
        if ui.interact(up_r, ui.id().with(("ds_fx_up", slot)), Sense::click()).clicked() {
            let (a, b) = (param::fx_at(slot), param::fx_at(slot - 1));
            for k in 0..11 { module.params.swap(a + k, b + k); changed.push(a + k); changed.push(b + k); }
        }
    }
    if slot < 11 {
        painter.rect_filled(dn_r, 3.0 * px, fill);
        let c = dn_r.center();
        painter.add(Shape::convex_polygon(vec![pos2(c.x, c.y + tri), pos2(c.x - tri, c.y - tri * 0.7), pos2(c.x + tri, c.y - tri * 0.7)], ink, Stroke::NONE));
        if ui.interact(dn_r, ui.id().with(("ds_fx_dn", slot)), Sense::click()).clicked() {
            let (a, b) = (param::fx_at(slot), param::fx_at(slot + 1));
            for k in 0..11 { module.params.swap(a + k, b + k); changed.push(a + k); changed.push(b + k); }
        }
    }
    changed
}
fn draw_fx_graph(ui: &mut Ui, cx: &UiCtx, _id: Id, r: Rect, module: &mut ModuleInstance, state: &mut PanelState, ink: Color32) -> Vec<usize> {
    let colors = &cx.theme.colors;
    let px = 1.0 / cx.m.ppp();
    let painter = ui.painter();
    painter.rect_filled(r, 4.0 * px, colors.control_fill.to_color32());
    let inner = r.shrink(6.0 * px);
    if inner.width() <= 6.0 || inner.height() <= 6.0 { return Vec::new(); }
    let grid = Stroke::new(px, colors.background.to_color32());
    painter.hline(inner.x_range(), inner.center().y, grid);
    for g in [0.25, 0.5, 0.75] {
        painter.vline(inner.left() + g * inner.width(), inner.y_range(), grid);
    }

    let page = state.settings.get(&64100).copied().unwrap_or(0.0).round() as usize;
    let start_slot = (page.min(5)) * 2;
    let mut target: Option<(usize, FxKind)> = None;
    for s in start_slot..start_slot + 2 {
        let at = param::fx_at(s);
        let on = module.params.get(at + FX_ON).copied().unwrap_or(1.0) >= 0.5;
        let kind = FxKind::from_param(module.params.get(at + FX_KIND).copied().unwrap_or(0.0));
        if on && matches!(kind, FxKind::Eq3 | FxKind::Filter) { target = Some((s, kind)); break; }
    }
    let font = cx.m.font_id(FontSize::Pt8);
    let Some((slot, kind)) = target else {
        painter.text(inner.center(), Align2::CENTER_CENTER, "FX Chain · Select 3-Band EQ or Filter to preview curve", font, colors.text.to_color32().gamma_multiply(0.55));
        return Vec::new();
    };
    let at = param::fx_at(slot);
        let slab_arc = live_analysis(ui, module.instance_id);
    let slab = slab_arc.as_deref().unwrap_or(&[]);
    let active = slab.len() >= ANALYSIS_LEN && slab[T_ACTIVE] > 0.5;
    if active {
        ui.ctx().request_repaint();
    }

    let fx_mod = |param_idx: usize| -> f32 {
        if !active {
            return 0.0;
        }
        let target_dest = 28 + slot * 8 + param_idx;
        let mut sum = 0.0f32;
        for s in 0..16 {
            let s_at = param::slot_at(s);
            let src = choice(module.params.get(s_at).copied().unwrap_or(0.0), 20);
            let dst = choice(module.params.get(s_at + 1).copied().unwrap_or(0.0), DEST_COUNT);
            if src != 0 && dst == target_dest {
                let depth = module.params.get(s_at + 2).copied().unwrap_or(0.5) * 2.0 - 1.0;
                let sig = match src {
                    1..=8 => {
                        let l_at = param::lfo_at(src - 1);
                        let rate = module.params.get(l_at + param::LFO_RATE).copied().unwrap_or(0.5);
                        let hz = 0.05 * 200.0f32.powf(rate);
                        let t = (ui.input(|i| i.time) as f32 * hz).fract();
                        let c_at = param::curve_at(src - 1);
                        if c_at + CURVE_PARAMS <= module.params.len() {
                            LfoCurve::from_params(&module.params[c_at..c_at + CURVE_PARAMS]).value(t) * 2.0 - 1.0
                        } else {
                            (t * std::f32::consts::TAU).sin()
                        }
                    }
                    13..=16 => module.params.get(param::macro_at(src - 13)).copied().unwrap_or(0.0),
                    _ => 0.5,
                };
                sum += sig * depth;
            }
        }
        sum
    };

    let sub = module.params.get(at + FX_SUB).copied().unwrap_or(0.0);
    let p1 = (module.params.get(at + FX_P1).copied().unwrap_or(0.5) + fx_mod(0)).clamp(0.0, 1.0);
    let p2 = (module.params.get(at + FX_P2).copied().unwrap_or(0.5) + fx_mod(1)).clamp(0.0, 1.0);
    let p3 = (module.params.get(at + FX_P3).copied().unwrap_or(0.5) + fx_mod(2)).clamp(0.0, 1.0);
    let p4 = (module.params.get(at + FX_P4).copied().unwrap_or(0.5) + fx_mod(3)).clamp(0.0, 1.0);

    let p5 = module.params.get(at + FX_P5).copied().unwrap_or(0.5);
    let p6 = module.params.get(at + FX_P6).copied().unwrap_or(0.5);
    let p7 = module.params.get(at + FX_P7).copied().unwrap_or(0.25);

    let steps = 96usize;
    let mut points = Vec::with_capacity(steps);
    match kind {
        FxKind::Eq3 => {
            let (f1, f2, f3) = (20.0 * 2.0f32.powf(10.0 * p1), 20.0 * 2.0f32.powf(10.0 * p2), 20.0 * 2.0f32.powf(10.0 * p3));
            let (g1, g2, g3) = ((p4 * 2.0 - 1.0) * 15.0, (p5 * 2.0 - 1.0) * 15.0, (p6 * 2.0 - 1.0) * 15.0);
            let q = 0.707 + 7.5 * p7 * p7;
            let mode = choice(sub, 9);
            let peak_db = |f: f32, fc: f32, gain: f32| { let d = (f / fc).log2() * q.sqrt(); gain * (-d * d * 2.2).exp() };
            let hp_db = |f: f32, fc: f32| { let w = (f / fc).max(1e-4); let w2 = w * w; let denom = ((1.0 - w2).powi(2) + (w / q).powi(2)).sqrt().max(1e-4); 20.0 * (w2 / denom).max(1e-3).log10() };
            let lp_db = |f: f32, fc: f32| { let w = (f / fc).max(1e-4); let w2 = w * w; let denom = ((1.0 - w2).powi(2) + (w / q).powi(2)).sqrt().max(1e-4); 20.0 * (1.0 / denom).max(1e-3).log10() };
            for i in 0..steps {
                let t = i as f32 / (steps - 1) as f32;
                let f = 20.0 * 2.0f32.powf(10.0 * t);
                let b1 = match mode { 0 | 3 | 5 => g1 / (1.0 + (f / f1).powi(2)), 1 | 2 | 8 => hp_db(f, f1), _ => peak_db(f, f1, g1) };
                let b2 = peak_db(f, f2, g2);
                let b3 = match mode { 0 | 2 | 7 => g3 / (1.0 + (f3 / f).powi(2)), 1 | 3 | 6 => lp_db(f, f3), _ => peak_db(f, f3, g3) };
                let db = (b1 + b2 + b3).clamp(-24.0, 24.0);
                let ny = ((db + 24.0) / 48.0).clamp(0.0, 1.0);
                points.push(pos2(inner.left() + t * inner.width(), inner.bottom() - ny * inner.height()));
            }
            painter.add(Shape::line(points, Stroke::new(2.0 * px, ink)));
            painter.text(pos2(inner.left() + 4.0 * px, inner.top() + 2.0 * px), Align2::LEFT_TOP, format!("FX {} · EQ ({} · {} · {} · Q {:.1})", slot + 1, format_hz(f1), format_hz(f2), format_hz(f3), q), font, colors.text.to_color32());
        }
        FxKind::Filter => {
            let idx = choice(sub, 11);
            let f_kind = FilterKind::from_index(idx as u8).unwrap_or(FilterKind::Lp12);
            let fc = 20.0 * 2.0f32.powf(10.0 * p1);
            let mut db_buf = [0.0f32; 96];
            frequency_response(f_kind, fc, p2, p3, 0.5, 48_000.0, &mut db_buf);
            for (i, &db) in db_buf.iter().enumerate() {
                let t = i as f32 / (db_buf.len() - 1) as f32;
                let ny = ((db - MIN_DB) / (MAX_DB - MIN_DB)).clamp(0.0, 1.0);
                points.push(pos2(inner.left() + t * inner.width(), inner.bottom() - ny * inner.height()));
            }
            painter.add(Shape::line(points, Stroke::new(2.0 * px, ink)));
            painter.text(pos2(inner.left() + 4.0 * px, inner.top() + 2.0 * px), Align2::LEFT_TOP, format!("FX {} · {} ({} · Res {:.0}%)", slot + 1, f_kind.name(), format_hz(fc), p2 * 100.0), font, colors.text.to_color32());
        }
        _ => {}
    }
    Vec::new()
}

#[cfg(test)]
pub const REFERENCE: Reference = Reference {
    size: [16.96, 19.5],
    settings: &[],
    cases: &[],
};
