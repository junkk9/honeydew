//! Per-note polyphonic pitch envelope & wave modulator (Ableton Live MPE style).

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PitchNode {
    /// Normalized position along the note in `[0.0, 1.0]`.
    /// First node is locked at `0.0`, last node is locked at `1.0`.
    pub t: f32,
    /// Pitch offset in semitones (`-24.0 ..= +24.0`).
    pub semitones: f32,
    /// Segment curvature toward the next node (`-1.0 ..= +1.0`, `0.0` = linear).
    pub tension: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PitchWave {
    #[default]
    Off,
    Sine,
    Saw,
    Square,
}

impl PitchWave {
    pub const ALL: [Self; 4] = [Self::Off, Self::Sine, Self::Saw, Self::Square];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Sine => "Sine",
            Self::Saw => "Saw",
            Self::Square => "Square",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Off => Self::Sine,
            Self::Sine => Self::Saw,
            Self::Saw => Self::Square,
            Self::Square => Self::Off,
        }
    }
}

/// Sync rate divisions in beats (1/4, 1/8, 1/16, 1/32, 1/64).
pub const PITCH_SYNC_BEATS: [f32; 5] = [1.0, 0.5, 0.25, 0.125, 0.0625];
pub const PITCH_SYNC_LABELS: [&str; 5] = ["1/4", "1/8", "1/16", "1/32", "1/64"];

#[derive(Clone, Debug, PartialEq)]
pub struct NotePitch {
    /// 2 to 4 nodes; index 0 is locked at `t = 0.0`, last is locked at `t = 1.0`.
    pub nodes: Vec<PitchNode>,
    pub wave: PitchWave,
    /// Wave modulation depth in semitones (`-24.0 ..= +24.0`).
    pub depth: f32,
    /// Index into [`PITCH_SYNC_BEATS`] (`0..5`).
    pub sync_idx: usize,
    /// Fade-in ramp duration as a fraction of note length (`0.0 ..= 1.0`).
    pub ramp: f32,
    /// Fade-in curve intensity (`-1.0` = slow start / exponential, `0.0` = linear, `+1.0` = fast start / logarithmic).
    pub ramp_curve: f32,
}

impl Default for NotePitch {
    fn default() -> Self {
        Self {
            nodes: vec![
                PitchNode {
                    t: 0.0,
                    semitones: 0.0,
                    tension: 0.0,
                },
                PitchNode {
                    t: 1.0,
                    semitones: 0.0,
                    tension: 0.0,
                },
            ],
            wave: PitchWave::Off,
            depth: 2.0,
            sync_idx: 2, // 1/16
            ramp: 0.0,
            ramp_curve: 0.0,
        }
    }
}

impl NotePitch {
    pub const MAX_NODES: usize = 4;

    pub fn is_flat(&self) -> bool {
        self.wave == PitchWave::Off
            && self.nodes.iter().all(|n| n.semitones.abs() < 0.01 && n.tension.abs() < 0.01)
    }

    /// Evaluates total pitch offset (envelope + wave modulator) at normalized note progress `u` (`0.0..=1.0`)
    /// and elapsed beats `elapsed_beats` from note start.
    pub fn evaluate(&self, u: f32, elapsed_beats: f32) -> f32 {
        let u = u.clamp(0.0, 1.0);
        let env = self.eval_envelope(u);
        let mod_val = if self.wave == PitchWave::Off || self.depth.abs() < 1e-4 {
            0.0
        } else {
            let period = PITCH_SYNC_BEATS[self.sync_idx.min(PITCH_SYNC_BEATS.len() - 1)];
            let phase = (elapsed_beats / period).rem_euclid(1.0);
            let raw = match self.wave {
                PitchWave::Off => 0.0,
                PitchWave::Sine => (phase * std::f32::consts::TAU).sin(),
                PitchWave::Saw => 1.0 - 2.0 * phase,
                PitchWave::Square => if phase < 0.5 { 1.0 } else { -1.0 },
            };
            let amp = if self.ramp <= 1e-4 {
                1.0
            } else {
                let x = (u / self.ramp).clamp(0.0, 1.0);
                let exp = (2.0_f32).powf(-2.0 * self.ramp_curve.clamp(-1.0, 1.0));
                x.powf(exp)
            };
            raw * self.depth * amp
        };
        (env + mod_val).clamp(-48.0, 48.0)
    }

    fn eval_envelope(&self, u: f32) -> f32 {
        if self.nodes.is_empty() {
            return 0.0;
        }
        if self.nodes.len() == 1 || u <= self.nodes[0].t {
            return self.nodes[0].semitones;
        }
        let last = self.nodes.len() - 1;
        if u >= self.nodes[last].t {
            return self.nodes[last].semitones;
        }
        for i in 0..last {
            let a = self.nodes[i];
            let b = self.nodes[i + 1];
            if u >= a.t && u <= b.t {
                let span = (b.t - a.t).max(1e-6);
                let local = ((u - a.t) / span).clamp(0.0, 1.0);
                let shaped = bend(local, a.tension);
                return a.semitones + (b.semitones - a.semitones) * shaped;
            }
        }
        self.nodes[last].semitones
    }

    /// Inserts an interior node at `t` (`0.02..=0.98`) if `< MAX_NODES`. Returns its index.
    pub fn add_node(&mut self, t: f32, semitones: f32) -> Option<usize> {
        if self.nodes.len() >= Self::MAX_NODES {
            return None;
        }
        let t = t.clamp(0.02, 0.98);
        let idx = self.nodes.partition_point(|n| n.t < t);
        if idx == 0 || idx >= self.nodes.len() {
            return None;
        }
        self.nodes.insert(
            idx,
            PitchNode {
                t,
                semitones: semitones.clamp(-24.0, 24.0),
                tension: 0.0,
            },
        );
        Some(idx)
    }

    /// Removes an interior node (`1 .. len - 1`). Endpoints (`0` and `last`) cannot be removed.
    pub fn remove_node(&mut self, index: usize) -> bool {
        if index == 0 || index + 1 >= self.nodes.len() {
            return false;
        }
        self.nodes.remove(index);
        true
    }
}

#[inline]
pub fn bend(t: f32, tension: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    let k = tension.clamp(-1.0, 1.0);
    if k.abs() < 1e-4 {
        return t;
    }
    let exp = (2.0_f32).powf(-2.5 * k);
    t.powf(exp)
}
