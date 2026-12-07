#![forbid(unsafe_code)]
//! DewGrain: a pitch-shifting granular delay that can play its grains backwards (in the manner of Soundtoys'
//! Crystallizer and Portal), in pure `std` Rust.
//!
//! # How a grain works (the maths)
//!
//! The input is written into a ring buffer of [`BUFFER_LEN`] samples per channel (allocated once, in
//! [`DewGrain::new`]). A *grain* is a window of the buffer played back at a speed `r = 2^(pitch/12)`, shaped by a Hann
//! window. Seen from the write head, a grain's read position is a *delay* `d` that changes linearly with the grain's
//! age `a` (in samples):
//!
//! ```text
//! d(a) = d0 + s·a          s = 1 − r  for a grain that plays forward (the write head moves 1, the read head r)
//!                          s = 1 + r  for a grain that plays backward (the read head moves −r)
//! ```
//!
//! A forward grain starts one grain length back (`d0 = 4 + len`, more when it needs room to catch up, `s < 0`), so the
//! effect is a delay of the grain size, and feedback gives echoes that far apart. A reverse grain starts at the newest
//! audio (`d0 = 4`) and plays back into the past: the last `r·len` samples, backwards. The delay always stays within
//! `[4, BUFFER_LEN − 4]` (the margins the 4-point interpolation needs); a grain that could not fit at an extreme
//! pitch and size is made shorter.
//!
//! The read is a cubic Hermite (Catmull-Rom) interpolation between the two samples around `d`:
//!
//! ```text
//! y(t) = ((c3·t + c2)·t + c1)·t + c0     c0 = x0   c1 = (x1 − x₋₁)/2   c2 = x₋₁ − 5·x0/2 + 2·x1 − x2/2   c3 = (x2 − x₋₁)/2 + 3(x0 − x1)/2
//! ```
//!
//! # Overlap
//!
//! A new grain starts every `len/6` samples (the grain length is rounded to a multiple of 6 so the hop is a whole
//! number), so six overlap. A periodic Hann window `½ − ½cos(2πa/len)` sums, at a hop of `len/6`, to exactly 3: the
//! output is scaled by 1/3 and a steady, unshifted signal comes back at unity gain. Grains are kept in eight slots so
//! one that has not quite finished never blocks the next. At a shifted pitch the overlapping grains are not in phase
//! with each other, which is the sound of the effect (a pure tone can partly cancel when its period is not a divisor
//! of the hop); `spread` pans each grain at random across the stereo field.
//!
//! # Feedback
//!
//! The wet signal goes back into the buffer through `tanh` (a soft limit), a one-pole low pass at 6 kHz (the
//! damping, so the echoes darken) and a DC blocker, scaled by `feedback` · 0.88. Its loop gain stays below 1 at
//! every frequency, so it always decays.
//!
//! # Real-time safety
//!
//! After [`DewGrain::new`] nothing allocates or locks (the buffers and the visualisation tap are made there), there
//! is no clock, every recursive state and every sample written to the buffer goes through [`flush`].

use std::f32::consts::{PI, TAU};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

/// Samples of the delay buffer, per channel.
pub const BUFFER_LEN: usize = 96_000;
/// Grains that sound at once, nominally.
pub const OVERLAP: u32 = 6;
/// Grain slots (a little spare room over [`OVERLAP`]).
pub const MAX_GRAINS: usize = 8;
/// Values per grain in the snapshot: position, amplitude, reverse, progress.
pub const GRAIN_FIELDS: usize = 4;
/// Length of the snapshot: [`MAX_GRAINS`] × [`GRAIN_FIELDS`].
pub const SNAPSHOT_VALUES: usize = MAX_GRAINS * GRAIN_FIELDS;
/// Frames between control updates.
pub const CONTROL_BLOCK: usize = 32;
/// The shortest delay a read may have: the 4-point interpolation needs two newer samples.
const MARGIN: f32 = 4.0;
/// The window table's resolution.
const WINDOW_POINTS: usize = 1024;
/// The most feedback gain.
const MAX_FEEDBACK: f32 = 0.88;
/// Control blocks between snapshot updates.
const SNAPSHOT_PERIOD: u32 = 4;

/// Below 1e-20 a sample or a state is silence, stored as 0, so a tail ends instead of circling as subnormal floats.
#[inline]
fn flush(x: f32) -> f32 {
    if x.abs() < 1e-20 { 0.0 } else { x }
}

#[inline]
fn sanitize(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

/// Cubic Hermite read of `buf` (a ring, `write` the index of the next write) at a delay of `delay` samples, which must lie
/// in `[MARGIN, BUFFER_LEN − MARGIN]`.
#[inline]
fn hermite_read(buf: &[f32], write: usize, delay: f32) -> f32 {
    let m = delay as usize;
    let t = delay - m as f32;
    let at = |k: usize| buf[(write + BUFFER_LEN - k) % BUFFER_LEN];
    // Older samples have larger delays: t runs from the sample at delay m towards the one at m + 1.
    let (xm1, x0, x1, x2) = (at(m - 1), at(m), at(m + 1), at(m + 2));
    let c1 = 0.5 * (x1 - xm1);
    let c2 = xm1 - 2.5 * x0 + 2.0 * x1 - 0.5 * x2;
    let c3 = 0.5 * (x2 - xm1) + 1.5 * (x0 - x1);
    ((c3 * t + c2) * t + c1) * t + x0
}

/// The grain a length, a pitch ratio `rate` and a direction make: its (possibly shortened) length in samples, its start
/// delay and the slope of its delay per sample. See the module docs.
fn plan(length: u32, rate: f32, reverse: bool) -> (u32, f32, f32) {
    let slope = if reverse { 1.0 + rate } else { 1.0 - rate };
    let room = BUFFER_LEN as f32 - 2.0 * MARGIN - 2.0;
    let mut len = length.max(16) as f32;
    if reverse {
        len = len.min(room / (1.0 + rate));
        let len = len.max(16.0) as u32;
        (len, MARGIN, slope)
    } else {
        // d(a) = MARGIN + len + max(0, −slope·len) + slope·a, which spans [MARGIN + len, MARGIN + len(1 + |slope|)].
        len = len.min(room / (1.0 + slope.abs()));
        let len = len.max(16.0) as u32;
        (len, MARGIN + len as f32 + (-slope * len as f32).max(0.0), slope)
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Visualisation tap
// ---------------------------------------------------------------------------------------------------------------------

/// The grains' state for a display, 0..=1, shared between the audio thread (which writes) and the UI (which reads):
/// 32 relaxed atomics, no lock. Eight grains, four values each: position (the read delay over the buffer length),
/// amplitude (the window), reverse (0 or 1), progress (age over length). An idle grain is all zeros.
pub struct GrainTap {
    values: [AtomicU32; SNAPSHOT_VALUES],
}

impl GrainTap {
    pub fn new() -> Self {
        Self {
            values: std::array::from_fn(|_| AtomicU32::new(0)),
        }
    }

    fn store(&self, i: usize, v: f32) {
        self.values[i].store(v.to_bits(), Ordering::Relaxed);
    }

    pub fn read(&self, out: &mut [f32; SNAPSHOT_VALUES]) {
        for (v, a) in out.iter_mut().zip(&self.values) {
            *v = f32::from_bits(a.load(Ordering::Relaxed));
        }
    }
}

impl Default for GrainTap {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Small building blocks
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Smoothed {
    target: f32,
    value: f32,
}

impl Smoothed {
    fn new(v: f32) -> Self {
        Self {
            target: v,
            value: v,
        }
    }

    fn set(&mut self, v: f32) {
        if v.is_finite() {
            self.target = v.clamp(0.0, 1.0);
        }
    }

    fn snap(&mut self) {
        self.value = self.target;
    }

    fn step(&mut self, coef: f32) {
        let d = self.target - self.value;
        if d.abs() < 1e-6 {
            self.value = self.target;
        } else {
            self.value += d * coef;
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Ramp {
    value: f32,
    step: f32,
}

impl Ramp {
    fn snap(&mut self, v: f32) {
        self.value = v;
        self.step = 0.0;
    }

    fn retarget(&mut self, target: f32) {
        self.step = (target - self.value) / CONTROL_BLOCK as f32;
    }

    #[inline]
    fn next(&mut self) -> f32 {
        let v = self.value;
        self.value += self.step;
        v
    }
}

/// xorshift32: the grains' random choices, the same on every run.
#[derive(Clone, Copy, Debug)]
struct Rng(u32);

impl Rng {
    /// A number in 0..1.
    fn unit(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        (x >> 8) as f32 / 16_777_216.0
    }
}

/// The feedback path of one channel: a low pass and a DC blocker.
#[derive(Clone, Copy, Debug, Default)]
struct FeedbackPath {
    low: f32,
    x1: f32,
    y1: f32,
}

impl FeedbackPath {
    #[inline]
    fn process(&mut self, x: f32, lowpass: f32, dc_r: f32) -> f32 {
        self.low = flush(self.low + (x - self.low) * lowpass);
        let y = self.low - self.x1 + dc_r * self.y1;
        self.x1 = self.low;
        self.y1 = flush(y);
        y
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Grain {
    active: bool,
    reverse: bool,
    age: u32,
    len: u32,
    d0: f32,
    slope: f32,
    gain_l: f32,
    gain_r: f32,
}

// ---------------------------------------------------------------------------------------------------------------------
// The effect
// ---------------------------------------------------------------------------------------------------------------------

pub struct DewGrain {
    sample_rate: f32,
    param_coef: f32,
    lowpass: f32,
    dc_r: f32,

    size: Smoothed,
    pitch: Smoothed,
    reverse: Smoothed,
    feedback: Smoothed,
    spread: Smoothed,
    mix: Smoothed,

    buf_l: Box<[f32]>,
    buf_r: Box<[f32]>,
    write: usize,
    window: [f32; WINDOW_POINTS + 1],

    grains: [Grain; MAX_GRAINS],
    rng: Rng,
    /// Samples until the next grain starts, and the hop between grains.
    countdown: i32,
    hop: i32,
    /// The grain length in samples (a multiple of [`OVERLAP`]), the pitch ratio and the feedback gain, from the smoothed
    /// params.
    length: u32,
    rate: f32,
    feedback_gain: f32,
    fb: [FeedbackPath; 2],
    mix_ramp: Ramp,

    tap: Arc<GrainTap>,
    block_pos: usize,
    snapshot_blocks: u32,
}

impl DewGrain {
    /// A new effect: 100 ms grains, no pitch shift, no reverse, no feedback, a little spread, half wet. The two delay
    /// buffers (96 000 samples each), the window table and the visualisation tap are allocated here, never in the
    /// audio path.
    pub fn new(sample_rate: f32) -> Self {
        let sample_rate = Self::valid_rate(sample_rate);
        let mut window = [0.0f32; WINDOW_POINTS + 1];
        for (i, w) in window.iter_mut().enumerate() {
            *w = 0.5 - 0.5 * (TAU * i as f32 / WINDOW_POINTS as f32).cos();
        }
        let mut grain = Self {
            sample_rate,
            param_coef: 0.0,
            lowpass: 0.0,
            dc_r: 0.0,
            size: Smoothed::new(0.537),
            pitch: Smoothed::new(0.5),
            reverse: Smoothed::new(0.0),
            feedback: Smoothed::new(0.0),
            spread: Smoothed::new(0.3),
            mix: Smoothed::new(0.5),
            buf_l: vec![0.0; BUFFER_LEN].into_boxed_slice(),
            buf_r: vec![0.0; BUFFER_LEN].into_boxed_slice(),
            write: 0,
            window,
            grains: [Grain::default(); MAX_GRAINS],
            rng: Rng(0x2545_F491),
            countdown: 0,
            hop: 1,
            length: 0,
            rate: 1.0,
            feedback_gain: 0.0,
            fb: [FeedbackPath::default(); 2],
            mix_ramp: Ramp::default(),
            tap: Arc::new(GrainTap::new()),
            block_pos: 0,
            snapshot_blocks: 0,
        };
        grain.set_rate_coefficients();
        grain.reset();
        grain
    }

    fn valid_rate(sample_rate: f32) -> f32 {
        if sample_rate.is_finite() {
            sample_rate.clamp(8_000.0, 384_000.0)
        } else {
            48_000.0
        }
    }

    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Changes the sample rate: the grain length (in milliseconds) and the filters are recomputed and the buffers cleared.
    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = Self::valid_rate(sample_rate);
        self.set_rate_coefficients();
        self.reset();
    }

    fn set_rate_coefficients(&mut self) {
        let fs = self.sample_rate;
        self.param_coef = 1.0 - (-(CONTROL_BLOCK as f32) / (fs * 0.020)).exp();
        self.lowpass = 1.0 - (-TAU * 6_000.0f32.min(0.4 * fs) / fs).exp();
        self.dc_r = 1.0 - TAU * 20.0 / fs;
    }

    /// Empties the buffers, stops every grain and jumps every smoothed value to its target; the params stay.
    pub fn reset(&mut self) {
        for p in [
            &mut self.size,
            &mut self.pitch,
            &mut self.reverse,
            &mut self.feedback,
            &mut self.spread,
            &mut self.mix,
        ] {
            p.snap();
        }
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write = 0;
        self.grains = [Grain::default(); MAX_GRAINS];
        self.fb = [FeedbackPath::default(); 2];
        self.countdown = 0;
        self.block_pos = 0;
        self.snapshot_blocks = 0;
        self.update_derived();
        self.mix_ramp.snap(self.mix.value);
        for i in 0..SNAPSHOT_VALUES {
            self.tap.store(i, 0.0);
        }
    }

    // ---- parameters --------------------------------------------------------------------------------------------

    /// Size, 0..=1 → 20 … 400 ms (exponential): the grain length, and the delay of a forward grain.
    pub fn set_size(&mut self, v: f32) {
        self.size.set(v);
    }

    /// Pitch, ½ = 0 semitones, −24 … +24.
    pub fn set_pitch(&mut self, v: f32) {
        self.pitch.set(v);
    }

    /// Reverse, 0..=1: the share of grains that play backwards.
    pub fn set_reverse(&mut self, v: f32) {
        self.reverse.set(v);
    }

    /// Feedback, 0..=1 → 0 … 0.88.
    pub fn set_feedback(&mut self, v: f32) {
        self.feedback.set(v);
    }

    /// Spread, 0..=1: how far from the middle the grains are panned at random.
    pub fn set_spread(&mut self, v: f32) {
        self.spread.set(v);
    }

    /// Dry/wet, 0..=1.
    pub fn set_mix(&mut self, v: f32) {
        self.mix.set(v);
    }

    /// The grain length in samples now (a multiple of 6): the delay of an unshifted forward grain is this plus 4.
    pub fn grain_length(&self) -> u32 {
        self.length
    }

    fn derive_length(&self) -> u32 {
        let ms = 20.0 * 20f32.powf(self.size.value);
        let samples = (ms * self.sample_rate * 0.001) as u32;
        (samples / OVERLAP).max(4) * OVERLAP
    }

    /// The values that follow from the smoothed params.
    fn update_derived(&mut self) {
        self.length = self.derive_length();
        self.hop = (self.length / OVERLAP) as i32;
        self.rate = (((self.pitch.value - 0.5) * 48.0) / 12.0).exp2();
        self.feedback_gain = self.feedback.value * MAX_FEEDBACK;
    }

    // ---- control rate -------------------------------------------------------------------------------------------

    fn control_update(&mut self) {
        let c = self.param_coef;
        for p in [
            &mut self.size,
            &mut self.pitch,
            &mut self.reverse,
            &mut self.feedback,
            &mut self.spread,
            &mut self.mix,
        ] {
            p.step(c);
        }
        self.update_derived();
        self.mix_ramp.retarget(self.mix.value);
        self.snapshot_blocks += 1;
        if self.snapshot_blocks >= SNAPSHOT_PERIOD {
            self.snapshot_blocks = 0;
            self.publish();
        }
    }

    /// Starts a grain with the current settings.
    fn spawn(&mut self) {
        let reverse = self.rng.unit() < self.reverse.value;
        let (len, d0, slope) = plan(self.length, self.rate, reverse);
        // A free slot, else the oldest grain.
        let slot = (0..MAX_GRAINS)
            .find(|&i| !self.grains[i].active)
            .unwrap_or_else(|| {
                (0..MAX_GRAINS)
                    .max_by_key(|&i| self.grains[i].age)
                    .unwrap_or(0)
            });
        let pan = (self.rng.unit() * 2.0 - 1.0) * self.spread.value;
        let (gain_l, gain_r) = if pan == 0.0 {
            (1.0, 1.0)
        } else {
            // A constant-power balance, 1 each in the middle.
            let angle = (pan + 1.0) * PI * 0.25;
            (std::f32::consts::SQRT_2 * angle.cos(), std::f32::consts::SQRT_2 * angle.sin())
        };
        self.grains[slot] = Grain {
            active: true,
            reverse,
            age: 0,
            len,
            d0,
            slope,
            gain_l,
            gain_r,
        };
    }

    /// The Hann window at progress `p` in 0..1.
    #[inline]
    fn window_at(&self, p: f32) -> f32 {
        let x = p * WINDOW_POINTS as f32;
        let i = (x as usize).min(WINDOW_POINTS - 1);
        let t = x - i as f32;
        self.window[i] + (self.window[i + 1] - self.window[i]) * t
    }

    fn publish(&self) {
        for (g, grain) in self.grains.iter().enumerate() {
            let base = g * GRAIN_FIELDS;
            if grain.active {
                let progress = grain.age as f32 / grain.len.max(1) as f32;
                let delay = grain.d0 + grain.slope * grain.age as f32;
                self.tap.store(base, (delay / BUFFER_LEN as f32).clamp(0.0, 1.0));
                self.tap.store(base + 1, self.window_at(progress.min(1.0)));
                self.tap.store(base + 2, if grain.reverse { 1.0 } else { 0.0 });
                self.tap.store(base + 3, progress.clamp(0.0, 1.0));
            } else {
                for k in 0..GRAIN_FIELDS {
                    self.tap.store(base + k, 0.0);
                }
            }
        }
    }

    // ---- audio rate ---------------------------------------------------------------------------------------------

    /// One stereo frame in, one out. No allocation, no lock.
    #[inline]
    pub fn process_frame(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        if self.block_pos == 0 {
            self.control_update();
        }
        self.block_pos += 1;
        if self.block_pos == CONTROL_BLOCK {
            self.block_pos = 0;
        }
        let (l, r) = (sanitize(in_l), sanitize(in_r));

        self.countdown -= 1;
        if self.countdown <= 0 {
            self.spawn();
            self.countdown += self.hop.max(1);
        }

        // The grains read the buffer as it was before this sample: every delay is at least MARGIN.
        let (mut wet_l, mut wet_r) = (0.0f32, 0.0f32);
        for g in 0..MAX_GRAINS {
            let grain = self.grains[g];
            if !grain.active {
                continue;
            }
            let delay = grain.d0 + grain.slope * grain.age as f32;
            let w = self.window_at(grain.age as f32 / grain.len as f32);
            let s_l = hermite_read(&self.buf_l, self.write, delay);
            let s_r = hermite_read(&self.buf_r, self.write, delay);
            wet_l += w * s_l * grain.gain_l;
            wet_r += w * s_r * grain.gain_r;
            let g_mut = &mut self.grains[g];
            g_mut.age += 1;
            if g_mut.age >= g_mut.len {
                g_mut.active = false;
            }
        }
        // Six Hann windows overlapped add to 3.
        let norm = 2.0 / OVERLAP as f32;
        let (wet_l, wet_r) = (flush(wet_l * norm), flush(wet_r * norm));

        // The feedback: a soft limit, the damping low pass, the DC blocker.
        let gain = self.feedback_gain;
        let fb_l = self.fb[0].process((wet_l * gain).tanh(), self.lowpass, self.dc_r);
        let fb_r = self.fb[1].process((wet_r * gain).tanh(), self.lowpass, self.dc_r);
        self.buf_l[self.write] = flush(l + fb_l * gain.min(1.0).max(0.0).min(1.0).max(gain));
        self.buf_r[self.write] = flush(r + fb_r * gain.min(1.0).max(0.0).min(1.0).max(gain));
        self.write = (self.write + 1) % BUFFER_LEN;

        let mix = self.mix_ramp.next();
        (
            flush(l + (wet_l - l) * mix),
            flush(r + (wet_r - r) * mix),
        )
    }

    /// Processes `left` and `right` in place (the shorter length of the two).
    pub fn process_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (out_l, out_r) = self.process_frame(*l, *r);
            *l = out_l;
            *r = out_r;
        }
    }

    // ---- visualisation ------------------------------------------------------------------------------------------

    /// The grains for a display: eight grains, four values each (position, amplitude, reverse, progress), 0..=1, as of
    /// the last update (every 4 control blocks). From the thread that owns the effect; another thread reads
    /// [`Self::grain_tap`].
    pub fn grain_snapshot(&self, out: &mut [f32; SNAPSHOT_VALUES]) {
        self.tap.read(out);
    }

    /// The shared grain state: clone once, read from the UI thread while the audio thread runs.
    pub fn grain_tap(&self) -> Arc<GrainTap> {
        Arc::clone(&self.tap)
    }
}

#[cfg(test)]
impl DewGrain {
    fn states_are_normal(&self) -> bool {
        let normal = |x: &f32| *x == 0.0 || x.abs() >= 1e-20;
        self.buf_l.iter().all(normal)
            && self.buf_r.iter().all(normal)
            && self.fb.iter().all(|f| normal(&f.low) && normal(&f.x1) && normal(&f.y1))
    }

    fn active_grains(&self) -> usize {
        self.grains.iter().filter(|g| g.active).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f32 = 48_000.0;

    /// The size param that makes `ms` milliseconds (a hair over, so the length rounds down to a whole multiple of 6).
    fn size_param(ms: f32) -> f32 {
        ((ms * 1.0001) / 20.0).ln() / 20f32.ln()
    }

    fn tone(i: usize) -> f32 {
        // 480 Hz is 8 cycles per 800-sample hop: grains of a shifted tone stay in phase with each other.
        0.5 * (TAU * 480.0 * i as f32 / FS).sin()
    }

    fn zero_crossings(x: &[f32]) -> usize {
        x.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count()
    }

    /// A fully wet effect with 100 ms grains, one voice of plain forward playback.
    fn plain() -> DewGrain {
        let mut g = DewGrain::new(FS);
        g.set_mix(1.0);
        g.set_size(size_param(100.0));
        g.set_spread(0.0);
        g.set_reverse(0.0);
        g.set_feedback(0.0);
        g.set_pitch(0.5);
        g.reset();
        g
    }

    fn render(g: &mut DewGrain, n: usize, input: impl Fn(usize) -> f32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = input(i);
                g.process_frame(x, x).0
            })
            .collect()
    }

    #[test]
    fn the_buffers_are_the_size_the_effect_promises() {
        let g = DewGrain::new(FS);
        assert_eq!(BUFFER_LEN, 96_000);
        assert_eq!(g.buf_l.len(), 96_000);
        assert_eq!(g.buf_r.len(), 96_000);
        assert_eq!(SNAPSHOT_VALUES, 32);
        // The window sums to a constant at the hop: exactly 3 grains' worth.
        let hop = WINDOW_POINTS / OVERLAP as usize;
        let _ = hop;
        for phase in [0usize, 7, 100, 171] {
            let sum: f32 = (0..OVERLAP as usize)
                .map(|k| g.window[(phase + k * WINDOW_POINTS / OVERLAP as usize) % WINDOW_POINTS])
                .sum();
            // 1024 is not a multiple of 6: allow the table's rounding.
            assert!((sum - 3.0).abs() < 0.02, "{phase}: {sum}");
        }
    }

    #[test]
    fn the_grain_length_follows_the_size_in_whole_sixths() {
        let mut g = DewGrain::new(FS);
        g.set_size(0.0);
        g.reset();
        assert_eq!(g.grain_length(), 960);
        g.set_size(1.0);
        g.reset();
        assert_eq!(g.grain_length(), 19_200);
        g.set_size(size_param(100.0));
        g.reset();
        assert_eq!(g.grain_length(), 4_800);
        assert_eq!(g.grain_length() % OVERLAP, 0);
    }

    #[test]
    fn an_unshifted_forward_grain_is_the_input_delayed_by_the_size() {
        let mut g = plain();
        let delay = g.grain_length() as usize + 4;
        let y = render(&mut g, 30_000, tone);
        for n in delay + 100..30_000 {
            assert!((y[n] - tone(n - delay)).abs() < 2e-3, "n {n}: {} vs {}", y[n], tone(n - delay));
        }
        // Before it, nothing.
        assert!(y[..delay - 1].iter().all(|&v| v.abs() < 1e-6));
    }

    #[test]
    fn the_pitch_param_shifts_by_its_ratio() {
        for (v, ratio) in [(0.75, 2.0), (0.25, 0.5), (0.5 + 7.0 / 48.0, 2f32.powf(7.0 / 12.0))] {
            let mut g = plain();
            g.set_pitch(v);
            g.reset();
            let y = render(&mut g, 48_000, tone);
            let x: Vec<f32> = (0..48_000).map(tone).collect();
            let got = zero_crossings(&y[24_000..]) as f32 / zero_crossings(&x[24_000..]) as f32;
            assert!((got / ratio - 1.0).abs() < 0.02, "v {v}: {got} vs {ratio}");
            // A shifted tone, in phase, keeps its level.
            let peak = y[24_000..].iter().fold(0.0f32, |p, s| p.max(s.abs()));
            assert!((peak - 0.5).abs() < 0.03, "v {v}: peak {peak}");
        }
    }

    #[test]
    fn reversed_grains_play_a_ramp_backwards() {
        // A fast rising saw: forward it keeps rising, backward it falls.
        let saw = |i: usize| (i % 400) as f32 / 400.0 - 0.5;
        let rising = |reverse: f32| {
            let mut g = plain();
            g.set_reverse(reverse);
            g.reset();
            let y = render(&mut g, 60_000, saw);
            let diffs = &y[30_000..];
            diffs.windows(2).filter(|w| w[1] > w[0]).count() as f32 / (diffs.len() - 1) as f32
        };
        assert!(rising(0.0) > 0.95, "{}", rising(0.0));
        assert!(rising(1.0) < 0.05, "{}", rising(1.0));
        // Half the grains reversed: a mix of both slopes.
        let mixed = rising(0.5);
        assert!(mixed > 0.1 && mixed < 0.9, "{mixed}");
    }

    #[test]
    fn a_grain_that_would_not_fit_is_made_shorter() {
        // Long grains at the extremes would read outside the buffer: the plan shortens them, whatever the settings.
        for length in [960u32, 4_800, 19_200, 76_800] {
            for st in -24..=24 {
                let rate = 2f32.powf(st as f32 / 12.0);
                for reverse in [false, true] {
                    let (len, d0, slope) = plan(length, rate, reverse);
                    assert!(len >= 16 && len <= length.max(16));
                    for age in [0, len / 2, len - 1] {
                        let d = d0 + slope * age as f32;
                        assert!(
                            d >= MARGIN - 1e-3 && d <= BUFFER_LEN as f32 - MARGIN + 1e-3,
                            "len {length} st {st} reverse {reverse} age {age}: {d}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn spread_pans_the_grains_and_no_spread_keeps_the_channels_equal() {
        let mut noise_seed = 0x1357_9BDFu32;
        let mut noise = move |_| {
            noise_seed ^= noise_seed << 13;
            noise_seed ^= noise_seed >> 17;
            noise_seed ^= noise_seed << 5;
            (noise_seed as f32 / u32::MAX as f32 - 0.5) * 0.5
        };
        let input: Vec<f32> = (0..40_000).map(&mut noise).collect();
        let diff = |spread: f32| {
            let mut g = plain();
            g.set_spread(spread);
            g.reset();
            let mut worst = 0.0f32;
            for &x in &input {
                let (l, r) = g.process_frame(x, x);
                worst = worst.max((l - r).abs());
            }
            worst
        };
        assert_eq!(diff(0.0), 0.0);
        assert!(diff(1.0) > 0.02);
    }

    #[test]
    fn feedback_echoes_decay_and_stay_bounded() {
        let mut g = plain();
        g.set_size(0.0);
        g.set_feedback(1.0);
        g.reset();
        let mut seed = 99u32;
        let mut peak = 0.0f32;
        // A burst of loud noise...
        for _ in 0..(0.3 * FS) as usize {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let x = (seed as f32 / u32::MAX as f32 - 0.5) * 2.0;
            let (l, r) = g.process_frame(x, x);
            assert!(l.is_finite() && r.is_finite());
            peak = peak.max(l.abs()).max(r.abs());
        }
        assert!(peak < 4.0, "{peak}");
        // ...rings out: the loop gain is below 1.
        let tail = render(&mut g, (8.0 * FS) as usize, |_| 0.0);
        assert!(tail[tail.len() - FS as usize..].iter().all(|v| v.abs() < 1e-6));
        // Echoes exist while it rings: the second after the burst is not silent.
        let mut g = plain();
        g.set_size(0.0);
        g.set_feedback(0.5);
        g.reset();
        render(&mut g, 4_800, |i| if i < 480 { tone(i) } else { 0.0 });
        let later = render(&mut g, 24_000, |_| 0.0);
        assert!(later.iter().fold(0.0f32, |p, v| p.max(v.abs())) > 0.001);
    }

    #[test]
    fn the_snapshot_shows_the_grains() {
        let mut g = plain();
        g.set_reverse(1.0);
        g.reset();
        let mut s = [0.0f32; SNAPSHOT_VALUES];
        g.grain_snapshot(&mut s);
        assert!(s.iter().all(|&v| v == 0.0));
        render(&mut g, 20_000, tone);
        g.grain_snapshot(&mut s);
        assert!(s.iter().all(|v| (0.0..=1.0).contains(v)), "{s:?}");
        // Five or six grains sound at once (a seventh may be just starting); each active one is a reversed grain.
        let active: Vec<usize> = (0..MAX_GRAINS).filter(|&i| s[i * 4 + 1] > 0.0 || s[i * 4 + 3] > 0.0).collect();
        assert!((4..=MAX_GRAINS).contains(&active.len()), "{active:?} {s:?}");
        assert!(active.iter().all(|&i| s[i * 4 + 2] == 1.0));
        assert!(g.active_grains() <= MAX_GRAINS);
        // The tap hands out the same numbers.
        let mut again = [0.0f32; SNAPSHOT_VALUES];
        g.grain_tap().read(&mut again);
        assert_eq!(s, again);
        // Forward grains say so.
        let mut f = plain();
        render(&mut f, 20_000, tone);
        f.grain_snapshot(&mut s);
        assert!((0..MAX_GRAINS).all(|i| s[i * 4 + 2] == 0.0));
    }

    #[test]
    fn dry_passes_at_zero_mix_and_the_tail_ends_in_exact_zeros() {
        let mut g = DewGrain::new(FS);
        g.set_mix(0.0);
        g.reset();
        for i in 0..20_000 {
            let x = tone(i);
            assert!((g.process_frame(x, x).0 - x).abs() < 1e-6);
        }
        let mut g = plain();
        g.set_size(0.0);
        g.set_feedback(1.0);
        g.reset();
        render(&mut g, 4_800, tone);
        for _ in 0..8 {
            render(&mut g, FS as usize, |_| 0.0);
            assert!(g.states_are_normal());
        }
        let (l, r) = g.process_frame(0.0, 0.0);
        assert_eq!((l, r), (0.0, 0.0));
    }

    #[test]
    fn nonsense_cannot_break_it() {
        let mut g = DewGrain::new(FS);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let (l, r) = g.process_frame(bad, bad);
            assert!(l.is_finite() && r.is_finite());
        }
        g.set_size(f32::NAN);
        g.set_pitch(9.0);
        g.set_reverse(1.0);
        g.set_feedback(1.0);
        g.set_spread(1.0);
        g.set_mix(-4.0);
        for i in 0..(2.0 * FS) as usize {
            // Wild automation of the size and the pitch while it plays.
            if i % 3_000 == 0 {
                g.set_size((i / 3_000 % 7) as f32 / 6.0);
                g.set_pitch((i / 3_000 % 5) as f32 / 4.0);
                g.set_mix(1.0);
            }
            let (l, r) = g.process_frame(tone(i), -tone(i));
            assert!(l.is_finite() && r.is_finite() && l.abs() < 8.0 && r.abs() < 8.0);
        }
    }

    #[test]
    fn it_works_at_any_sample_rate_and_can_change_it() {
        for rate in [22_050.0, 44_100.0, 96_000.0, 192_000.0] {
            let mut g = DewGrain::new(rate);
            g.set_mix(1.0);
            g.set_size(1.0);
            g.set_pitch(1.0);
            g.set_reverse(0.5);
            g.reset();
            for i in 0..(0.5 * rate) as usize {
                let x = 0.5 * (TAU * 480.0 * i as f32 / rate).sin();
                let (l, r) = g.process_frame(x, x);
                assert!(l.is_finite() && r.is_finite(), "{rate}");
            }
            // The longest grain at the highest rate is made to fit.
            assert!(g.grain_length() > 0);
        }
        let mut g = DewGrain::new(48_000.0);
        render(&mut g, 10_000, tone);
        g.set_sample_rate(96_000.0);
        assert_eq!(g.sample_rate(), 96_000.0);
        assert!(g.states_are_normal());
        assert_eq!(g.process_frame(0.0, 0.0), (0.0, 0.0));
        g.set_sample_rate(f32::NAN);
        assert_eq!(g.sample_rate(), 48_000.0);
    }

    #[test]
    fn a_block_is_the_same_as_its_frames() {
        let make = || {
            let mut g = DewGrain::new(FS);
            g.set_size(0.3);
            g.set_pitch(0.7);
            g.set_reverse(0.4);
            g.set_feedback(0.5);
            g.set_spread(0.8);
            g.set_mix(0.7);
            g.reset();
            g
        };
        let input: Vec<(f32, f32)> = (0..20_000).map(|i| (tone(i), 0.3 * (i as f32 * 0.013).sin())).collect();
        let mut by_frame = make();
        let want: Vec<(f32, f32)> = input.iter().map(|&(l, r)| by_frame.process_frame(l, r)).collect();
        let mut by_block = make();
        let (mut l, mut r): (Vec<f32>, Vec<f32>) = input.iter().cloned().unzip();
        for (lc, rc) in l.chunks_mut(37).zip(r.chunks_mut(37)) {
            by_block.process_block(lc, rc);
        }
        for (i, w) in want.iter().enumerate() {
            assert_eq!((l[i], r[i]), *w, "frame {i}");
        }
    }
}
