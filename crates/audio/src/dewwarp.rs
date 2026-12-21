#![forbid(unsafe_code)]
//! DewWarp: a non-destructive time-stretch and pitch-shift engine in the manner of Ableton Live's Warp, in pure `std`
//! Rust. A loaded sample is never modified; [`DewWarp::process_block`] renders it at any tempo ratio and transposition,
//! from any position ([`DewWarp::seek`]), at any output sample rate.
//!
//! # The two-stage scheme (the maths)
//!
//! Stretching and shifting are separated. With a stretch ratio `ρ` (output duration over source duration) and a pitch
//! ratio `p = 2^(semitones/12)`:
//!
//! ```text
//! stage 1 (time domain):  stretch the source by  s = p·ρ        (WSOLA, or the Beats engine), at the source rate
//! stage 2 (resampler):    read that stream at  q = p·(fs_src/fs_out)  per output frame
//! ```
//!
//! The stream is `s` times longer than the source, the resampler consumes `q` of it per output frame, so one output
//! frame advances `q/s = (fs_src/fs_out)/ρ` source frames (the tempo is right) and every frequency is multiplied by `p`
//! (the pitch is right), whatever the two sample rates. [`WarpMode::RePitch`] skips stage 1: speed and pitch are one
//! thing, the source is read at `(fs_src/fs_out)·p/ρ` per output frame.
//!
//! # Resampling
//!
//! For a step `q ≤ 1` a cubic Hermite (Catmull-Rom) interpolation reads between the two nearest samples:
//! `y(t) = ((c3·t + c2)·t + c1)·t + c0` with `c0 = x0, c1 = (x1 − x₋₁)/2, c2 = x₋₁ − 5x0/2 + 2x1 − x2/2,
//! c3 = (x2 − x₋₁)/2 + 3(x0 − x1)/2`. For `q > 1` (reading faster, which would fold everything above `fs/(2q)` back
//! into the band) the interpolator is a Kaiser-windowed sinc with its cutoff at `1/q` and a width of 8 zero crossings,
//! looked up in a table and normalised to unity gain at DC: anti-alias filter and interpolator in one.
//!
//! # WSOLA (Tones)
//!
//! Waveform-Similarity Overlap-Add keeps the grains' phase continuous. Grains of `N` samples (35 ms), 50 % overlap
//! (`hs = N/2`), periodic Hann windows (which sum to 1 at that hop), are taken from the source at a nominal position
//! that advances `hs/s` per grain, and each is shifted by up to ±`tol` (12 ms) to the place where it best continues the
//! previous grain: the candidate start `c` maximising the normalised cross-correlation
//!
//! ```text
//! NCC(c) = Σ t[j]·x[c + j] / √(Σ t[j]² · Σ x[c + j]²)      t[j] = x[prev + hs + j]     (j < hs)
//! ```
//!
//! where `t` is what the previous grain *would* have played next. The search is coarse (every 4th sample of the
//! template, every 4th candidate) then fine around the best one. The first grain after a start or a seek has a flat
//! first half, so the attack at the start is not faded in. With `s = 1` the best candidate is exactly the natural
//! continuation, so unity settings return the source sample for sample.
//!
//! # Complex and ComplexPro
//!
//! The source is split once (when the mode is first used) by a Linkwitz-Riley 4th-order crossover at 180 Hz; each band
//! is stretched by its own WSOLA, the sub with 100 ms grains and ±25 ms of search (a bass period is long), the top with
//! 30 ms and ±10 ms, so each aligns its phase independently; their sum is resampled. `low + high` is an allpass of the
//! source, so unity settings keep its level and its spectrum.
//!
//! ComplexPro adds a formant corrector after the resampler. A pitch shift by `p` moves the spectral envelope `E` of a
//! voice to `E_s(f) = E(f/p)`: the "chipmunk" or "monster". The corrector estimates `E_s` per frame by liftering the
//! real cepstrum of the log magnitude (keeping the first ~1 ms of quefrency), and multiplies the spectrum by
//! `G(f) = (E_s(p·f)/E_s(f))^a` (`a` = `formant_preserve`, limited to ±18 dB), which puts the envelope back where it
//! was while the harmonics stay where the pitch shift put them. It is a windowed STFT (Hann analysis and synthesis, hop
//! N/4, N = 2048, or 4096 above 64 kHz) with `Σ w² = 3/2` normalisation. It delays the output by `N` frames
//! ([`DewWarp::latency_frames`]); a seek keeps the stage running, so the old sound is smoothed into the new one by the
//! window overlap.
//!
//! # Beats
//!
//! At load an onset map is made: a one-pole high-pass at 1.5 kHz, a fast (1 ms) and a slow (20 ms) rectified envelope,
//! and a drum hit is where their ratio passes 9 dB (80 ms apart at the least, placed 2 ms early so the whole attack
//! is inside). The stretcher plays every segment between two onsets at its original speed (attacks untouched, sample
//! for sample) and gives it a slot of `segment length · s`. When the slot is longer, the tail of the segment is
//! looped (the last ≤ 80 ms, cross-faded over a quarter of it) and fades by 24 dB over the extra time; when it is
//! shorter, the segment is cut and fades out over 2 ms before the next onset.
//!
//! # Seeks, mode changes, the end
//!
//! [`DewWarp::seek`] and [`DewWarp::set_mode`] render the next 512 frames of the old sound into a buffer before they
//! reposition, and [`DewWarp::process_block`] cross-fades it out while the new position fades in: no click.
//! When the source ends, the rest of the block is zeros and the return value is the number of frames that were
//! rendered.
//!
//! # Real-time safety
//!
//! Everything that allocates is in [`DewWarp::new`], [`DewWarp::load`] (the sample's copies, the onset map, the engines'
//! buffers) and the first switch to Complex or ComplexPro after a load in another mode (the band split; call
//! [`DewWarp::prepare_bands`] from a non-audio thread to move it). [`DewWarp::process_block`], [`DewWarp::seek`] and the
//! setters never allocate or lock; there is no clock; every recursive state and every output sample goes through
//! [`flush`], and non-finite input is replaced by silence.

use std::f64::consts::PI;
use std::sync::Arc;

/// Frames between parameter updates.
pub const CONTROL_BLOCK: usize = 32;
/// The range of the stretch ratio.
pub const MIN_RATIO: f32 = 0.25;
pub const MAX_RATIO: f32 = 4.0;
/// The range of the transposition.
pub const MAX_SEMITONES: f32 = 24.0;
/// Frames of the old sound that a seek or a mode change fades out.
const GHOST_LEN: usize = 512;
/// The windowed-sinc resampler: zero crossings each side of the centre, and table points per zero crossing.
const KERNEL_ZEROS: usize = 8;
const KERNEL_RES: usize = 256;
const KAISER_BETA: f64 = 8.0;
/// The Complex modes' crossover.
const SPLIT_HZ: f64 = 180.0;
/// The most the formant corrector changes a bin: ±18 dB, in natural-log units.
const FORMANT_CLAMP_LN: f64 = 18.0 / 8.685_889_638;
/// The resampler's step stays within this.
const MAX_STEP: f64 = 64.0;

/// Below 1e-20 a sample or a state is silence, stored as 0.
#[inline]
fn flush(x: f32) -> f32 {
    if x.abs() < 1e-20 { 0.0 } else { x }
}

#[inline]
fn sanitize(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

/// `buf[i]`, or 0 outside the slice.
#[inline]
fn at(buf: &[f32], i: i64) -> f32 {
    if i >= 0 && (i as usize) < buf.len() { buf[i as usize] } else { 0.0 }
}

fn valid_rate(rate: f32) -> f32 {
    if rate.is_finite() { rate.clamp(8_000.0, 384_000.0) } else { 48_000.0 }
}

/// How a loaded sample is warped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarpMode {
    /// Speed and pitch are one thing: the source is resampled at `(fs_src/fs_out)·2^(st/12)/ratio` per output frame.
    RePitch,
    /// Transient-preserving: attacks are played untouched, the tails between hits are looped and faded or cut.
    Beats,
    /// WSOLA with a normalised cross-correlation search, for monophonic basses and leads.
    Tones,
    /// Two-band (sub below 180 Hz, top above) WSOLA with independent phase alignment, for mixes.
    Complex,
    /// Complex plus cepstral spectral-envelope correction (`formant_preserve`) after a pitch shift.
    ComplexPro,
}

// ---------------------------------------------------------------------------------------------------------------------
// Resampling
// ---------------------------------------------------------------------------------------------------------------------

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term) = (1.0, 1.0);
    let q = x * x / 4.0;
    for k in 1..60 {
        term *= q / (k * k) as f64;
        sum += term;
        if term < 1e-18 * sum {
            break;
        }
    }
    sum
}

/// The windowed-sinc table: `sinc(t)·kaiser(t/8)` at `t` = 0 … 8 zero crossings, [`KERNEL_RES`] points each (+2 spare).
fn build_kernel() -> Vec<f32> {
    let i0 = bessel_i0(KAISER_BETA);
    (0..KERNEL_ZEROS * KERNEL_RES + 2)
        .map(|i| {
            let t = i as f64 / KERNEL_RES as f64;
            let x = (t / KERNEL_ZEROS as f64).min(1.0);
            let window = bessel_i0(KAISER_BETA * (1.0 - x * x).max(0.0).sqrt()) / i0;
            let sinc = if t == 0.0 { 1.0 } else { (PI * t).sin() / (PI * t) };
            (sinc * window) as f32
        })
        .collect()
}

/// Cubic Hermite interpolation of `get` at the fractional position `pos`.
#[inline]
fn hermite<F: Fn(i64) -> f32>(get: F, pos: f64) -> f32 {
    let i = pos.floor() as i64;
    let t = (pos - i as f64) as f32;
    let (xm1, x0, x1, x2) = (get(i - 1), get(i), get(i + 1), get(i + 2));
    let c1 = 0.5 * (x1 - xm1);
    let c2 = xm1 - 2.5 * x0 + 2.0 * x1 - 0.5 * x2;
    let c3 = 0.5 * (x2 - xm1) + 1.5 * (x0 - x1);
    ((c3 * t + c2) * t + c1) * t + x0
}

/// Band-limited interpolation of `get` at `pos` for a step `q > 1`: a sinc of cutoff `1/q`, Kaiser-windowed, `8·q` samples
/// either side, normalised to unity DC gain.
#[inline]
fn kernel_interp<F: Fn(i64) -> f32>(get: F, pos: f64, q: f64, lut: &[f32]) -> f32 {
    let cutoff = 1.0 / q;
    let half_width = KERNEL_ZEROS as f64 * q;
    let first = (pos - half_width).ceil() as i64;
    let last = (pos + half_width).floor() as i64;
    let (mut acc, mut weights) = (0.0f64, 0.0f64);
    for k in first..=last {
        let x = ((k as f64 - pos) * cutoff).abs();
        let f = x * KERNEL_RES as f64;
        let i = (f as usize).min(KERNEL_ZEROS * KERNEL_RES);
        let w = f64::from(lut[i]) + f64::from(lut[i + 1] - lut[i]) * (f - i as f64).clamp(0.0, 1.0);
        acc += w * f64::from(get(k));
        weights += w;
    }
    if weights.abs() > 1e-9 { (acc / weights) as f32 } else { 0.0 }
}

/// Reads `get` at `pos`, `q` samples per output frame: Hermite up to 1, the anti-aliasing kernel above.
#[inline]
fn resample<F: Fn(i64) -> f32>(get: F, pos: f64, q: f64, lut: &[f32]) -> f32 {
    if q > 1.0001 { kernel_interp(get, pos, q, lut) } else { hermite(get, pos) }
}

// ---------------------------------------------------------------------------------------------------------------------
// The source, its bands and its onsets
// ---------------------------------------------------------------------------------------------------------------------

/// The sample split at [`SPLIT_HZ`] by a Linkwitz-Riley 4th-order crossover.
struct Bands {
    low_l: Vec<f32>,
    low_r: Vec<f32>,
    high_l: Vec<f32>,
    high_r: Vec<f32>,
    low_mono: Vec<f32>,
    high_mono: Vec<f32>,
}

struct Source {
    left: Arc<[f32]>,
    right: Arc<[f32]>,
    rate: f32,
    len: usize,
    mono: Vec<f32>,
    onsets: Vec<usize>,
    bands: Option<Bands>,
}

impl Source {
    fn build(left: Arc<[f32]>, right: Arc<[f32]>, rate: f32) -> Self {
        let clean = |a: Arc<[f32]>| -> Arc<[f32]> {
            if a.iter().all(|v| v.is_finite()) {
                a
            } else {
                a.iter().map(|&v| sanitize(v)).collect::<Vec<f32>>().into()
            }
        };
        let (left, right) = (clean(left), clean(right));
        let len = left.len().min(right.len());
        let mono: Vec<f32> = (0..len).map(|i| 0.5 * (left[i] + right[i])).collect();
        let onsets = detect_onsets(&mono, rate);
        Self {
            left,
            right,
            rate,
            len,
            mono,
            onsets,
            bands: None,
        }
    }

    fn l(&self) -> &[f32] {
        &self.left[..self.len]
    }

    fn r(&self) -> &[f32] {
        &self.right[..self.len]
    }
}

/// One Butterworth 2nd-order state-variable section (`k = √2`), `f64`: low and high pass at once.
struct Section {
    a1: f64,
    a2: f64,
    a3: f64,
    ic1: f64,
    ic2: f64,
}

impl Section {
    fn new(freq: f64, rate: f64) -> Self {
        let g = (PI * freq.min(0.45 * rate) / rate).tan();
        let a1 = 1.0 / (1.0 + g * (g + std::f64::consts::SQRT_2));
        Self {
            a1,
            a2: g * a1,
            a3: g * g * a1,
            ic1: 0.0,
            ic2: 0.0,
        }
    }

    /// (low, high) of `x`.
    fn tick(&mut self, x: f64) -> (f64, f64) {
        let v3 = x - self.ic2;
        let v1 = self.a1 * self.ic1 + self.a2 * v3;
        let v2 = self.ic2 + self.a2 * self.ic1 + self.a3 * v3;
        self.ic1 = 2.0 * v1 - self.ic1;
        self.ic2 = 2.0 * v2 - self.ic2;
        (v2, x - std::f64::consts::SQRT_2 * v1 - v2)
    }
}

/// The LR4 split of `x` into (low, high).
fn split_lr4(x: &[f32], rate: f32) -> (Vec<f32>, Vec<f32>) {
    let rate = f64::from(rate);
    let mut first = Section::new(SPLIT_HZ, rate);
    let mut low = Section::new(SPLIT_HZ, rate);
    let mut high = Section::new(SPLIT_HZ, rate);
    let (mut lo, mut hi) = (Vec::with_capacity(x.len()), Vec::with_capacity(x.len()));
    for &v in x {
        let (l1, h1) = first.tick(f64::from(v));
        lo.push(low.tick(l1).0 as f32);
        hi.push(high.tick(h1).1 as f32);
    }
    (lo, hi)
}

fn build_bands(source: &Source) -> Bands {
    let (low_l, high_l) = split_lr4(source.l(), source.rate);
    let (low_r, high_r) = split_lr4(source.r(), source.rate);
    let mono = |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(x, y)| 0.5 * (x + y)).collect() };
    let low_mono = mono(&low_l, &low_r);
    let high_mono = mono(&high_l, &high_r);
    Bands {
        low_l,
        low_r,
        high_l,
        high_r,
        low_mono,
        high_mono,
    }
}

/// The onset map (see the module docs): always begins with 0, strictly increasing.
fn detect_onsets(mono: &[f32], rate: f32) -> Vec<usize> {
    let rate = f64::from(rate);
    let hp = 1.0 - (-2.0 * PI * 1_500.0 / rate).exp();
    let fast = 1.0 - (-1.0 / (rate * 0.001)).exp();
    let slow = 1.0 - (-1.0 / (rate * 0.020)).exp();
    let gap = (0.080 * rate) as usize;
    let pre = (0.002 * rate) as usize;
    let (mut lp, mut env_fast, mut env_slow) = (0.0f64, 0.0f64, 0.0f64);
    let mut onsets = vec![0usize];
    let mut last = 0usize;
    let mut above = false;
    for (n, &v) in mono.iter().enumerate() {
        let v = f64::from(v);
        lp += (v - lp) * hp;
        let h = (v - lp).abs();
        env_fast += (h - env_fast) * fast;
        env_slow += (h - env_slow) * slow;
        let ratio_db = 20.0 * ((env_fast + 1e-5) / (env_slow + 1e-5)).log10();
        if ratio_db > 9.0 && env_fast > 2e-3 && !above && n >= last + gap {
            let at = n.saturating_sub(pre);
            if at > *onsets.last().unwrap_or(&0) {
                onsets.push(at);
                last = n;
            }
            above = true;
        } else if ratio_db < 4.5 {
            above = false;
        }
    }
    onsets
}

// ---------------------------------------------------------------------------------------------------------------------
// The intermediate stream and its engines
// ---------------------------------------------------------------------------------------------------------------------

/// A stereo ring of the stretched stream, indexed by an absolute sample number (negative reads are silence).
struct Ring {
    l: Vec<f32>,
    r: Vec<f32>,
    mask: i64,
}

impl Ring {
    fn new(size: usize) -> Self {
        let size = size.next_power_of_two();
        Self {
            l: vec![0.0; size],
            r: vec![0.0; size],
            mask: size as i64 - 1,
        }
    }

    fn clear(&mut self) {
        self.l.fill(0.0);
        self.r.fill(0.0);
    }

    #[inline]
    fn get_l(&self, i: i64) -> f32 {
        if i < 0 { 0.0 } else { self.l[(i & self.mask) as usize] }
    }

    #[inline]
    fn get_r(&self, i: i64) -> f32 {
        if i < 0 { 0.0 } else { self.r[(i & self.mask) as usize] }
    }

    #[inline]
    fn add(&mut self, i: i64, l: f32, r: f32) {
        let k = (i & self.mask) as usize;
        self.l[k] += l;
        self.r[k] += r;
    }

    #[inline]
    fn set(&mut self, i: i64, l: f32, r: f32) {
        let k = (i & self.mask) as usize;
        self.l[k] = l;
        self.r[k] = r;
    }

    fn clear_range(&mut self, from: i64, to: i64) {
        for i in from..to {
            self.set(i, 0.0, 0.0);
        }
    }
}

/// A streaming WSOLA time-stretcher over one set of source arrays.
struct Wsola {
    n: usize,
    hs: usize,
    tol: i64,
    stride: usize,
    window: Vec<f32>,
    ring: Ring,
    /// The ring index where the next grain starts, and the end of what is final.
    next_start: i64,
    final_end: i64,
    /// The source start of the previous grain.
    prev: i64,
    /// The nominal source position of the next grain.
    analysis: f64,
    fresh: bool,
}

impl Wsola {
    fn new(rate: f32, frame_ms: f32, tol_ms: f32, stride: usize) -> Self {
        let n = (((frame_ms * 0.001 * rate) as usize / 2) * 2).max(64);
        let window = (0..n)
            .map(|j| (0.5 - 0.5 * (2.0 * PI * j as f64 / n as f64).cos()) as f32)
            .collect();
        Self {
            n,
            hs: n / 2,
            tol: (tol_ms * 0.001 * rate) as i64,
            stride: stride.max(1),
            window,
            ring: Ring::new(8 * n),
            next_start: 0,
            final_end: 0,
            prev: 0,
            analysis: 0.0,
            fresh: true,
        }
    }

    /// Starts a new stream at the source position `source_pos`.
    fn restart(&mut self, source_pos: f64) {
        self.ring.clear();
        self.next_start = 0;
        self.final_end = 0;
        self.prev = 0;
        self.analysis = source_pos;
        self.fresh = true;
    }

    /// The start `c` in `[center − tol, center + tol]` at which a grain best continues the previous one (module docs).
    fn search(&self, mono: &[f32], center: i64) -> i64 {
        let hs = self.hs;
        let max_start = (mono.len() as i64 - self.n as i64).max(0);
        let lo = (center - self.tol).max(0);
        let hi = (center + self.tol).min(max_start);
        if lo > hi {
            return center.clamp(0, max_start);
        }
        let template = self.prev + hs as i64;
        let tol = self.tol.max(1) as f64;
        let mut template_energy = 0.0f64;
        for j in (0..hs).step_by(self.stride) {
            let t = f64::from(at(mono, template + j as i64));
            template_energy += t * t;
        }
        if template_energy < 1e-12 {
            return center.clamp(lo, hi);
        }
        // The NCC over every `step`th sample of the overlap, with a pull towards the nominal position so that ties go
        // to the grain that moves least.
        let score = |c: i64, step: usize| -> f64 {
            let (mut xy, mut xx, mut tt) = (0.0f64, 0.0f64, 0.0f64);
            for j in (0..hs).step_by(step) {
                let t = f64::from(at(mono, template + j as i64));
                let x = f64::from(at(mono, c + j as i64));
                xy += t * x;
                xx += x * x;
                tt += t * t;
            }
            if xx < 1e-12 || tt < 1e-12 {
                -1.0
            } else {
                xy / (xx * tt).sqrt() - 1e-6 * ((c - center).abs() as f64) / tol
            }
        };
        let mut best = lo;
        let mut best_score = f64::NEG_INFINITY;
        for c in (lo..=hi).step_by(self.stride) {
            let s = score(c, self.stride);
            if s > best_score {
                best_score = s;
                best = c;
            }
        }
        let fine = (self.stride / 2).max(1);
        let reach = self.stride as i64;
        let mut refined = best;
        let mut refined_score = f64::NEG_INFINITY;
        for c in (best - reach).max(lo)..=(best + reach).min(hi) {
            let s = score(c, fine);
            if s > refined_score {
                refined_score = s;
                refined = c;
            }
        }
        refined
    }

    /// Adds grains until everything before `until` is final.
    fn ensure(&mut self, until: i64, src_l: &[f32], src_r: &[f32], mono: &[f32], s: f64) {
        let hop = self.hs as f64 / s;
        while self.final_end < until {
            let start = self.next_start;
            let center = self.analysis.round() as i64;
            let c = if self.fresh { center } else { self.search(mono, center) };
            // The second half of this grain is the first to touch the ring there.
            self.ring.clear_range(start + self.hs as i64, start + self.n as i64);
            for j in 0..self.n {
                let w = if self.fresh && j < self.hs { 1.0 } else { self.window[j] };
                let k = c + j as i64;
                self.ring.add(start + j as i64, at(src_l, k) * w, at(src_r, k) * w);
            }
            self.prev = c;
            self.fresh = false;
            self.analysis += hop;
            self.next_start = start + self.hs as i64;
            self.final_end = self.next_start;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BeatPhase {
    Natural,
    Cross,
    Loop,
    Silent,
}

/// The Beats engine: segments between onsets at their own speed, looped and faded or cut to fill their slots.
struct Beats {
    ring: Ring,
    written: i64,
    seg: usize,
    done: bool,
    carry: f64,
    // The current segment.
    t: i64,
    alloc: i64,
    natural: i64,
    ext: i64,
    fade: i64,
    read: i64,
    trigger: i64,
    loop_start: i64,
    xf: usize,
    cross_j: usize,
    phase: BeatPhase,
    loop_max: i64,
    fade_max: i64,
}

impl Beats {
    fn new(rate: f32) -> Self {
        Self {
            ring: Ring::new(1 << 16),
            written: 0,
            seg: 0,
            done: true,
            carry: 0.0,
            t: 0,
            alloc: 0,
            natural: 0,
            ext: 1,
            fade: 0,
            read: 0,
            trigger: 0,
            loop_start: 0,
            xf: 0,
            cross_j: 0,
            phase: BeatPhase::Silent,
            loop_max: (0.080 * rate) as i64,
            fade_max: (0.002 * rate) as i64,
        }
    }

    /// Starts at the source position `from`, inside the segment that contains it.
    fn restart(&mut self, onsets: &[usize], len: usize, from: f64, s: f64) {
        self.ring.clear();
        self.written = 0;
        self.carry = 0.0;
        self.done = from >= len as f64 || onsets.is_empty();
        if self.done {
            return;
        }
        self.seg = onsets.partition_point(|&o| (o as f64) <= from).saturating_sub(1);
        let start = from.round() as i64;
        let end = onsets.get(self.seg + 1).copied().unwrap_or(len) as i64;
        self.begin_segment(start, end.max(start), s);
    }

    fn begin_segment(&mut self, start: i64, end: i64, s: f64) {
        let natural = end - start;
        let wanted = natural as f64 * s + self.carry;
        self.alloc = wanted.floor() as i64;
        self.carry = wanted - self.alloc as f64;
        let loop_len = natural.min(self.loop_max);
        self.xf = if natural >= 64 { (loop_len / 4) as usize } else { 0 };
        self.loop_start = end - loop_len;
        self.trigger = if self.xf > 0 { end - self.xf as i64 } else { end };
        self.natural = natural;
        self.ext = (self.alloc - natural).max(1);
        self.fade = (self.alloc / 4).min(self.fade_max);
        self.read = start;
        self.phase = BeatPhase::Natural;
        self.cross_j = 0;
        self.t = 0;
    }

    fn next_sample(&mut self, src_l: &[f32], src_r: &[f32], onsets: &[usize], len: usize, s: f64) -> (f32, f32) {
        while !self.done && self.t >= self.alloc {
            self.seg += 1;
            if self.seg >= onsets.len() {
                self.done = true;
            } else {
                let start = onsets[self.seg] as i64;
                let end = onsets.get(self.seg + 1).copied().unwrap_or(len) as i64;
                self.begin_segment(start, end.max(start), s);
            }
        }
        if self.done {
            return (0.0, 0.0);
        }
        let (mut l, mut r) = (0.0f32, 0.0f32);
        match self.phase {
            BeatPhase::Natural => {
                l = at(src_l, self.read);
                r = at(src_r, self.read);
                self.read += 1;
                if self.read >= self.trigger {
                    self.phase = if self.xf > 0 { BeatPhase::Cross } else { BeatPhase::Silent };
                    self.cross_j = 0;
                }
            }
            BeatPhase::Cross => {
                let w = (self.cross_j + 1) as f32 / (self.xf + 1) as f32;
                let incoming = self.loop_start + self.cross_j as i64;
                l = at(src_l, self.read) * (1.0 - w) + at(src_l, incoming) * w;
                r = at(src_r, self.read) * (1.0 - w) + at(src_r, incoming) * w;
                self.read += 1;
                self.cross_j += 1;
                if self.cross_j >= self.xf {
                    self.read = self.loop_start + self.xf as i64;
                    self.phase = BeatPhase::Loop;
                }
            }
            BeatPhase::Loop => {
                l = at(src_l, self.read);
                r = at(src_r, self.read);
                self.read += 1;
                if self.read >= self.trigger {
                    self.phase = BeatPhase::Cross;
                    self.cross_j = 0;
                }
            }
            BeatPhase::Silent => {}
        }
        // The tail fades by 24 dB over the extra time, and the slot ends with a short fade-out.
        let mut g = 1.0f32;
        if self.t >= self.natural {
            let x = ((self.t - self.natural) as f64 / self.ext as f64).min(1.0);
            g *= 10f64.powf(-1.2 * x) as f32;
        }
        if self.fade > 0 && self.t >= self.alloc - self.fade {
            g *= (self.alloc - self.t) as f32 / self.fade as f32;
        }
        self.t += 1;
        (l * g, r * g)
    }

    fn ensure(&mut self, until: i64, src_l: &[f32], src_r: &[f32], onsets: &[usize], len: usize, s: f64) {
        while self.written < until {
            let (l, r) = self.next_sample(src_l, src_r, onsets, len, s);
            self.ring.set(self.written, l, r);
            self.written += 1;
        }
    }
}

struct Engines {
    tones: Wsola,
    low: Wsola,
    high: Wsola,
    beats: Beats,
}

impl Engines {
    fn new(rate: f32) -> Self {
        let stride = |div: f32| ((rate / div) as usize).max(1);
        Self {
            tones: Wsola::new(rate, 35.0, 12.0, stride(12_000.0)),
            low: Wsola::new(rate, 100.0, 25.0, stride(6_000.0)),
            high: Wsola::new(rate, 30.0, 10.0, stride(12_000.0)),
            beats: Beats::new(rate),
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The formant corrector
// ---------------------------------------------------------------------------------------------------------------------

/// An in-place radix-2 FFT with precomputed twiddles.
struct Fft {
    n: usize,
    cos: Vec<f64>,
    sin: Vec<f64>,
    rev: Vec<u32>,
}

impl Fft {
    fn new(n: usize) -> Self {
        let bits = n.trailing_zeros();
        Self {
            n,
            cos: (0..n / 2).map(|k| (2.0 * PI * k as f64 / n as f64).cos()).collect(),
            sin: (0..n / 2).map(|k| (2.0 * PI * k as f64 / n as f64).sin()).collect(),
            rev: (0..n).map(|i| (i.reverse_bits() >> (usize::BITS - bits)) as u32).collect(),
        }
    }

    /// The transform of (`re`, `im`) in place; the inverse is scaled by 1/n.
    fn run(&self, re: &mut [f64], im: &mut [f64], inverse: bool) {
        let n = self.n;
        for i in 0..n {
            let j = self.rev[i] as usize;
            if j > i {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= n {
            let half = len / 2;
            let step = n / len;
            let mut start = 0;
            while start < n {
                for k in 0..half {
                    let wr = self.cos[k * step];
                    let wi = if inverse { self.sin[k * step] } else { -self.sin[k * step] };
                    let (a, b) = (start + k, start + k + half);
                    let tr = re[b] * wr - im[b] * wi;
                    let ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
                start += len;
            }
            len *= 2;
        }
        if inverse {
            let scale = 1.0 / n as f64;
            for i in 0..n {
                re[i] *= scale;
                im[i] *= scale;
            }
        }
    }
}

/// The STFT formant corrector of one frame size (see the module docs).
struct FormantCore {
    n: usize,
    hop: usize,
    fft: Fft,
    window: Vec<f64>,
    input: [Vec<f32>; 2],
    ola: [Vec<f64>; 2],
    count: usize,
    re: Vec<f64>,
    im: Vec<f64>,
    cre: Vec<f64>,
    cim: Vec<f64>,
    env: Vec<f64>,
    lifter: Vec<f64>,
}

/// The sum of the squared Hann windows at a hop of N/4.
const OLA_NORM: f64 = 1.0 / 1.5;

impl FormantCore {
    fn new(n: usize) -> Self {
        let window = (0..n).map(|j| 0.5 - 0.5 * (2.0 * PI * j as f64 / n as f64).cos()).collect();
        let mut core = Self {
            n,
            hop: n / 4,
            fft: Fft::new(n),
            window,
            input: [vec![0.0; n], vec![0.0; n]],
            ola: [vec![0.0; n], vec![0.0; n]],
            count: 0,
            re: vec![0.0; n],
            im: vec![0.0; n],
            cre: vec![0.0; n],
            cim: vec![0.0; n],
            env: vec![0.0; n / 2 + 1],
            lifter: vec![0.0; n],
        };
        core.set_lifter(48_000.0);
        core
    }

    fn reset(&mut self) {
        for ch in 0..2 {
            self.input[ch].fill(0.0);
            self.ola[ch].fill(0.0);
        }
        self.count = 0;
    }

    /// The cepstral lifter: the first ~1 ms of quefrency, cosine-tapered.
    fn set_lifter(&mut self, rate: f32) {
        let len = ((rate / 1_000.0) as usize).clamp(8, self.n / 4);
        self.lifter.fill(0.0);
        self.lifter[0] = 1.0;
        for q in 1..len {
            let w = 0.5 + 0.5 * (PI * q as f64 / len as f64).cos();
            self.lifter[q] = w;
            self.lifter[self.n - q] = w;
        }
    }

    /// One stereo frame in; the frame `n` frames earlier, corrected, out.
    fn push(&mut self, l: f32, r: f32, pitch: f64, amount: f64) -> (f32, f32) {
        let slot = self.count % self.n;
        let out = (self.ola[0][slot] as f32, self.ola[1][slot] as f32);
        self.ola[0][slot] = 0.0;
        self.ola[1][slot] = 0.0;
        self.input[0][slot] = l;
        self.input[1][slot] = r;
        self.count += 1;
        if self.count % self.hop == 0 {
            for ch in 0..2 {
                self.frame(ch, pitch, amount);
            }
        }
        out
    }

    fn frame(&mut self, ch: usize, pitch: f64, amount: f64) {
        let n = self.n;
        let half = n / 2;
        // The oldest sample of the frame is at slot `count % n`.
        for j in 0..n {
            self.re[j] = f64::from(self.input[ch][(self.count + j) % n]) * self.window[j];
            self.im[j] = 0.0;
        }
        if amount < 1e-4 || (pitch - 1.0).abs() < 1e-4 {
            // No correction: the frame goes back as it is (FFT and inverse FFT cancel).
            for j in 0..n {
                self.ola[ch][(self.count + j) % n] += self.re[j] * self.window[j] * OLA_NORM;
            }
            return;
        }
        self.fft.run(&mut self.re, &mut self.im, false);
        // The cepstrum of the log magnitude, liftered, and back: the smooth log envelope.
        for k in 0..=half {
            let magnitude = (self.re[k] * self.re[k] + self.im[k] * self.im[k]).sqrt() + 1e-9;
            let log = magnitude.ln();
            self.cre[k] = log;
            if k > 0 && k < half {
                self.cre[n - k] = log;
            }
        }
        self.cim.fill(0.0);
        self.fft.run(&mut self.cre, &mut self.cim, true);
        for q in 0..n {
            self.cre[q] *= self.lifter[q];
            self.cim[q] = 0.0;
        }
        self.fft.run(&mut self.cre, &mut self.cim, false);
        for k in 0..=half {
            self.env[k] = self.cre[k];
        }
        // G(f) = (E(p·f)/E(f))^a, limited, applied to the bin and its mirror.
        for k in 0..=half {
            let at = (k as f64 * pitch).min(half as f64);
            let i = at as usize;
            let shifted = if i >= half {
                self.env[half]
            } else {
                let fr = at - i as f64;
                self.env[i] * (1.0 - fr) + self.env[i + 1] * fr
            };
            let gain = (amount * (shifted - self.env[k])).clamp(-FORMANT_CLAMP_LN, FORMANT_CLAMP_LN).exp();
            self.re[k] *= gain;
            self.im[k] *= gain;
            if k > 0 && k < half {
                self.re[n - k] *= gain;
                self.im[n - k] *= gain;
            }
        }
        self.fft.run(&mut self.re, &mut self.im, true);
        for j in 0..n {
            self.ola[ch][(self.count + j) % n] += self.re[j] * self.window[j] * OLA_NORM;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The engine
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

    fn step(&mut self, coef: f32) {
        let d = self.target - self.value;
        if d.abs() < 1e-6 {
            self.value = self.target;
        } else {
            self.value += d * coef;
        }
    }
}

pub struct DewWarp {
    mode: WarpMode,
    ratio: Smoothed,
    semitones: Smoothed,
    formant: f32,
    source: Option<Source>,
    engines: Option<Engines>,
    kernel: Vec<f32>,
    cores: [FormantCore; 2],
    core: usize,

    out_rate: f32,
    smooth_coef: f32,
    running: bool,
    finished: bool,
    /// Frames still to render after the source's end (ComplexPro's latency), or -1.
    drain: i64,
    block_pos: usize,

    /// The source position of the next output frame.
    play_pos: f64,
    /// The position in the stretched stream (stage 2).
    rpos: f64,
    /// Source frames per output frame; the resampler's step; the stretch of stage 1; the pitch ratio.
    tempo: f64,
    step: f64,
    stretch: f64,
    pitch: f64,

    ghost_l: [f32; GHOST_LEN],
    ghost_r: [f32; GHOST_LEN],
    ghost_len: usize,
    ghost_pos: usize,
}

impl DewWarp {
    /// A new engine for an output of `output_sample_rate` (the rate each `process_block` is given overrides it). No
    /// sample is loaded yet; the default mode is [`WarpMode::Tones`].
    pub fn new(output_sample_rate: f32) -> Self {
        let mut warp = Self {
            mode: WarpMode::Tones,
            ratio: Smoothed::new(1.0),
            semitones: Smoothed::new(0.0),
            formant: 0.0,
            source: None,
            engines: None,
            kernel: build_kernel(),
            cores: [FormantCore::new(2048), FormantCore::new(4096)],
            core: 0,
            out_rate: 48_000.0,
            smooth_coef: 0.0,
            running: false,
            finished: true,
            drain: -1,
            block_pos: 0,
            play_pos: 0.0,
            rpos: 0.0,
            tempo: 1.0,
            step: 1.0,
            stretch: 1.0,
            pitch: 1.0,
            ghost_l: [0.0; GHOST_LEN],
            ghost_r: [0.0; GHOST_LEN],
            ghost_len: 0,
            ghost_pos: 0,
        };
        warp.apply_output_rate(valid_rate(output_sample_rate));
        warp
    }

    fn apply_output_rate(&mut self, rate: f32) {
        self.out_rate = rate;
        self.smooth_coef = 1.0 - (-(CONTROL_BLOCK as f32) / (rate * 0.010)).exp();
        self.core = if rate <= 64_000.0 { 0 } else { 1 };
        for core in &mut self.cores {
            core.set_lifter(rate);
        }
        self.block_pos = 0;
    }

    // ---- loading ------------------------------------------------------------------------------------------------

    /// Loads a stereo sample (`source_sample_rate` Hz). Allocates: the engines' buffers, the onset map, and, in
    /// Complex or ComplexPro, the band split. Playback restarts at frame 0.
    pub fn load(&mut self, left: Arc<[f32]>, right: Arc<[f32]>, source_sample_rate: f32) {
        let rate = valid_rate(source_sample_rate);
        self.source = Some(Source::build(left, right, rate));
        self.engines = Some(Engines::new(rate));
        if matches!(self.mode, WarpMode::Complex | WarpMode::ComplexPro) {
            self.prepare_bands();
        }
        self.ghost_len = 0;
        self.reposition(0.0);
    }

    /// Loads a sample from slices (copied).
    pub fn load_slices(&mut self, left: &[f32], right: &[f32], source_sample_rate: f32) {
        self.load(Arc::from(left), Arc::from(right), source_sample_rate);
    }

    /// Makes the Complex modes' band split if it is not there yet. Called by [`Self::load`] and [`Self::set_mode`] when
    /// they need it; call it from a non-audio thread to keep the first switch to Complex off the audio thread.
    pub fn prepare_bands(&mut self) {
        if let Some(source) = self.source.as_mut() {
            if source.bands.is_none() {
                source.bands = Some(build_bands(source));
            }
        }
    }

    /// Length of the loaded sample in frames (0 before [`Self::load`]).
    pub fn source_frames(&self) -> usize {
        self.source.as_ref().map_or(0, |s| s.len)
    }

    // ---- parameters --------------------------------------------------------------------------------------------

    pub fn mode(&self) -> WarpMode {
        self.mode
    }

    /// Switches the mode at the current position; the old sound is faded out over 512 frames. The first switch to
    /// Complex or ComplexPro allocates the band split (see [`Self::prepare_bands`]).
    pub fn set_mode(&mut self, mode: WarpMode) {
        if mode == self.mode {
            return;
        }
        self.capture_ghost();
        self.mode = mode;
        if matches!(mode, WarpMode::Complex | WarpMode::ComplexPro) {
            self.prepare_bands();
        }
        if mode == WarpMode::ComplexPro {
            self.cores[self.core].reset();
        }
        let here = self.play_pos;
        self.reposition(here);
    }

    /// The stretch ratio, 0.25 … 4: 1 is the original tempo, 2 twice as long. Out-of-range values are clamped, NaN is
    /// ignored. In [`WarpMode::RePitch`] it also sets the pitch (speed is `1/ratio`).
    pub fn set_stretch_ratio(&mut self, ratio: f32) {
        if ratio.is_finite() {
            self.ratio.target = ratio.clamp(MIN_RATIO, MAX_RATIO);
            if !self.running {
                self.ratio.value = self.ratio.target;
            }
        }
    }

    /// The transposition, −24 … +24 semitones, independent of the stretch ratio in every mode but
    /// [`WarpMode::RePitch`], where it multiplies the speed.
    pub fn set_pitch_semitones(&mut self, semitones: f32) {
        if semitones.is_finite() {
            self.semitones.target = semitones.clamp(-MAX_SEMITONES, MAX_SEMITONES);
            if !self.running {
                self.semitones.value = self.semitones.target;
            }
        }
    }

    /// How much of the spectral envelope [`WarpMode::ComplexPro`] holds in place against a pitch shift, 0..=1.
    pub fn set_formant_preserve(&mut self, amount: f32) {
        if amount.is_finite() {
            self.formant = amount.clamp(0.0, 1.0);
        }
    }

    /// The source position (in source frames) of the next output frame.
    pub fn position(&self) -> f64 {
        self.play_pos
    }

    /// Whether the end of the sample has been reached.
    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Frames by which the output lags the source position: ComplexPro's corrector window, 0 in the other modes.
    pub fn latency_frames(&self) -> usize {
        if self.mode == WarpMode::ComplexPro { self.cores[self.core].n } else { 0 }
    }

    // ---- seeking ------------------------------------------------------------------------------------------------

    /// Jumps to `source_frame` (clamped to the sample); the old sound is faded out over 512 frames, so there is no
    /// click. Does not allocate.
    pub fn seek(&mut self, source_frame: f64) {
        if !source_frame.is_finite() {
            return;
        }
        self.capture_ghost();
        self.reposition(source_frame);
    }

    /// Renders the next [`GHOST_LEN`] frames of the present sound into the ghost buffer, to be faded out.
    fn capture_ghost(&mut self) {
        self.ghost_len = 0;
        if !self.running || self.finished || self.source.is_none() || self.mode == WarpMode::ComplexPro {
            return;
        }
        for i in 0..GHOST_LEN {
            let (l, r) = self.render_frame();
            self.ghost_l[i] = l;
            self.ghost_r[i] = r;
        }
        self.ghost_len = GHOST_LEN;
        self.ghost_pos = 0;
    }

    fn reposition(&mut self, frame: f64) {
        let (len, done) = match self.source.as_ref() {
            Some(s) => (s.len as f64, false),
            None => (0.0, true),
        };
        if done {
            return;
        }
        let f = frame.clamp(0.0, len);
        self.play_pos = f;
        self.rpos = 0.0;
        self.finished = f >= len;
        self.drain = -1;
        self.block_pos = 0;
        if let (Some(source), Some(engines)) = (self.source.as_ref(), self.engines.as_mut()) {
            engines.tones.restart(f);
            engines.low.restart(f);
            engines.high.restart(f);
            engines.beats.restart(&source.onsets, source.len, f, self.stretch);
        }
    }

    // ---- rendering ----------------------------------------------------------------------------------------------

    /// Once per block: the smoothed ratio and pitch, and the rates they make.
    fn update_block(&mut self) {
        let c = self.smooth_coef;
        self.ratio.step(c);
        self.semitones.step(c);
        let ratio = f64::from(self.ratio.value).clamp(f64::from(MIN_RATIO), f64::from(MAX_RATIO));
        let pitch = (f64::from(self.semitones.value) / 12.0).exp2();
        let rate_ratio = self.source.as_ref().map_or(1.0, |s| f64::from(s.rate) / f64::from(self.out_rate));
        self.pitch = pitch;
        if self.mode == WarpMode::RePitch {
            self.tempo = (rate_ratio * pitch / ratio).clamp(1.0 / MAX_STEP, MAX_STEP);
            self.step = self.tempo;
        } else {
            self.tempo = rate_ratio / ratio;
            self.step = (pitch * rate_ratio).clamp(1.0 / MAX_STEP, MAX_STEP);
            self.stretch = (pitch * ratio).clamp(1.0 / 16.0, 16.0);
        }
    }

    /// One output frame of the present mode (and the corrector, in ComplexPro), advancing the position.
    fn render_frame(&mut self) -> (f32, f32) {
        if self.block_pos == 0 {
            self.update_block();
        }
        self.block_pos += 1;
        if self.block_pos == CONTROL_BLOCK {
            self.block_pos = 0;
        }
        let (l, r) = self.render_core();
        let (l, r) = if self.mode == WarpMode::ComplexPro {
            let (pitch, amount) = (self.pitch, f64::from(self.formant));
            self.cores[self.core].push(l, r, pitch, amount)
        } else {
            (l, r)
        };
        self.play_pos += self.tempo;
        let len = self.source.as_ref().map_or(0.0, |s| s.len as f64);
        if self.play_pos >= len {
            if self.mode == WarpMode::ComplexPro {
                if self.drain < 0 {
                    self.drain = self.cores[self.core].n as i64;
                }
                if self.drain == 0 {
                    self.finished = true;
                } else {
                    self.drain -= 1;
                }
            } else {
                self.finished = true;
            }
        }
        (l, r)
    }

    /// Stage 2 (or the whole of RePitch): the resampled sample at the present position.
    fn render_core(&mut self) -> (f32, f32) {
        let Some(source) = self.source.as_ref() else {
            return (0.0, 0.0);
        };
        let Some(engines) = self.engines.as_mut() else {
            return (0.0, 0.0);
        };
        let (q, s) = (self.step, self.stretch);
        let ahead = if q > 1.0 { KERNEL_ZEROS as f64 * q } else { 2.0 } + 2.0;
        let need = (self.rpos + ahead).ceil() as i64 + 1;
        let pos = self.rpos;
        let lut = &self.kernel[..];
        let mode = if matches!(self.mode, WarpMode::Complex | WarpMode::ComplexPro) && source.bands.is_none() {
            WarpMode::Tones
        } else {
            self.mode
        };
        let out = match mode {
            WarpMode::RePitch => {
                let (l, r) = (source.l(), source.r());
                let p = self.play_pos;
                (resample(|i| at(l, i), p, q, lut), resample(|i| at(r, i), p, q, lut))
            }
            WarpMode::Beats => {
                engines.beats.ensure(need, source.l(), source.r(), &source.onsets, source.len, s);
                let ring = &engines.beats.ring;
                (resample(|i| ring.get_l(i), pos, q, lut), resample(|i| ring.get_r(i), pos, q, lut))
            }
            WarpMode::Tones => {
                engines.tones.ensure(need, source.l(), source.r(), &source.mono, s);
                let ring = &engines.tones.ring;
                (resample(|i| ring.get_l(i), pos, q, lut), resample(|i| ring.get_r(i), pos, q, lut))
            }
            WarpMode::Complex | WarpMode::ComplexPro => {
                let Some(bands) = source.bands.as_ref() else {
                    return (0.0, 0.0);
                };
                engines.low.ensure(need, &bands.low_l, &bands.low_r, &bands.low_mono, s);
                engines.high.ensure(need, &bands.high_l, &bands.high_r, &bands.high_mono, s);
                let (low, high) = (&engines.low.ring, &engines.high.ring);
                (
                    resample(|i| low.get_l(i) + high.get_l(i), pos, q, lut),
                    resample(|i| low.get_r(i) + high.get_r(i), pos, q, lut),
                )
            }
        };
        if self.mode != WarpMode::RePitch {
            self.rpos += q;
        }
        out
    }

    /// Renders the next `out_l.len()` frames at `output_sample_rate` into `out_l` and `out_r` (the shorter of the two),
    /// and returns how many frames came from the sample: less than the block length only at the end of the sample,
    /// where the rest of the block is zeros. Does not allocate or lock.
    pub fn process_block(&mut self, out_l: &mut [f32], out_r: &mut [f32], output_sample_rate: f32) -> usize {
        let n = out_l.len().min(out_r.len());
        let rate = valid_rate(output_sample_rate);
        if rate != self.out_rate {
            self.apply_output_rate(rate);
        }
        if self.source.is_none() {
            out_l.fill(0.0);
            out_r.fill(0.0);
            return 0;
        }
        self.running = true;
        let mut produced = 0;
        for i in 0..n {
            if self.finished {
                out_l[i] = 0.0;
                out_r[i] = 0.0;
                continue;
            }
            let (mut l, mut r) = self.render_frame();
            if self.ghost_pos < self.ghost_len {
                // The old sound fades out as the new one fades in.
                let w = (self.ghost_pos as f32 + 0.5) / self.ghost_len as f32;
                l = l * w + self.ghost_l[self.ghost_pos] * (1.0 - w);
                r = r * w + self.ghost_r[self.ghost_pos] * (1.0 - w);
                self.ghost_pos += 1;
            }
            out_l[i] = flush(sanitize(l));
            out_r[i] = flush(sanitize(r));
            produced += 1;
        }
        for i in n..out_l.len() {
            out_l[i] = 0.0;
        }
        for i in n..out_r.len() {
            out_r[i] = 0.0;
        }
        produced
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    const FS: f32 = 48_000.0;

    fn sine(freq: f32, seconds: f32, rate: f32, amp: f32) -> Arc<[f32]> {
        (0..(seconds * rate) as usize)
            .map(|i| amp * (TAU * freq * i as f32 / rate).sin())
            .collect::<Vec<f32>>()
            .into()
    }

    fn loaded(left: Arc<[f32]>, rate: f32, mode: WarpMode) -> DewWarp {
        let mut w = DewWarp::new(FS);
        w.set_mode(mode);
        w.load(left.clone(), left, rate);
        w
    }

    /// Renders everything the sample has, in blocks of 256, returning the left channel and the frames produced.
    fn render_all(w: &mut DewWarp, out_rate: f32) -> (Vec<f32>, usize) {
        let (mut out, mut produced) = (Vec::new(), 0usize);
        let mut l = [0.0f32; 256];
        let mut r = [0.0f32; 256];
        for _ in 0..4_000 {
            let n = w.process_block(&mut l, &mut r, out_rate);
            out.extend_from_slice(&l[..n]);
            produced += n;
            if n < 256 {
                break;
            }
        }
        (out, produced)
    }

    fn zero_crossing_freq(x: &[f32], rate: f32) -> f32 {
        let crossings = x.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count();
        crossings as f32 * rate / x.len() as f32
    }

    /// The Goertzel power of `x` at `freq`.
    fn tone_power(x: &[f32], freq: f32, rate: f32) -> f64 {
        let w = f64::from(TAU * freq / rate);
        let (mut re, mut im) = (0.0f64, 0.0f64);
        for (i, &v) in x.iter().enumerate() {
            re += f64::from(v) * (w * i as f64).cos();
            im -= f64::from(v) * (w * i as f64).sin();
        }
        (re * re + im * im) / (x.len() as f64).powi(2)
    }

    fn middle(x: &[f32], rate: f32) -> &[f32] {
        let margin = (0.3 * rate) as usize;
        &x[margin..x.len() - margin]
    }

    #[test]
    fn the_fft_is_a_transform() {
        let fft = Fft::new(1024);
        let (mut re, mut im): (Vec<f64>, Vec<f64>) = ((0..1024).map(|i| (i as f64 * 0.37).sin() + 0.2).collect(), vec![0.0; 1024]);
        let original = re.clone();
        fft.run(&mut re, &mut im, false);
        // A sine of 100 cycles has its energy in bin 100.
        let mut tone: Vec<f64> = (0..1024).map(|i| (2.0 * PI * 100.0 * i as f64 / 1024.0).sin()).collect();
        let mut zeros = vec![0.0; 1024];
        fft.run(&mut tone, &mut zeros, false);
        let peak = (0..512).max_by(|&a, &b| (tone[a].powi(2) + zeros[a].powi(2)).total_cmp(&(tone[b].powi(2) + zeros[b].powi(2)))).unwrap();
        assert_eq!(peak, 100);
        fft.run(&mut re, &mut im, true);
        for (a, b) in re.iter().zip(&original) {
            assert!((a - b).abs() < 1e-10);
        }
    }

    #[test]
    fn the_resampler_follows_the_step_and_filters_before_it_decimates() {
        let lut = build_kernel();
        // Hermite at whole positions is the sample itself.
        let x: Vec<f32> = (0..100).map(|i| (i as f32 * 0.3).sin()).collect();
        for i in 5..90 {
            assert_eq!(resample(|k| at(&x, k), i as f64, 1.0, &lut), x[i]);
        }
        // At a step of 4 a 15 kHz tone (which would fold to 12 kHz) is removed and a 1 kHz tone is not.
        let rate = 48_000.0;
        let high = sine(15_000.0, 0.5, rate, 0.5);
        let low = sine(1_000.0, 0.5, rate, 0.5);
        let read = |src: &[f32]| -> Vec<f32> { (200..4_000).map(|n| resample(|k| at(src, k), n as f64 * 4.0, 4.0, &lut)).collect() };
        let (h, l) = (read(&high), read(&low));
        let rms = |v: &[f32]| (v.iter().map(|a| a * a).sum::<f32>() / v.len() as f32).sqrt();
        assert!(rms(&h) < 0.005, "{}", rms(&h));
        assert!((rms(&l) / (0.5 / std::f32::consts::SQRT_2) - 1.0).abs() < 0.03, "{}", rms(&l));
        // Unity DC gain.
        let dc = vec![1.0f32; 4_000];
        assert!((resample(|k| at(&dc, k), 2_000.0, 3.0, &lut) - 1.0).abs() < 1e-4);
    }

    #[test]
    fn the_search_lands_on_the_period() {
        // A 480 Hz tone has a period of 100 samples: the best continuation is a whole number of periods on.
        let tone = sine(480.0, 1.0, FS, 0.5);
        let mut wsola = Wsola::new(FS, 35.0, 12.0, 4);
        let hs = wsola.hs as i64;
        wsola.prev = 3_000;
        let natural = wsola.prev + hs;
        for offset in [-37i64, 0, 23, 61, -90] {
            let c = wsola.search(&tone, natural + offset);
            let wanted = natural + 100 * ((offset as f64 / 100.0).round() as i64);
            assert_eq!(c, wanted, "offset {offset}");
        }
    }

    #[test]
    fn repitch_changes_pitch_and_duration_together() {
        let src = sine(440.0, 2.0, FS, 0.5);
        let mut w = loaded(src.clone(), FS, WarpMode::RePitch);
        w.set_stretch_ratio(2.0);
        let (y, produced) = render_all(&mut w, FS);
        assert!((produced as i64 - 192_000).abs() <= 2, "{produced}");
        assert!((zero_crossing_freq(middle(&y, FS), FS) / 220.0 - 1.0).abs() < 0.005);
        // +12 semitones is twice the speed.
        let mut w = loaded(src, FS, WarpMode::RePitch);
        w.set_pitch_semitones(12.0);
        let (y, produced) = render_all(&mut w, FS);
        assert!((produced as i64 - 48_000).abs() <= 2, "{produced}");
        assert!((zero_crossing_freq(&y[2_000..y.len() - 2_000], FS) / 880.0 - 1.0).abs() < 0.005);
    }

    #[test]
    fn tones_stretches_without_changing_the_pitch() {
        let src = sine(440.0, 2.0, FS, 0.5);
        for (ratio, length) in [(1.5, 144_000), (0.5, 48_000), (2.0, 192_000)] {
            let mut w = loaded(src.clone(), FS, WarpMode::Tones);
            w.set_stretch_ratio(ratio);
            let (y, produced) = render_all(&mut w, FS);
            assert!((produced as i64 - length).abs() <= 2, "ratio {ratio}: {produced}");
            let f = zero_crossing_freq(middle(&y, FS), FS);
            assert!((f / 440.0 - 1.0).abs() < 0.01, "ratio {ratio}: {f}");
            let peak = middle(&y, FS).iter().fold(0.0f32, |p, v| p.max(v.abs()));
            assert!(peak < 0.56 && peak > 0.44, "ratio {ratio}: peak {peak}");
        }
    }

    #[test]
    fn tones_shifts_the_pitch_without_changing_the_length() {
        let src = sine(440.0, 2.0, FS, 0.5);
        for st in [7.0f32, -12.0, 24.0, -24.0] {
            let mut w = loaded(src.clone(), FS, WarpMode::Tones);
            w.set_pitch_semitones(st);
            let (y, produced) = render_all(&mut w, FS);
            assert!((produced as i64 - 96_000).abs() <= 2, "{st}: {produced}");
            let f = zero_crossing_freq(middle(&y, FS), FS);
            let want = 440.0 * 2f32.powf(st / 12.0);
            assert!((f / want - 1.0).abs() < 0.01, "{st} st: {f} vs {want}");
        }
        // Both together: slower and lower, independently.
        let mut w = loaded(src, FS, WarpMode::Tones);
        w.set_pitch_semitones(-12.0);
        w.set_stretch_ratio(2.0);
        let (y, produced) = render_all(&mut w, FS);
        assert!((produced as i64 - 192_000).abs() <= 2);
        assert!((zero_crossing_freq(middle(&y, FS), FS) / 220.0 - 1.0).abs() < 0.01);
    }

    #[test]
    fn unity_tones_returns_the_source_sample_for_sample() {
        let src: Arc<[f32]> = (0..48_000)
            .map(|i| {
                let t = i as f32 / FS;
                0.3 * (TAU * 220.0 * t).sin() + 0.2 * (TAU * 330.0 * t).sin() + 0.1 * (TAU * 550.0 * t).sin()
            })
            .collect::<Vec<f32>>()
            .into();
        let mut w = loaded(src.clone(), FS, WarpMode::Tones);
        let (y, produced) = render_all(&mut w, FS);
        assert_eq!(produced, 48_000);
        for i in 0..45_000 {
            assert!((y[i] - src[i]).abs() < 1e-4, "frame {i}: {} vs {}", y[i], src[i]);
        }
    }

    #[test]
    fn complex_keeps_a_bass_and_a_high_tone_both_in_tune() {
        let (bass, high) = (sine(45.0, 3.0, FS, 0.4), sine(2_200.0, 3.0, FS, 0.3));
        let mix: Arc<[f32]> = bass.iter().zip(high.iter()).map(|(a, b)| a + b).collect::<Vec<f32>>().into();
        for mode in [WarpMode::Complex, WarpMode::ComplexPro] {
            let mut w = loaded(mix.clone(), FS, mode);
            w.set_stretch_ratio(1.7);
            w.set_pitch_semitones(5.0);
            let (y, produced) = render_all(&mut w, FS);
            let expected = (3.0 * FS * 1.7) as i64 + w.latency_frames() as i64;
            assert!((produced as i64 - expected).abs() <= 2, "{mode:?}: {produced} vs {expected}");
            let seg = &y[2 * FS as usize..4 * FS as usize];
            let p = 2f32.powf(5.0 / 12.0);
            for (freq, original) in [(45.0 * p, 45.0), (2_200.0 * p, 2_200.0)] {
                let (right, wrong) = (tone_power(seg, freq, FS), tone_power(seg, original, FS));
                assert!(right > 20.0 * wrong, "{mode:?} {freq}: {right} vs {wrong}");
            }
        }
    }

    /// A synthetic voiced vowel: a pulse train through three resonators.
    fn vowel(f0: f32, seconds: f32) -> Arc<[f32]> {
        let n = (seconds * FS) as usize;
        let mut y: Vec<f64> = vec![0.0; n];
        let period = f64::from(FS / f0);
        let mut k = 0.0;
        while (k as usize) < n {
            y[k as usize] = 1.0;
            k += period;
        }
        for (f, bw) in [(700.0f64, 80.0f64), (1220.0, 90.0), (2600.0, 150.0)] {
            let r = (-PI * bw / f64::from(FS)).exp();
            let (a1, a2) = (-2.0 * r * (2.0 * PI * f / f64::from(FS)).cos(), r * r);
            let (mut y1, mut y2) = (0.0, 0.0);
            for v in y.iter_mut() {
                let o = *v - a1 * y1 - a2 * y2;
                y2 = y1;
                y1 = o;
                *v = o;
            }
        }
        let peak = y.iter().fold(0.0f64, |p, v| p.max(v.abs()));
        y.iter().map(|v| (v / peak * 0.5) as f32).collect::<Vec<f32>>().into()
    }

    #[test]
    fn complexpro_holds_the_formants_where_complex_moves_them() {
        let src = vowel(120.0, 2.0);
        let band_power = |x: &[f32], lo: f32, hi: f32| -> f64 {
            let n = 16_384;
            let fft = Fft::new(n);
            let mut re: Vec<f64> = (0..n).map(|i| f64::from(x[i]) * (0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos())).collect();
            let mut im = vec![0.0; n];
            fft.run(&mut re, &mut im, false);
            let bin = |f: f32| (f * n as f32 / FS) as usize;
            (bin(lo)..bin(hi)).map(|k| re[k] * re[k] + im[k] * im[k]).sum()
        };
        // The first formant is at 700 Hz; a shift of +7 semitones would carry it to about 1050 Hz.
        let balance = |preserve: f32| -> f64 {
            let mut w = loaded(src.clone(), FS, WarpMode::ComplexPro);
            w.set_pitch_semitones(7.0);
            w.set_formant_preserve(preserve);
            let (y, _) = render_all(&mut w, FS);
            let seg = &y[30_000..30_000 + 16_384];
            band_power(seg, 550.0, 850.0) / band_power(seg, 950.0, 1_300.0)
        };
        let (plain, held) = (balance(0.0), balance(1.0));
        assert!(held > 1.25 * plain, "plain {plain} held {held}");
        // With no pitch shift the corrector changes nothing.
        let mut w = loaded(src.clone(), FS, WarpMode::ComplexPro);
        w.set_formant_preserve(1.0);
        let (y, _) = render_all(&mut w, FS);
        let mut v = loaded(src, FS, WarpMode::ComplexPro);
        v.set_formant_preserve(0.0);
        let (z, _) = render_all(&mut v, FS);
        assert!(y.iter().zip(&z).all(|(a, b)| a == b));
    }

    /// A drum loop: kicks at 0, 0.5 and 1 s, hats between.
    fn drums() -> Arc<[f32]> {
        let n = (1.5 * FS) as usize;
        let mut x = vec![0.0f32; n];
        let mut seed = 7u32;
        let mut noise = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as f32 / u32::MAX as f32 - 0.5
        };
        for kick in [0.0f32, 0.5, 1.0] {
            let i = (kick * FS) as usize;
            for k in 0..((0.4 * FS) as usize).min(n - i) {
                let t = k as f32 / FS;
                x[i + k] += 0.8 * (TAU * (60.0 + 120.0 * (-t * 40.0).exp()) * t).sin() * (-t * 9.0).exp() + 0.6 * noise() * (-t * 300.0).exp();
            }
        }
        for hat in [0.25f32, 0.75] {
            let i = (hat * FS) as usize;
            for k in 0..(0.05 * FS) as usize {
                x[i + k] += 0.5 * noise() * (-(k as f32 / FS) * 120.0).exp();
            }
        }
        x.into()
    }

    #[test]
    fn beats_finds_the_hits_and_plays_them_untouched() {
        let src = drums();
        let mut w = loaded(src.clone(), FS, WarpMode::Beats);
        let onsets = w.source.as_ref().unwrap().onsets.clone();
        assert!(onsets.len() >= 4 && onsets[0] == 0, "{onsets:?}");
        w.set_stretch_ratio(1.5);
        let (y, produced) = render_all(&mut w, FS);
        assert!((produced as i64 - 108_000).abs() <= 2, "{produced}");
        // Each later onset arrives at 1.5 times its time, and its first 5 ms are the source's, sample for sample.
        for &o in &onsets[1..] {
            let target = (o as f64 * 1.5).round() as i64;
            let mut best = (f32::MAX, 0i64);
            for lag in -3..=3i64 {
                let start = (target + lag) as usize;
                let diff = (0..240).map(|j| (y[start + j] - src[o + j]).abs()).fold(0.0f32, f32::max);
                if diff < best.0 {
                    best = (diff, lag);
                }
            }
            assert!(best.0 < 1e-4, "onset {o}: {best:?}");
        }
        // The tails are looped, not stretched: no click anywhere in the output.
        let biggest = y.windows(2).map(|p| (p[1] - p[0]).abs()).fold(0.0f32, f32::max);
        let source_biggest = src.windows(2).map(|p| (p[1] - p[0]).abs()).fold(0.0f32, f32::max);
        assert!(biggest <= source_biggest * 1.01, "{biggest} vs {source_biggest}");
        // Compressed, the hits still arrive on time.
        let mut c = loaded(src, FS, WarpMode::Beats);
        c.set_stretch_ratio(0.5);
        let (_, produced) = render_all(&mut c, FS);
        assert!((produced as i64 - 36_000).abs() <= 2);
    }

    #[test]
    fn a_seek_fades_rather_than_clicks() {
        for mode in [WarpMode::RePitch, WarpMode::Tones, WarpMode::Complex, WarpMode::Beats] {
            let src = sine(200.0, 4.0, FS, 0.5);
            let mut w = loaded(src, FS, mode);
            let (mut l, mut r) = (vec![0.0f32; 4_000], vec![0.0f32; 4_000]);
            w.process_block(&mut l, &mut r, FS);
            // A jump to a place whose phase does not match.
            w.seek(100_237.0);
            let (mut l2, mut r2) = (vec![0.0f32; 4_000], vec![0.0f32; 4_000]);
            let n = w.process_block(&mut l2, &mut r2, FS);
            assert_eq!(n, 4_000);
            let joined: Vec<f32> = l[3_000..].iter().chain(&l2[..1_500]).cloned().collect();
            let biggest = joined.windows(2).map(|p| (p[1] - p[0]).abs()).fold(0.0f32, f32::max);
            // A 200 Hz sine of 0.5 moves 0.013 per sample; a click would be a jump of the amplitude.
            assert!(biggest < 0.05, "{mode:?}: {biggest}");
            assert!((w.position() - 100_237.0 - 4_000.0 - 512.0).abs() < 40.0 || w.position() > 100_237.0, "{mode:?}");
        }
    }

    #[test]
    fn seeking_plays_from_the_new_place() {
        let src: Arc<[f32]> = (0..96_000).map(|i| i as f32 / 96_000.0).collect::<Vec<f32>>().into();
        let mut w = loaded(src, FS, WarpMode::RePitch);
        w.seek(60_000.0);
        let (mut l, mut r) = (vec![0.0f32; 1_000], vec![0.0f32; 1_000]);
        w.process_block(&mut l, &mut r, FS);
        // A ramp: the output is the position over the length.
        assert!((l[0] - 0.625).abs() < 1e-5 && (l[999] - (60_999.0 / 96_000.0)).abs() < 1e-5);
        // Out of range seeks are clamped; NaN is ignored.
        w.seek(1e12);
        assert!(w.is_finished());
        w.seek(-5.0);
        assert_eq!(w.position(), 0.0);
        w.seek(f64::NAN);
        assert_eq!(w.position(), 0.0);
    }

    #[test]
    fn the_end_of_the_sample_is_zeros_and_the_count_is_exact() {
        for mode in [WarpMode::RePitch, WarpMode::Tones, WarpMode::Complex, WarpMode::Beats, WarpMode::ComplexPro] {
            let src = sine(300.0, 0.5, FS, 0.5);
            let mut w = loaded(src, FS, mode);
            let (mut total, mut last_n) = (0usize, 0usize);
            let (mut l, mut r) = (vec![1.0f32; 100], vec![1.0f32; 100]);
            let mut after_end_zero = true;
            for _ in 0..2_000 {
                let n = w.process_block(&mut l, &mut r, FS);
                total += n;
                if n < 100 {
                    after_end_zero &= l[n..].iter().chain(&r[n..]).all(|&v| v == 0.0);
                    last_n = n;
                    break;
                }
            }
            let expected = 24_000 + w.latency_frames();
            assert_eq!(total, expected, "{mode:?}: {total}");
            assert!(after_end_zero && last_n < 100, "{mode:?}");
            // And after the end, only zeros and a count of 0.
            let n = w.process_block(&mut l, &mut r, FS);
            assert_eq!(n, 0);
            assert!(l.iter().chain(&r).all(|&v| v == 0.0));
        }
    }

    #[test]
    fn it_works_at_44_1_48_and_96_khz_in_and_out() {
        for (src_rate, out_rate) in [(44_100.0, 44_100.0), (44_100.0, 48_000.0), (48_000.0, 96_000.0), (96_000.0, 48_000.0), (96_000.0, 44_100.0)] {
            for mode in [WarpMode::RePitch, WarpMode::Tones, WarpMode::Complex] {
                let src = sine(440.0, 2.0, src_rate, 0.5);
                let mut w = DewWarp::new(out_rate);
                w.set_mode(mode);
                w.load(src.clone(), src, src_rate);
                let (y, produced) = render_all(&mut w, out_rate);
                let expected = (2.0 * out_rate) as i64;
                assert!((produced as i64 - expected).abs() <= 3, "{mode:?} {src_rate}->{out_rate}: {produced} vs {expected}");
                let f = zero_crossing_freq(middle(&y, out_rate), out_rate);
                assert!((f / 440.0 - 1.0).abs() < 0.01, "{mode:?} {src_rate}->{out_rate}: {f}");
            }
        }
        // A pitch shift and a stretch across rates.
        let src = sine(440.0, 2.0, 44_100.0, 0.5);
        let mut w = DewWarp::new(96_000.0);
        w.load(src.clone(), src, 44_100.0);
        w.set_pitch_semitones(12.0);
        w.set_stretch_ratio(1.5);
        let (y, produced) = render_all(&mut w, 96_000.0);
        assert!((produced as i64 - 288_000).abs() <= 3, "{produced}");
        assert!((zero_crossing_freq(middle(&y, 96_000.0), 96_000.0) / 880.0 - 1.0).abs() < 0.01);
    }

    #[test]
    fn nonsense_cannot_break_it() {
        // NaN and infinities in the sample are silence; NaN parameters are ignored.
        let mut data: Vec<f32> = sine(440.0, 1.0, FS, 0.5).to_vec();
        data[1_000] = f32::NAN;
        data[2_000] = f32::INFINITY;
        data[3_000] = f32::NEG_INFINITY;
        let src: Arc<[f32]> = data.into();
        for mode in [WarpMode::RePitch, WarpMode::Tones, WarpMode::Complex, WarpMode::Beats, WarpMode::ComplexPro] {
            let mut w = loaded(src.clone(), FS, mode);
            w.set_stretch_ratio(f32::NAN);
            w.set_pitch_semitones(f32::INFINITY);
            w.set_formant_preserve(f32::NAN);
            assert!(w.ratio.target == 1.0 && w.semitones.target == 0.0);
            for (ratio, st) in [(0.25, -24.0), (4.0, 24.0), (0.25, 24.0), (4.0, -24.0), (100.0, 100.0), (-3.0, -90.0)] {
                w.set_stretch_ratio(ratio);
                w.set_pitch_semitones(st);
                w.set_formant_preserve(1.0);
                w.seek(0.0);
                let (mut l, mut r) = (vec![0.0f32; 2_048], vec![0.0f32; 2_048]);
                for _ in 0..6 {
                    w.process_block(&mut l, &mut r, FS);
                    assert!(l.iter().chain(&r).all(|v| v.is_finite() && v.abs() < 8.0), "{mode:?} {ratio} {st}");
                }
            }
        }
        // No sample, an empty sample, odd lengths and absurd rates.
        let mut w = DewWarp::new(f32::NAN);
        let (mut l, mut r) = (vec![1.0f32; 64], vec![1.0f32; 64]);
        assert_eq!(w.process_block(&mut l, &mut r, FS), 0);
        assert!(l.iter().all(|&v| v == 0.0));
        w.load_slices(&[], &[], 48_000.0);
        assert_eq!(w.process_block(&mut l, &mut r, FS), 0);
        w.load_slices(&[0.5; 100], &[0.5; 37], f32::NAN);
        w.process_block(&mut l, &mut r, 1.0);
        assert!(l.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn a_mode_change_in_the_middle_is_click_free() {
        let src = sine(200.0, 3.0, FS, 0.5);
        let mut w = loaded(src, FS, WarpMode::Tones);
        let (mut l, mut r) = (vec![0.0f32; 3_000], vec![0.0f32; 3_000]);
        w.process_block(&mut l, &mut r, FS);
        w.set_mode(WarpMode::Complex);
        let (mut l2, mut r2) = (vec![0.0f32; 3_000], vec![0.0f32; 3_000]);
        w.process_block(&mut l2, &mut r2, FS);
        let joined: Vec<f32> = l[2_000..].iter().chain(&l2[..1_500]).cloned().collect();
        let biggest = joined.windows(2).map(|p| (p[1] - p[0]).abs()).fold(0.0f32, f32::max);
        assert!(biggest < 0.05, "{biggest}");
        assert_eq!(w.mode(), WarpMode::Complex);
    }
}
