//! Playout policy for the jitter buffer between received wave blocks and an audio device.
//!
//! Wave blocks arrive in bursts and on the server's clock, while the device consumes frames at
//! a steady rate on its own clock. [`PlayoutController`] decides, for every device period, how many
//! buffered frames to play so that the buffer settles at a latency target:
//!
//! - it builds up the target before playing, and again after an underrun, but starts anyway once
//!   the buffer has stopped growing for as long as the target, so a short sound is not held back;
//! - it absorbs clock drift by playing 0.5% more or fewer frames than the period needs while the
//!   smoothed buffer level stays outside a tolerance band around the target;
//! - it discards a backlog far above the target at once, so a network stall does not leave audio
//!   lagging behind video for the rest of the session. Audio already buffered when playback starts
//!   (for example while the device was opening) is played rather than discarded, and drift
//!   correction drains it.
//!   Below 100 ms, a burst outside the tolerance band that the target cannot grow to keep is
//!   trimmed after an underrun to leave the target queued after the first device period, keeping a
//!   cushion for the next wave block;
//! - when a single wave exceeds the interactive target and its tolerance, it must last until the next wave.
//!   [Supplying its size](PlayoutController::next_period_with_wave) keeps that audio out of the
//!   backlog estimate and lets the device build a cushion without waiting for a second wave;
//! - it adapts the target to the connection. The configured latency is a floor: when blocks arrive
//!   late enough to starve the device, the target grows to keep the burst that ends the stall,
//!   whether it arrives in one piece or several, up to [`MAX_ADAPTIVE_TARGET`]. It shrinks again
//!   once the buffer has kept unused headroom for two ten-second windows.
//!   After a long silence, interactive playback starts a new sound at the configured latency.
//!   A burst that fills the gap keeps the connection's learned target.
//!   The first seconds of a new sound do not grow the target, as the sender's own pauses and bursts arrive.
//!
//! The controller only does arithmetic on frame counts; [`stretch`] resamples the frames it selects
//! to the period length.

use core::time::Duration;

/// Smoothing factor of the buffer level, as a power of two (the level moves 1/16 of the way to each
/// new sample).
const LEVEL_SMOOTHING_SHIFT: u32 = 4;

/// Fixed-point fraction bits of the smoothed level.
const LEVEL_FRACTION_BITS: u32 = 8;

/// Fraction of a period added or removed while correcting drift (1/200, so 0.5%).
const DRIFT_CORRECTION_DIVISOR: usize = 200;

/// Longest target the controller grows to when wave blocks keep arriving late.
///
/// A configured latency above this value is kept as is and never adapted.
pub const MAX_ADAPTIVE_TARGET: Duration = Duration::from_millis(400);

/// Device time at the start of a sound during which the target does not grow.
///
/// A sender starts a sound with pauses and bursts, and Windows steps through its codecs, for
/// several seconds. They say nothing about the connection, and a target grown for them would
/// delay everything that follows.
const SETTLING_TIME: Duration = Duration::from_secs(8);

/// Device time after a stall ends during which more of the audio it held up may still arrive.
const BURST_TIME: Duration = Duration::from_millis(200);

/// Playing time observed before a grown target is reduced.
const ADAPTATION_WINDOW: Duration = Duration::from_secs(10);

/// What the device callback does with one period.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Period {
    /// Output silence without consuming frames while the buffer fills.
    Silence,
    /// Discard `skip` frames, then consume `consume` frames and stretch them to the period.
    Play { skip: usize, consume: usize },
    /// Play the `consume` frames left, followed by silence, and refill the buffer.
    Underrun { consume: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Buffering,
    Rebuffering,
    Playing,
}

/// Tracks the size of an individual wave on the producer side of a playback buffer.
///
/// A short tail can arrive while most of a longer wave is still queued.
/// Replacing the size with the tail alone would make that audio look like a backlog.
#[derive(Debug, Default)]
pub struct WaveSize {
    /// Each candidate wave's remaining frames and the number of frames queued after it.
    pending: Vec<(usize, usize)>,
}

impl WaveSize {
    /// Records `frames` about to join `buffered` queued frames.
    /// Pass the result to [`PlayoutController::next_period_with_wave`] until the next write.
    pub fn record(&mut self, buffered: usize, frames: usize) -> usize {
        // Count from the tail of the queue.
        // A trim can consume older audio while leaving the newest wave intact.
        // Once a full wave's worth of newer audio has arrived, that older wave no
        // longer determines the time until the next arrival. A steady stream needs one entry.
        let mut largest = frames;
        self.pending.retain_mut(|(remaining, following)| {
            *remaining = (*remaining).min(buffered.saturating_sub(*following));
            *following = following.saturating_add(frames);
            if *following >= *remaining {
                return false;
            }
            largest = largest.max(*remaining);
            true
        });
        self.pending.push((frames, 0));
        largest
    }
}

/// Evidence that delayed audio belongs to the same sound after an empty buffer.
#[derive(Debug, Clone)]
struct Interruption {
    target: usize,
    gap: usize,
    consumed: usize,
    remaining: usize,
    largest_wave: usize,
    /// Extra frames held back from a trim at the configured target.
    deferred_skip: usize,
    /// Total frames received when the trim was scheduled, including frames already played.
    deferred_end: usize,
}

impl Interruption {
    fn defer_trim(&mut self, buffered: usize, ready: usize) {
        self.deferred_skip = buffered.saturating_sub(ready);
        self.deferred_end = buffered.saturating_add(self.consumed);
    }

    /// Limit any later discard to the batch that originally exceeded the limit.
    fn trimmable(&self) -> usize {
        self.deferred_skip.min(self.deferred_end.saturating_sub(self.consumed))
    }

    fn trimmed(&mut self, skip: usize, requested: usize) {
        // Playback can already have used some of the opening. Exclude that
        // extra headroom when comparing later arrivals with the running limit.
        self.deferred_skip = self.deferred_skip.saturating_sub(skip);
        self.consumed = self.consumed.saturating_add(skip).saturating_add(requested);
    }
}

/// Jitter buffer policy; see the [module documentation](self).
#[derive(Debug, Clone)]
pub struct PlayoutController {
    /// Buffer level to settle at, in frames. Starts at `floor` and follows the connection's jitter.
    target: usize,
    /// Configured target, in frames; the adapted target never goes below it.
    floor: usize,
    /// Largest target adaptation reaches, in frames.
    limit: usize,
    /// Smallest tolerance and smallest change of the target, in frames.
    min_tolerance: usize,
    /// Smallest backlog allowed above the tolerance band before it is discarded, in frames.
    min_backlog: usize,
    /// Frames of silence since an underrun, until playback resumes.
    starved: Option<usize>,
    interruption: Option<Interruption>,
    /// Frames of device time left before the target may grow, and where it restarts for each
    /// sound.
    settling: usize,
    settling_time: usize,
    /// Frames of device time left in which a backlog is the rest of the burst that ended a stall.
    recovering: usize,
    /// During recovery, whether the first part of the delayed burst has yet to arrive.
    awaiting_burst: bool,
    /// Length of that time, in frames.
    burst: usize,
    /// Frames played in the current adaptation window, the highest cushion and the least audio
    /// left after serving a period.
    window_played: usize,
    window_high: usize,
    window_low: usize,
    /// Deepest dip of the window before, so a stall that recurs less often than once a window
    /// still counts.
    previous_dip: usize,
    /// Length of an adaptation window, in frames.
    window: usize,
    /// Distance from the target the smoothed level may drift before it is corrected, in frames.
    tolerance: usize,
    /// Level above which a backlog is discarded at once, in frames.
    resync_level: usize,
    /// Current discard threshold: `resync_level`, or higher while a backlog present at the start of
    /// playback drains.
    ceiling: usize,
    state: State,
    /// Interactive playback trims stale frames on recovery, but preserves the start of a sound.
    trim_on_resume: bool,
    /// Largest opening to preserve after silence, allowing a pair of ordinary Windows
    /// wave blocks (about 46 ms each) even at lower configured latencies.
    opening_limit: usize,
    /// Smoothed buffer level, in frames scaled by `2^LEVEL_FRACTION_BITS`.
    level: u64,
    /// Previous buffer level and frames spent waiting with a playable long wave
    /// or an unchanged short sound.
    buffering_level: usize,
    buffering_stalled: usize,
}

/// Number of frames `duration` spans at `sample_rate` frames per second, saturating.
pub fn frames_in(duration: Duration, sample_rate: u32) -> usize {
    let frames = duration.as_micros() * u128::from(sample_rate) / 1_000_000;
    usize::try_from(frames).unwrap_or(usize::MAX)
}

impl PlayoutController {
    /// Creates a controller for a device running at `sample_rate` frames per second.
    ///
    /// `target` is the buffered audio to keep ahead of the device; it trades latency for
    /// resilience to network jitter.
    pub fn new(sample_rate: u32, target: Duration) -> Self {
        let frames = |duration: Duration| frames_in(duration, sample_rate);
        let trim_on_resume = target < Duration::from_millis(100);
        let floor = frames(target).max(1);
        let mut controller = Self {
            target: floor,
            floor,
            limit: floor.max(frames(MAX_ADAPTIVE_TARGET)),
            min_tolerance: frames(Duration::from_millis(10)),
            min_backlog: frames(Duration::from_millis(200)),
            starved: None,
            interruption: None,
            settling: frames(SETTLING_TIME),
            settling_time: frames(SETTLING_TIME),
            recovering: 0,
            awaiting_burst: false,
            burst: frames(BURST_TIME),
            window_played: 0,
            window_high: 0,
            window_low: usize::MAX,
            previous_dip: 0,
            window: frames(ADAPTATION_WINDOW).max(1),
            tolerance: 0,
            resync_level: 0,
            ceiling: 0,
            state: State::Buffering,
            trim_on_resume,
            opening_limit: floor.max(frames(Duration::from_millis(50))).saturating_mul(2),
            level: 0,
            buffering_level: 0,
            buffering_stalled: 0,
        };
        controller.retarget(floor);
        controller.ceiling = controller.resync_level;
        controller
    }

    fn tolerance_for(&self, target: usize) -> usize {
        (target / 4).max(self.min_tolerance)
    }

    fn resync_level_for(&self, target: usize) -> usize {
        target + self.tolerance_for(target) + target.max(self.min_backlog)
    }

    /// Moves the target, and the levels derived from it, to `target` frames.
    fn retarget(&mut self, target: usize) {
        self.target = target;
        self.tolerance = self.tolerance_for(target);
        self.resync_level = self.resync_level_for(target);
    }

    /// Returns whether `silent` frames of silence were a stall the target adapts to.
    ///
    /// A gap longer than the largest target is the end of a sound or a stalled connection, which
    /// no buffer of that size would have bridged.
    fn stalled(&self, silent: usize) -> bool {
        self.floor < self.limit && silent <= self.limit && self.settling == 0
    }

    /// Grows the target to keep the `buffered` frames queued when a stall ends.
    ///
    /// Audio that was held up arrives in a burst, so what is queued beyond the target is how much
    /// more buffer would have kept the device playing. The target grows to keep that burst rather
    /// than discard it. A sender that paused leaves no burst.
    fn grow(&mut self, buffered: usize) {
        let late = buffered.saturating_sub(self.target);
        if self.limit <= self.target || late == 0 {
            return;
        }
        let step = late.saturating_add(self.min_tolerance);
        self.retarget(self.target.saturating_add(step).min(self.limit));
        // The stall needed all of the new target, which no period was there to measure.
        self.reset_window(self.target);
    }

    fn reset_window(&mut self, previous_dip: usize) {
        self.window_played = 0;
        self.window_high = 0;
        self.window_low = usize::MAX;
        self.previous_dip = previous_dip;
    }

    fn needs_trim(&self, backlog: usize, requested: usize) -> bool {
        self.target.saturating_add(self.tolerance.max(requested)) < backlog
    }

    /// Starts playing from `buffered` frames, after trimming them to the target if `trim` is set.
    fn start(&mut self, buffered: usize, requested: usize, trim: bool, wave: usize) -> Option<Period> {
        let backlog = buffered.saturating_sub(wave);
        if trim && self.needs_trim(backlog, requested) {
            if let Some(pending) = &mut self.interruption
                && self.target == self.floor
            {
                // Remember the opening trim without losing the cushion in case
                // the rest of the delayed burst is just one callback behind.
                pending.defer_trim(buffered, self.target.saturating_add(requested).saturating_add(wave));
            } else {
                return Some(self.resync(buffered, requested, wave));
            }
        }
        self.reset_level(buffered, wave);
        None
    }

    fn reset_level(&mut self, buffered: usize, wave: usize) {
        self.level = scaled(buffered);
        // Protect audio already accepted at opening, even if the sender switches
        // to smaller waves as it drains. The opening may still be building its cushion.
        let opening = buffered.max(wave.saturating_add(self.target));
        self.ceiling = self.resync_level.max(opening.saturating_add(self.tolerance));
    }

    /// Records how far a period left the buffer below the level it had and, once per window, moves
    /// a grown target halfway to what the deepest dip of this window and the one before needed.
    ///
    /// A window can begin halfway through a stall.
    /// Keep both extremes so the first low point still counts when the cushion returns later.
    fn observe(&mut self, level: usize, left: usize, requested: usize) {
        self.window_high = self.window_high.max(level);
        self.window_low = self.window_low.min(left);
        self.window_played = self.window_played.saturating_add(requested);
        if self.window_played < self.window {
            return;
        }
        // The smallest tolerance stays spare below the deepest dip. More would hold the target
        // above a configured latency that the dips between punctual blocks nearly fill.
        let current_dip = self.window_high.saturating_sub(self.window_low);
        let dip = current_dip.max(self.previous_dip);
        let needed = dip.saturating_add(self.min_tolerance).max(self.floor);
        self.reset_window(current_dip);
        if needed < self.target {
            let excess = self.target - needed;
            let step = if excess <= self.min_tolerance {
                excess
            } else {
                excess / 2
            };
            self.retarget(self.target - step);
        }
    }

    /// Target buffer level, in frames: the configured latency, or more while blocks arrive late.
    pub fn target(&self) -> usize {
        self.target
    }

    /// Initial silent frames to queue before the first device callback, if bounded.
    ///
    /// Interactive streams can skip further silent blocks beyond an ordinary opening burst.
    /// Once playback starts or a block carries sound, every pause carries timing.
    pub fn startup_silence_limit(&self) -> Option<usize> {
        self.trim_on_resume.then_some(self.opening_limit)
    }

    /// Returns whether the controller is building up the buffer rather than playing.
    pub fn is_buffering(&self) -> bool {
        self.state != State::Playing
    }

    /// Stops waiting for more of a delayed burst after playback has resumed.
    ///
    /// Call this when the output device goes away. Frames queued while it reopens
    /// give no information about how much network jitter the target needs to cover.
    pub fn cancel_recovery(&mut self) {
        self.recovering = 0;
        self.awaiting_burst = false;
        self.interruption = None;
    }

    /// Decides what to do with a device period of `requested` frames when `buffered` frames are
    /// available.
    ///
    /// The returned frame counts never exceed `buffered`.
    pub fn next_period(&mut self, buffered: usize, requested: usize) -> Period {
        self.next_period_with_wave(buffered, requested, 0)
    }

    /// Like [`Self::next_period`], with the most recent [`WaveSize::record`] result in decoded frames.
    ///
    /// Pass zero when the block size is unknown.
    /// Windows can send about 185 ms of ADPCM at once even on a punctual connection.
    /// Trimming such a wave to 60 ms guarantees an underrun before its successor.
    pub fn next_period_with_wave(&mut self, buffered: usize, requested: usize, wave: usize) -> Period {
        // Only protect waves that a return to the configured target would actually trim.
        let margin = self.tolerance_for(self.floor).max(requested);
        let wave = if self.trim_on_resume && self.floor.saturating_add(margin) < wave {
            // The adaptive limit bounds extra jitter protection, not the size of a single wave.
            wave
        } else {
            0
        };
        let backlog = buffered.saturating_sub(wave);
        let long_wave = self.opening_limit < wave;
        self.settling = self.settling.saturating_sub(requested);
        // Include packets that arrived during the final device period.
        let expired = self.interruption.as_ref().is_some_and(|pending| pending.remaining == 0);
        let resume = self.resume_after_gap(buffered, requested, wave);
        let trim = self.trim_fresh_opening(buffered, requested, wave, expired);
        if expired && let Some(pending) = self.interruption.take() {
            // Carry the retained headroom into the running ceiling. Otherwise
            // the next on-time packet can cause a second, larger discard.
            self.ceiling = self
                .ceiling
                .max(self.resync_level_for(self.floor).saturating_add(pending.deferred_skip));
        }
        if let Some(period) = trim {
            return period;
        }
        if self.is_buffering() {
            // A confirmed catch-up ends starvation. Keep the opening prefill
            // schedule even if the restored jitter target is much higher.
            let prefill_target = if self.starved.is_some() {
                self.target
            } else {
                self.floor
            };
            // Start a short notification as soon as it meets the target. Only a wave
            // larger than an ordinary opening burst needs a separate startup cushion.
            let ready = if long_wave { backlog } else { buffered };
            if ready < prefill_target || buffered < requested {
                // A sound shorter than the target never fills the buffer: play what arrived once
                // nothing more has come for as long as the target. When a long wave
                // is playable, further arrivals must not restart the prefill timeout.
                let playable = long_wave && self.buffering_level >= requested;
                if buffered != 0 && (playable || buffered == self.buffering_level) {
                    self.buffering_stalled = self.buffering_stalled.saturating_add(requested);
                } else {
                    self.buffering_stalled = 0;
                }
                self.buffering_level = buffered;
                if buffered == 0 || self.buffering_stalled < prefill_target {
                    // Holding a playable wave to build the cushion does not extend the outage.
                    if let Some(silent) = self.starved.as_mut()
                        && (wave == 0 || buffered < requested)
                    {
                        *silent = silent.saturating_add(requested);
                        // Reset while empty. Waiting for the next sound to fill the old target
                        // can delay a short reply by the entire adaptive buffer a second time.
                        if self.trim_on_resume && buffered == 0 && self.limit < *silent && self.floor < self.target {
                            self.interruption = Some(Interruption {
                                target: self.target,
                                gap: 0,
                                consumed: 0,
                                remaining: self.burst,
                                largest_wave: 0,
                                deferred_skip: 0,
                                deferred_end: 0,
                            });
                            self.retarget(self.floor);
                            self.reset_window(0);
                        }
                    }
                    return Period::Silence;
                }
            }
            self.recovering = 0;
            self.awaiting_burst = false;
            let mut trim = self.trim_on_resume && self.state == State::Rebuffering;
            if let Some(silent) = self.starved.take() {
                if self.limit < silent {
                    self.settling = self.settling_time;
                    // The block that crosses the target may arrive with the preceding one.
                    // Keep that opening intact, but trim larger backlogs after an outage.
                    trim &= self.opening_limit < buffered;
                } else if self.stalled(silent) {
                    // Long waves can resume at their usual cadence for several blocks before
                    // the delayed audio catches up. Only extend recovery if the target
                    // can still grow to keep that audio.
                    self.awaiting_burst = wave != 0 && backlog <= self.target && self.target < self.limit;
                    self.recovering = if self.awaiting_burst { self.window } else { self.burst };
                    self.grow(backlog);
                }
            }
            self.buffering_level = 0;
            self.buffering_stalled = 0;
            self.state = State::Playing;
            if let Some(period) = self.start(buffered, requested, trim, resume.unwrap_or(wave)) {
                return period;
            }
        } else if let Some(reserve) = resume
            && self.needs_trim(buffered.saturating_sub(reserve), requested)
        {
            let ready = self.target.saturating_add(requested).saturating_add(reserve);
            return self.trim_playing(buffered, requested, buffered.saturating_sub(ready));
        }
        let recovering = self.recovering != 0;
        self.recovering = self.recovering.saturating_sub(requested);

        if buffered < requested {
            self.state = State::Rebuffering;
            if let Some(pending) = &mut self.interruption {
                pending.deferred_skip = 0;
            }
            self.consumed_after_gap(buffered);
            self.starved = Some(requested - buffered);
            return Period::Underrun { consume: buffered };
        }

        // Exponential moving average; the level is non-negative, so the arithmetic stays unsigned.
        let sample = scaled(buffered);
        if self.level < sample {
            self.level += (sample - self.level) >> LEVEL_SMOOTHING_SHIFT;
        } else {
            self.level -= (self.level - sample) >> LEVEL_SMOOTHING_SHIFT;
        }

        // The ceiling follows a draining backlog down to the configured level. It stays as far
        // above the smoothed level as it is above the target once drained, which leaves room for
        // the blocks that keep arriving.
        let level_frames = usize::try_from(self.level >> LEVEL_FRACTION_BITS).unwrap_or(usize::MAX);
        let headroom = self.resync_level - self.target;
        self.ceiling = self
            .resync_level
            .max(self.ceiling.min(level_frames.saturating_add(headroom)));

        // A short wave resumes immediately. Even a small excess on the first catch-up
        // measures real lateness. Long waves already waited to build a cushion, so
        // allow ordinary variation before treating the next arrival as a catch-up.
        let threshold = if self.awaiting_burst && !long_wave {
            self.target
        } else {
            self.target.saturating_add(self.tolerance)
        };
        if recovering && threshold < backlog {
            // The rest of the burst that ended a stall: keep it as if it had arrived in one piece.
            self.grow(backlog);
            if self.awaiting_burst {
                self.awaiting_burst = false;
                self.recovering = self.burst;
            }
            if let Some(period) = self.start(buffered, requested, self.trim_on_resume, wave) {
                return period;
            }
        } else if self.interruption.is_none() && self.ceiling < buffered && self.resync_level < backlog {
            // The opening ceiling and the allowance for the current wave overlap.
            // Only discard audio beyond both.
            return self.resync(buffered, requested, wave);
        }

        // Before each callback a punctual long wave drains from a full wave down to one period.
        // Correct drift around that cycle's midpoint.
        let center = if wave == 0 {
            self.target
        } else {
            self.target.saturating_add(wave.midpoint(requested))
        };
        let correction = drift_correction(requested);
        let consume = if scaled(center.saturating_add(self.tolerance)) < self.level {
            (requested + correction).min(buffered)
        } else if self.level < scaled(center.saturating_sub(self.tolerance)) && correction < requested {
            requested - correction
        } else {
            requested
        };
        // For long waves, the peak level minus one wave measures the cushion directly.
        // Subtracting a whole wave from a smoothed peak would hide recurring stalls.
        let cushion = if wave == 0 { level_frames } else { backlog };
        self.observe(cushion, buffered - consume, requested);
        self.consumed_after_gap(consume);
        Period::Play { skip: 0, consume }
    }

    fn consumed_after_gap(&mut self, frames: usize) {
        if let Some(pending) = &mut self.interruption {
            pending.consumed = pending.consumed.saturating_add(frames);
        }
    }

    // If another full silence would remain even after a follow-up, treat
    // it as a fresh opening while there is still opening audio to trim.
    // Otherwise let the follow-ups cover the rest of the burst window.
    fn trim_fresh_opening(&mut self, buffered: usize, requested: usize, wave: usize, expired: bool) -> Option<Period> {
        let pending = self.interruption.as_mut()?;
        if self.target != self.floor || self.state != State::Playing || pending.deferred_skip == 0 {
            return None;
        }
        let received = pending.consumed.saturating_add(buffered);
        let follow_up = received.saturating_sub(pending.deferred_end);
        let needed = burst_cushion(pending.remaining, requested).saturating_add(requested);
        let still_silent = self.limit < pending.gap.saturating_sub(received);
        if !expired && (follow_up == 0 || (!still_silent && follow_up < needed)) {
            return None;
        }

        let ready = self.target.saturating_add(requested).saturating_add(wave);
        let skip = pending.trimmable().min(buffered.saturating_sub(ready));
        if skip == 0 {
            return None;
        }
        Some(self.trim_playing(buffered, requested, skip))
    }

    fn trim_playing(&mut self, buffered: usize, requested: usize, skip: usize) -> Period {
        // A shorter wave may already have replaced the opening size hint.
        // Only the frames actually trimmed can lower its existing ceiling.
        let ceiling = self.ceiling.saturating_sub(skip);
        self.reset_level(buffered - skip, 0);
        self.ceiling = self.ceiling.max(ceiling);
        if let Some(pending) = &mut self.interruption {
            pending.trimmed(skip, requested);
        }
        Period::Play {
            skip,
            consume: requested,
        }
    }

    // A real pause and a stalled connection both drain the queue. Start at the floor
    // while we wait up to one burst for the missing audio. Return the amount to
    // protect beyond the target if we need to trim the resumed stream.
    fn resume_after_gap(&mut self, buffered: usize, requested: usize, wave: usize) -> Option<usize> {
        let allowance = self.resync_level_for(self.floor);
        let pending = self.interruption.as_mut()?;
        if pending.gap == 0 {
            if buffered == 0 {
                return None;
            }
            // Leave the silence marker intact for an ordinary opening that
            // might still be filling when this window expires.
            pending.gap = self.starved?;
        }

        let learned = pending.target;
        let confirmed = self.target != self.floor;
        let left = buffered.saturating_sub(pending.deferred_skip);
        if self.state == State::Playing
            && (buffered > self.ceiling || (confirmed && self.ceiling <= self.resync_level))
            && left.saturating_sub(wave) > allowance
        {
            // A later batch can itself be a backlog. Only add to the allowed
            // trim if this batch would have exceeded the running limit even
            // after the original trim, including after confirmation.
            pending.defer_trim(buffered, self.floor.saturating_add(requested).saturating_add(wave));
            if !confirmed {
                self.level = scaled(buffered);
                self.ceiling = self.resync_level.max(buffered.saturating_add(self.tolerance));
            }
        }
        let keep = if self.state == State::Playing {
            buffered.saturating_sub(pending.trimmable()).saturating_sub(requested)
        } else {
            0
        };
        let elapsed = self.burst.saturating_sub(pending.remaining);
        pending.remaining = pending.remaining.saturating_sub(requested);
        let remaining = pending.remaining;
        let split = pending.consumed > 0;
        if !confirmed {
            // Count earlier pieces even if already played. One long wave and its
            // short tail can be a new notification, not a network catch-up.
            let received = pending.consumed.saturating_add(buffered);
            pending.largest_wave = pending.largest_wave.max(wave);
            // As the window progresses, punctual packets cover playback time,
            // not the earlier gap. Allow an opening burst or one large wave of
            // scheduling skew and a callback for device rounding.
            let paced = elapsed.saturating_sub(self.opening_limit.max(pending.largest_wave).saturating_add(requested));
            if received.saturating_sub(paced) < pending.gap
                || received.saturating_sub(pending.largest_wave) <= self.opening_limit
            {
                return None;
            }
            if self.state == State::Rebuffering {
                pending.defer_trim(buffered, self.floor.saturating_add(requested).saturating_add(wave));
            }
            self.starved = None;
            self.settling = 0;
            self.retarget(learned);
            self.reset_window(learned);
        }
        // A callback can consume a little extra for drift. Cover every period
        // until the rest of the burst has had a chance to reach the device.
        let needed = burst_cushion(remaining, requested);
        // When playback already started, allow the ordinary opening cushion
        // as well. A small follow-up should not get trimmed with the first batch.
        let opening = self.floor.saturating_add(requested);
        let needed = if split { needed.saturating_add(opening) } else { needed };
        let reserve = if wave == 0 { self.tolerance } else { wave };
        let reserve = reserve.max(needed.saturating_sub(self.target));
        let minimum = keep.saturating_sub(self.target);
        // A second large batch may follow the first. Leave normal arrivals intact.
        if confirmed {
            if (self.resync_level < self.ceiling && buffered <= self.ceiling)
                || buffered.saturating_sub(reserve) <= self.target.saturating_add(self.min_backlog)
            {
                return None;
            }
            return Some(reserve.max(opening).max(minimum));
        }
        Some(reserve.max(minimum))
    }

    // Keep the target queued after serving this callback. Counting the current period as part
    // of the cushion can cause another underrun before the next large wave block arrives.
    fn resync(&mut self, buffered: usize, requested: usize, wave: usize) -> Period {
        let ready = self.target.saturating_add(requested).saturating_add(wave);
        self.reset_level(ready, wave);
        let skip = buffered.saturating_sub(ready);
        if let Some(pending) = &mut self.interruption {
            pending.trimmed(skip, requested);
        }
        Period::Play {
            skip,
            consume: requested,
        }
    }
}

fn burst_cushion(remaining: usize, requested: usize) -> usize {
    let periods = remaining.div_ceil(requested.max(1));
    periods.saturating_mul(requested.saturating_add(drift_correction(requested)))
}

fn drift_correction(requested: usize) -> usize {
    (requested / DRIFT_CORRECTION_DIVISOR).max(1)
}

fn scaled(frames: usize) -> u64 {
    u64::try_from(frames).unwrap_or(u64::MAX >> LEVEL_FRACTION_BITS) << LEVEL_FRACTION_BITS
}

/// Resamples interleaved `input` frames to fill `output` by linear interpolation.
///
/// The output runs from the first input frame to the last one (up to fixed-point rounding), so
/// consecutive calls on consecutive input stay continuous. Empty input fills `output` with silence.
pub fn stretch(input: &[i16], channels: usize, output: &mut [i16]) {
    let channels = channels.max(1);
    let in_frames = input.len() / channels;
    let out_frames = output.len() / channels;
    // Samples past the last whole output frame stay silent.
    let (frames, tail) = output.split_at_mut(out_frames * channels);
    tail.fill(0);

    if in_frames == 0 {
        frames.fill(0);
        return;
    }
    if in_frames == out_frames {
        frames.copy_from_slice(&input[..frames.len()]);
        return;
    }

    // Position of each output frame in the input, in 16.16 fixed point.
    let step = if out_frames < 2 {
        0
    } else {
        ((in_frames - 1) << 16) / (out_frames - 1)
    };
    let last = in_frames - 1;
    for (index, frame) in frames.chunks_exact_mut(channels).enumerate() {
        let position = index * step;
        let base = (position >> 16).min(last);
        let next = (base + 1).min(last);
        let weight = i64::from(u16::try_from(position & 0xFFFF).unwrap_or(u16::MAX));
        let from = &input[base * channels..][..channels];
        let to = &input[next * channels..][..channels];
        for ((sample, from), to) in frame.iter_mut().zip(from).zip(to) {
            // Interpolating between two i16 samples stays within their range.
            let value = i64::from(*from) + (((i64::from(*to) - i64::from(*from)) * weight) >> 16);
            *sample = i16::try_from(value).unwrap_or_default();
        }
    }
}
