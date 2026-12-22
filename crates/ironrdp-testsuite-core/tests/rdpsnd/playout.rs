use core::time::Duration;

use ironrdp_rdpsnd::playout::{Period, PlayoutController, WaveSize, stretch};
use rstest::rstest;

const RATE: u32 = 48_000;
/// A 10 ms device period at 48 kHz.
const PERIOD: usize = 480;

fn controller() -> PlayoutController {
    PlayoutController::new(RATE, Duration::from_millis(100))
}

/// Feeds `periods` device periods at a constant buffer level and returns the last decision.
fn settle(controller: &mut PlayoutController, level: usize, periods: usize) -> Period {
    let mut period = Period::Silence;
    for _ in 0..periods {
        period = controller.next_period(level, PERIOD);
    }
    period
}

// oracle: mutant latency target converted with the wrong unit
#[test]
fn target_is_converted_to_frames() {
    assert_eq!(controller().target(), 4_800);
}

// oracle: mutant playback starting before the latency target is buffered
#[test]
fn buffers_until_the_target_is_reached() {
    let mut controller = controller();

    assert_eq!(controller.next_period(4_799, PERIOD), Period::Silence);
    assert!(controller.is_buffering());
    assert_eq!(
        controller.next_period(4_800, PERIOD),
        Period::Play {
            skip: 0,
            consume: PERIOD
        }
    );
    assert!(!controller.is_buffering());
}

// oracle: mutant underrun not draining the buffer or not rebuffering
#[test]
fn underrun_plays_what_is_left_then_rebuffers() {
    let mut controller = controller();
    controller.next_period(4_800, PERIOD);

    assert_eq!(controller.next_period(100, PERIOD), Period::Underrun { consume: 100 });
    assert!(controller.is_buffering());
    // Playback resumes only once the target is buffered again.
    assert_eq!(controller.next_period(2_000, PERIOD), Period::Silence);
    let target = controller.target();
    assert_eq!(controller.next_period(target - 1, PERIOD), Period::Silence);
    assert!(matches!(controller.next_period(target, PERIOD), Period::Play { .. }));
}

// oracle: mutant short sounds held back until more audio arrives
#[test]
fn short_sound_plays_once_the_buffer_stops_growing() {
    let mut controller = controller();

    // A complete 50 ms sound never reaches the 100 ms target.
    assert_eq!(settle(&mut controller, 2_400, 10), Period::Silence);
    // After 100 ms without new audio, it plays anyway.
    assert_eq!(
        controller.next_period(2_400, PERIOD),
        Period::Play {
            skip: 0,
            consume: PERIOD - 2
        }
    );
}

// oracle: mutant the stall timeout firing while audio still arrives
#[test]
fn growing_buffer_keeps_waiting_for_the_target() {
    let mut controller = controller();

    for level in (480..4_800).step_by(240) {
        assert_eq!(controller.next_period(level, PERIOD), Period::Silence);
    }
}

// oracle: mutant drift correction inside the tolerance band
#[test]
fn steady_level_within_tolerance_plays_one_period() {
    let mut controller = controller();

    // 25 ms of tolerance around the 100 ms target: 108 ms stays uncorrected.
    let period = settle(&mut controller, 5_200, 200);

    assert_eq!(
        period,
        Period::Play {
            skip: 0,
            consume: PERIOD
        }
    );
}

// oracle: mutant drift corrected in the wrong direction or by the wrong amount
#[rstest]
#[case::server_clock_faster(6_400, PERIOD + 2)]
#[case::server_clock_slower(3_200, PERIOD - 2)]
fn persistent_drift_is_corrected_by_half_a_percent(#[case] level: usize, #[case] consume: usize) {
    let mut controller = controller();
    controller.next_period(4_800, PERIOD);

    let period = settle(&mut controller, level, 200);

    assert_eq!(period, Period::Play { skip: 0, consume });
}

// oracle: mutant one burst triggering drift correction
#[test]
fn short_burst_is_smoothed_out() {
    let mut controller = controller();
    settle(&mut controller, 4_800, 50);

    // One period well above the band moves the smoothed level by only a sixteenth.
    assert_eq!(
        controller.next_period(7_200, PERIOD),
        Period::Play {
            skip: 0,
            consume: PERIOD
        }
    );
}

// oracle: mutant backlog not cut back to the target
#[test]
fn large_backlog_is_discarded_down_to_the_target() {
    let mut controller = controller();
    controller.next_period(4_800, PERIOD);

    // 400 ms buffered is beyond target + tolerance + 200 ms.
    let period = controller.next_period(19_200, PERIOD);

    assert_eq!(
        period,
        Period::Play {
            skip: 19_200 - PERIOD - 4_800,
            consume: PERIOD
        }
    );
    // Afterwards the controller treats the buffer as settled at the target.
    assert_eq!(
        controller.next_period(4_800, PERIOD),
        Period::Play {
            skip: 0,
            consume: PERIOD
        }
    );
}

// oracle: mutant audio buffered while the device opens being discarded
#[test]
fn backlog_present_at_start_is_played_and_drained() {
    let mut controller = controller();

    // 350 ms accumulated while the device was opening: nothing is discarded.
    assert_eq!(
        controller.next_period(16_800, PERIOD),
        Period::Play {
            skip: 0,
            consume: PERIOD + 2
        }
    );
    // Drift correction drains it while the level stays high.
    assert_eq!(
        settle(&mut controller, 16_000, 100),
        Period::Play {
            skip: 0,
            consume: PERIOD + 2
        }
    );
    // A burst on top of the draining backlog is still discarded.
    assert!(matches!(
        controller.next_period(40_000, PERIOD),
        Period::Play { skip, .. } if skip == 40_000 - PERIOD - 4_800
    ));
}

// oracle: reference linear interpolation, hand-derived
#[test]
fn stretch_copies_equal_lengths() {
    let input = [1, -1, 2, -2, 3, -3];
    let mut output = [0; 6];

    stretch(&input, 2, &mut output);

    assert_eq!(output, input);
}

// oracle: reference linear interpolation, hand-derived
#[test]
fn stretch_interpolates_extra_frames() {
    let input = [0, 100, 200];
    let mut output = [0; 5];

    stretch(&input, 1, &mut output);

    assert_eq!(output, [0, 50, 100, 150, 200]);
}

// oracle: reference linear interpolation, hand-derived
#[test]
fn stretch_drops_frames_evenly() {
    let input = [0, 10, 20, 30, 40, 50, 60];
    let mut output = [0; 4];

    stretch(&input, 1, &mut output);

    assert_eq!(output, [0, 20, 40, 60]);
}

// oracle: reference linear interpolation, hand-derived
#[test]
fn stretch_keeps_channels_apart() {
    let input = [0, 1000, 100, 900];
    let mut output = [0; 6];

    stretch(&input, 2, &mut output);

    assert_eq!(output, [0, 1000, 50, 950, 100, 900]);
}

// oracle: mutant stale samples left in the output
#[test]
fn stretch_of_nothing_is_silence() {
    let mut output = [7; 4];

    stretch(&[], 2, &mut output);

    assert_eq!(output, [0; 4]);
}

// oracle: mutant periods that take more frames than are buffered, or correct drift by more than 0.5%
#[test]
fn periods_stay_within_the_buffer_and_the_drift_correction_bound() {
    use proptest::prelude::*;

    proptest!(|(
        target_ms in 20u64..500,
        periods in proptest::collection::vec((0usize..60_000, 1usize..4_800), 1..200),
    )| {
        let mut controller = PlayoutController::new(RATE, Duration::from_millis(target_ms));
        for (buffered, requested) in periods {
            let correction = (requested / 200).max(1);
            match controller.next_period(buffered, requested) {
                Period::Silence => {}
                Period::Underrun { consume } => {
                    prop_assert_eq!(consume, buffered);
                    prop_assert!(consume < requested);
                }
                Period::Play { skip, consume } => {
                    prop_assert!(skip + consume <= buffered);
                    prop_assert!(requested - correction.min(requested) <= consume);
                    prop_assert!(consume <= requested + correction);
                }
            }
        }
    });
}

// oracle: regression, a 150 ms stall followed by a burst left interactive audio behind for over 20 seconds. A stream
// starts with such a burst whatever the connection is like, so its first second still trims it.
#[test]
fn interactive_playback_recovers_on_the_first_period_after_a_stall_at_the_start() {
    let mut controller = PlayoutController::new(RATE, Duration::from_millis(60));
    // Keep the start of a sound buffered while the device opens.
    assert!(matches!(
        controller.next_period(7_200, PERIOD),
        Period::Play { skip: 0, .. }
    ));
    assert_eq!(controller.next_period(0, PERIOD), Period::Underrun { consume: 0 });

    let Period::Play { skip, consume } = controller.next_period(7_200, PERIOD) else {
        panic!("expected playback to resume");
    };
    assert_eq!(consume, PERIOD);
    assert_eq!(controller.target(), 2_880);
    assert!((controller.target() - PERIOD..=controller.target()).contains(&(7_200 - skip - consume)));
}

// oracle: regression, the 150 ms burst that ended a stall was cut back to the 60 ms target, dropping 90 ms of speech
// after every stall of a relayed call. The target now grows to keep the burst and returns once the connection calms.
#[test]
fn interactive_playback_keeps_the_burst_that_ends_a_stall() {
    let mut controller = PlayoutController::new(RATE, Duration::from_millis(60));
    // Steady playback through the settling time at the start of a sound.
    for _ in 0..=9 * 48_000 / PERIOD {
        assert!(matches!(
            controller.next_period(2_880 + PERIOD, PERIOD),
            Period::Play { skip: 0, .. }
        ));
    }
    assert_eq!(controller.next_period(0, PERIOD), Period::Underrun { consume: 0 });

    let Period::Play { skip, consume } = controller.next_period(7_200, PERIOD) else {
        panic!("expected playback to resume");
    };
    assert_eq!((skip, consume), (0, PERIOD));
    assert!(7_200 <= controller.target());
}

// oracle: regression, trimming two 46 ms blocks on resume starved the device when the next block was 8 ms late.
#[test]
fn interactive_playback_keeps_enough_audio_for_the_next_block_after_rebuffering() {
    const CALLBACK: usize = 512;
    const BLOCK: usize = 46 * 48;
    let mut controller = PlayoutController::new(RATE, Duration::from_millis(60));
    controller.next_period(controller.target(), CALLBACK);
    assert_eq!(controller.next_period(0, CALLBACK), Period::Underrun { consume: 0 });

    // At 48 kHz the device needs six whole callbacks to cover the 54 ms until the next arrival.
    let mut buffered = 2 * BLOCK;
    for elapsed in (0..BLOCK + 8 * 48).step_by(CALLBACK) {
        let Period::Play { skip, consume } = controller.next_period(buffered, CALLBACK) else {
            panic!("ran out of audio after {elapsed} frames");
        };
        buffered -= skip + consume;
    }
}

// oracle: regression, Windows sent a wave every 189 ms. Even when perfectly punctual,
// a single wave was trimmed as a backlog and then the device waited for two whole waves.
#[rstest]
fn a_long_windows_wave_plays_through_to_the_next_wave(#[values(128, 512, 1024)] period: usize) {
    let mut link = Link::with(60, 189 * 48, period);
    link.play(120, |_| 0);
    assert_eq!(link.skipped, 0);
    assert_eq!(link.underruns, 0);
    assert!(link.buffered <= link.block + 60 * 48);
}

// oracle: regression, a recurring 120 ms stall was hidden by the normal drain of a 180 ms wave.
// After adapting once, the device has enough headroom for every identical stall.
#[rstest]
fn long_waves_do_not_hide_a_recurring_stall(#[values(1, 3, 5, 12)] delayed_waves: usize) {
    let mut link = Link::with(60, 180 * 48, PERIOD);
    link.play(1_500, |i| if 61 <= i && i % 61 < delayed_waves { 120 * 48 } else { 0 });
    assert!(link.underruns <= 1);
    assert_eq!(link.skipped, 0);
}

// oracle: regression, when a 90 ms wave was delayed by 72.5 ms, the catch-up
// stayed within the 15 ms drift tolerance and every recurrence starved the device.
#[test]
fn the_first_catch_up_can_be_smaller_than_the_drift_tolerance() {
    let mut link = Link::with(60, 90 * 48, 120);
    link.play(1_000, |i| if 150 <= i && i % 50 == 0 { 72 * 48 + 24 } else { 0 });
    assert!(link.underruns <= 1);
    assert_eq!(link.skipped, 0);
}

// oracle: regression, the time spent rebuilding a cushion after 350 ms of starvation
// turned a recoverable stall into a new sound and discarded 110 ms.
#[test]
fn waiting_with_a_playable_wave_does_not_extend_the_stall() {
    let mut link = Link::with(60, 180 * 48, PERIOD);
    link.play(60, |_| 0);
    // About 230 ms is still queued when the last wave arrives.
    link.silence(580 * 48);
    link.queue(link.block);
    link.silence(60 * 48);
    link.queue(link.block);
    link.callback();
    assert_eq!(link.skipped, 0);
}

// oracle: regression, a 190 ms wave arriving after a 180 ms wave restarted the
// entire 300 ms prefill timeout even though the device could play throughout.
#[test]
fn a_larger_wave_does_not_restart_a_playable_prefill() {
    let mut link = Link::with(60, 40 * 48, PERIOD);
    link.play(225, |_| 0);
    link.silence(200 * 48);
    for _ in 0..5 {
        link.queue(58 * 48);
    }
    link.callback();
    assert_eq!(link.controller.target(), 300 * 48);
    link.silence(400 * 48);
    link.queue(180 * 48);
    link.silence(180 * 48);
    link.queue(190 * 48);
    link.silence(120 * 48);
    link.callback();
    assert!(!link.controller.is_buffering());
    assert_eq!(link.skipped, 0);
}

// oracle: regression, a split burst started just before the observation window ended.
// Its second part arrived only 100 ms later but the device cut 239 ms from the queue.
#[test]
fn a_late_catch_up_keeps_the_whole_split_burst() {
    let mut link = Link::with(60, 180 * 48, PERIOD);
    link.play(60, |_| 0);
    link.silence(380 * 48);
    link.play(56, |_| 0);
    link.silence(110 * 48);
    link.queue(link.block);
    link.silence(100 * 48);
    link.queue(link.block);
    link.queue(link.block);
    link.callback();
    assert_eq!(link.skipped, 0);
}

// oracle: regression, a device change several seconds after a network stall made
// the controller treat 450 ms queued during the switch as network jitter.
#[test]
fn a_device_change_ends_the_wait_for_a_delayed_burst() {
    let mut link = Link::with(60, 40 * 48, PERIOD);
    link.play(225, |_| 0);
    link.silence(210 * 48);
    link.block = 90 * 48;
    link.play(65, |_| 0);
    assert_eq!(link.controller.target(), 60 * 48);

    link.controller.cancel_recovery();
    for _ in 0..5 {
        link.queue(link.block);
    }
    link.callback();
    assert_eq!(link.controller.target(), 60 * 48);
    assert!(link.buffered <= link.block + 60 * 48);
}

// oracle: regression, at the maximum target a wave-size change two seconds after
// recovery triggered a second recovery trim and discarded 128 ms of playable audio.
#[test]
fn a_full_target_does_not_extend_recovery() {
    let mut link = Link::with(60, 40 * 48, PERIOD);
    link.play(225, |_| 0);
    link.silence(200 * 48);
    for _ in 0..6 {
        link.queue(65 * 48);
    }
    link.silence(500 * 48);
    assert_eq!(link.controller.target(), 400 * 48);
    for _ in 0..4 {
        link.queue(100 * 48);
    }
    link.block = 100 * 48;
    link.play(20, |_| 0);
    link.silence(link.block - PERIOD);
    for _ in 0..3 {
        link.queue(Link::BLOCK);
    }
    link.callback();
    assert_eq!(link.skipped, 0);
}

// oracle: regression, replacing the size of a barely started wave with a 23 ms tail
// discarded 218 ms from a continuous stream.
#[test]
fn a_short_tail_preserves_the_wave_already_playing() {
    let mut link = Link::with(60, Link::BLOCK, 5 * 48);
    link.queue(40 * 48);
    link.queue(45 * 48);
    link.callback();
    link.queue(185 * 48);
    link.callback();
    link.queue(23 * 48);
    link.callback();
    assert_eq!(link.skipped, 0);
}

// oracle: regression, discarding an older backlog erased the size of the newest intact wave.
// A short tail then triggered a second cut even though it fit within the normal cushion.
#[rstest]
fn a_short_tail_does_not_cut_a_wave_kept_after_an_outage(#[values(185, 230)] first_ms: usize) {
    let mut link = Link::with(60, Link::BLOCK, PERIOD);
    link.play(10, |_| 0);
    link.silence(48_000);
    link.queue(first_ms * 48);
    link.queue(185 * 48);
    link.queue(185 * 48);
    link.callback();
    let skipped = link.skipped;
    link.queue(46 * 48);
    link.callback();
    assert_eq!(link.skipped, skipped);
}

// oracle: regression, a 185 ms wave discarded from an old backlog still delayed the
// newer stream of 40 ms waves by its full duration.
#[test]
fn an_old_wave_does_not_delay_the_short_waves_that_replace_it() {
    let mut link = Link::new(60);
    link.play(10, |_| 0);
    link.silence(48_000);
    link.queue(185 * 48);
    for _ in 0..8 {
        link.queue(40 * 48);
    }
    link.callback();
    assert!(link.buffered <= 60 * 48);
}

// oracle: regression, a complete short notification already meeting the configured
// latency waited an extra 60 ms for an unnecessary second wave.
#[rstest]
fn a_short_notification_starts_as_soon_as_it_is_ready(
    #[values(60, 90)] duration_ms: usize,
    #[values(200, 1_000)] gap_ms: usize,
) {
    let mut link = Link::new(60);
    link.play(Link::SETTLED, |_| 0);
    link.silence(link.buffered + gap_ms * 48);
    link.queue(duration_ms * 48);
    link.callback();
    assert!(!link.controller.is_buffering());
    assert_eq!(link.skipped, 0);
}

// oracle: regression, the initial ceiling counted the protected wave a second time.
// A third wave just after opening could leave an extra 290 ms queued for a minute.
#[test]
fn a_wave_arriving_after_opening_does_not_double_the_allowance() {
    let mut link = Link::with(60, 185 * 48, PERIOD);
    link.queue(link.block);
    link.queue(link.block);
    link.callback();
    assert_eq!(link.skipped, 0);
    link.queue(link.block);
    link.callback();
    assert_eq!(link.buffered, link.block + 60 * 48);
}

// oracle: regression, a change to punctual 46 ms waves retired the large-wave allowance
// and cut 293 ms of audio already buffered while the device was opening.
#[rstest]
#[case(2, 185, 46)]
#[case(1, 350, 90)]
fn shorter_waves_do_not_discard_the_opening(#[case] count: usize, #[case] first_ms: usize, #[case] next_ms: usize) {
    let mut link = Link::with(60, next_ms * 48, PERIOD);
    for _ in 0..count {
        link.queue(first_ms * 48);
    }
    link.silence(link.block + PERIOD - 1);
    link.play(40, |_| 0);
    assert_eq!(link.skipped, 0);
}

// oracle: regression, a short tail arriving before the first callback of a reply
// caused the player to skip the beginning of the reply.
#[rstest]
fn a_short_tail_preserves_a_long_wave_after_silence(
    #[values(185, 600)] wave_ms: usize,
    #[values(0, 40)] tail_delay_ms: usize,
) {
    let mut link = Link::with(60, Link::BLOCK, PERIOD);
    link.play(10, |_| 0);
    link.silence(48_000);
    link.queue(wave_ms * 48);
    link.silence(tail_delay_ms * 48);
    link.queue(23 * 48);
    link.silence((60 - tail_delay_ms) * 48 + PERIOD);
    assert!(!link.controller.is_buffering());
    assert_eq!(link.skipped, 0);
}

/// A device fed by wave blocks over an ordered stream: a block arrives `late(index)` frames after its due time, and
/// never before the block sent ahead of it.
struct Link {
    controller: PlayoutController,
    wave_size: WaveSize,
    wave: usize,
    buffered: usize,
    /// Arrival time of each block still on its way, in frames.
    arrivals: Vec<usize>,
    /// Frames in a wave block and in a device callback.
    block: usize,
    period: usize,
    now: usize,
    underruns: usize,
    skipped: usize,
}

impl Link {
    /// A 46 ms wave block, the size Windows sends for 48 kHz PCM.
    const BLOCK: usize = 46 * 48;
    /// A CoreAudio-sized device callback.
    const CALLBACK: usize = 512;
    /// Blocks that outlast the settling time at the start of a sound.
    const SETTLED: usize = 9_000 / 46;

    fn new(latency_ms: u64) -> Self {
        Self::with(latency_ms, Self::BLOCK, Self::CALLBACK)
    }

    fn with(latency_ms: u64, block: usize, period: usize) -> Self {
        Self {
            controller: PlayoutController::new(RATE, Duration::from_millis(latency_ms)),
            wave_size: WaveSize::default(),
            wave: 0,
            buffered: 0,
            arrivals: Vec::new(),
            block,
            period,
            now: 0,
            underruns: 0,
            skipped: 0,
        }
    }

    /// A 60 ms interactive stream that has already adapted to 120 ms of jitter.
    fn after_jitter() -> Self {
        let mut link = Self::with(60, Self::BLOCK, PERIOD);
        link.play(300, |i| if i == 250 { 120 * 48 } else { 0 });
        assert!(120 * 48 < link.controller.target());
        link
    }

    /// Sends `blocks` blocks back to back and plays until the last one has arrived.
    fn play(&mut self, blocks: usize, late: impl FnMut(usize) -> usize) {
        self.send(blocks, late);
        self.run();
    }

    /// Sends `blocks` blocks back to back, starting now.
    fn send(&mut self, blocks: usize, mut late: impl FnMut(usize) -> usize) {
        let start = self.now;
        let mut previous = start;
        self.arrivals.extend((0..blocks).map(|index| {
            previous = previous.max(start + index * self.block + late(index));
            previous
        }));
    }

    /// Plays until every block sent has arrived.
    fn run(&mut self) {
        while !self.arrivals.is_empty() {
            self.callback();
        }
    }

    fn queue(&mut self, frames: usize) {
        self.wave = self.wave_size.record(self.buffered, frames);
        self.buffered += frames;
    }

    fn callback(&mut self) {
        let now = self.now;
        let arrived = self.arrivals.iter().filter(|arrival| **arrival <= now).count();
        self.arrivals.retain(|arrival| now < *arrival);
        for _ in 0..arrived {
            self.queue(self.block);
        }
        match self
            .controller
            .next_period_with_wave(self.buffered, self.period, self.wave)
        {
            Period::Silence => {}
            Period::Play { skip, consume } => {
                self.buffered -= skip + consume;
                self.skipped += skip;
            }
            Period::Underrun { consume } => {
                self.buffered -= consume;
                self.underruns += 1;
            }
        }
        self.now += self.period;
    }

    fn silence(&mut self, frames: usize) {
        for _ in 0..frames / self.period {
            self.callback();
        }
    }
}

/// Lateness of up to `max_ms`, from a fixed pseudo-random sequence.
fn jitter(max_ms: usize) -> impl FnMut(usize) -> usize {
    let mut state: u64 = 0x2545_F491_4F6C_DD1D;
    move |_| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        usize::try_from(state % (u64::try_from(max_ms).unwrap() * 48 + 1)).unwrap()
    }
}

// oracle: regression, a relayed call stalled for about 350 ms and let one block through part way. The target grew by
// the silence before that block only, and the burst that ended the stall was cut back to it, dropping 160 ms of speech.
#[test]
fn stall_that_lets_one_block_through_keeps_the_burst_that_ends_it() {
    let mut link = Link::new(60);
    link.play(Link::SETTLED, |_| 0);
    let (underruns, skipped) = (link.underruns, link.skipped);

    link.play(40, |index| match index {
        10 => 200 * 48,
        11 => 350 * 48,
        _ => 0,
    });

    // The block that got through is played on its own, so the stall starves the device twice.
    assert_eq!(link.underruns, underruns + 2);
    assert_eq!(link.skipped, skipped, "late audio was discarded");
    assert!(300 * 48 < link.controller.target());
}

// oracle: regression, blocks up to 70 ms late through a relay starved a 60 ms buffer several times a second for a
// whole call.
#[test]
fn late_blocks_grow_the_target_until_they_stop_starving_the_device() {
    let mut link = Link::new(60);
    let floor = link.controller.target();
    let mut late = jitter(70);

    // Twenty seconds to learn the connection, then a minute that must play through.
    link.play(20_000 / 46, &mut late);
    let learning = link.underruns;
    link.play(60_000 / 46, &mut late);

    assert!(
        learning != 0,
        "the jitter must exceed what the configured latency absorbs"
    );
    assert_eq!(link.underruns, learning, "underruns after the target adapted");
    assert!(floor < link.controller.target());
    assert!(link.controller.target() <= PlayoutController::new(RATE, Duration::from_millis(400)).target());
}

// oracle: mutant target growing without bound, or past the adaptive limit
#[test]
fn target_stops_growing_at_the_adaptive_limit() {
    let mut link = Link::new(60);
    let limit = PlayoutController::new(RATE, Duration::from_millis(400)).target();

    // The connection stalls for 390 ms every two seconds, holding up the blocks sent meanwhile.
    for _ in 0..15 {
        link.play(43, |index| if index == 21 { 390 * 48 } else { 0 });
        assert!(link.controller.target() <= limit);
    }

    assert!(limit - limit / 8 < link.controller.target());
}

// oracle: mutant end of a sound mistaken for a late block, raising latency after every notification
#[test]
fn end_of_a_sound_leaves_the_target_alone() {
    let mut link = Link::new(60);
    let floor = link.controller.target();

    for _ in 0..5 {
        link.play(20, |_| 0);
        // The buffer drains, then stays empty for a second before the next sound.
        link.silence(48_000);
    }

    assert_eq!(link.underruns, 5);
    assert_eq!(link.controller.target(), floor);
}

// oracle: mutant grown target never released, leaving audio late for the rest of the session
#[test]
fn calm_connection_returns_to_the_configured_latency() {
    let mut link = Link::new(60);
    let floor = link.controller.target();

    link.play(20_000 / 46, jitter(150));
    let grown = link.controller.target();
    assert!(floor < grown);
    let skipped = link.skipped;

    link.play(120_000 / 46, |_| 0);
    assert_eq!(link.controller.target(), floor);
    assert_eq!(link.skipped, skipped, "audio was discarded to reach the lower target");
    assert!(
        link.buffered <= floor + Link::BLOCK,
        "buffer drained to the configured latency"
    );
}

// oracle: mutant steady connection drifting above the configured latency
#[test]
fn punctual_blocks_keep_the_configured_latency() {
    let mut link = Link::new(60);
    let floor = link.controller.target();

    link.play(60_000 / 46, |_| 0);

    assert_eq!(link.underruns, 0);
    assert_eq!(link.controller.target(), floor);
}

// oracle: mutant latency above the adaptive limit lowered to it, or adapted at all
#[test]
fn latency_above_the_adaptive_limit_is_kept() {
    let mut link = Link::new(500);
    let configured = link.controller.target();

    link.play(20_000 / 46, |index| if index % 43 == 42 { 600 * 48 } else { 0 });

    assert!(link.underruns != 0);
    assert_eq!(link.controller.target(), configured);
}

// oracle: regression, the burst that ends a stall reached the device in two parts, and the second part was discarded
// as a backlog although the target had room to keep it.
#[test]
fn burst_split_across_two_callbacks_is_kept() {
    let mut link = Link::new(60);
    link.play(Link::SETTLED, |_| 0);
    let skipped = link.skipped;

    // Eight blocks are held up. Two arrive before one callback and the other six before the next.
    let resumed = link.now + 8 * Link::BLOCK;
    link.arrivals.extend([resumed; 2]);
    link.arrivals.extend([resumed + Link::CALLBACK; 6]);
    link.run();
    link.play(Link::SETTLED, |_| 0);

    assert_eq!(link.skipped, skipped, "late audio was discarded");
}

// oracle: regression, one stall grew the target, and 40 s later the shrinking target discarded 210 ms of the backlog
// that drift correction was still draining.
#[rstest]
fn single_stall_is_drained_without_discarding_audio(#[values(128, 512, 1024)] period: usize) {
    let mut link = Link::with(60, Link::BLOCK, period);
    let floor = link.controller.target();

    link.play(240_000 / 46, |index| if index == 250 { 375 * 48 } else { 0 });

    assert_eq!(link.skipped, 0);
    assert_eq!(link.controller.target(), floor);
}

// oracle: regression, the target shrank below what a stall recurring every two seconds needs, so the device starved
// and the target grew back every few windows.
#[rstest]
fn recurring_stalls_keep_the_target_they_need(
    #[values(128, 512, 1024)] period: usize,
    #[values(180, 300)] stall_ms: usize,
) {
    let mut link = Link::with(60, Link::BLOCK, period);
    let stalls = |index: usize| if index % 46 == 45 { stall_ms * 48 } else { 0 };

    link.play(20_000 / 46, stalls);
    let (underruns, skipped) = (link.underruns, link.skipped);
    link.play(120_000 / 46, stalls);

    assert_eq!(link.underruns, underruns, "underruns after the target adapted");
    assert_eq!(link.skipped, skipped, "audio was discarded");
}

// oracle: regression, a stall that ended a sound left its recovery time running through the silence, and the start
// of the next sound a minute later grew the target as if it were the rest of that stall's burst.
#[test]
fn recovery_time_does_not_outlast_the_sound() {
    let mut link = Link::new(60);
    link.play(Link::SETTLED, |_| 0);

    // A 100 ms stall ends with the last two blocks of the sound, then nothing for a minute.
    let resumed = link.now + 2 * Link::BLOCK + 100 * 48;
    link.arrivals.extend([resumed; 2]);
    link.run();
    link.silence(60 * 48_000);
    let target = link.controller.target();

    // The next sound starts with a burst that arrives in two parts.
    link.arrivals.extend([link.now; 3]);
    link.arrivals.extend([link.now + Link::CALLBACK; 6]);
    link.run();

    assert_eq!(link.controller.target(), target);
}

// oracle: regression, the discard threshold followed the smoothed level down to less than a wave block above it, so
// a backlog kept at the start was cut by the next punctual block.
#[rstest]
#[case::built_up_while_the_device_opened(60, 0)]
#[case::left_by_a_stall_too_long_to_adapt_to(100, 500)]
fn backlog_that_was_kept_is_not_cut_by_the_next_block(#[case] latency_ms: u64, #[case] stall_ms: usize) {
    let mut link = Link::new(latency_ms);
    link.arrivals.extend([0; 7]);

    link.play(20_000 / 46, |index| if index == 100 { stall_ms * 48 } else { 0 });

    assert_eq!(link.skipped, 0);
}

// oracle: regression, the second part of a split burst stayed under the discard threshold and was kept without
// growing the target, so the buffer drained and the same stall starved the device again.
#[test]
fn burst_split_under_the_discard_threshold_still_grows_the_target() {
    let mut link = Link::new(60);
    link.play(Link::SETTLED, |_| 0);

    let resumed = link.now + 8 * Link::BLOCK;
    link.arrivals.extend([resumed; 3]);
    link.arrivals.extend([resumed + Link::CALLBACK; 5]);
    link.run();

    assert!(300 * 48 < link.controller.target());
}

// oracle: regression, a stall every 12 s fell outside each ten-second window, so the target halved before every
// stall and the device starved every time.
#[rstest]
fn stalls_further_apart_than_a_window_keep_the_target(
    #[values(12, 15)] every_s: usize,
    #[values(180, 300)] stall_ms: usize,
    #[values(128, 512, 1024)] period: usize,
) {
    let mut link = Link::with(60, Link::BLOCK, period);
    let cadence = every_s * 1000 / 46;

    // One stream for four minutes, the first of them to learn the connection.
    link.send(240_000 / 46, |index| {
        if index % cadence == cadence - 1 {
            stall_ms * 48
        } else {
            0
        }
    });
    while link.now < 60 * 48_000 {
        link.callback();
    }
    let underruns = link.underruns;
    link.run();

    assert_eq!(link.underruns, underruns, "underruns after the target adapted");
    assert_eq!(link.skipped, 0, "audio was discarded");
}

// oracle: regression, Windows pauses twice in the first seconds of every sound. Each pause grew the target, so a
// call began 380 ms late and the ringing was still heard after it was answered.
#[test]
fn pauses_at_the_start_of_a_sound_leave_the_target_alone() {
    let mut link = Link::new(60);
    let floor = link.controller.target();
    let pauses = |index: usize| match index {
        80 => 190 * 48,
        125 => 370 * 48,
        _ => 0,
    };

    // The first sound of the stream, then a second one after two seconds of silence.
    link.play(Link::SETTLED, pauses);
    assert_eq!(link.controller.target(), floor);
    link.silence(2 * 48_000);
    link.play(Link::SETTLED, pauses);
    assert_eq!(link.controller.target(), floor);

    // Once the sound has settled, the same pause is the connection's and the target adapts.
    link.play(40, |index| if index == 20 { 190 * 48 } else { 0 });
    assert!(floor < link.controller.target());
}

// oracle: regression, an earlier stall held a short reply for the previous 400 ms target
// and trimming a normal pair of blocks removed the start of the next sound.
#[rstest]
#[case::spaced(60, 0)]
#[case::coalesced(60, Link::BLOCK)]
#[case::target_below_one_block(40, Link::BLOCK)]
fn interactive_reply_after_silence_starts_with_both_blocks_intact(
    #[case] latency_ms: u64,
    #[case] delay: usize,
    #[values(128, 512, 1024)] period: usize,
) {
    let mut link = Link::with(latency_ms, Link::BLOCK, period);
    let floor = link.controller.target();
    link.play(300, |i| if i == 250 { 375 * 48 } else { 0 });
    assert!(link.controller.target() > 2 * Link::BLOCK);
    link.silence(2 * 48_000);

    let skipped = link.skipped;
    link.play(2, |index| if index == 0 { delay } else { 0 });
    assert!(!link.controller.is_buffering());
    assert_eq!(link.controller.target(), floor);
    assert_eq!(link.skipped, skipped);
}

// oracle: regression, after a 600 ms outage the same 120 ms jitter that the connection
// had already adapted to caused five more underruns and discarded speech.
#[test]
fn an_outage_does_not_forget_recurring_jitter() {
    // Deliver all the late packets together or split them across two device callbacks.
    for (block_ms, first) in [(46, 0), (46, 2), (46, 8), (185, 0), (185, 2)] {
        let mut link = Link::with(60, block_ms * 48, Link::CALLBACK);
        let outage = 30_000usize.div_ceil(block_ms);
        link.send(59_000 / block_ms, |i| {
            if i == outage {
                600 * 48
            } else if i == outage + first {
                (600 - first * block_ms) * 48 + Link::CALLBACK
            } else if i != 0 && i * block_ms % 2_000 < block_ms {
                120 * 48
            } else {
                0
            }
        });

        // Let the connection catch up, excluding the outage itself.
        while link.now < 31 * 48_000 {
            link.callback();
        }
        let (underruns, skipped) = (link.underruns, link.skipped);
        link.run();
        assert_eq!(link.underruns, underruns, "block: {block_ms}, first: {first}");
        assert_eq!(link.skipped, skipped, "block: {block_ms}, first: {first}");
    }
}

// oracle: mutant treating a network outage as a fresh start and playing the entire stale burst.
#[rstest]
fn interactive_playback_still_trims_a_backlog_after_long_silence(#[values(5, 15)] blocks: usize) {
    let mut link = Link::new(60);
    link.play(20, |_| 0);
    link.silence(48_000);
    link.arrivals.extend(core::iter::repeat_n(link.now, blocks));
    link.run();
    assert!(link.buffered <= link.controller.target());
    assert!(link.skipped > 0);
}

// oracle: regression, trimming the first ten packets to the floor left too little audio
// to survive the next jitter spike, even after the final packets restored the target.
#[test]
fn a_split_catch_up_restores_the_cushion_even_when_the_second_batch_is_small() {
    for (delay, count) in [(10, 2), (10, 4), (100, 4), (100, 2), (150, 1)] {
        let mut link = Link::after_jitter();
        let learned = link.controller.target();
        link.silence(link.buffered + 480 * 48);
        let skipped = link.skipped;
        link.arrivals.extend([link.now; 10]);
        link.arrivals.extend(core::iter::repeat_n(link.now + delay * 48, count));
        link.run();
        assert_eq!(link.controller.target(), learned, "delay: {delay}, count: {count}");

        // Delaying the trim must not consume the small follow-up, which would
        // fit the ordinary playback ceiling after a trim of the first batch.
        assert!(link.skipped - skipped <= 10 * Link::BLOCK - 60 * 48 - PERIOD);

        let underruns = link.underruns;
        link.play(100, |i| Link::BLOCK + if i % 43 == 42 { 120 * 48 } else { 0 });
        assert_eq!(link.underruns, underruns, "delay: {delay}, count: {count}");
    }
}

// oracle: mutant counting a single long notification and its short tail as a network catch-up.
#[test]
fn a_long_notification_after_jitter_uses_the_configured_latency() {
    let mut link = Link::after_jitter();
    link.silence(link.buffered + 480 * 48);
    let skipped = link.skipped;
    link.queue(600 * 48);
    link.silence(100 * 48);
    link.queue(23 * 48);
    link.silence(120 * 48);
    assert_eq!(link.controller.target(), 60 * 48);
    assert_eq!(link.skipped, skipped);
}

// oracle: mutant restoring the network target from audio queued while an output device reopened.
#[test]
fn a_reopened_device_does_not_confirm_an_outage() {
    let mut link = Link::after_jitter();
    link.silence(link.buffered + 480 * 48);
    link.controller.cancel_recovery();
    link.arrivals.extend([link.now; 12]);
    link.run();
    assert_eq!(link.controller.target(), 60 * 48);
}

// oracle: regression, ending the catch-up window trimmed a new reply that was already playing.
#[test]
fn a_new_reply_keeps_ordinary_arrivals_when_the_burst_window_ends() {
    let mut link = Link::after_jitter();
    link.silence(2 * 48_000);
    let skipped = link.skipped;
    let underruns = link.underruns;
    link.arrivals
        .extend([0, 50, 60, 100, 200, 200, 200, 320].map(|ms| link.now + ms * 48));
    link.run();
    assert_eq!(link.skipped, skipped);
    assert_eq!(link.underruns, underruns);
    assert_eq!(link.controller.target(), 60 * 48);
}

// oracle: regression, a long opening wave still raises the running ceiling after smaller waves retire its hint.
#[test]
fn a_long_opening_keeps_its_ceiling_when_the_burst_window_ends() {
    for with_tail in [false, true] {
        let mut link = Link::after_jitter();
        link.silence(2 * 48_000);
        let skipped = link.skipped;
        link.queue(300 * 48);
        if with_tail {
            link.queue(46 * 48);
            link.queue(23 * 48);
            link.silence(220 * 48);
            link.arrivals.extend([link.now; 5]);
        } else {
            link.silence(200 * 48);
            link.arrivals.extend([link.now; 4]);
        }
        link.run();
        assert_eq!(link.skipped, skipped, "with tail: {with_tail}");
    }
}

// oracle: mutant allowing a large multi-packet opening to raise the ceiling for the whole call.
#[test]
fn an_unconfirmed_backlog_is_bounded_after_the_burst_window() {
    let mut link = Link::after_jitter();
    link.silence(2 * 48_000);
    let skipped = link.skipped;
    link.arrivals.extend([link.now; 15]);
    link.silence(210 * 48);
    assert!(link.skipped > skipped);
    assert!(link.buffered <= link.controller.target());
}

// oracle: regression, prefill waited for a learned 380 ms on top of a 185 ms wave,
// despite a playable 555 ms burst already covering the next arrival.
#[test]
fn a_confirmed_outage_plays_the_first_large_batch_immediately() {
    let mut link = Link::with(60, Link::BLOCK, PERIOD);
    link.play(300, |i| if i == 250 { 375 * 48 } else { 0 });
    let learned = link.controller.target();
    assert!(370 * 48 < learned);
    link.silence(link.buffered + 480 * 48);
    for _ in 0..3 {
        link.queue(185 * 48);
    }
    link.callback();
    assert_eq!(link.controller.target(), learned);
    assert!(!link.controller.is_buffering());
    assert_eq!(link.buffered, (555 - 10) * 48);
}

// oracle: regression, an opening that filled just after the burst window lost the first 30 ms.
#[test]
fn a_reply_that_is_still_prefilling_at_burst_expiry_keeps_its_opening() {
    let mut link = Link::after_jitter();
    link.silence(2 * 48_000);
    let skipped = link.skipped;
    link.block = PERIOD;
    link.arrivals
        .extend([0, 50, 100, 150, 180, 220, 220, 220, 220, 220].map(|ms| link.now + ms * 48));
    link.run();
    assert!(!link.controller.is_buffering());
    assert_eq!(link.skipped, skipped);
}

// oracle: regression, confirmation partway through prefill held a playable wave until the
// full learned target accumulated instead of starting on the 60 ms schedule.
#[test]
fn confirming_the_outage_does_not_extend_an_active_prefill() {
    let mut link = Link::with(60, Link::BLOCK, PERIOD / 2);
    link.play(300, |i| if i == 250 { 375 * 48 } else { 0 });
    let learned = link.controller.target();
    link.silence(link.buffered + 410 * 48);
    link.arrivals.extend([link.now; 4]);
    link.silence(195 * 48);
    link.queue(185 * 48);
    link.queue(46 * 48);
    link.silence(70 * 48);
    assert_eq!(link.controller.target(), learned);
    assert!(!link.controller.is_buffering());
}

// oracle: regression, trimming the first batch to the learned 102 ms left too little
// for the rest of the burst. Even 190 ms queued fell short with drift correction active.
#[test]
fn a_confirmed_burst_covers_the_wait_for_its_later_packets() {
    for delay in [150, 195] {
        let mut link = Link::with(60, Link::BLOCK, PERIOD);
        link.play(300, |i| if i == 250 { 75 * 48 } else { 0 });
        assert_eq!(link.controller.target(), 102 * 48);
        link.silence(link.buffered + 420 * 48);
        let underruns = link.underruns;
        link.arrivals.extend([link.now; 10]);
        link.arrivals.extend([link.now + delay * 48; 2]);
        link.run();
        assert_eq!(link.underruns, underruns, "delay: {delay}");
    }
}

// oracle: regression, a deferred 22 ms trim lowered the opening ceiling, so
// the first punctual block after the burst window discarded over 300 ms.
#[test]
fn a_long_reply_with_a_tail_survives_punctual_follow_ups() {
    let mut link = Link::after_jitter();
    link.silence(2 * 48_000);
    let skipped = link.skipped;
    link.queue(300 * 48);
    link.queue(46 * 48);
    link.queue(46 * 48);
    link.play(20, |_| Link::BLOCK);
    assert!(
        link.skipped - skipped <= 22 * 48,
        "skipped {} ms",
        (link.skipped - skipped) / 48
    );
}

// oracle: regression, catch-up expiry trimmed two late 185 ms waves a second time,
// discarding audio that would fit the running queue after the original opening trim.
#[test]
fn an_unconfirmed_wave_pair_covers_the_next_arrival() {
    let mut link = Link::after_jitter();
    link.silence(link.buffered + 800 * 48);
    let (skipped, underruns) = (link.skipped, link.underruns);
    link.block = 185 * 48;
    link.arrivals.extend([0, 0, 180, 180, 500].map(|ms| link.now + ms * 48));
    link.run();
    assert!(link.skipped - skipped <= 115 * 48);
    assert_eq!(link.underruns, underruns);
}

// oracle: regression, applying the opening trim a second time dropped a batch within the running limit.
#[test]
fn a_confirming_batch_that_fits_while_playing_is_kept() {
    let mut link = Link::with(60, Link::BLOCK, PERIOD);
    link.play(300, |i| if i == 250 { 75 * 48 } else { 0 });
    link.silence(link.buffered + 420 * 48);
    let (skipped, underruns) = (link.skipped, link.underruns);
    link.block = 90 * 48;
    link.arrivals
        .extend([0, 90, 90, 90, 90, 310].map(|ms| link.now + ms * 48));
    link.run();
    assert_eq!(link.skipped, skipped);
    assert_eq!(link.underruns, underruns);
}

// oracle: regression, the confirming batch retired a wave whose 375 ms opening ceiling still applied.
#[test]
fn a_confirming_batch_respects_the_long_opening_ceiling() {
    for (block, batch, follow_up) in [(46, 180, 330), (40, 200, 210)] {
        let mut link = Link::with(60, Link::BLOCK, PERIOD);
        link.play(300, |i| if i == 250 { 75 * 48 } else { 0 });
        link.silence(link.buffered + 420 * 48);
        let (skipped, underruns) = (link.skipped, link.underruns);
        link.queue(300 * 48);
        link.block = block * 48;
        link.arrivals.extend([link.now + batch * 48; 4]);
        link.arrivals.push(link.now + follow_up * 48);
        link.run();
        assert_eq!(link.skipped, skipped);
        assert_eq!(link.underruns, underruns);
    }
}

// oracle: regression, cancelling a deferred trim left a punctual reply 205 ms behind for tens of seconds.
#[test]
fn a_new_reply_discards_a_deferred_opening_backlog() {
    for pause in [420, 2_000] {
        let mut link = Link::after_jitter();
        link.silence(link.buffered + pause * 48);
        let opening = 6 * Link::BLOCK;
        link.arrivals.extend([link.now; 6]);
        link.send(40, |_| Link::BLOCK);
        let mut removed = 0;
        while !link.arrivals.is_empty() {
            let arrived = link.arrivals.iter().filter(|time| **time <= link.now).count();
            let available = link.buffered + arrived * Link::BLOCK;
            let skipped = link.skipped;
            link.callback();
            if link.skipped != skipped {
                assert!(
                    removed + link.skipped - skipped <= opening,
                    "trim cut punctual follow-ups"
                );
            }
            removed += available - link.buffered;
        }
        assert!(link.buffered <= 120 * 48, "buffered {} ms", link.buffered / 48);
        assert_eq!(link.controller.target(), 60 * 48);
    }
}

// oracle: regression, a third batch was cut more than the original opening trim
// and another underrun occurred before the following 370 ms arrival.
#[test]
fn later_parts_of_a_confirmed_burst_keep_their_running_cushion() {
    let mut link = Link::with(60, Link::BLOCK, PERIOD);
    link.play(300, |i| if i == 250 { 75 * 48 } else { 0 });
    link.silence(link.buffered + 440 * 48);
    let (skipped, underruns) = (link.skipped, link.underruns);
    link.arrivals.extend([link.now; 9]);
    link.arrivals
        .extend([10, 80, 130, 180, 180, 180, 180, 370].map(|ms| link.now + ms * 48));
    link.run();
    assert_eq!(link.underruns, underruns);
    assert!(link.skipped - skipped <= 9 * Link::BLOCK - 60 * 48 - PERIOD);
}

// oracle: regression, deferring only the first trim let a second batch leave the
// queue 210 ms behind when the burst expired below the running threshold.
#[test]
fn a_backlog_during_an_unconfirmed_burst_is_still_trimmed() {
    for (initial, arrivals, next) in [
        (2, &[40, 40, 40, 40, 40][..], 100),
        (5, &[40, 80, 120, 170, 200, 200, 200, 200, 200][..], 260),
    ] {
        let mut link = Link::after_jitter();
        link.silence(link.buffered + 800 * 48);
        link.arrivals.extend(core::iter::repeat_n(link.now, initial));
        link.arrivals.extend(arrivals.iter().map(|ms| link.now + ms * 48));
        link.play(40, |_| next * 48);
        assert!(link.buffered <= 120 * 48, "queued {} ms", link.buffered / 48);
    }
}

// oracle: regression, a deferred running trim for a 200 ms wave lost the
// ceiling protecting it when shorter waves followed at the burst boundary.
#[test]
fn a_deferred_running_trim_keeps_the_ceiling_for_its_wave() {
    let mut link = Link::after_jitter();
    link.silence(link.buffered + 48_000);
    let underruns = link.underruns;
    link.arrivals.extend([link.now; 2]);
    link.run();
    for _ in 0..5 {
        link.queue(Link::BLOCK);
    }
    link.queue(200 * 48);
    link.silence(190 * 48);
    link.block = 40 * 48;
    link.arrivals.extend([link.now; 5]);
    link.arrivals.push(link.now + 90 * 48);
    link.run();
    assert_eq!(link.underruns, underruns);
}

// oracle: regression, one packet in the middle of a delayed burst triggered
// an opening trim that starved the device before the last group arrived.
#[test]
fn an_intermediate_packet_keeps_enough_to_finish_a_split_catch_up() {
    let mut link = Link::after_jitter();
    let (learned, skipped) = (link.controller.target(), link.skipped);
    link.silence(link.buffered + 600 * 48);
    let underruns = link.underruns;
    link.arrivals.extend([link.now; 8]);
    link.arrivals.push(link.now + 50 * 48);
    link.arrivals.extend([link.now + 150 * 48; 5]);
    link.run();
    assert_eq!(link.underruns, underruns);
    assert_eq!(link.controller.target(), learned);
    assert!(link.skipped - skipped <= 8 * Link::BLOCK - 60 * 48 - PERIOD);
}

// oracle: regression, a partially applied opening trim counted against the
// next batch, causing a second discard and starving the device at 300 ms.
#[test]
fn an_incomplete_opening_trim_does_not_force_a_second_discard() {
    let mut link = Link::after_jitter();
    link.silence(2 * 48_000);
    let (skipped, underruns) = (link.skipped, link.underruns);
    link.arrivals.extend([link.now; 4]);
    link.arrivals
        .extend([50, 100, 150, 150, 150, 150, 150, 300].map(|ms| link.now + ms * 48));
    link.run();
    assert_eq!(link.underruns, underruns);
    assert!(link.skipped - skipped <= 4 * Link::BLOCK - 60 * 48 - PERIOD);
}

// oracle: regression, when long waves resumed over several callbacks the
// later discard could exceed the total trims at the configured target.
#[test]
fn split_long_waves_do_not_spend_the_same_trim_twice() {
    let mut link = Link::after_jitter();
    link.silence(link.buffered + 600 * 48);
    let skipped = link.skipped;
    link.block = 185 * 48;
    link.arrivals
        .extend([0, 0, 0, 50, 150, 170].map(|ms| link.now + ms * 48));
    link.run();
    // At the floor the opening keeps one wave and the target after the
    // callback. Two more waves arrive during the next 150 ms of playback.
    let opening = 2 * link.block - 60 * 48 - PERIOD;
    let later = 2 * link.block - 150 * 48;
    assert!(link.skipped - skipped <= opening + later);
}

// oracle: regression, the first on-time waves after a three-part recovery
// triggered a second discard 267 ms into resumed playback.
#[test]
fn a_recovered_stream_still_allows_the_next_punctual_wave() {
    let mut link = Link::with(60, Link::BLOCK, Link::CALLBACK);
    let outage = 30_000usize.div_ceil(46);
    link.send(outage + 40, |i| match i.checked_sub(outage) {
        Some(0) => 600 * 48,
        Some(10) => 650 * 48 - 10 * Link::BLOCK,
        Some(11) => 700 * 48 - 11 * Link::BLOCK,
        _ if i != 0 && i * 46 % 2_000 < 46 => 120 * 48,
        _ => 0,
    });

    while link.now < 30 * 48_000 {
        link.callback();
    }
    let skipped = link.skipped;
    link.run();
    assert!(link.skipped - skipped <= 10 * Link::BLOCK - 60 * 48 - Link::CALLBACK);
}

// oracle: regression, restoring the learned target while applying a small opening
// trim lowered the long wave's ceiling and discarded most of the following batch.
#[test]
fn restoring_the_target_preserves_the_trimmed_opening_ceiling() {
    let mut link = Link::with(60, Link::BLOCK, PERIOD);
    link.play(300, |i| if i == 250 { 75 * 48 } else { 0 });
    link.silence(link.buffered + 420 * 48);
    let (skipped, underruns) = (link.skipped, link.underruns);
    link.queue(300 * 48);
    link.arrivals
        .extend([0, 0, 160, 160, 180, 180, 400].map(|ms| link.now + ms * 48));
    link.run();
    assert_eq!(link.underruns, underruns);
    assert!(link.skipped - skipped <= 22 * 48);
}

// oracle: regression, waiting until the opening had played before trimming
// left a fresh reply 70 ms late, even when subsequent arrivals were punctual.
#[test]
fn a_fresh_opening_after_silence_returns_to_interactive_latency() {
    for (floor, block, count) in [(40u16, 40, 3), (40, 40, 6), (60, 46, 3), (60, 46, 6)] {
        let mut link = Link::with(u64::from(floor), Link::BLOCK, PERIOD);
        link.play(300, |i| if i == 250 { 120 * 48 } else { 0 });
        assert!(link.controller.target() > 120 * 48);
        link.silence(2 * 48_000);
        let underruns = link.underruns;
        link.block = block * 48;
        link.arrivals.extend(core::iter::repeat_n(link.now, count));
        link.play(40, |_| block * 48);
        assert_eq!(link.underruns, underruns);
        assert!(link.buffered <= (usize::from(floor) + 10) * 48);
    }
}
