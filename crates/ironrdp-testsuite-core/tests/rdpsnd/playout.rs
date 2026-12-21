use core::time::Duration;

use ironrdp_rdpsnd::playout::{Period, PlayoutController, stretch};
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

/// A device fed by wave blocks over an ordered stream: a block arrives `late(index)` frames after its due time, and
/// never before the block sent ahead of it.
struct Link {
    controller: PlayoutController,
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
            buffered: 0,
            arrivals: Vec::new(),
            block,
            period,
            now: 0,
            underruns: 0,
            skipped: 0,
        }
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

    fn callback(&mut self) {
        let now = self.now;
        let arrived = self.arrivals.iter().filter(|arrival| **arrival <= now).count();
        self.arrivals.retain(|arrival| now < *arrival);
        self.buffered += arrived * self.block;
        match self.controller.next_period(self.buffered, self.period) {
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
