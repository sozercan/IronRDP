use ironrdp_rdpsnd::pdu::{AudioFormat, WaveFormat};
use ironrdp_rdpsnd_native::{is_pcm_capture_format, take_capture_packets};

// oracle: regression #2469
#[test]
fn consecutive_capture_uplink_failures_warn_once_until_recovery() {
    use core::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use ironrdp_core::encode_vec;
    use ironrdp_dvc::DvcProcessor as _;
    use ironrdp_rdpeai::client::{AudioPacketSink, RdpeaiCaptureHandler, RdpeaiClient};
    use ironrdp_rdpeai::pdu::{FormatsPdu, OpenPdu, OpenReplyPdu, RdpeaiPdu, Version, VersionPdu, pcm_format};
    use tracing_subscriber::layer::SubscriberExt as _;

    struct Capture {
        formats: Vec<AudioFormat>,
        sink: Arc<Mutex<Option<AudioPacketSink>>>,
    }

    impl RdpeaiCaptureHandler for Capture {
        fn supported_formats(&self) -> &[AudioFormat] {
            &self.formats
        }

        fn open(&mut self, _: &AudioFormat, _: &AudioFormat, _: usize, sink: AudioPacketSink) -> i32 {
            *self.sink.lock().unwrap() = Some(sink);
            OpenReplyPdu::S_OK
        }

        fn set_format(&mut self, _: &AudioFormat, _: usize) -> bool {
            true
        }

        fn close(&mut self) {
            *self.sink.lock().unwrap() = None;
        }
    }

    #[derive(Clone, Default)]
    struct Warnings(Arc<Mutex<Vec<String>>>);

    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Warnings {
        fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
            struct Message(String);
            impl tracing::field::Visit for Message {
                fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn core::fmt::Debug) {
                    if field.name() == "message" {
                        self.0 = format!("{value:?}");
                    }
                }
            }
            if event.metadata().target() == "ironrdp_rdpeai::client"
                && *event.metadata().level() == tracing::Level::WARN
            {
                let mut message = Message(String::new());
                event.record(&mut message);
                self.0.lock().unwrap().push(message.0);
            }
        }
    }

    let warnings = Warnings::default();
    let _guard = tracing::subscriber::set_default(tracing_subscriber::registry().with(warnings.clone()));
    let format = pcm_format(1, 16_000, 16);
    let sink = Arc::new(Mutex::new(None));
    let failing = Arc::new(AtomicBool::new(true));
    let uplink_failing = Arc::clone(&failing);
    let mut client = RdpeaiClient::new(
        Box::new(Capture {
            formats: vec![format.clone()],
            sink: Arc::clone(&sink),
        }),
        Box::new(move |_, _| {
            if uplink_failing.load(Ordering::Acquire) {
                Err(ironrdp_pdu::pdu_other_err!("capture queue full"))
            } else {
                Ok(())
            }
        }),
    );
    client.start(3).unwrap();
    for pdu in [
        RdpeaiPdu::Version(VersionPdu::new(Version::V1)),
        RdpeaiPdu::Formats(FormatsPdu::server(vec![format.clone()])),
    ] {
        client.process(3, &encode_vec(&pdu).unwrap()).unwrap();
    }

    for expected in [2, 4] {
        failing.store(true, Ordering::Release);
        let open = RdpeaiPdu::Open(OpenPdu {
            frames_per_packet: 2,
            initial_format: 0,
            capture_format: format.clone(),
        });
        client.process(3, &encode_vec(&open).unwrap()).unwrap();
        for _ in 0..3 {
            sink.lock().unwrap().as_mut().unwrap()(vec![0; 4]);
        }
        failing.store(false, Ordering::Release);
        sink.lock().unwrap().as_mut().unwrap()(vec![0; 4]);
        failing.store(true, Ordering::Release);
        sink.lock().unwrap().as_mut().unwrap()(vec![0; 4]);
        assert_eq!(
            warnings
                .0
                .lock()
                .unwrap()
                .iter()
                .filter(|message| message.as_str() == "Failed to uplink AUDIO_INPUT data")
                .count(),
            expected
        );
    }
}

#[test]
fn take_capture_packets_splits_exact_frames() {
    let mut buffer = vec![0u8; 10];
    for (i, b) in buffer.iter_mut().enumerate() {
        *b = u8::try_from(i).expect("small index");
    }
    let packets = take_capture_packets(&mut buffer, 4);
    assert_eq!(packets.len(), 2);
    assert_eq!(packets[0], vec![0, 1, 2, 3]);
    assert_eq!(packets[1], vec![4, 5, 6, 7]);
    assert_eq!(buffer, vec![8, 9]);
}

// oracle: regression #2469, a 4,096-frame stereo callback with two-byte packets
#[test]
fn capture_callback_packets_do_not_retain_oversized_allocations() {
    let data: Vec<u8> = (0..=250u8).cycle().take(16_385).collect();
    let mut buffer = data.clone();

    let packets = take_capture_packets(&mut buffer, 2);

    assert_eq!(packets.len(), 8_192);
    assert!(packets.iter().map(Vec::capacity).sum::<usize>() <= 2 * data.len());
    assert!(packets.iter().flatten().copied().eq(data[..16_384].iter().copied()));
    assert_eq!(buffer, data[16_384..]);
}

#[test]
fn take_capture_packets_zero_size_is_noop() {
    let mut buffer = vec![1, 2, 3];
    let packets = take_capture_packets(&mut buffer, 0);
    assert!(packets.is_empty());
    assert_eq!(buffer, vec![1, 2, 3]);
}

#[test]
fn plain_pcm_is_capture_format() {
    let fmt = AudioFormat {
        format: WaveFormat::PCM,
        n_channels: 1,
        n_samples_per_sec: 16_000,
        n_avg_bytes_per_sec: 32_000,
        n_block_align: 2,
        bits_per_sample: 16,
        data: None,
    };
    assert!(is_pcm_capture_format(&fmt));
}

#[test]
fn extensible_pcm_subtype_is_capture_format() {
    // wValidBitsPerSample=16, dwChannelMask=SPEAKER_FRONT_CENTER, SubFormat=PCM
    let mut data = vec![16, 0, 0x04, 0x00, 0x00, 0x00];
    data.extend_from_slice(&[
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
    ]);
    let fmt = AudioFormat {
        format: WaveFormat::EXTENSIBLE,
        n_channels: 1,
        n_samples_per_sec: 16_000,
        n_avg_bytes_per_sec: 32_000,
        n_block_align: 2,
        bits_per_sample: 16,
        data: Some(data),
    };
    assert!(is_pcm_capture_format(&fmt));
}

#[test]
fn extensible_non_pcm_subtype_is_rejected() {
    let mut data = vec![16, 0, 0x04, 0x00, 0x00, 0x00];
    // IEEE_FLOAT subtype
    data.extend_from_slice(&[
        0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
    ]);
    let fmt = AudioFormat {
        format: WaveFormat::EXTENSIBLE,
        n_channels: 1,
        n_samples_per_sec: 16_000,
        n_avg_bytes_per_sec: 32_000,
        n_block_align: 2,
        bits_per_sample: 16,
        data: Some(data),
    };
    assert!(!is_pcm_capture_format(&fmt));
}

// oracle: mutant unencodable formats offered, or PCM offered before compressed formats
#[test]
fn capture_offers_encodable_formats_compressed_first() {
    use ironrdp_rdpeai::client::RdpeaiCaptureHandler as _;
    use ironrdp_rdpeai::pdu::pcm_format;
    use ironrdp_rdpsnd::codec;
    use ironrdp_rdpsnd_native::RdpeaiCaptureBackend;

    let server = vec![
        pcm_format(1, 16_000, 16),
        codec::gsm610_format(8_000),
        codec::alaw_format(1, 8_000),
        codec::ms_adpcm_format(1, 22_050, 512),
        pcm_format(2, 44_100, 8),
    ];

    let chosen = RdpeaiCaptureBackend::new().choose_formats(&server);

    // GSM 6.10 has no encoder; every other format is offered, compressed ones before PCM.
    assert_eq!(chosen.len(), 4);
    assert!(!chosen.contains(&codec::gsm610_format(8_000)));
    let first_pcm = chosen.iter().position(is_pcm_capture_format).unwrap();
    assert!(chosen[..first_pcm].iter().all(|format| !is_pcm_capture_format(format)));
    assert!(chosen[first_pcm..].iter().all(is_pcm_capture_format));
    assert_eq!(first_pcm, 2);
}

// oracle: mutant reject PCM above 48 kHz during native format negotiation
#[test]
fn capture_negotiation_preserves_high_rate_and_multichannel_pcm() {
    use ironrdp_rdpeai::client::RdpeaiCaptureHandler as _;
    use ironrdp_rdpeai::pdu::pcm_format;
    use ironrdp_rdpsnd_native::RdpeaiCaptureBackend;

    let high_rate = pcm_format(1, 192_000, 16);
    let multichannel = pcm_format(6, 48_000, 16);
    let server = [high_rate, multichannel];

    assert_eq!(RdpeaiCaptureBackend::new().choose_formats(&server), server);
}

// oracle: mutant accepting a capture format with no encoder.
#[test]
fn capture_refuses_a_format_without_an_encoder_before_opening_the_microphone() {
    use ironrdp_rdpeai::client::RdpeaiCaptureHandler as _;
    use ironrdp_rdpeai::pdu::{OpenReplyPdu, pcm_format};
    use ironrdp_rdpsnd::codec;
    use ironrdp_rdpsnd_native::RdpeaiCaptureBackend;

    let mut backend = RdpeaiCaptureBackend::new();

    // Refused before any device is opened.
    let result = backend.open(
        &pcm_format(1, 16_000, 16),
        &codec::gsm610_format(8_000),
        640,
        Box::new(|_| {}),
    );

    assert_eq!(result, OpenReplyPdu::E_FAIL);
}

// oracle: mutant guard against the playback fallback list dropping GSM 6.10 or advertising a format it cannot decode
#[test]
fn playback_fallback_formats_are_decodable_and_include_gsm610() {
    use ironrdp_rdpsnd::client::RdpsndClientHandler as _;
    use ironrdp_rdpsnd::codec::{self, AudioDecoder};
    use ironrdp_rdpsnd_native::cpal::RdpsndBackend;

    let backend = RdpsndBackend::new();
    let formats = backend.get_formats();

    assert!(formats.contains(&codec::gsm610_format(8_000)));
    // Opus, offered with the `opus` feature, goes to the native Opus decoder instead.
    assert!(
        formats
            .iter()
            .filter(|format| format.format != WaveFormat::OPUS)
            .all(AudioDecoder::supports)
    );
}

// oracle: mutant undecodable formats advertised or the server's order lost
// WASAPI opens every layout, so the device does not filter the formats on Windows.
#[cfg(windows)]
#[test]
fn playback_advertises_decodable_formats_in_server_order() {
    use ironrdp_rdpsnd::client::RdpsndClientHandler as _;
    use ironrdp_rdpsnd::codec;
    use ironrdp_rdpsnd_native::cpal::RdpsndBackend;

    let pcm = AudioFormat {
        format: WaveFormat::PCM,
        n_channels: 2,
        n_samples_per_sec: 44_100,
        n_avg_bytes_per_sec: 176_400,
        n_block_align: 4,
        bits_per_sample: 16,
        data: None,
    };
    let mp3 = AudioFormat {
        format: WaveFormat::MPEGLAYER3,
        n_channels: 2,
        n_samples_per_sec: 44_100,
        n_avg_bytes_per_sec: 16_000,
        n_block_align: 1,
        bits_per_sample: 0,
        data: None,
    };
    let server = vec![
        codec::ms_adpcm_format(2, 44_100, 2048),
        mp3,
        codec::gsm610_format(8_000),
        pcm.clone(),
        codec::ima_adpcm_format(1, 22_050, 512),
        codec::mulaw_format(2, 22_050),
    ];

    let chosen = RdpsndBackend::new().choose_formats(&server);

    assert_eq!(
        chosen,
        vec![
            codec::ms_adpcm_format(2, 44_100, 2048),
            codec::gsm610_format(8_000),
            pcm,
            codec::ima_adpcm_format(1, 22_050, 512),
            codec::mulaw_format(2, 22_050),
        ]
    );
}

mod playback_startup {
    use core::time::Duration;
    use std::borrow::Cow;

    use ironrdp_rdpeai::pdu::pcm_format;
    use ironrdp_rdpsnd::client::RdpsndClientHandler as _;
    use ironrdp_rdpsnd_native::DeviceSelector;
    use ironrdp_rdpsnd_native::cpal::{PlaybackConfig, RdpsndBackend};

    fn missing_output(target_ms: u64) -> RdpsndBackend {
        RdpsndBackend::with_config(PlaybackConfig {
            device: DeviceSelector::Id("no-such-host-or-device".to_owned()),
            latency: Duration::from_millis(target_ms),
        })
    }

    // oracle: regression, two seconds of leading digital silence filled the ring while the device
    // was opening. The first nonzero block was dropped and the reported delay stayed at two seconds.
    #[test]
    fn a_missing_output_cannot_fill_the_interactive_queue_with_leading_silence() {
        let mut backend = missing_output(60);
        let pcm = pcm_format(2, 48_000, 16);
        let silence = [0; 960 * 4]; // 20 ms of stereo
        for _ in 0..110 {
            backend.wave(&pcm, 0, Cow::Borrowed(&silence));
        }
        let before = backend.playback_latency();
        let mut onset = silence;
        onset[2] = 1; // Even one quiet sample in the right channel starts the sound.
        backend.wave(&pcm, 0, Cow::Borrowed(&onset));
        assert_eq!(backend.playback_latency() - before, Duration::from_millis(20));
        assert!((Duration::from_millis(60)..=Duration::from_millis(120)).contains(&before));

        // Silence after the onset carries timing and must survive.
        for _ in 0..15 {
            backend.wave(&pcm, 0, Cow::Borrowed(&silence));
        }
        assert_eq!(backend.playback_latency() - before, Duration::from_millis(320));
    }

    // oracle: mutant dropping a long opening block at ordinary playback latency, or allowing a
    // single silent wave to take the whole ring even at an interactive target.
    #[rstest::rstest]
    #[case::interactive(60, 120)]
    #[case::ordinary(100, 500)]
    fn a_long_silent_first_wave_respects_the_configured_playback_mode(#[case] target_ms: u64, #[case] queued_ms: u64) {
        let mut backend = missing_output(target_ms);
        let pcm = pcm_format(1, 16_000, 16);
        backend.wave(&pcm, 0, Cow::Owned(vec![0; 16_000]));
        assert_eq!(backend.playback_latency(), Duration::from_millis(queued_ms));
    }
}

// oracle: mutant server-chosen layouts sizing unbounded buffers
#[test]
fn playback_refuses_extreme_channel_counts_and_rates() {
    use ironrdp_rdpsnd::client::RdpsndClientHandler as _;
    use ironrdp_rdpsnd_native::cpal::RdpsndBackend;

    let pcm = |channels: u16, rate: u32| AudioFormat {
        format: WaveFormat::PCM,
        n_channels: channels,
        n_samples_per_sec: rate,
        n_avg_bytes_per_sec: rate.saturating_mul(u32::from(channels) * 2),
        n_block_align: channels.saturating_mul(2),
        bits_per_sample: 16,
        data: None,
    };
    let server = vec![pcm(9, 48_000), pcm(2, 3_999), pcm(2, 192_001), pcm(u16::MAX, u32::MAX)];

    // Each of these would size the playback buffer from a server-chosen value.
    assert!(RdpsndBackend::new().choose_formats(&server).is_empty());
}

// oracle: mutant the Media Foundation AAC path panics, hangs or wedges the backend on hostile frames
#[cfg(windows)]
#[test]
fn malformed_aac_frames_leave_the_backend_usable() {
    use std::borrow::Cow;

    use ironrdp_rdpsnd::client::RdpsndClientHandler as _;
    use ironrdp_rdpsnd_native::cpal::RdpsndBackend;

    // The format Windows Server 2025 offers for AAC: no HEAACWAVEINFO bytes.
    let aac = AudioFormat {
        format: WaveFormat::AAC_MS,
        n_channels: 2,
        n_samples_per_sec: 44_100,
        n_avg_bytes_per_sec: 12_000,
        n_block_align: 4,
        bits_per_sample: 16,
        data: None,
    };
    let mut state: u32 = 0x1234_5678;
    let mut noise = |len: usize| -> Vec<u8> {
        core::iter::repeat_with(|| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state.to_le_bytes()[0]
        })
        .take(len)
        .collect()
    };
    let mut frames = vec![
        Vec::new(),
        vec![0x21],
        vec![0xFF, 0xF1, 0x50, 0x80, 0xFF, 0xFF, 0xFC], // ADTS header with an impossible length
        vec![0xFF; 4096],
    ];
    frames.extend((0..32).map(|index| noise(1 + index * 37)));

    let mut backend = RdpsndBackend::new();
    for frame in &frames {
        backend.wave(&aac, 0, Cow::Borrowed(frame));
    }
    // The backend still answers after the hostile frames, and closes cleanly.
    let _ = backend.playback_latency();
    backend.close();
}

// oracle: regression, opening the microphone stalled the session and capture filled the ordinary input queue.
#[tokio::test]
async fn microphone_open_and_capture_do_not_block_the_session_or_outlive_the_channel() {
    use core::time::Duration;
    use std::sync::mpsc;

    use ironrdp_client::audio::__test_audio_input;
    use ironrdp_client::rdp::{DvcInstanceMessages, RdpInputEvent, RdpInputSender};
    use ironrdp_core::{decode, encode_vec};
    use ironrdp_dvc::pdu::{DrdynvcClientPdu, DrdynvcDataPdu};
    use ironrdp_pdu::PduResult;
    use ironrdp_rdpeai::client::{AudioPacketSink, RdpeaiCaptureHandler};
    use ironrdp_rdpeai::pdu::{
        FormatChangePdu, FormatsPdu, OpenPdu, OpenReplyPdu, RdpeaiPdu, Version, VersionPdu, pcm_format,
    };

    struct DelayedMic {
        formats: Vec<AudioFormat>,
        release: mpsc::Receiver<()>,
        sink: Option<AudioPacketSink>,
    }

    impl RdpeaiCaptureHandler for DelayedMic {
        fn supported_formats(&self) -> &[AudioFormat] {
            &self.formats
        }

        fn open(&mut self, _: &AudioFormat, _: &AudioFormat, _: usize, mut sink: AudioPacketSink) -> i32 {
            // This sample arrives before the Open reply and must never reach Windows.
            sink(vec![1; 4]);
            if self.release.recv_timeout(Duration::from_secs(5)).is_err() {
                return OpenReplyPdu::E_FAIL;
            }
            self.sink = Some(sink);
            OpenReplyPdu::S_OK
        }

        fn set_format(&mut self, _: &AudioFormat, _: usize) -> bool {
            false
        }

        fn set_format_ordered(
            &mut self,
            _: &AudioFormat,
            _: usize,
            confirm: &mut dyn FnMut() -> PduResult<()>,
        ) -> PduResult<bool> {
            // Fill the uplink with old-format audio before changing format.
            for _ in 0..32 {
                self.sink.as_mut().unwrap()(vec![2; 4]);
            }
            confirm()?;
            Ok(true)
        }

        fn close(&mut self) {
            self.sink = None;
        }
    }

    fn replies(event: DvcInstanceMessages) -> Vec<RdpeaiPdu> {
        let (id, messages) = event.__test_into_open().unwrap();
        assert_eq!(id, 3);
        messages
            .iter()
            .map(|message| {
                let encoded = message.encode_unframed_pdu().unwrap();
                let DrdynvcClientPdu::Data(DrdynvcDataPdu::Data(data)) = decode(&encoded).unwrap() else {
                    unreachable!();
                };
                decode(data.data()).unwrap()
            })
            .collect()
    }

    async fn next(receiver: &mut tokio::sync::mpsc::Receiver<RdpInputEvent>) -> DvcInstanceMessages {
        let Some(RdpInputEvent::SendDvcInstanceMessages(batch)) =
            tokio::time::timeout(Duration::from_secs(5), receiver.recv())
                .await
                .unwrap()
        else {
            unreachable!();
        };
        batch
    }

    let (release, wait) = mpsc::channel();
    let formats = vec![pcm_format(1, 16_000, 16), pcm_format(1, 48_000, 16)];
    let backend = DelayedMic {
        formats: formats.clone(),
        release: wait,
        sink: None,
    };
    let (sender, mut receiver) = RdpInputSender::channel(16);
    let mut channel = __test_audio_input(3, sender, Box::new(backend)).unwrap();
    channel.start(3).unwrap();
    let version = RdpeaiPdu::Version(VersionPdu::new(Version::V1));
    let change = RdpeaiPdu::FormatChange(FormatChangePdu::new(1));
    for request in [
        version.clone(),
        RdpeaiPdu::Formats(FormatsPdu::server(formats.clone())),
        RdpeaiPdu::Open(OpenPdu {
            frames_per_packet: 2,
            initial_format: 0,
            capture_format: formats[0].clone(),
        }),
        change.clone(),
    ] {
        assert!(channel.process(3, &encode_vec(&request).unwrap()).unwrap().is_empty());
    }
    // The session can still deliver replies and process input while the device is opening.
    assert_eq!(replies(next(&mut receiver).await), [version]);
    assert_eq!(
        replies(next(&mut receiver).await),
        [RdpeaiPdu::DataIncoming, RdpeaiPdu::Formats(FormatsPdu::client(formats))]
    );
    assert!(receiver.is_empty());
    release.send(()).unwrap();
    assert_eq!(
        replies(next(&mut receiver).await),
        [
            RdpeaiPdu::FormatChange(FormatChangePdu::new(0)),
            RdpeaiPdu::OpenReply(OpenReplyPdu::ok()),
        ]
    );
    let mut samples = Vec::new();
    for _ in 0..4 {
        samples.push(next(&mut receiver).await);
    }
    assert_eq!(replies(next(&mut receiver).await), [change]);
    // A stalled session drops expired audio even when the same channel is still open.
    tokio::time::sleep(Duration::from_millis(75)).await;
    assert!(samples.drain(..).all(|batch| batch.__test_into_open().is_none()));
    let change_back = RdpeaiPdu::FormatChange(FormatChangePdu::new(0));
    channel.process(3, &encode_vec(&change_back).unwrap()).unwrap();
    for _ in 0..4 {
        samples.push(next(&mut receiver).await);
    }
    assert_eq!(replies(next(&mut receiver).await), [change_back]);
    channel.close(3);
    assert!(samples.into_iter().all(|batch| batch.__test_into_open().is_none()));
}

// oracle: regression, Windows can reopen a channel while both earlier devices are still shutting down.
#[tokio::test]
async fn microphone_reopen_waits_for_teardown_without_rejecting_the_channel() {
    use core::time::Duration;

    use ironrdp_client::audio::__test_audio_listener;
    use ironrdp_client::rdp::{RdpInputEvent, RdpInputSender};
    use ironrdp_core::encode_vec;
    use ironrdp_dvc::DvcChannelListener as _;
    use ironrdp_rdpeai::pdu::{RdpeaiPdu, Version, VersionPdu};

    let (sender, mut receiver) = RdpInputSender::channel(16);
    let (mut listener, workers) = __test_audio_listener(sender);
    // Hold both worker slots as a slow device close would, without accessing a microphone.
    let closing = workers.try_acquire_many(2).unwrap();
    let version = encode_vec(&RdpeaiPdu::Version(VersionPdu::new(Version::V1))).unwrap();
    let mut first = listener.create(7).expect("reopen during teardown");
    first.start(7).unwrap();
    first.process(7, &version).unwrap();
    let mut next = listener.create(8).unwrap();
    assert!(listener.create(9).is_none());
    first.close(7);
    next.start(8).unwrap();
    next.process(8, &version).unwrap();
    tokio::task::yield_now().await;
    assert!(receiver.is_empty());
    drop(closing);
    let Some(RdpInputEvent::SendDvcInstanceMessages(reply)) =
        tokio::time::timeout(Duration::from_secs(5), receiver.recv())
            .await
            .unwrap()
    else {
        panic!("missing microphone negotiation");
    };
    assert_eq!(reply.__test_into_open().unwrap().0, 8);
    next.close(8);
}
