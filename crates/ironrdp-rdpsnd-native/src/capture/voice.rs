//! Microphone capture through the voice processing unit of macOS and iOS.

use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use coreaudio::audio_unit::audio_format::LinearPcmFlags;
use coreaudio::audio_unit::render_callback::{Args, data};
use coreaudio::audio_unit::{AudioUnit, Element, IOType, SampleFormat, Scope, StreamFormat};
use cpal::StreamConfig;
use cpal::traits::StreamTrait;
use tracing::debug;

use super::{CaptureStopSignal, SinkState, push_samples};

/// `kAudioOutputUnitProperty_EnableIO`.
#[cfg(target_os = "ios")]
const ENABLE_IO: u32 = 2003;

/// `kAudioUnitProperty_SampleRate`.
const SAMPLE_RATE: u32 = 2;

/// `kAUVoiceIOProperty_OtherAudioDuckingConfiguration`, available from macOS 14 and iOS 17.
const OTHER_AUDIO_DUCKING_CONFIGURATION: u32 = 2108;

/// `AUVoiceIOOtherAudioDuckingConfiguration`.
#[repr(C)]
struct OtherAudioDucking {
    enable_advanced_ducking: u8,
    ducking_level: u32,
}

/// `kAUVoiceIOOtherAudioDuckingLevelMin`.
const DUCKING_LEVEL_MIN: u32 = 10;

/// The default microphone, without the sound that the default output device plays.
///
/// The unit reports no errors once it runs. `heard` is set whenever it delivers samples instead.
/// Dropping the stream stops it.
pub(super) struct VoiceStream(Mutex<AudioUnit>);

impl StreamTrait for VoiceStream {
    fn play(&self) -> Result<(), cpal::PlayStreamError> {
        let mut unit = self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        unit.start().map_err(|error| cpal::PlayStreamError::BackendSpecific {
            err: cpal::BackendSpecificError {
                description: error.to_string(),
            },
        })
    }

    fn pause(&self) -> Result<(), cpal::PauseStreamError> {
        let mut unit = self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        unit.stop().map_err(|error| cpal::PauseStreamError::BackendSpecific {
            err: cpal::BackendSpecificError {
                description: error.to_string(),
            },
        })
    }
}

// UNTESTED: the unit needs microphone access and real devices.
pub(super) fn open(
    sink_state: &Arc<Mutex<Option<SinkState>>>,
    stop_requested: &CaptureStopSignal,
    heard: &Arc<AtomicBool>,
) -> Result<VoiceStream, String> {
    let (unit, sample_rate) = open_unit(sink_state, stop_requested, heard)
        .map_err(|error| format!("could not set up voice processing: {error}"))?;

    let source = StreamConfig {
        channels: 1,
        sample_rate,
        buffer_size: cpal::BufferSize::Default,
    };
    let mut guard = sink_state.lock().map_err(|_| "capture state is poisoned")?;
    let state = guard.as_mut().ok_or("capture was stopped")?;
    state.set_layout(source, state.target.clone())?;
    Ok(VoiceStream(Mutex::new(unit)))
}

fn open_unit(
    sink_state: &Arc<Mutex<Option<SinkState>>>,
    stop_requested: &CaptureStopSignal,
    heard: &Arc<AtomicBool>,
) -> Result<(AudioUnit, u32), coreaudio::Error> {
    let mut unit = AudioUnit::new_uninitialized(IOType::VoiceProcessingIO)?;
    // iOS leaves the microphone off unless asked. The application configures its audio session for recording.
    #[cfg(target_os = "ios")]
    unit.set_property(ENABLE_IO, Scope::Input, Element::Input, Some(&1u32))?;
    // The unit runs at the rate of the microphone, for both directions, and always records one channel.
    let sample_rate: f64 = unit.get_property(SAMPLE_RATE, Scope::Output, Element::Input)?;
    let format = StreamFormat {
        sample_rate,
        sample_format: SampleFormat::F32,
        flags: LinearPcmFlags::IS_FLOAT | LinearPcmFlags::IS_PACKED,
        channels: 1,
    };
    unit.set_stream_format(format, Scope::Output, Element::Input)?;
    unit.set_stream_format(format, Scope::Input, Element::Output)?;

    // Voice processing turns down the sound of other applications. Ask for as little of that as possible.
    let ducking = OtherAudioDucking {
        enable_advanced_ducking: 0,
        ducking_level: DUCKING_LEVEL_MIN,
    };
    if let Err(error) = unit.set_property(
        OTHER_AUDIO_DUCKING_CONFIGURATION,
        Scope::Global,
        Element::Output,
        Some(&ducking),
    ) {
        debug!(%error, "Other applications keep the default ducking");
    }

    // The unit plays nothing itself. It takes the sound to remove from the output device.
    unit.set_render_callback(|args: Args<data::Interleaved<f32>>| {
        args.data.buffer.fill(0.0);
        Ok(())
    })?;
    let sink_state = Arc::clone(sink_state);
    let stop_requested = stop_requested.clone();
    let heard = Arc::clone(heard);
    unit.set_input_callback(move |args: Args<data::Interleaved<f32>>| {
        heard.store(true, Ordering::Relaxed);
        let samples = args.data.buffer.iter().copied();
        push_samples(
            &sink_state,
            samples.map(cpal::Sample::to_sample::<i16>),
            &stop_requested,
        );
        Ok(())
    })?;
    unit.initialize()?;
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the conversion saturates, and `set_layout` checks the rate"
    )]
    Ok((unit, sample_rate as u32))
}
