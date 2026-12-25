//! Audio output ([MS-RDPEA]) and audio input ([MS-RDPEAI]) wiring.
//!
//! One playback backend serves the static `RDPSND` channel and the `AUDIO_PLAYBACK_DVC` and
//! `AUDIO_PLAYBACK_LOSSY_DVC` dynamic channels. Windows 8 and later servers use the dynamic channel,
//! which rides the UDP transport when one is up, and keep the static channel as the fallback.
//!
//! [MS-RDPEA]: https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rdpea/bea2d5cf-e3b9-4419-92e5-0e074ff9bc5b
//! [MS-RDPEAI]: https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rdpeai/2eb8be0c-4f17-418b-9911-edb8d2ffcde5

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use core::time::Duration;
use std::borrow::Cow;
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::time::Instant;

use ironrdp_core::impl_as_any;
use ironrdp_dvc::{DrdynvcClient, DvcChannelListener, DvcClientProcessor, DvcMessage, DvcProcessor};
use ironrdp_pdu::{PduResult, pdu_other_err};
use ironrdp_rdpeai::client::{RdpeaiCaptureHandler, RdpeaiClient};
use ironrdp_rdpsnd::client::{Clock, DVC_CHANNEL_NAME, LOSSY_DVC_CHANNEL_NAME, RdpsndClientHandler, RdpsndDvcState};
use ironrdp_rdpsnd::pdu::{AudioFormat, AudioFormatFlags, PitchPdu, QualityMode, VolumePdu};
use ironrdp_rdpsnd_native::capture::CaptureConfig;
use ironrdp_rdpsnd_native::cpal::{PlaybackConfig, RdpsndBackend};
pub use ironrdp_rdpsnd_native::{AudioDeviceInfo, Direction, list_devices};
use ironrdp_rdpsnd_native::{CaptureStopSignal, DeviceSelector, RdpeaiCaptureBackend};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tracing::{debug, warn};

use crate::rdp::{DvcInstanceMessages, RdpInputEvent, RdpInputSender};

/// `.rdp` property naming the audio output device (IronRDP extension).
pub const OUTPUT_DEVICE_PROPERTY: &str = "ironrdp_audiooutputdevice";

/// `.rdp` property naming the audio input device (IronRDP extension).
pub const INPUT_DEVICE_PROPERTY: &str = "ironrdp_audioinputdevice";

/// `.rdp` property holding the playback latency target in milliseconds (IronRDP extension).
pub const LATENCY_PROPERTY: &str = "ironrdp_audiolatency";

/// Audio device and buffering settings.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AudioConfig {
    /// Output device: a device ID or (part of) a device name. `None` follows the system default.
    pub output_device: Option<String>,
    /// Input device: a device ID or (part of) a device name. `None` follows the system default.
    pub input_device: Option<String>,
    /// Removes echo and background noise from the default microphone, on macOS.
    pub voice_processing: bool,
    /// Audio kept buffered ahead of the output device. `None` uses the backend default (100 ms).
    pub latency: Option<Duration>,
}

impl AudioConfig {
    pub(crate) fn playback(&self) -> PlaybackConfig {
        let mut config = PlaybackConfig::default();
        if let Some(device) = &self.output_device {
            config.device = DeviceSelector::parse(device);
        }
        if let Some(latency) = self.latency {
            config.latency = latency;
        }
        config
    }

    pub(crate) fn capture(&self) -> CaptureConfig {
        CaptureConfig {
            device: self
                .input_device
                .as_deref()
                .map_or(DeviceSelector::Default, DeviceSelector::parse),
            voice_processing: self.voice_processing,
        }
    }
}

/// Monotonic clock for Wave Confirm timing.
pub(crate) fn clock() -> Clock {
    let origin = Instant::now();
    Box::new(move || origin.elapsed())
}

/// Playback backend shared by the static and dynamic audio output channels.
#[derive(Debug, Clone)]
pub(crate) struct SharedPlayback {
    backend: Arc<Mutex<RdpsndBackend>>,
    /// Snapshot of the backend's fallback format list, which never changes.
    formats: Arc<[AudioFormat]>,
}

impl SharedPlayback {
    pub(crate) fn new(config: &AudioConfig) -> Self {
        let backend = RdpsndBackend::with_config(config.playback());
        let formats = backend.get_formats().into();
        Self {
            backend: Arc::new(Mutex::new(backend)),
            formats,
        }
    }

    fn with_backend<T>(&self, f: impl FnOnce(&mut RdpsndBackend) -> T) -> T {
        f(&mut self.backend.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

impl RdpsndClientHandler for SharedPlayback {
    fn get_flags(&self) -> AudioFormatFlags {
        self.with_backend(|backend| backend.get_flags())
    }

    fn get_formats(&self) -> &[AudioFormat] {
        &self.formats
    }

    fn choose_formats(&self, server_formats: &[AudioFormat]) -> Vec<AudioFormat> {
        self.with_backend(|backend| backend.choose_formats(server_formats))
    }

    fn wave(&mut self, format: &AudioFormat, ts: u32, data: Cow<'_, [u8]>) {
        self.with_backend(|backend| backend.wave(format, ts, data));
    }

    fn playback_latency(&self) -> Duration {
        self.with_backend(|backend| backend.playback_latency())
    }

    fn set_volume(&mut self, volume: VolumePdu) {
        self.with_backend(|backend| backend.set_volume(volume));
    }

    fn set_pitch(&mut self, pitch: PitchPdu) {
        self.with_backend(|backend| backend.set_pitch(pitch));
    }

    fn close(&mut self) {
        self.with_backend(RdpsndBackend::close);
    }
}

/// Registers the audio output dynamic channels, backed by `playback`.
///
/// Both channels share one negotiation state; see [`RdpsndDvcState`].
pub(crate) fn attach_playback(
    drdynvc: DrdynvcClient,
    playback: &SharedPlayback,
    quality_mode: QualityMode,
) -> DrdynvcClient {
    let state = RdpsndDvcState::new(Box::new(playback.clone()))
        .with_quality_mode(quality_mode)
        .with_clock(clock());
    let lossy = state.clone();
    drdynvc
        .with_dynamic_channel_factory(DVC_CHANNEL_NAME, move || state.channel())
        .with_dynamic_channel_factory(LOSSY_DVC_CHANNEL_NAME, move || lossy.lossy_channel())
}

/// Every new microphone channel gets a fresh capture device and cancellation signal.
pub(crate) struct AudioInputListener {
    sender: RdpInputSender,
    config: AudioConfig,
    channels: Arc<Semaphore>,
    workers: Arc<Semaphore>,
}

impl AudioInputListener {
    pub(crate) fn new(sender: RdpInputSender, config: AudioConfig) -> Self {
        // Allow a reopen while the previous device is stopping, but bound slow or stuck device opens.
        Self {
            sender,
            config,
            channels: Arc::new(Semaphore::new(2)),
            workers: Arc::new(Semaphore::new(2)),
        }
    }
}

impl DvcChannelListener for AudioInputListener {
    fn channel_name(&self) -> &str {
        ironrdp_rdpeai::CHANNEL_NAME
    }

    fn create(&mut self, channel_id: u32) -> Option<Box<dyn DvcClientProcessor>> {
        let backend = RdpeaiCaptureBackend::with_config(self.config.capture());
        let stop = backend.stop_signal();
        AudioInput::spawn(self, channel_id, Box::new(backend), stop)
    }

    fn is_available(&self) -> bool {
        self.channels.available_permits() != 0
    }
}

/// The session never waits for the recording device, including on channel close.
struct AudioInput {
    channel: Option<OwnedSemaphorePermit>,
    waiting: Option<tokio::task::JoinHandle<()>>,
    requests: Option<mpsc::SyncSender<Vec<u8>>>,
    open: Arc<AtomicBool>,
    stop: CaptureStopSignal,
}

impl AudioInput {
    fn spawn(
        listener: &AudioInputListener,
        channel_id: u32,
        backend: Box<dyn RdpeaiCaptureHandler>,
        stop: CaptureStopSignal,
    ) -> Option<Box<dyn DvcClientProcessor>> {
        // A channel releases its slot on Close, but a slow native device can still own its worker.
        let channel = Arc::clone(&listener.channels).try_acquire_owned().ok()?;
        let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(8);
        let open = Arc::new(AtomicBool::new(true));
        let mut processor = Self {
            channel: Some(channel),
            waiting: None,
            requests: Some(tx),
            open: Arc::clone(&open),
            stop,
        };
        let sender = listener.sender.clone();
        let start = move |slot: OwnedSemaphorePermit| {
            let result = std::thread::Builder::new().name("rdpeai".to_owned()).spawn(move || {
                let _slot = slot;
                if let Err(error) = run_capture(channel_id, &sender, backend, &open, rx) {
                    warn!(%error, "Failed to process microphone request");
                }
            });
            if let Err(error) = result {
                warn!(%error, "Could not start microphone worker");
                return false;
            }
            true
        };
        let workers = Arc::clone(&listener.workers);
        if let Ok(slot) = Arc::clone(&workers).try_acquire_owned() {
            if !start(slot) {
                return None;
            }
        } else {
            // Queue negotiation while earlier devices stop, without blocking RDP or spawning extra threads.
            let current = Arc::clone(&processor.open);
            processor.waiting = Some(tokio::runtime::Handle::try_current().ok()?.spawn(async move {
                if let Ok(slot) = workers.acquire_owned().await
                    && current.load(Ordering::Acquire)
                {
                    start(slot);
                }
            }));
        }
        Some(Box::new(processor))
    }

    fn stop(&mut self) {
        self.open.store(false, Ordering::Release);
        if let Some(waiting) = self.waiting.take() {
            waiting.abort();
        }
        self.channel = None;
        self.stop.request_stop();
        self.requests = None;
    }
}

impl Drop for AudioInput {
    fn drop(&mut self) {
        self.stop();
    }
}

impl_as_any!(AudioInput);

impl DvcClientProcessor for AudioInput {}

impl DvcProcessor for AudioInput {
    fn channel_name(&self) -> &str {
        ironrdp_rdpeai::CHANNEL_NAME
    }

    fn max_message_size(&self) -> Option<usize> {
        // Only version, format and recording control messages are expected from the server.
        Some(256 * 1024)
    }

    fn start(&mut self, _channel_id: u32) -> PduResult<Vec<DvcMessage>> {
        Ok(Vec::new())
    }

    fn process(&mut self, _channel_id: u32, payload: &[u8]) -> PduResult<Vec<DvcMessage>> {
        self.requests
            .as_ref()
            .ok_or_else(|| pdu_other_err!("microphone channel closed"))?
            .try_send(payload.to_vec())
            .map_err(|_| pdu_other_err!("microphone control queue unavailable"))?;
        Ok(Vec::new())
    }

    fn close(&mut self, _channel_id: u32) {
        self.stop();
    }
}

/// Keep control replies ordered with data without making the device callback wait for queue space.
fn run_capture(
    channel_id: u32,
    sender: &RdpInputSender,
    backend: Box<dyn RdpeaiCaptureHandler>,
    open: &Arc<AtomicBool>,
    requests: mpsc::Receiver<Vec<u8>>,
) -> PduResult<()> {
    // Each server request produces at most one batch, potentially under the native format-change lock.
    // Stage it there and wait for space only once the device lock has been released.
    let reply = Arc::new(Mutex::new(None));
    let pending = Arc::clone(&reply);
    let current = Arc::clone(open);
    let control = Box::new(move |id, messages| {
        let batch = DvcInstanceMessages::new(id, messages, Arc::clone(&current));
        *pending.lock().unwrap_or_else(PoisonError::into_inner) = Some(RdpInputEvent::SendDvcInstanceMessages(batch));
        Ok(())
    });

    let packets = Arc::new(Semaphore::new(4));
    let input = sender.clone();
    let current = Arc::clone(open);
    let pending = Arc::clone(&reply);
    // A microphone that Windows hears nothing from is otherwise indistinguishable from a silent one.
    let counts = Arc::new(PacketCounts::default());
    let counted = Arc::clone(&counts);
    let mut client = RdpeaiClient::new(backend, control)
        .with_ordered_replies()
        .with_packet_uplink(Box::new(move |id, messages| {
            // Discard samples that could overtake a confirmation or fill the shared input queue.
            let Ok(reply) = pending.try_lock() else {
                counted.held.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            };
            if reply.is_some() || !current.load(Ordering::Acquire) {
                counted.held.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
            let Ok(slot) = Arc::clone(&packets).try_acquire_owned() else {
                counted.busy.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            };
            let deadline = Instant::now() + Duration::from_millis(60);
            let open = Arc::clone(&current);
            let sent = Arc::clone(&counted);
            input
                .try_send_dvc(id, messages, move || {
                    drop(slot);
                    let fresh = open.load(Ordering::Acquire) && Instant::now() < deadline;
                    let count = if fresh { &sent.forwarded } else { &sent.expired };
                    count.fetch_add(1, Ordering::Relaxed);
                    fresh
                })
                .map_err(|_| {
                    counted.refused.fetch_add(1, Ordering::Relaxed);
                    pdu_other_err!("send audio input messages to the event loop")
                })
        }));

    client.start(channel_id)?;
    for request in requests {
        if !open.load(Ordering::Acquire) {
            break;
        }
        let result = client.process(channel_id, &request);
        let mut pending = reply.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(event) = pending.take()
            && !sender.blocking_send(event)
        {
            break;
        }
        drop(pending);
        if let Err(error) = result {
            client.close(channel_id);
            counts.report();
            return Err(error);
        }
    }
    client.close(channel_id);
    counts.report();
    Ok(())
}

/// What became of the packets one microphone channel captured.
#[derive(Default)]
struct PacketCounts {
    /// Handed to the session to write while still fresh.
    forwarded: AtomicU64,
    /// Waited in the input queue past their deadline, or until the channel closed.
    expired: AtomicU64,
    /// Captured while four earlier packets were still queued.
    busy: AtomicU64,
    /// Captured while a control reply was waiting to be queued, or after the channel closed.
    held: AtomicU64,
    /// Refused by a full input queue.
    refused: AtomicU64,
}

impl PacketCounts {
    fn report(&self) {
        let load = |count: &AtomicU64| count.load(Ordering::Relaxed);
        debug!(
            forwarded = load(&self.forwarded),
            expired = load(&self.expired),
            busy = load(&self.busy),
            held = load(&self.held),
            refused = load(&self.refused),
            "Microphone packets"
        );
    }
}

#[cfg(feature = "__test")]
#[doc(hidden)]
pub fn __test_audio_input(
    channel_id: u32,
    sender: RdpInputSender,
    backend: Box<dyn RdpeaiCaptureHandler>,
) -> Option<Box<dyn DvcClientProcessor>> {
    let stop = RdpeaiCaptureBackend::new().stop_signal();
    let listener = AudioInputListener::new(sender, AudioConfig::default());
    AudioInput::spawn(&listener, channel_id, backend, stop)
}

/// Sends capture data from the separate audio endpoint redirection channels.
#[cfg(feature = "audio-endpoints")]
pub(crate) fn input_uplink(sender: RdpInputSender) -> ironrdp_rdpeai::client::DvcUplink {
    Box::new(move |channel_id, messages| {
        sender
            .try_send(RdpInputEvent::SendDvcMessages { channel_id, messages })
            .map_err(|_| pdu_other_err!("send audio input messages to the event loop"))?;
        Ok(())
    })
}

#[cfg(feature = "__test")]
#[doc(hidden)]
pub fn __test_audio_listener(sender: RdpInputSender) -> (impl DvcChannelListener, Arc<Semaphore>) {
    let listener = AudioInputListener::new(sender, AudioConfig::default());
    let workers = Arc::clone(&listener.workers);
    (listener, workers)
}
