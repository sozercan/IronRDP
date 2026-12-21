//! Wake an audio worker as soon as the system default changes.

use core::ptr::NonNull;

use block2::RcBlock;
use objc2_core_audio::{
    AudioObjectAddPropertyListenerBlock, AudioObjectPropertyAddress, AudioObjectRemovePropertyListenerBlock,
    kAudioHardwarePropertyDefaultInputDevice, kAudioHardwarePropertyDefaultOutputDevice,
    kAudioObjectPropertyElementMain, kAudioObjectPropertyScopeGlobal, kAudioObjectSystemObject,
};

use crate::{DeviceSelector, Direction};

const SYSTEM: u32 = kAudioObjectSystemObject.cast_unsigned();

/// Stays registered across opens, including while the worker waits to retry a missing device.
/// The worker still polls and compares device IDs in case a notification is missed.
pub(crate) struct DefaultDeviceListener {
    address: AudioObjectPropertyAddress,
    callback: RcBlock<dyn Fn(u32, NonNull<AudioObjectPropertyAddress>)>,
}

impl DefaultDeviceListener {
    pub(crate) fn new(
        direction: Direction,
        selected: &DeviceSelector,
        fallback: Option<&DeviceSelector>,
    ) -> Option<Self> {
        if !selected.is_default() && !fallback.is_some_and(DeviceSelector::is_default) {
            return None;
        }
        // UNTESTED: hardware notifications must match the direction of the stream. The native
        // test invokes the registered block without changing the machine's default devices.
        let address = AudioObjectPropertyAddress {
            mSelector: match direction {
                Direction::Input => kAudioHardwarePropertyDefaultInputDevice,
                Direction::Output => kAudioHardwarePropertyDefaultOutputDevice,
            },
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain,
        };
        let worker = std::thread::current();
        let callback = RcBlock::new(move |_, _| worker.unpark());
        // SAFETY: The address is valid for the call. Core Audio copies the block, which owns only
        // a thread handle and can run on any thread, even after the stream has been torn down.
        let status = unsafe {
            AudioObjectAddPropertyListenerBlock(SYSTEM, NonNull::from(&address), None, RcBlock::as_ptr(&callback))
        };
        if status != 0 {
            tracing::debug!(
                ?direction,
                status,
                "Could not observe the default audio device, polling instead"
            );
            return None;
        }
        Some(Self { address, callback })
    }
}

#[cfg(feature = "__test")]
pub fn default_device_change_trigger(direction: Direction) -> Option<impl Fn()> {
    let listener = DefaultDeviceListener::new(direction, &DeviceSelector::Default, None)?;
    Some(move || listener.callback.call((1, NonNull::from(&listener.address))))
}

impl Drop for DefaultDeviceListener {
    fn drop(&mut self) {
        // SAFETY: Unregister the same object, address, queue and live block used to subscribe.
        unsafe {
            AudioObjectRemovePropertyListenerBlock(
                SYSTEM,
                NonNull::from(&self.address),
                None,
                RcBlock::as_ptr(&self.callback),
            );
        }
    }
}
