use ironrdp_client::rdp::{RdpInputEvent, RdpInputSender};

#[test]
fn input_sender_reservation_prevents_state_changes_without_queue_capacity() {
    let (sender, mut receiver) = RdpInputSender::channel(1);
    let permit = sender.try_reserve().expect("the empty queue has capacity");
    assert!(sender.try_reserve().is_err());

    permit.send(RdpInputEvent::Resize {
        width: 1024,
        height: 768,
        scale_factor: 100,
        physical_size: None,
    });

    assert!(matches!(receiver.try_recv(), Ok(RdpInputEvent::Resize { .. })));
}

// oracle: a queued sample must not be sent after a channel ID is reassigned.
#[test]
fn queued_samples_check_the_channel_at_delivery() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    let (sender, mut receiver) = RdpInputSender::channel(2);
    let active = Arc::new(AtomicBool::new(true));
    for _ in 0..2 {
        let current = Arc::clone(&active);
        sender
            .try_send_dvc(7, Vec::new(), move || current.load(Ordering::Acquire))
            .unwrap();
    }
    assert!(sender.try_send_dvc(7, Vec::new(), || true).is_err());
    let mut receive = || {
        let RdpInputEvent::SendDvcInstanceMessages(batch) = receiver.try_recv().unwrap() else {
            panic!("expected guarded DVC messages");
        };
        batch.__test_into_open().map(|(id, _)| id)
    };
    assert_eq!(receive(), Some(7));
    active.store(false, Ordering::Release);
    assert_eq!(receive(), None);
}
