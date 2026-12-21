use core::pin::Pin;
use core::task::{Context, Poll, Waker};

use ironrdp_client::output_channel::{OutputEventReceiver, output_channel};
use ironrdp_client::rdp::{RdpInputEvent, RdpInputSender, RdpOutputEvent};
use ironrdp_pdu::input::fast_path::FastPathInputEvent;
use ironrdp_rdpeudp_tokio::{TunnelMessage, UdpTransport};
use tokio::io::{AsyncReadExt as _, AsyncWrite as _, AsyncWriteExt as _, DuplexStream};
use tokio::sync::{mpsc, watch};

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

struct Fixture {
    sender: RdpInputSender,
    peer: DuplexStream,
    events: OutputEventReceiver,
    datagram: mpsc::Sender<TunnelMessage>,
    session: Pin<Box<dyn Future<Output = ironrdp_session::SessionResult<bool>>>>,
    _out: mpsc::Receiver<TunnelMessage>,
}

fn fixture(
    stream_capacity: usize,
    input_capacity: usize,
    channel: mpsc::UnboundedReceiver<RdpInputEvent>,
    close: watch::Receiver<bool>,
) -> Fixture {
    let (sender, input) = RdpInputSender::channel(input_capacity);
    let (tcp, peer) = tokio::io::duplex(stream_capacity);
    let (datagram, rx) = mpsc::channel(1);
    let (tx, out) = mpsc::channel(1);
    let (output, events) = output_channel(8);
    let session = ironrdp_client::rdp::__test_active_session(
        connection(),
        tcp,
        UdpTransport::from_channels(rx, tx),
        input,
        channel,
        close,
        output,
    );
    Fixture {
        sender,
        peer,
        events,
        datagram,
        session: Box::pin(session),
        _out: out,
    }
}

impl Fixture {
    fn next_desktop(&mut self) -> ironrdp_client::rdp::DesktopUpdate {
        let mut cx = Context::from_waker(Waker::noop());
        loop {
            assert!(self.session.as_mut().poll(&mut cx).is_pending());
            match core::pin::pin!(self.events.recv()).poll(&mut cx) {
                Poll::Ready(Some(RdpOutputEvent::DesktopUpdate(update))) => return update,
                Poll::Ready(Some(_)) => continue,
                _ => panic!("missing desktop update"),
            }
        }
    }
}

type Pixel = (u16, u16, [u8; 4]);

// One Fast-Path frame can contain several bitmap updates, each with its own rectangles.
fn bitmap_frame(updates: &[&[Pixel]]) -> Vec<u8> {
    use ironrdp_core::encode_vec;
    use ironrdp_pdu::bitmap::{BitmapData, BitmapUpdateData, Compression};
    use ironrdp_pdu::fast_path::{EncryptionFlags, FastPathHeader, UpdateCode};
    use ironrdp_pdu::geometry::InclusiveRectangle;

    let mut data = Vec::new();
    for update in updates {
        let rectangles = update
            .iter()
            .map(|(x, y, pixel)| BitmapData {
                rectangle: InclusiveRectangle {
                    left: *x,
                    top: *y,
                    right: *x,
                    bottom: *y,
                },
                width: 1,
                height: 1,
                bits_per_pixel: 24,
                compression_flags: Compression::empty(),
                compressed_data_header: None,
                bitmap_data: pixel,
            })
            .collect();
        let bitmap = encode_vec(&BitmapUpdateData { rectangles }).unwrap();
        data.push(UpdateCode::Bitmap.as_u8());
        data.extend_from_slice(&u16::try_from(bitmap.len()).unwrap().to_le_bytes());
        data.extend_from_slice(&bitmap);
    }
    let mut frame = encode_vec(&FastPathHeader::new(EncryptionFlags::empty(), data.len())).unwrap();
    frame.extend(data);
    frame
}

// oracle: a full first image, then only the changed pixels, with no copy across a gap.
#[tokio::test(start_paused = true)]
async fn desktop_damage_joins_tiles_but_keeps_distant_pixels_separate() {
    let (_channels, channel) = mpsc::unbounded_channel();
    let (_stop, close) = watch::channel(false);
    let mut live = fixture(1024, 1, channel, close);
    let mut cx = Context::from_waker(Waker::noop());
    let pixel = |x, y, blue| (x, y, [blue, 0, 0, 0]);
    let initial = bitmap_frame(&[&[pixel(0, 0, 1)]]);
    let sparse = bitmap_frame(&[&[pixel(0, 0, 2), pixel(127, 95, 3)]]);
    let tiled = bitmap_frame(&[
        &[pixel(4, 4, 4)],
        &[pixel(5, 4, 5)],
        &[pixel(4, 5, 6)],
        &[pixel(5, 5, 7)],
        &[pixel(7, 5, 8)],
    ]);
    // Repainting the same pixel should still report one final value.
    let dense = bitmap_frame(&[&[pixel(9, 9, 9), pixel(9, 9, 10)]]);
    for frame in [initial, sparse, tiled, dense] {
        live.peer.write_all(&frame).await.unwrap();
        assert!(live.session.as_mut().poll(&mut cx).is_pending());
    }
    assert_eq!(live.next_desktop().buffer().len(), 128 * 96);
    for (x, y, pixels) in [
        (0, 0, &[2][..]),
        (127, 95, &[3]),
        (4, 4, &[4, 5, 6, 7]),
        (7, 5, &[8]),
        (9, 9, &[10]),
    ] {
        let update = live.next_desktop();
        let r = update.region();
        assert_eq!((r.left, r.top, update.buffer().len()), (x, y, pixels.len()));
        assert_eq!(update.buffer(), pixels);
    }
}

// oracle: the server must receive the key before the display consumes even the first bitmap.
// Successive paints of the same pixel must still arrive in wire order.
#[tokio::test(start_paused = true)]
async fn stalled_desktop_delivers_input_without_losing_paints() {
    use ironrdp_core::encode_vec;
    use ironrdp_pdu::input::fast_path::{FastPathInput, KeyboardFlags};

    let (_channels, channel) = mpsc::unbounded_channel();
    let (_stop, close) = watch::channel(false);
    let mut live = fixture(1024, 1, channel, close);
    let mut cx = Context::from_waker(Waker::noop());
    for blue in 1..=12 {
        let frame = bitmap_frame(&[&[(0, 0, [blue, 0, 0, 0])]]);
        live.peer.write_all(&frame).await.unwrap();
        assert!(live.session.as_mut().poll(&mut cx).is_pending());
    }
    let key = FastPathInputEvent::KeyboardEvent(KeyboardFlags::empty(), 0x1e);
    let expected = encode_vec(&FastPathInput::new(vec![key]).unwrap()).unwrap();
    live.sender
        .try_send(RdpInputEvent::FastPath([key].into_iter().collect()))
        .unwrap();
    assert!(live.session.as_mut().poll(&mut cx).is_pending());
    let mut sent = vec![0; expected.len()];
    assert!(matches!(
        core::pin::pin!(live.peer.read_exact(&mut sent)).poll(&mut cx),
        Poll::Ready(Ok(_))
    ));
    assert_eq!(sent, expected);

    for blue in 1..=12 {
        let update = live.next_desktop();
        assert_eq!(update.buffer()[0], blue);
        assert_eq!(update.buffer().len(), if blue == 1 { 128 * 96 } else { 1 });
    }
}

// oracle: mutant gating both reads while a sender holds the last permit.
#[tokio::test(start_paused = true)]
async fn an_input_reservation_cannot_block_idle_transports() {
    let (_channels, channel) = mpsc::unbounded_channel();
    let (_stop, close) = watch::channel(false);
    let mut live = fixture(POINTER.len(), 1, channel, close);
    let sender = live.sender.clone();
    let _permit = sender.try_reserve().unwrap();
    assert_readers_ready(&mut live).await;
}

// oracle: mutant a batched move keeps the readers closed until its deadline even with the input queue empty.
#[tokio::test(start_paused = true)]
async fn a_move_awaiting_its_send_interval_allows_both_reads() {
    let (_channels, channel) = mpsc::unbounded_channel();
    let (_stop, close) = watch::channel(false);
    let mut live = fixture(POINTER.len(), 1, channel, close);
    live.sender
        .try_send(RdpInputEvent::FastPath([mouse_move()].into_iter().collect()))
        .unwrap();

    let mut cx = Context::from_waker(Waker::noop());
    assert!(live.session.as_mut().poll(&mut cx).is_pending());
    let mut byte = [0];
    assert!(
        core::pin::pin!(live.peer.read_exact(&mut byte))
            .poll(&mut cx)
            .is_pending()
    );
    assert_readers_ready(&mut live).await;
    tokio::time::advance(core::time::Duration::from_millis(5)).await;
    assert!(live.session.as_mut().poll(&mut cx).is_pending());
    assert!(matches!(
        core::pin::pin!(live.peer.read_exact(&mut byte)).poll(&mut cx),
        Poll::Ready(Ok(1))
    ));
}

async fn assert_readers_ready(live: &mut Fixture) {
    live.peer.write_all(&POINTER).await.unwrap();
    live.datagram.try_send(Vec::new().into()).unwrap();
    let mut cx = Context::from_waker(Waker::noop());
    assert!(live.session.as_mut().poll(&mut cx).is_pending());
    assert_eq!(live.datagram.capacity(), 1, "the session must take the UDP packet");
    assert!(matches!(
        Pin::new(&mut live.peer).poll_write(&mut cx, &POINTER),
        Poll::Ready(Ok(5))
    ));
}

// oracle: spec MS-RDPBCGR §2.2.9.1.2 and §2.2.9.1.2.1.6.
// The five-byte fast-path PDU contains one uncompressed default pointer update with no body.
const POINTER: [u8; 5] = [0, 5, 6, 0, 0];

#[derive(Clone, Copy, Debug)]
enum Reader {
    Tcp,
    Udp,
}

// oracle: mutant carrying a partial count across idle or opening a reader before the ninth input.
// Resetting the counter on every turn would prevent either reader from running.
#[rstest::rstest]
#[case::tcp(Reader::Tcp)]
#[case::udp(Reader::Udp)]
#[tokio::test(start_paused = true)]
async fn a_fresh_input_burst_defers_each_reader_for_eight_turns(#[case] reader: Reader) {
    // A ready read competes with the ninth input.
    // Repeat with just one ready reader so neither hides the other.
    let mut progressed = false;
    for _ in 0..32 {
        tokio::task::yield_now().await;
        progressed |= read_during_burst(reader).await;
    }
    assert!(progressed, "a ready transport never ran with input still queued");
}

async fn read_during_burst(reader: Reader) -> bool {
    use ironrdp_pdu::input::fast_path::{FastPathInput, KeyboardFlags};

    let keys = [
        FastPathInputEvent::KeyboardEvent(KeyboardFlags::empty(), 0x1e),
        FastPathInputEvent::KeyboardEvent(KeyboardFlags::RELEASE, 0x1e),
    ];
    let expected = ironrdp_core::encode_vec(&FastPathInput::new(keys.to_vec()).unwrap()).unwrap();
    assert_eq!(expected.len(), 6);
    // Exactly five key pairs in one direction, six pointer updates in the other.
    let (_channels, channel) = mpsc::unbounded_channel();
    let (_stop, close) = watch::channel(false);
    let mut live = fixture(30, 9, channel, close);
    let send = || live.sender.try_send(RdpInputEvent::FastPath(keys.into())).unwrap();
    let mut cx = Context::from_waker(Waker::noop());
    // Fill the stream, then go idle for a turn.
    // The next write blocks so we can queue the entire second burst before the next select.
    for _ in 0..5 {
        send();
    }
    assert!(live.session.as_mut().poll(&mut cx).is_pending());
    send();
    assert!(live.session.as_mut().poll(&mut cx).is_pending());
    for _ in 0..9 {
        send();
    }
    match reader {
        Reader::Tcp => live.peer.write_all(&POINTER.repeat(6)).await.unwrap(),
        Reader::Udp => live.datagram.try_send(Vec::new().into()).unwrap(),
    }

    // Free one key pair at a time.
    // The peer cannot accept another update until the corresponding read actually runs.
    for turn in 1..=9 {
        let mut pair = [0; 6];
        live.peer.read_exact(&mut pair).await.unwrap();
        assert_eq!(pair.as_slice(), expected);
        assert!(live.session.as_mut().poll(&mut cx).is_pending());
        let progressed = match reader {
            Reader::Tcp => matches!(
                Pin::new(&mut live.peer).poll_write(&mut cx, &POINTER),
                Poll::Ready(Ok(5))
            ),
            Reader::Udp => live.datagram.capacity() == 1,
        };
        if progressed {
            assert_eq!(turn, 9, "a transport read interrupted the initial burst");
            return true;
        }
    }
    false
}

fn mouse_move() -> FastPathInputEvent {
    use ironrdp_pdu::input::MousePdu;
    use ironrdp_pdu::input::mouse::PointerFlags;

    FastPathInputEvent::MouseEvent(MousePdu {
        flags: PointerFlags::MOVE,
        number_of_wheel_rotation_units: 0,
        x_position: 15,
        y_position: 32,
    })
}

fn connection() -> ironrdp_connector::ConnectionResult {
    use ironrdp_client::config::{ConfigBuilder, Destination};
    use ironrdp_connector::connection_activation::ConnectionActivationFactory;
    use ironrdp_pdu::rdp::capability_sets::{InputFlags, MajorPlatformType};

    let config = ConfigBuilder::new()
        .with_destination(Destination::from_parts("input.invalid", 3389))
        .with_username("user")
        .with_password(String::new())
        .with_client_build(1)
        .with_client_dir(r"C:\")
        .with_platform(MajorPlatformType::WINDOWS)
        .with_client_name("client")
        .build()
        .unwrap();
    let connector = ironrdp_client::__test_build_connector(&config, None).unwrap();
    ironrdp_connector::ConnectionResult {
        selected_protocol: ironrdp_pdu::nego::SecurityProtocol::SSL,
        kerberos_authenticated: false,
        io_channel_id: 1003,
        user_channel_id: 1002,
        message_channel_id: None,
        share_id: 0x103ea,
        static_channels: connector.static_channels,
        desktop_size: ironrdp_connector::DesktopSize { width: 128, height: 96 },
        input_flags: InputFlags::FASTPATH_INPUT,
        enable_server_pointer: false,
        pointer_software_rendering: false,
        refresh_rect_support: false,
        suppress_output_support: false,
        window_support_level: None,
        rail_support_level: None,
        drawing_orders_color_depth: None,
        monitor_layout: None,
        network_characteristics: None,
        activation_factory: ConnectionActivationFactory::new(connector.config, 1003, 1002),
        compression_type: None,
        server_rdp_version: ironrdp_pdu::gcc::RdpVersion::V5_PLUS,
    }
}

enum SignalAt {
    BlockedWrite,
    Queued,
    Drained,
}

// oracle: mutant leaving a mouse write blocked after close until the peer reads again.
#[tokio::test(start_paused = true)]
async fn user_close_cancels_a_blocked_write_with_input_queued() {
    let (_channels, channel) = mpsc::unbounded_channel();
    let (stop, close) = watch::channel(false);
    let result = with_queued_input(channel, close, SignalAt::BlockedWrite, || stop.send(true).unwrap()).await;
    assert!(matches!(result, Poll::Ready(Ok(true))));
}

// oracle: mutant gating clipboard events with the transport readers lets input win every time.
// Each keyboard write then blocks until the peer reads again.
#[tokio::test(start_paused = true)]
async fn clipboard_channel_loss_can_interrupt_queued_input() {
    // Tokio may choose either ready branch.
    // Check that the channel can win.
    let mut interrupted = false;
    for _ in 0..32 {
        tokio::task::yield_now().await;
        let (channels, channel) = mpsc::unbounded_channel();
        let (_stop, close) = watch::channel(false);
        if let Poll::Ready(result) = with_queued_input(channel, close, SignalAt::Queued, || drop(channels)).await {
            assert!(result.is_err(), "channel loss was reported as a user close");
            interrupted = true;
            break;
        }
    }
    assert!(interrupted, "queued input blocked every clipboard signal");
}

// oracle: mutant suppressing user shutdown after an input burst.
#[tokio::test(start_paused = true)]
async fn user_close_after_queued_input_ends_the_session_cleanly() {
    for _ in 0..16 {
        let (_channels, channel) = mpsc::unbounded_channel();
        let (stop, close) = watch::channel(false);
        let result = with_queued_input(channel, close, SignalAt::Drained, || stop.send(true).unwrap()).await;
        assert!(matches!(result, Poll::Ready(Ok(true))));
    }
}

// oracle: mutant treating loss of the clipboard channel as a user close.
#[tokio::test(start_paused = true)]
async fn clipboard_channel_loss_after_queued_input_reports_an_error() {
    for _ in 0..16 {
        let (channels, channel) = mpsc::unbounded_channel();
        let (_stop, close) = watch::channel(false);
        let result = with_queued_input(channel, close, SignalAt::Drained, || drop(channels)).await;
        assert!(matches!(
            result,
            Poll::Ready(Err(err)) if matches!(err.kind(), ironrdp_session::SessionErrorKind::General)
        ));
    }
}

// oracle: mutant omitting either read guard lets that transport take bytes before the input write.
// Each test repeats the race because Tokio varies the polling order of ready branches.
async fn with_queued_input(
    channel: mpsc::UnboundedReceiver<RdpInputEvent>,
    close: watch::Receiver<bool>,
    when: SignalAt,
    finish: impl FnOnce(),
) -> Poll<ironrdp_session::SessionResult<bool>> {
    use ironrdp_pdu::input::fast_path::{FastPathInput, KeyboardFlags};

    let motion = mouse_move();
    let keys = vec![
        FastPathInputEvent::KeyboardEvent(KeyboardFlags::empty(), 0x1e),
        FastPathInputEvent::KeyboardEvent(KeyboardFlags::RELEASE, 0x1e),
    ];
    let encode = |events| ironrdp_core::encode_vec(&FastPathInput::new(events).unwrap()).unwrap();
    let expected = [encode(vec![motion]), encode(keys.clone())].concat();
    // A five-byte stream buffer blocks each write before the loop can read again.
    // The timed move takes nine bytes and the key pair takes six.
    assert_eq!(expected.len(), 3 * POINTER.len());
    let mut live = fixture(POINTER.len(), 1, channel, close);
    let mut cx = Context::from_waker(Waker::noop());
    // An idle select already checked its guards.
    // Start a timed mouse write first.
    assert!(live.session.as_mut().poll(&mut cx).is_pending());
    live.sender
        .try_send(RdpInputEvent::FastPath([motion].into_iter().collect()))
        .unwrap();
    assert!(live.session.as_mut().poll(&mut cx).is_pending());
    let mut received = [0; 15];
    assert!(
        core::pin::pin!(live.peer.read_exact(&mut received[..1]))
            .poll(&mut cx)
            .is_pending()
    );
    tokio::time::advance(core::time::Duration::from_millis(10)).await;
    assert!(live.session.as_mut().poll(&mut cx).is_pending());

    live.sender.try_send(RdpInputEvent::FastPath(keys.into())).unwrap();
    if matches!(when, SignalAt::BlockedWrite) {
        // The peer has read nothing, so only cancellation can finish this write.
        finish();
        return live.session.as_mut().poll(&mut cx);
    }

    // Both transports and the keyboard are ready before the next select begins.
    let read = |peer: &mut DuplexStream, buffer: &mut [u8]| {
        let mut cx = Context::from_waker(Waker::noop());
        assert!(matches!(
            core::pin::pin!(peer.read_exact(buffer)).poll(&mut cx),
            Poll::Ready(Ok(_))
        ));
    };
    read(&mut live.peer, &mut received[..5]);
    live.peer.write_all(&POINTER).await.unwrap();
    live.datagram.try_send(vec![1].into()).unwrap();
    if matches!(when, SignalAt::Queued) {
        // If input wins, its write cannot finish until the peer reads again.
        finish();
        return live.session.as_mut().poll(&mut cx);
    }
    assert!(live.session.as_mut().poll(&mut cx).is_pending());
    assert_eq!(live.datagram.capacity(), 0, "UDP ran ahead of input");
    assert!(
        Pin::new(&mut live.peer).poll_write(&mut cx, &POINTER).is_pending(),
        "TCP ran ahead of input"
    );

    // Let the next input write complete.
    // Both reads must be eligible again.
    read(&mut live.peer, &mut received[5..10]);
    assert!(live.session.as_mut().poll(&mut cx).is_pending());
    read(&mut live.peer, &mut received[10..]);
    assert_eq!(received.as_slice(), expected);
    assert_eq!(live.datagram.capacity(), 1, "UDP must resume");
    assert!(matches!(
        Pin::new(&mut live.peer).poll_write(&mut cx, &POINTER),
        Poll::Ready(Ok(5))
    ));
    finish();
    live.session.as_mut().poll(&mut cx)
}
