use core::time::Duration;
use std::sync::mpsc;
use std::thread;

use ironrdp_client::GraphicsWorker;
use ironrdp_client::output_channel::output_channel;
use ironrdp_core::encode_vec;
use ironrdp_dvc::DvcProcessor as _;
use ironrdp_egfx::client::{GraphicsPipelineClient, GraphicsPipelineHandler};
use ironrdp_egfx::pdu::{
    CreateSurfacePdu, EndFramePdu, GfxPdu, MapSurfaceToScaledWindowPdu, MapSurfaceToWindowPdu, PixelFormat,
};
use ironrdp_graphics::zgfx::wrap_uncompressed;

struct Recorder(mpsc::Sender<(u32, thread::ThreadId)>);
impl GraphicsPipelineHandler for Recorder {
    fn on_frame_complete(&mut self, id: u32) {
        self.0.send((id, thread::current().id())).unwrap();
    }
}

fn frame(frame_id: u32) -> Vec<u8> {
    wrap_uncompressed(&encode_vec(&GfxPdu::EndFrame(EndFramePdu { frame_id })).unwrap())
}

// oracle: mutant processing the frame inline prevents the caller from servicing input and audio.
#[tokio::test]
async fn frames_complete_in_order_off_the_session_thread() {
    let (tx, rx) = mpsc::channel();
    let mut graphics = GraphicsWorker::new(GraphicsPipelineClient::new(Box::new(Recorder(tx)), None)).unwrap();
    let (output, _events) = output_channel(1);
    graphics.start(7).unwrap();
    let (caps, _) = graphics.next(&output).await.unwrap();
    assert_eq!(caps.channel_id(), 7);
    assert!(!caps.messages().is_empty());
    for id in [8, 9] {
        graphics.process(7, &frame(id)).unwrap();
    }
    for id in [8, 9] {
        let (response, _) = tokio::time::timeout(Duration::from_secs(3), graphics.next(&output))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(response.channel_id(), 7);
        assert_eq!(response.messages().len(), 1);
        let (completed, worker) = rx.recv_timeout(Duration::from_secs(3)).unwrap();
        assert_eq!(completed, id);
        assert_ne!(worker, thread::current().id());
    }
}

// oracle: mutant waiting for another command while a window still misses a part
#[tokio::test]
async fn a_window_larger_than_the_free_memory_arrives_while_the_server_is_quiet() {
    let (tx, _rx) = mpsc::channel();
    let mut graphics = GraphicsWorker::new(GraphicsPipelineClient::new(Box::new(Recorder(tx)), None)).unwrap();
    let (output, _events) = output_channel(1);
    graphics.start(7).unwrap();
    // All but 64 of 512 MiB. The operating system provides no memory for what is never written.
    let mut commands: Vec<_> = (1..8)
        .map(|surface_id| (surface_id, 4096))
        .chain([(8, 64)])
        .map(|(surface_id, edge)| {
            GfxPdu::CreateSurface(CreateSurfacePdu {
                surface_id,
                width: edge,
                height: edge,
                pixel_format: PixelFormat::XRgb,
            })
        })
        .collect();
    // 96 MiB.
    commands.push(GfxPdu::MapSurfaceToScaledWindow(MapSurfaceToScaledWindowPdu {
        surface_id: 8,
        window_id: 42,
        mapped_width: 64,
        mapped_height: 64,
        target_width: 6144,
        target_height: 4096,
    }));
    commands.push(GfxPdu::EndFrame(EndFramePdu { frame_id: 1 }));
    for command in &commands {
        graphics
            .process(7, &wrap_uncompressed(&encode_vec(command).unwrap()))
            .unwrap();
    }
    let mut painted = 0;
    for _ in 0..commands.len() + 2 {
        let (_, part) = tokio::time::timeout(Duration::from_secs(10), graphics.next(&output))
            .await
            .expect("another part, without another command")
            .unwrap();
        painted += usize::from(!part.is_empty());
    }
    assert_eq!(painted, 2);
    let more = tokio::time::timeout(Duration::from_millis(200), graphics.next(&output)).await;
    assert!(more.is_err(), "nothing is missing");
}

// oracle: mutant dropping a request once the queue is full, or taking the place of a message
#[tokio::test]
async fn a_window_is_painted_again_on_request() {
    let (tx, _rx) = mpsc::channel();
    let mut graphics = GraphicsWorker::new(GraphicsPipelineClient::new(Box::new(Recorder(tx)), None)).unwrap();
    let (output, _events) = output_channel(1);
    graphics.start(7).unwrap();
    let commands = [
        GfxPdu::CreateSurface(CreateSurfacePdu {
            surface_id: 1,
            width: 2,
            height: 2,
            pixel_format: PixelFormat::XRgb,
        }),
        GfxPdu::MapSurfaceToWindow(MapSurfaceToWindowPdu {
            surface_id: 1,
            window_id: 42,
            mapped_width: 2,
            mapped_height: 2,
        }),
        GfxPdu::EndFrame(EndFramePdu { frame_id: 1 }),
    ];
    for command in &commands {
        graphics
            .process(7, &wrap_uncompressed(&encode_vec(command).unwrap()))
            .unwrap();
    }
    // More than the queue holds, and nothing takes the results yet.
    for window_id in 0..1000 {
        graphics.repaint_window(window_id);
    }
    // The server can still send as much as before.
    for id in 2..30 {
        graphics.process(7, &frame(id)).unwrap();
    }
    let mut painted = 0;
    while let Ok(part) = tokio::time::timeout(Duration::from_millis(500), graphics.next(&output)).await {
        painted += usize::from(!part.unwrap().1.is_empty());
    }
    assert_eq!(painted, 2, "once by its frame, and once on request");

    graphics.repaint_window(42);
    let (_, part) = tokio::time::timeout(Duration::from_secs(3), graphics.next(&output))
        .await
        .unwrap()
        .unwrap();
    assert!(!part.is_empty());
}

struct Paused {
    entered: mpsc::Sender<()>,
    resume: mpsc::Receiver<()>,
}

impl GraphicsPipelineHandler for Paused {
    fn on_frame_complete(&mut self, id: u32) {
        if id == 1 {
            self.entered.send(()).unwrap();
            let _ = self.resume.recv_timeout(Duration::from_secs(5));
        }
    }
}

// oracle: mutant retaining an old frame acknowledgement across a close and reuse of the same ID.
#[tokio::test]
async fn a_reopened_channel_receives_only_its_own_responses() {
    let (entered, paused) = mpsc::channel();
    let (release, resume) = mpsc::channel();
    let mut graphics =
        GraphicsWorker::new(GraphicsPipelineClient::new(Box::new(Paused { entered, resume }), None)).unwrap();
    let (output, _events) = output_channel(1);
    graphics.start(4).unwrap();
    let (caps, _) = graphics.next(&output).await.unwrap();
    let expected = caps.messages()[0].encode_unframed_pdu().unwrap();
    graphics.process(4, &frame(1)).unwrap();
    paused.recv_timeout(Duration::from_secs(3)).unwrap();
    for _ in 0..2 {
        graphics.close(4);
        graphics.start(4).unwrap();
    }
    release.send(()).unwrap();
    let (reopened, _) = tokio::time::timeout(Duration::from_secs(3), graphics.next(&output))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(reopened.messages()[0].encode_unframed_pdu().unwrap(), expected);
}

// oracle: regression, a full display queue took the session out of its select loop,
// delaying input and microphone packets until the application consumed a paint.
#[tokio::test]
async fn a_full_display_queue_leaves_the_completion_pending_and_cancellable() {
    use ironrdp_client::rdp::RdpOutputEvent;

    let (tx, rx) = mpsc::channel();
    let mut graphics = GraphicsWorker::new(GraphicsPipelineClient::new(Box::new(Recorder(tx)), None)).unwrap();
    let (output, mut events) = output_channel(1);
    output.try_send(RdpOutputEvent::Connected).unwrap();
    graphics.start(7).unwrap();
    // Capability negotiation and surface setup have no display payload.
    let (caps, _) = tokio::time::timeout(Duration::from_secs(3), graphics.next(&output))
        .await
        .unwrap()
        .unwrap();
    assert!(!caps.messages().is_empty());
    for pdu in [
        GfxPdu::CreateSurface(CreateSurfacePdu {
            surface_id: 1,
            width: 2,
            height: 2,
            pixel_format: PixelFormat::XRgb,
        }),
        GfxPdu::MapSurfaceToWindow(MapSurfaceToWindowPdu {
            surface_id: 1,
            window_id: 42,
            mapped_width: 2,
            mapped_height: 2,
        }),
    ] {
        graphics
            .process(7, &wrap_uncompressed(&encode_vec(&pdu).unwrap()))
            .unwrap();
        tokio::time::timeout(Duration::from_secs(3), graphics.next(&output))
            .await
            .unwrap()
            .unwrap();
    }
    for id in [8, 9] {
        graphics.process(7, &frame(id)).unwrap();
    }
    // The second decode proves that the first completion is already queued.
    for id in [8, 9] {
        assert_eq!(rx.recv_timeout(Duration::from_secs(3)).unwrap().0, id);
    }
    tokio::select! {
        biased;
        _ = graphics.next(&output) => panic!("a paint would block the session"),
        () = core::future::ready(()) => {}
    }
    assert!(matches!(events.recv().await, Some(RdpOutputEvent::Connected)));
    for empty in [false, true] {
        let (batch, graphics_output) = tokio::time::timeout(Duration::from_secs(3), graphics.next(&output))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(batch.messages().len(), 1);
        assert_eq!(graphics_output.is_empty(), empty);
    }
}
