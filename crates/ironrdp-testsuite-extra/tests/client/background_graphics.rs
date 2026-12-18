use core::time::Duration;
use std::sync::mpsc;
use std::thread;

use ironrdp_client::GraphicsWorker;
use ironrdp_core::encode_vec;
use ironrdp_dvc::DvcProcessor as _;
use ironrdp_egfx::client::{GraphicsPipelineClient, GraphicsPipelineHandler};
use ironrdp_egfx::pdu::{EndFramePdu, GfxPdu};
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
    graphics.start(7).unwrap();
    let (caps, _) = graphics.next().await.unwrap();
    assert_eq!(caps.channel_id(), 7);
    assert!(!caps.messages().is_empty());
    for id in [8, 9] {
        graphics.process(7, &frame(id)).unwrap();
    }
    for id in [8, 9] {
        let (response, _) = tokio::time::timeout(Duration::from_secs(3), graphics.next())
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
    graphics.start(4).unwrap();
    let (caps, _) = graphics.next().await.unwrap();
    let expected = caps.messages()[0].encode_unframed_pdu().unwrap();
    graphics.process(4, &frame(1)).unwrap();
    paused.recv_timeout(Duration::from_secs(3)).unwrap();
    for _ in 0..2 {
        graphics.close(4);
        graphics.start(4).unwrap();
    }
    release.send(()).unwrap();
    let (reopened, _) = tokio::time::timeout(Duration::from_secs(3), graphics.next())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(reopened.messages()[0].encode_unframed_pdu().unwrap(), expected);
}
