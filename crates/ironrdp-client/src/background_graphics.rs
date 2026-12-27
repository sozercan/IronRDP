//! Decode one RemoteApp graphics stream in wire order without holding up input and media.
//! The session owns the desktop and transport. Only complete EGFX messages cross to the worker.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, mpsc as sync};

use ironrdp_core::impl_as_any;
use ironrdp_dvc::{DvcClientProcessor, DvcMessage, DvcMessageBatch, DvcProcessor};
use ironrdp_egfx::client::GraphicsPipelineClient;
use ironrdp_pdu::{PduResult, pdu_other_err};
use ironrdp_session::{ActiveStage, GraphicsOutput, SessionError, SessionErrorExt as _, SessionResult};
use tokio::sync::mpsc;

use crate::output_channel::OutputEventSender;

// Pause reads at either limit. The final complete message may itself exceed the byte budget.
// A response queue of one limits decoded pixels even when the session is busy writing.
const MESSAGE_LIMIT: usize = 32;
const BYTE_LIMIT: usize = 8 << 20;

type Completed = (DvcMessageBatch, GraphicsOutput);

enum Command {
    Message(Vec<u8>),
    /// Paint the windows in [`Repaints`] again. At most one of these is in the queue, on top of the messages.
    Repaint,
}

/// The windows to paint again. They wait here, so that no number of them can fill the queue.
#[derive(Default)]
struct Repaints {
    windows: BTreeSet<u64>,
    /// Whether [`Command::Repaint`] is in the queue.
    queued: bool,
}

/// What the worker made of one command, or a part of that.
struct Completion {
    /// The size of the command, with its first part.
    size: usize,
    /// Whether another part follows.
    more: bool,
    /// Whether the command counts for the limit of messages.
    is_message: bool,
    result: SessionResult<Completed>,
}

struct Open {
    id: u32,
    commands: sync::Receiver<Command>,
    repaints: Arc<Mutex<Repaints>>,
    completed: mpsc::Sender<Completion>,
}

impl Open {
    fn run(self, gfx: &mut GraphicsPipelineClient) {
        if self.completed.is_closed() {
            return;
        }
        let mut command: Option<Command> = None;
        loop {
            let replies = match &command {
                None => gfx.start(self.id),
                Some(Command::Message(bytes)) => gfx.process(self.id, bytes),
                Some(Command::Repaint) => {
                    let repaints = core::mem::take(&mut *self.repaints.lock().expect("windows to repaint"));
                    for window_id in repaints.windows {
                        gfx.repaint_window(window_id);
                    }
                    Ok(Vec::new())
                }
            };
            let result = replies.map_err(SessionError::pdu).and_then(|messages| {
                let messages = ironrdp_dvc::encode_dvc_messages(self.id, messages, ironrdp_svc::ChannelFlags::empty())
                    .map_err(SessionError::encode)?;
                let batch = DvcMessageBatch::try_new(self.id, messages).map_err(SessionError::pdu)?;
                Ok((batch, GraphicsOutput::drain(gfx)))
            });
            let size = match &command {
                Some(Command::Message(bytes)) => bytes.len(),
                _ => 0,
            };
            let is_message = !matches!(command, Some(Command::Repaint));
            drop(command);
            let failed = result.is_err();
            let mut more = !failed && gfx.has_late_window_updates();
            let completion = Completion {
                size,
                more,
                is_message,
                result,
            };
            if self.completed.blocking_send(completion).is_err() || failed {
                break;
            }
            // The server can be quiet from here on, so do not wait for another command. The queue
            // holds one part at a time.
            while more {
                let graphics = GraphicsOutput::drain(gfx);
                more = !graphics.is_empty() && gfx.has_late_window_updates();
                let result = DvcMessageBatch::try_new(self.id, Vec::new())
                    .map(|batch| (batch, graphics))
                    .map_err(SessionError::pdu);
                let completion = Completion {
                    size: 0,
                    more,
                    is_message,
                    result,
                };
                if self.completed.blocking_send(completion).is_err() {
                    break;
                }
            }
            let Ok(next) = self.commands.recv() else {
                break;
            };
            if self.completed.is_closed() {
                break;
            }
            command = Some(next);
        }
        gfx.close(self.id);
    }
}

struct Waiting {
    size: usize,
    more: bool,
    is_message: bool,
    completed: Completed,
}

struct Channel {
    commands: sync::SyncSender<Command>,
    repaints: Arc<Mutex<Repaints>>,
    completed: mpsc::Receiver<Completion>,
    /// A decoded paint waiting for the application. It remains charged against both limits.
    waiting: Option<Waiting>,
    /// Commands without their last part, and how many of them are messages.
    pending: usize,
    messages: usize,
    bytes: usize,
}

/// The two queues belong to one opening, so a late return cannot reach a reused channel ID.
pub struct GraphicsWorker {
    open: Arc<Mutex<Option<Open>>>,
    wake: sync::SyncSender<()>,
    channel: Option<Channel>,
}

impl GraphicsWorker {
    /// Starts the thread that decodes graphics.
    ///
    /// # Panics
    ///
    /// The thread panics if another one panicked while it opened a channel.
    pub fn new(mut graphics: GraphicsPipelineClient) -> std::io::Result<Self> {
        let (wake, rx) = sync::sync_channel(1);
        let open = Arc::new(Mutex::new(None::<Open>));
        let next = Arc::clone(&open);
        std::thread::Builder::new().name("rdpgfx".to_owned()).spawn(move || {
            for () in rx {
                let pending = next.lock().expect("graphics open slot").take();
                if let Some(open) = pending {
                    open.run(&mut graphics);
                }
            }
        })?;
        Ok(Self {
            open,
            wake,
            channel: None,
        })
    }

    pub(crate) fn pending(&self) -> bool {
        self.channel.as_ref().is_some_and(|channel| channel.pending != 0)
    }

    /// Has the worker send all of a window again. Does nothing without an open channel.
    ///
    /// # Panics
    ///
    /// Panics if the worker did while it took such requests.
    pub fn repaint_window(&mut self, window_id: u64) {
        let Some(channel) = self.channel.as_mut() else {
            return;
        };
        let mut repaints = channel.repaints.lock().expect("windows to repaint");
        repaints.windows.insert(window_id);
        if !repaints.queued && channel.commands.try_send(Command::Repaint).is_ok() {
            repaints.queued = true;
            channel.pending += 1;
        }
    }

    pub(crate) fn full(&self) -> bool {
        self.channel
            .as_ref()
            .is_some_and(|channel| channel.messages >= MESSAGE_LIMIT || channel.bytes >= BYTE_LIMIT)
    }

    /// Waits for the next decoded message, and for room to display what it painted.
    ///
    /// Keep the wait inside the session's select. While the UI is behind, input and
    /// media can still run. Cancelling either wait leaves the completion in wire order.
    ///
    /// # Panics
    ///
    /// Never: a completion stays in place until this returns it.
    pub async fn next(&mut self, output: &OutputEventSender) -> SessionResult<Completed> {
        let channel = self
            .channel
            .as_mut()
            .ok_or_else(|| SessionError::general("graphics channel closed"))?;
        let waiting = match &mut channel.waiting {
            Some(next) => next,
            None => {
                let Completion {
                    size,
                    more,
                    is_message,
                    result,
                } = channel
                    .completed
                    .recv()
                    .await
                    .ok_or_else(|| SessionError::general("graphics worker stopped"))?;
                channel.waiting.insert(Waiting {
                    size,
                    more,
                    is_message,
                    completed: result?,
                })
            }
        };
        // Protocol replies and decode-only commands need no display queue space.
        if !waiting.completed.1.is_empty() {
            output.wait_for_capacity().await?;
        }
        let done = channel.waiting.take().expect("paint retained across the wait");
        // The command is done with its last part.
        channel.pending -= usize::from(!done.more);
        channel.messages -= usize::from(!done.more && done.is_message);
        channel.bytes -= done.size;
        Ok(done.completed)
    }
}

impl_as_any!(GraphicsWorker);
impl DvcClientProcessor for GraphicsWorker {}

impl DvcProcessor for GraphicsWorker {
    fn channel_name(&self) -> &str {
        ironrdp_egfx::CHANNEL_NAME
    }

    fn max_message_size(&self) -> Option<usize> {
        // Bound reassembly and the owned copy, allowing a full uncompressed 8K display.
        Some(128 << 20)
    }

    fn start(&mut self, channel_id: u32) -> PduResult<Vec<DvcMessage>> {
        let (commands, rx) = sync::sync_channel(MESSAGE_LIMIT + 1);
        let repaints = Arc::new(Mutex::new(Repaints::default()));
        let (tx, completed) = mpsc::channel(1);
        // Several opens can be superseded during a single slow frame.
        // There is only one live channel, so an outstanding wake also covers a replacement.
        *self.open.lock().expect("graphics open slot") = Some(Open {
            id: channel_id,
            commands: rx,
            repaints: Arc::clone(&repaints),
            completed: tx,
        });
        if let Err(sync::TrySendError::Disconnected(())) = self.wake.try_send(()) {
            return Err(pdu_other_err!("graphics worker stopped"));
        }
        self.channel = Some(Channel {
            commands,
            repaints,
            completed,
            waiting: None,
            pending: 1,
            messages: 1,
            bytes: 0,
        });
        Ok(Vec::new())
    }

    fn process(&mut self, _channel_id: u32, payload: &[u8]) -> PduResult<Vec<DvcMessage>> {
        let channel = self
            .channel
            .as_mut()
            .ok_or_else(|| pdu_other_err!("graphics channel closed"))?;
        channel
            .commands
            .try_send(Command::Message(payload.to_vec()))
            .map_err(|_| pdu_other_err!("graphics worker unavailable"))?;
        channel.pending += 1;
        channel.messages += 1;
        channel.bytes += payload.len();
        Ok(Vec::new())
    }

    fn close(&mut self, _channel_id: u32) {
        // Dropping both ends wakes a worker waiting either to send a frame or to receive more data.
        self.channel = None;
    }
}

pub(crate) async fn completion(stage: &mut ActiveStage, output: &OutputEventSender) -> SessionResult<Completed> {
    match stage.get_dvc_mut::<GraphicsWorker>() {
        Some(mut worker) => worker.processor_mut().next(output).await,
        None => core::future::pending().await,
    }
}
