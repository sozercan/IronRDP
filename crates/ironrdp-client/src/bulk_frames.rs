//! Lets input overtake large replies on the drive and clipboard channels.
//!
//! One read of a shared folder or a copied file can be a megabyte, which takes a slow uplink longer to send than a user
//! takes to notice that the pointer lags. The session loop writes such a frame a piece at a time and serves everything
//! else in between.

use std::collections::VecDeque;

/// The most of a deferred frame that is written before the session loop turns to other work.
///
/// This is what one TLS record holds.
const MAX_PIECE_SIZE: usize = 16 * 1024;

/// How much may wait before the session loop stops reading from the server, whose requests are what adds more.
const MAX_WAITING_SIZE: usize = 4 * 1024 * 1024;

/// Encoded frames that other traffic may overtake.
#[derive(Debug, Default)]
pub(crate) struct BulkFrames {
    /// The static channels whose large frames are deferred.
    channels: Vec<u16>,
    /// INVARIANT: Holds the rest of a frame whose first pieces were written, then whole frames, in the order they are
    /// due.
    pending: VecDeque<Vec<u8>>,
    /// How much of the first pending frame was written. It always ends a PDU.
    written: usize,
    /// How much of all pending frames was not written.
    waiting: usize,
}

impl BulkFrames {
    pub(crate) fn new(channels: Vec<u16>) -> Self {
        Self {
            channels,
            ..Self::default()
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// Returns whether the server has to wait until more is written.
    pub(crate) fn is_full(&self) -> bool {
        MAX_WAITING_SIZE < self.waiting
    }

    /// Forgets every frame but the first.
    ///
    /// Later frames of its channel keep waiting behind it, so none can end up between its chunks.
    pub(crate) fn keep_first(&mut self) {
        self.pending.truncate(1);
        self.waiting = self.pending.front().map_or(0, |frame| frame.len() - self.written);
    }

    /// Takes `frame` for later if other traffic may overtake it, or returns it to be written now.
    ///
    /// A small frame also waits while an earlier one of its channel does, since the chunks of two messages on a channel
    /// must not mix.
    pub(crate) fn defer(&mut self, frame: Vec<u8>) -> Option<Vec<u8>> {
        let channel = channel_id(&frame).filter(|channel| self.channels.contains(channel));
        let waits = channel.is_some()
            && (MAX_PIECE_SIZE < frame.len() || self.pending.iter().any(|earlier| channel_id(earlier) == channel));
        if waits {
            self.waiting += frame.len();
            self.pending.push_back(frame);
            None
        } else {
            Some(frame)
        }
    }

    /// Returns the next piece, which holds whole PDUs only.
    pub(crate) fn next_piece(&self) -> Option<&[u8]> {
        let rest = &self.pending.front()?[self.written..];
        let mut end = 0;
        while let Some(length) = tpkt_length(&rest[end..]) {
            if end != 0 && MAX_PIECE_SIZE < end + length {
                break;
            }
            end += length;
        }
        // Frames come from this client's own encoder. Send one it can't walk in one go, as it would be otherwise.
        Some(if end == 0 { rest } else { &rest[..end] })
    }

    /// Records that a piece of `length` bytes from [`Self::next_piece`] was written.
    pub(crate) fn advance(&mut self, length: usize) {
        self.written += length;
        self.waiting -= length;
        if self.pending.front().is_some_and(|frame| frame.len() <= self.written) {
            self.pending.pop_front();
            self.written = 0;
        }
    }
}

/// Returns the length of the TPKT packet `data` starts with, if `data` holds all of it.
fn tpkt_length(data: &[u8]) -> Option<usize> {
    let &[3, _, high, low, ..] = data else {
        return None;
    };
    let length = usize::from(u16::from_be_bytes([high, low]));
    (4 <= length && length <= data.len()).then_some(length)
}

/// Returns the channel of the MCS Send Data Request that `frame` starts with.
fn channel_id(frame: &[u8]) -> Option<u16> {
    /// The PER choice of `SendDataRequest` in the `DomainMCSPDU` of T.125, in the high six bits.
    const SEND_DATA_REQUEST: u8 = 25 << 2;

    // A TPKT header, an X.224 Data TPDU header, then the choice, the initiator and the channel.
    match frame {
        &[3, _, _, _, 2, 0xF0, 0x80, choice, _, _, high, low, ..] if choice & 0xFC == SEND_DATA_REQUEST => {
            Some(u16::from_be_bytes([high, low]))
        }
        _ => None,
    }
}
