//! Bulk compression history and RDP 8.0 interoperability with the graphics pipeline.

use ironrdp_bulk::rdp8::Rdp8Decompressor;
use ironrdp_bulk::{BulkCompressor, CompressionType, flags};
use ironrdp_graphics::zgfx::{CompressionMode, Compressor, compress_and_wrap_egfx};
use rstest::rstest;

fn compressed<'a>(sender: &'a mut BulkCompressor, input: &[u8]) -> (&'a [u8], u32) {
    let (size, packet_flags) = sender.compress(input).unwrap();
    assert_ne!(packet_flags & flags::PACKET_COMPRESSED, 0, "fixture must compress");
    (sender.compressed_data(size), packet_flags)
}

// oracle: property round-trip
#[test]
fn bulk_keeps_each_inbound_history_across_codec_switches_and_sends() {
    let mut client = BulkCompressor::new(CompressionType::Rdp5);
    let mut sink = BulkCompressor::new(CompressionType::Rdp5);
    let mut sources = [
        (CompressionType::Rdp5, b"server to client; ".repeat(16)),
        (CompressionType::Rdp6, b"NCRUSH inbound. ".repeat(16)),
        (CompressionType::Rdp61, b"XCRUSH inbound. ".repeat(16)),
    ]
    .map(|(level, input)| (BulkCompressor::new(level), input));
    let reply = b"client to server; ".repeat(16);

    // Each second packet refers back to the first packet of its own stream.
    for _ in 0..2 {
        for (sender, input) in &mut sources {
            let (wire, flags) = compressed(sender, input);
            assert_eq!(client.decompress(wire, flags).unwrap(), input.as_slice());
        }
        let (wire, flags) = compressed(&mut client, &reply);
        assert_eq!(sink.decompress(wire, flags).unwrap(), reply);
    }
}

// oracle: mutant resetting only one direction or clearing cumulative traffic counters.
#[rstest]
#[case::rdp4(CompressionType::Rdp4)]
#[case::rdp5(CompressionType::Rdp5)]
#[case::ncrush(CompressionType::Rdp6)]
#[case::xcrush(CompressionType::Rdp61)]
fn bulk_reset_clears_both_histories_but_keeps_totals(#[case] level: CompressionType) {
    let mut endpoint = BulkCompressor::new(level);
    let mut peer = BulkCompressor::new(level);
    let input = b"server to client; ".repeat(4);
    let reply = b"client to server; ".repeat(4);
    let (first, flags) = compressed(&mut peer, &input);
    assert_eq!(endpoint.decompress(first, flags).unwrap(), input);
    let (first_reply, _) = compressed(&mut endpoint, &reply);
    let sent = first_reply.len();
    let received = first.len();
    let (next, flags) = compressed(&mut peer, &input);
    assert_eq!(endpoint.decompress(next, flags).unwrap(), input);

    endpoint.reset();
    assert_eq!(
        endpoint.total_compressed_bytes(),
        u64::try_from(sent + received + next.len()).unwrap()
    );
    assert_eq!(
        endpoint.total_uncompressed_bytes(),
        u64::try_from(2 * input.len() + reply.len()).unwrap()
    );

    // A fresh receiver must understand the new reply.
    let (wire, reply_flags) = compressed(&mut endpoint, &reply);
    assert_eq!(BulkCompressor::new(level).decompress(wire, reply_flags).unwrap(), reply);

    // Without the old history, a continuation must give the same bytes or fail as on a fresh receiver.
    let mut fresh = BulkCompressor::new(level);
    assert_eq!(
        endpoint.decompress(next, flags).ok(),
        fresh.decompress(next, flags).ok()
    );
}

macro_rules! zgfx_asset {
    ($name:literal) => {
        include_bytes!(concat!("../../ironrdp-graphics/src/zgfx/test_assets/", $name))
    };
}

#[test]
fn rdp8_decodes_windows_egfx_captures() {
    let pairs: [(&[u8], &[u8]); 5] = [
        (zgfx_asset!("encoded.0.bin"), zgfx_asset!("decoded.0.bin")),
        (zgfx_asset!("encoded.1.bin"), zgfx_asset!("decoded.1.bin")),
        (zgfx_asset!("encoded.2.bin"), zgfx_asset!("decoded.2.bin")),
        (zgfx_asset!("encoded.3.bin"), zgfx_asset!("decoded.3.bin")),
        (zgfx_asset!("encoded.4.bin"), zgfx_asset!("decoded.4.bin")),
    ];

    // One decompressor for the whole sequence: later captures match against earlier ones.
    let mut decompressor = Rdp8Decompressor::new();
    for (i, (encoded, decoded)) in pairs.into_iter().enumerate() {
        let mut output = Vec::new();
        let written = decompressor
            .decompress(encoded, &mut output)
            .unwrap_or_else(|e| panic!("capture #{i} should decompress: {e}"));
        assert_eq!(written, decoded.len(), "capture #{i}");
        assert_eq!(output, decoded, "capture #{i}");
    }
}

#[test]
fn rdp8_decodes_ironrdp_compressor_output() {
    let text = "The quick brown fox jumps over the lazy dog. ".repeat(40).into_bytes();
    let mut noise = Vec::with_capacity(70_000);
    let mut state = 0x2545_f491u32;
    for _ in 0..noise.capacity() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        noise.push(state.to_le_bytes()[0]);
    }
    // Larger than one 65,535-byte segment, so the compressor emits a multipart message.
    let large: Vec<u8> = text.iter().chain(&noise).copied().collect();

    let mut compressor = Compressor::new();
    let mut decompressor = Rdp8Decompressor::new();
    for (i, message) in [&text, &noise, &text, &large, &noise].into_iter().enumerate() {
        let compressed =
            compress_and_wrap_egfx(message, &mut compressor, CompressionMode::Always).expect("message should compress");

        let mut output = Vec::new();
        decompressor
            .decompress(&compressed, &mut output)
            .unwrap_or_else(|e| panic!("message #{i} should decompress: {e}"));
        assert_eq!(&output, message, "message #{i}");
    }
}
