use ironrdp_bulk::rdp8::Rdp8Decompressor;

// oracle: reference linear history with ABC repeated every three bytes across the Lite window boundary.
#[test]
fn lite_repeats_a_wrapped_match_and_keeps_it_in_history() {
    let mut decoder = Rdp8Decompressor::new_lite();
    let mut raw = vec![0xe0, 0x06];
    raw.resize(2 + 8190, 0);
    decoder.decompress(&raw, &mut Vec::new()).unwrap();
    decoder
        .decompress(&[0xe0, 0x06, b'A', b'B', b'C'], &mut Vec::new())
        .unwrap();

    // A 57-byte match at distance 3 reads AB from the end of the ring and C from the start.
    let mut output = b"prefix".to_vec();
    let repeat = [0xe0, 0x26, 0x88, 0xfd, 0x90, 4];
    assert_eq!(decoder.decompress(&repeat, &mut output), Ok(57));
    assert_eq!(output, [b"prefix".as_slice(), &b"ABC".repeat(19)].concat());

    // A match of length and distance 8192 copies the entire window in chronological order.
    output.clear();
    let window = [0xe0, 0x26, 0xb0, 0x96, 0x0f, 0xff, 0, 0, 2];
    assert_eq!(decoder.decompress(&window, &mut output), Ok(8192));
    assert_eq!(output, [vec![0; 8192 - 60], b"ABC".repeat(20)].concat());
}
