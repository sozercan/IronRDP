use ironrdp_graphics::nscodec::decode;

// oracle: spec MS-RDPNSC §2.2.2 (each full-resolution raw plane has one byte per pixel)
// oracle: spec MS-RDPEGDI §3.1.9.1.2 (Y 100, Co 10, Cg 0 give red 110, green 100, blue 90)
#[test]
fn full_resolution_keeps_alpha_aligned_across_rows() {
    let stream = [
        4, 0, 0, 0, // LumaPlaneByteCount
        4, 0, 0, 0, // OrangeChromaPlaneByteCount
        4, 0, 0, 0, // GreenChromaPlaneByteCount
        4, 0, 0, 0, // AlphaPlaneByteCount
        1, 0, 0, 0, // ColorLossLevel, ChromaSubsamplingLevel, Reserved
        10, 20, 100, 40, // Y
        0, 0, 10, 0, // Co
        0, 0, 0, 0, // Cg
        0, 128, 255, 64, // Alpha
    ];
    assert_eq!(
        decode(&stream, 2, 2).unwrap(),
        [10, 10, 10, 0, 20, 20, 20, 128, 90, 100, 110, 255, 40, 40, 40, 64]
    );
}
