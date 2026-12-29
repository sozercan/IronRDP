use ironrdp_graphics::diff::{Rect, find_different_rects_sub};

#[test]
fn compares_late_changes_but_not_row_padding() {
    // oracle: mutant skipping the last visible bytes of a nearly changed band or comparing stride padding.
    const WIDTH: usize = 194;
    const HEIGHT: usize = 66;
    const ROW_BYTES: usize = WIDTH * 3;
    const STRIDE: usize = ROW_BYTES + 5;
    let original = vec![0; (ROW_BYTES + 1) * HEIGHT];
    let mut update = vec![0; STRIDE * (HEIGHT - 1) + ROW_BYTES];
    update[..192 * 3].fill(1);
    update[63 * STRIDE + ROW_BYTES - 1] = 1;
    update[64 * STRIDE + ROW_BYTES] = 1; // Only padding differs on this row.
    update[65 * STRIDE + 64 * 3] = 1;

    let rects = find_different_rects_sub::<3>(
        &original,
        ROW_BYTES + 1,
        WIDTH,
        HEIGHT,
        &update,
        STRIDE,
        WIDTH,
        HEIGHT,
        0,
        0,
    );
    assert_eq!(rects, [Rect::new(0, 0, WIDTH, 64), Rect::new(64, 64, 64, 2)]);
}
