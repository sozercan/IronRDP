use ironrdp_graphics::wide::{i16x8, u8x16};
use std::sync::atomic::{AtomicU8, Ordering};

pub static BACKEND: AtomicU8 = AtomicU8::new(0);

unsafe extern "C" {
    fn avc_row(
        y: *const u8,
        ny: usize,
        u: *const u8,
        nu: usize,
        v: *const u8,
        nv: usize,
        dst: *mut u8,
        len: usize,
    ) -> i32;
}

pub fn convert_row(y: &[u8], u: &[u8], v: &[u8], out: &mut [u8]) {
    match BACKEND.load(Ordering::Relaxed) {
        0 => rust_convert_row(y, u, v, out),
        1 => wide_row(y, u, v, out),
        _ => {
            // SAFETY: Inputs are immutable and output is exclusive for the duration of the call.
            let ok = unsafe {
                avc_row(
                    y.as_ptr(),
                    y.len(),
                    u.as_ptr(),
                    u.len(),
                    v.as_ptr(),
                    v.len(),
                    out.as_mut_ptr(),
                    out.len(),
                )
            };
            assert_eq!(ok, 1, "Blood AVC conversion trapped");
        }
    }
}

fn wide_row(y: &[u8], u: &[u8], v: &[u8], out: &mut [u8]) {
    let channels = |l: i16x8, a: i16x8, b: i16x8| {
        let a = a - i16x8::splat(128);
        let b = b - i16x8::splat(128);
        [
            l + (b << 1) + ((b * -109) >> 8),
            l + ((a * -48 - b * 120) >> 8),
            l + (a << 1) + ((a * -37) >> 8),
        ]
    };
    let n = y.len() / 16 * 16;
    for i in (0..n).step_by(16) {
        let [l, a, b] = [y, u, v].map(|s| u8x16::new(s[i..i + 16].try_into().unwrap()));
        let low = i16x8::from_u8x16_low;
        let high = i16x8::from_u8x16_high;
        let lo = channels(low(l), low(a), low(b));
        let hi = channels(high(l), high(a), high(b));
        let [r, g, b] = [0, 1, 2].map(|j| u8x16::narrow_i16x8(lo[j], hi[j]));
        let alpha = u8x16::splat(255);
        let [low, high] = [u8x16::unpack_low as fn(_, _) -> _, u8x16::unpack_high];
        let (rl, rh, gl, gh) = (low(r, b), high(r, b), low(g, alpha), high(g, alpha));
        for (dst, chunk) in
            out[4 * i..][..64]
                .chunks_exact_mut(16)
                .zip([low(rl, gl), high(rl, gl), low(rh, gh), high(rh, gh)])
        {
            dst.copy_from_slice(chunk.as_array_ref());
        }
    }
    rust_convert_row(&y[n..], &u[n..], &v[n..], &mut out[4 * n..]);
}
