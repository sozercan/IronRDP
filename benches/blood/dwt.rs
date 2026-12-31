use std::sync::atomic::{AtomicU8, Ordering};

pub static BACKEND: AtomicU8 = AtomicU8::new(0);

unsafe extern "C" {
    fn rfx_inverse(data: *mut i16, len: usize, temp: *mut i16, capacity: usize) -> i32;
}

pub fn decode(buffer: &mut [i16], temp: &mut [i16]) {
    if BACKEND.load(Ordering::Relaxed) == 0 {
        return rust_decode(buffer, temp);
    }
    // SAFETY: Exclusive, disjoint slices stay live through the synchronous call.
    let ok = unsafe { rfx_inverse(buffer.as_mut_ptr(), buffer.len(), temp.as_mut_ptr(), temp.len()) };
    assert_eq!(ok, 1, "Blood DWT trapped");
}
