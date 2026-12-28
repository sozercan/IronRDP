use ironrdp::pdu::geometry::{InclusiveRectangle, Rectangle as _};
use ironrdp::session::image::DecodedImage;
use ironrdp_core::WriteBuf;

/// Appends tightly packed rows of the dirty `region` to `buffer`.
/// Widening a partial update would also make the canvas paint untouched pixels opaque.
pub(crate) fn extract_partial_image(
    image: &DecodedImage,
    region: InclusiveRectangle,
    buffer: &mut WriteBuf,
) -> InclusiveRectangle {
    let src = image.data_for_rect(&region);
    if region.width() == image.width() {
        buffer.write_slice(src);
    } else {
        let row_bytes = usize::from(region.width()) * image.bytes_per_pixel();
        buffer.initialize(row_bytes * usize::from(region.height()));
        for row in src.chunks(image.stride()) {
            buffer.write_slice(&row[..row_bytes]);
        }
    }

    region
}

#[cfg(test)]
mod tests {
    use ironrdp::graphics::image_processing::PixelFormat;

    use super::*;

    // oracle: mutant widening a tall update makes the canvas paint untouched columns opaque.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn a_tall_strip_keeps_its_exact_canvas_bounds() {
        let image = DecodedImage::new(PixelFormat::RgbA32, 100, 80);
        let dirty = InclusiveRectangle {
            left: 98,
            top: 10,
            right: 99,
            bottom: 79,
        };
        let mut buffer = WriteBuf::new();

        let drawn = extract_partial_image(&image, dirty.clone(), &mut buffer);

        assert_eq!(drawn, dirty);
        assert_eq!(buffer.filled_len(), 2 * 70 * 4);
    }
}
