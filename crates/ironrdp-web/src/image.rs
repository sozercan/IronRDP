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
    use ironrdp::pdu::bitmap::{BitmapData, BitmapUpdateData, Compression};
    use ironrdp::session::fast_path::ProcessorBuilder;

    use super::*;

    // oracle: mutant widening the strip, shifting its origin or reversing the packed rows.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn a_tall_strip_keeps_its_exact_canvas_bounds() {
        let mut image = DecodedImage::new(PixelFormat::RgbA32, 100, 80);
        // Encode the column in red and the row in green, in bottom-up BGRX order.
        let pixels: Vec<_> = (0..80u8)
            .rev()
            .flat_map(|y| (0..100u8).map(move |x| [42, y, x, 0]))
            .collect();
        let update = BitmapUpdateData {
            rectangles: vec![BitmapData {
                rectangle: InclusiveRectangle {
                    left: 0,
                    top: 0,
                    right: 99,
                    bottom: 79,
                },
                width: 100,
                height: 80,
                bits_per_pixel: 32,
                compression_flags: Compression::empty(),
                compressed_data_header: None,
                bitmap_data: pixels.as_flattened(),
            }],
        };
        ProcessorBuilder {
            io_channel_id: 0,
            user_channel_id: 0,
            share_id: 0,
            enable_server_pointer: false,
            pointer_software_rendering: false,
        }
        .build()
        .process_bitmap_update(&mut image, update)
        .unwrap();

        let dirty = InclusiveRectangle {
            left: 98,
            top: 10,
            right: 99,
            bottom: 79,
        };
        let mut buffer = WriteBuf::new();

        let drawn = extract_partial_image(&image, dirty.clone(), &mut buffer);

        assert_eq!(drawn, dirty);
        let expected: Vec<_> = (10..80u8).map(|y| [98, y, 42, 255, 99, y, 42, 255]).collect();
        assert_eq!(buffer.filled(), expected.as_flattened());
    }
}
