use ironrdp_graphics::image_processing::PixelFormat;
use ironrdp_pdu::bitmap::{BitmapData, BitmapUpdateData, Compression};
use ironrdp_pdu::geometry::InclusiveRectangle;
use ironrdp_session::fast_path::{ProcessorBuilder, UpdateKind};
use ironrdp_session::image::DecodedImage;

// oracle: mutant mixing up destination channels, copying a cropped column or treating the bottom row as the top.
// The default palette has sky blue at index 9 and white at 255.
#[rstest::rstest]
#[case::argb(PixelFormat::ARgb32, [255, 166, 202, 240])]
#[case::xrgb(PixelFormat::XRgb32, [255, 166, 202, 240])]
#[case::abgr(PixelFormat::ABgr32, [255, 240, 202, 166])]
#[case::xbgr(PixelFormat::XBgr32, [255, 240, 202, 166])]
#[case::bgra(PixelFormat::BgrA32, [240, 202, 166, 255])]
#[case::bgrx(PixelFormat::BgrX32, [240, 202, 166, 255])]
#[case::rgba(PixelFormat::RgbA32, [166, 202, 240, 255])]
#[case::rgbx(PixelFormat::RgbX32, [166, 202, 240, 255])]
fn indexed_rows_land_in_the_destination_format(
    #[case] format: PixelFormat,
    #[case] sky_blue: [u8; 4],
    #[values(2, 32)] height: u16,
) {
    let mut processor = ProcessorBuilder {
        io_channel_id: 0,
        user_channel_id: 0,
        share_id: 0,
        enable_server_pointer: false,
        pointer_software_rendering: false,
    }
    .build();
    let mut image = DecodedImage::new(format, 18, height + 1);
    let rectangle = InclusiveRectangle {
        left: 1,
        top: 1,
        right: 16,
        bottom: height,
    };
    // One cropped index and three padding bytes follow the visible pixels on each row.
    let mut indices = vec![[0; 20]; usize::from(height)];
    for row in &mut indices {
        row[..16].fill(255);
    }
    indices[0][0] = 9;
    let update = BitmapUpdateData {
        rectangles: vec![BitmapData {
            rectangle: rectangle.clone(),
            width: 17,
            height,
            bits_per_pixel: 8,
            compression_flags: Compression::empty(),
            compressed_data_header: None,
            bitmap_data: indices.as_flattened(),
        }],
    };
    let updates = processor.process_bitmap_update(&mut image, update).unwrap();
    assert!(matches!(updates.as_slice(), [UpdateKind::Region(r)] if *r == rectangle));

    let mut expected = vec![[0; 4]; 18 * usize::from(height + 1)];
    for row in expected.chunks_exact_mut(18).skip(1) {
        row[1..17].fill([255; 4]);
    }
    expected[18 * usize::from(height) + 1] = sky_blue;
    assert_eq!(image.data(), expected.as_flattened());
}
