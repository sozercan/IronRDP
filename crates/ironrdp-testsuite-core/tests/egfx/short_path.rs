//! The short way of an AVC420 picture to a window: the decoder lends it with interleaved chroma, and the client drains
//! pixels that the window system can compose.

use ironrdp_core::encode_vec;
use ironrdp_dvc::DvcProcessor as _;
use ironrdp_egfx::client::{BitmapUpdate, GraphicsPipelineClient, GraphicsPipelineHandler};
use ironrdp_egfx::compositor::WindowPixelFormat;
use ironrdp_egfx::decode::{DecodedFrame, DecoderError, DecoderResult, H264Decoder, Yuv420Frame, Yuv420View};
use ironrdp_egfx::pdu::{
    Avc420BitmapStream, CapabilitiesConfirmPdu, CapabilitiesV81Flags, CapabilitySet, Codec1Type, CreateSurfacePdu,
    EndFramePdu, GfxPdu, MapSurfaceToOutputPdu, MapSurfaceToScaledWindowPdu, MapSurfaceToWindowPdu, PixelFormat,
    QuantQuality, ResetGraphicsPdu, StartFramePdu, Timestamp, WireToSurface1Pdu,
};
use ironrdp_graphics::zgfx::wrap_uncompressed;
use ironrdp_pdu::geometry::ExclusiveRectangle;
use proptest::prelude::*;

/// The picture is larger than any surface here, as pictures are padded to whole macroblocks.
const PICTURE: (u16, u16) = (48, 32);

/// How a decoder hands over its picture, made from the first byte of the data. Zero is an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Decoder {
    Converts,
    Copies,
    Lends,
}

fn samples(data: &[u8]) -> DecoderResult<impl Fn(usize) -> u8> {
    let seed = match data.first() {
        None | Some(0) => return Err(DecoderError::msg("no picture")),
        Some(&seed) => usize::from(seed),
    };
    Ok(move |index: usize| ((index * 37 + index / 48 * 11) * seed % 251).to_le_bytes()[0])
}

impl H264Decoder for Decoder {
    fn decode(&mut self, data: &[u8]) -> DecoderResult<DecodedFrame> {
        self.decode_yuv420(data).map(|picture| picture.to_rgba())
    }

    fn supports_yuv420(&self) -> bool {
        *self != Self::Converts
    }

    fn decode_yuv420(&mut self, data: &[u8]) -> DecoderResult<Yuv420Frame> {
        let sample = samples(data)?;
        let (width, height) = (usize::from(PICTURE.0), usize::from(PICTURE.1));
        let chroma = width / 2 * (height / 2);
        Yuv420Frame::new(
            PICTURE.0,
            PICTURE.1,
            (0..width * height).map(&sample).collect(),
            width,
            (0..chroma).map(|index| sample(2 * index + 5)).collect(),
            (0..chroma).map(|index| sample(2 * index + 6)).collect(),
            width / 2,
        )
    }

    fn decode_yuv420_with(
        &mut self,
        data: &[u8],
        scratch: &mut Yuv420Frame,
        paint: &mut dyn FnMut(Yuv420View<'_>),
    ) -> DecoderResult<()> {
        if *self != Self::Lends {
            self.decode_yuv420_into(data, scratch)?;
            paint(scratch.view());
            return Ok(());
        }
        let sample = samples(data)?;
        let (width, height) = (usize::from(PICTURE.0), usize::from(PICTURE.1));
        // Hardware decoders pad their rows.
        let stride = width + 16;
        let mut y = vec![0xEE; stride * height];
        let mut uv = vec![0xEE; stride * (height / 2)];
        for (row, line) in y.chunks_exact_mut(stride).enumerate() {
            for (col, value) in line[..width].iter_mut().enumerate() {
                *value = sample(row * width + col);
            }
        }
        for (row, line) in uv.chunks_exact_mut(stride).enumerate() {
            for (col, value) in line[..width].iter_mut().enumerate() {
                *value = sample(row * width + col + 5);
            }
        }
        paint(Yuv420View::interleaved(PICTURE.0, PICTURE.1, &y, stride, &uv, stride)?);
        Ok(())
    }
}

/// Takes every bitmap, so that pictures become RGBA before they reach the surface.
struct TakesBitmaps;
impl GraphicsPipelineHandler for TakesBitmaps {}

struct DrainsOutput;
impl GraphicsPipelineHandler for DrainsOutput {
    fn wants_bitmaps(&self) -> bool {
        false
    }

    fn on_bitmap_updated(&mut self, update: &BitmapUpdate) {
        assert_ne!(update.codec_id, Codec1Type::Avc420, "nobody wants these bitmaps");
    }
}

fn send(client: &mut GraphicsPipelineClient, pdu: GfxPdu) {
    client
        .process(0, &wrap_uncompressed(&encode_vec(&pdu).expect("the PDU encodes")))
        .expect("the client processes the PDU");
}

fn rect(left: u16, top: u16, right: u16, bottom: u16) -> ExclusiveRectangle {
    ExclusiveRectangle {
        left,
        top,
        right,
        bottom,
    }
}

fn wire(codec_id: Codec1Type, destination_rectangle: ExclusiveRectangle, bitmap_data: Vec<u8>) -> GfxPdu {
    GfxPdu::WireToSurface1(WireToSurface1Pdu {
        surface_id: 1,
        codec_id,
        pixel_format: PixelFormat::XRgb,
        destination_rectangle,
        bitmap_data,
    })
}

fn picture(seed: u8, destination: ExclusiveRectangle, regions: &[ExclusiveRectangle]) -> GfxPdu {
    let stream = Avc420BitmapStream {
        rectangles: regions.to_vec(),
        quant_qual_vals: vec![
            QuantQuality {
                quantization_parameter: 22,
                progressive: false,
                quality: 100,
            };
            regions.len()
        ],
        data: &[seed],
    };
    wire(
        Codec1Type::Avc420,
        destination,
        encode_vec(&stream).expect("the stream encodes"),
    )
}

#[derive(Debug, Clone, Copy)]
enum Target {
    Output,
    Window,
    WindowWithAlpha,
    ScaledWindowWithAlpha,
}

/// Every changed region with its pixels, one list for each frame.
type Changes = Vec<Vec<(ExclusiveRectangle, Vec<u8>)>>;

fn play(
    handler: Box<dyn GraphicsPipelineHandler>,
    decoder: Decoder,
    format: WindowPixelFormat,
    (width, height): (u16, u16),
    target: Target,
    pictures: &[(u8, ExclusiveRectangle, Vec<ExclusiveRectangle>)],
) -> Changes {
    let mut client = GraphicsPipelineClient::new(handler, Some(Box::new(decoder))).with_window_pixel_format(format);
    // A protocol reset starts the graphics over, and the client still expects its format.
    client.close(0);
    client.start(0).expect("the channel opens");
    let confirm = CapabilitiesConfirmPdu::from_typed(&CapabilitySet::V8_1 {
        flags: CapabilitiesV81Flags::AVC420_ENABLED,
    });
    send(&mut client, GfxPdu::CapabilitiesConfirm(confirm));
    send(
        &mut client,
        GfxPdu::ResetGraphics(ResetGraphicsPdu {
            width: u32::from(width),
            height: u32::from(height),
            monitors: vec![],
        }),
    );
    send(
        &mut client,
        GfxPdu::CreateSurface(CreateSurfacePdu {
            surface_id: 1,
            width,
            height,
            pixel_format: PixelFormat::XRgb,
        }),
    );
    let map = match target {
        Target::Output => GfxPdu::MapSurfaceToOutput(MapSurfaceToOutputPdu {
            surface_id: 1,
            output_origin_x: 0,
            output_origin_y: 0,
        }),
        Target::Window | Target::WindowWithAlpha => GfxPdu::MapSurfaceToWindow(MapSurfaceToWindowPdu {
            surface_id: 1,
            window_id: 7,
            mapped_width: u32::from(width),
            mapped_height: u32::from(height),
        }),
        // Windows rounds the size of a window up, so that some rows and columns repeat.
        Target::ScaledWindowWithAlpha => GfxPdu::MapSurfaceToScaledWindow(MapSurfaceToScaledWindowPdu {
            surface_id: 1,
            window_id: 7,
            mapped_width: u32::from(width),
            mapped_height: u32::from(height),
            target_width: u32::from(width) + 5,
            target_height: u32::from(height) + 3,
        }),
    };
    send(&mut client, map);
    if matches!(target, Target::WindowWithAlpha | Target::ScaledWindowWithAlpha) {
        // MS-RDPEGFX 2.2.4.3: an uncompressed alpha plane that differs for each pixel.
        let mut alpha = vec![0x4C, 0x41, 0x00, 0x00];
        alpha.extend((0..usize::from(width) * usize::from(height)).map(|index| (index * 13).to_le_bytes()[0]));
        send(&mut client, wire(Codec1Type::Alpha, rect(0, 0, width, height), alpha));
    }

    let mut changes = Vec::new();
    for (frame_id, (seed, destination, regions)) in (1u32..).zip(pictures) {
        let timestamp = Timestamp {
            milliseconds: 0,
            seconds: 0,
            minutes: 0,
            hours: 0,
        };
        send(&mut client, GfxPdu::StartFrame(StartFramePdu { timestamp, frame_id }));
        send(&mut client, picture(*seed, destination.clone(), regions));
        send(&mut client, GfxPdu::EndFrame(EndFramePdu { frame_id }));
        let output = client
            .drain_output()
            .into_iter()
            .map(|update| (update.region, update.data));
        let mut regions_of_frame: Vec<_> = output.collect();
        let windows = client.drain_window_updates().into_iter();
        let windows = windows.inspect(|update| assert_eq!(update.format, format));
        regions_of_frame.extend(windows.map(|update| (update.region, update.data)));
        changes.push(regions_of_frame);
    }
    changes
}

fn rectangle_within(width: u16, height: u16) -> impl Strategy<Value = ExclusiveRectangle> {
    (0..width, 0..height).prop_flat_map(move |(left, top)| {
        (left + 1..=width, top + 1..=height).prop_map(move |(right, bottom)| rect(left, top, right, bottom))
    })
}

type Scenario = ((u16, u16), Vec<(u8, ExclusiveRectangle, Vec<ExclusiveRectangle>)>);

fn scenario() -> impl Strategy<Value = Scenario> {
    (1..=PICTURE.0, 1..=PICTURE.1).prop_flat_map(|(width, height)| {
        // Regions can reach past the surface, and an empty list paints the destination from the picture's origin.
        let regions = prop::collection::vec(rectangle_within(PICTURE.0, PICTURE.1), 0..4);
        let update = (0u8..=250, rectangle_within(width, height), regions);
        (Just((width, height)), prop::collection::vec(update, 1..4))
    })
}

proptest! {
    /// Lending a picture changes how its pixels get to the surface, not which ones do.
    // oracle: property both ways paint the same surface
    #[test]
    fn a_lent_picture_paints_what_a_copied_one_does(
        (size, pictures) in scenario(),
        target in prop::sample::select(vec![
            Target::Output, Target::Window, Target::WindowWithAlpha, Target::ScaledWindowWithAlpha,
        ]),
    ) {
        let copied = play(Box::new(TakesBitmaps), Decoder::Copies, WindowPixelFormat::Rgba, size, target, &pictures);
        let lent = play(Box::new(DrainsOutput), Decoder::Lends, WindowPixelFormat::Rgba, size, target, &pictures);
        prop_assert_eq!(&lent, &copied);
        let converted = play(Box::new(DrainsOutput), Decoder::Converts, WindowPixelFormat::Rgba, size, target, &pictures);
        prop_assert_eq!(&converted, &copied);
    }

    /// The format of window pixels changes how they are stored, and nothing else.
    // oracle: property each color is its product with alpha over 255, rounded to nearest
    #[test]
    fn premultiplied_window_pixels_are_the_straight_ones_composed(
        (size, pictures) in scenario(),
        target in prop::sample::select(vec![Target::Window, Target::WindowWithAlpha, Target::ScaledWindowWithAlpha]),
    ) {
        let mut expected = play(Box::new(DrainsOutput), Decoder::Lends, WindowPixelFormat::Rgba, size, target, &pictures);
        for (_, pixels) in expected.iter_mut().flatten() {
            for pixel in pixels.chunks_exact_mut(4) {
                let alpha = u32::from(pixel[3]);
                let premultiply = |color: u8| (u32::from(color) * alpha * 2 + 255) / 510;
                let [b, g, r] = [pixel[2], pixel[1], pixel[0]].map(premultiply);
                for (byte, color) in pixel.iter_mut().zip([b, g, r]) {
                    *byte = u8::try_from(color).expect("at most the color");
                }
            }
        }
        let format = WindowPixelFormat::PremultipliedBgra;
        prop_assert_eq!(play(Box::new(DrainsOutput), Decoder::Lends, format, size, target, &pictures), expected);
    }
}

// oracle: spec MS-RDPEGFX §3.3.8.3.1
#[test]
fn a_lent_picture_replaces_only_its_regions() {
    let everything = rect(0, 0, 4, 4);
    let pictures = [
        (1, everything.clone(), vec![everything.clone()]),
        (2, everything, vec![rect(1, 1, 3, 2)]),
    ];

    let format = WindowPixelFormat::Rgba;
    let changes = play(
        Box::new(DrainsOutput),
        Decoder::Lends,
        format,
        (4, 4),
        Target::Window,
        &pictures,
    );

    assert_eq!(changes[0].len(), 1);
    assert_eq!(changes[0][0].1.len(), 4 * 4 * 4);
    let [(region, pixels)] = &*changes[1] else {
        panic!("one region changes: {:?}", changes[1]);
    };
    assert_eq!(*region, rect(1, 1, 3, 2));
    assert_eq!(pixels.len(), 2 * 4);
}
