//! AVC420 pictures that the client of a RemoteApp window paints itself, between everything else that draws there.

use core::any::Any;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use ironrdp_core::encode_vec;
use ironrdp_dvc::DvcProcessor as _;
use ironrdp_egfx::client::{GraphicsPipelineClient, GraphicsPipelineHandler};
use ironrdp_egfx::compositor::{WindowPicture, WindowScrollSubscription, WindowUpdate};
use ironrdp_egfx::decode::{
    DecodedFrame, DecoderError, DecoderResult, H264Decoder, SharedPicture, Yuv420Frame, Yuv420View,
};
use ironrdp_egfx::pdu::{
    Avc420BitmapStream, CacheToSurfacePdu, CapabilitiesConfirmPdu, CapabilitiesV104Flags, CapabilitySet, Codec1Type,
    Color, CreateSurfacePdu, DeleteSurfacePdu, EndFramePdu, GfxPdu, MapSurfaceToOutputPdu, MapSurfaceToScaledOutputPdu,
    MapSurfaceToScaledWindowPdu, PixelFormat, Point, QuantQuality, ResetGraphicsPdu, SolidFillPdu, StartFramePdu,
    SurfaceToCachePdu, SurfaceToSurfacePdu, Timestamp, WireToSurface1Pdu,
};
use ironrdp_graphics::zgfx::wrap_uncompressed;
use ironrdp_pdu::geometry::ExclusiveRectangle;
use proptest::prelude::*;

const WIDTH: u16 = 520;
const HEIGHT: u16 = 300;
/// Pictures are padded to whole macroblocks.
const PICTURE: (u16, u16) = (528, 304);
const WINDOW_ID: u64 = 7;

/// How often anything read the planes of a picture, which its client does not need.
type Reads = Arc<AtomicUsize>;

#[derive(Debug)]
struct Picture {
    frame: Yuv420Frame,
    allocated: usize,
    reads: Reads,
}

impl SharedPicture for Picture {
    fn width(&self) -> u16 {
        self.frame.width()
    }

    fn height(&self) -> u16 {
        self.frame.height()
    }

    fn allocated_bytes(&self) -> usize {
        self.allocated
    }

    fn read(&self, read: &mut dyn FnMut(Yuv420View<'_>)) {
        self.reads.fetch_add(1, Ordering::Relaxed);
        read(self.frame.view());
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Returns a picture made from the first byte of the data.
#[derive(Default)]
struct Decoder {
    reads: Reads,
    /// What each picture claims to allocate, if that is not its size.
    allocated: Option<usize>,
    /// Whether the same data returns the same picture again.
    repeats: bool,
    last: Option<(Vec<u8>, Arc<dyn SharedPicture>)>,
}

impl H264Decoder for Decoder {
    fn decode(&mut self, _data: &[u8]) -> DecoderResult<DecodedFrame> {
        Err(DecoderError::msg("only returns planes"))
    }

    fn supports_yuv420(&self) -> bool {
        true
    }

    fn decode_yuv420(&mut self, data: &[u8]) -> DecoderResult<Yuv420Frame> {
        let seed = usize::from(*data.first().ok_or_else(|| DecoderError::msg("no picture"))?);
        let (width, height) = (usize::from(PICTURE.0), usize::from(PICTURE.1));
        let plane = |count: usize, step: usize| -> Vec<u8> {
            (0..count)
                .map(|index| ((index * step + index / width + seed * 29) % 253).to_le_bytes()[0])
                .collect()
        };
        let chroma = width / 2 * (height / 2);
        Yuv420Frame::new(
            PICTURE.0,
            PICTURE.1,
            plane(width * height, 3),
            width,
            plane(chroma, 5),
            plane(chroma, 7),
            width / 2,
        )
    }

    fn shares_pictures(&self) -> bool {
        true
    }

    fn decode_shared(&mut self, data: &[u8]) -> DecoderResult<Arc<dyn SharedPicture>> {
        if let Some((_, picture)) = self.last.as_ref().filter(|(last, _)| self.repeats && last == data) {
            return Ok(Arc::clone(picture));
        }
        let frame = self.decode_yuv420(data)?;
        let picture: Arc<dyn SharedPicture> = Arc::new(Picture {
            allocated: self.allocated.unwrap_or_else(|| frame.allocated_bytes()),
            frame,
            reads: Arc::clone(&self.reads),
        });
        if self.repeats {
            self.last = Some((data.to_vec(), Arc::clone(&picture)));
        }
        Ok(picture)
    }
}

struct Handler;
impl GraphicsPipelineHandler for Handler {
    fn wants_bitmaps(&self) -> bool {
        false
    }
}

fn rect(left: u16, top: u16, right: u16, bottom: u16) -> ExclusiveRectangle {
    ExclusiveRectangle {
        left,
        top,
        right,
        bottom,
    }
}

/// A client with one RemoteApp window, and the bitmap that its application keeps from the updates.
struct Session {
    client: GraphicsPipelineClient,
    size: (u16, u16),
    canvas: Vec<u8>,
    scrolls: Option<WindowScrollSubscription>,
    reads: Reads,
    pictures: usize,
}

impl Session {
    fn new(pictures: bool, pixel_format: PixelFormat) -> Self {
        Self::with_decoder(Decoder::default(), pictures, pixel_format)
    }

    fn with_decoder(decoder: Decoder, pictures: bool, pixel_format: PixelFormat) -> Self {
        let mut session = Self::unopened(decoder, |client| client.with_window_pictures(pictures));
        session.open(pixel_format);
        session
    }

    fn unopened(decoder: Decoder, configure: impl FnOnce(GraphicsPipelineClient) -> GraphicsPipelineClient) -> Self {
        let reads = Arc::clone(&decoder.reads);
        Self {
            client: configure(GraphicsPipelineClient::new(Box::new(Handler), Some(Box::new(decoder)))),
            size: (0, 0),
            canvas: Vec::new(),
            scrolls: None,
            reads,
            pictures: 0,
        }
    }

    fn confirm_capabilities(&mut self) {
        let confirm = CapabilitiesConfirmPdu::from_typed(&CapabilitySet::V10_5 {
            flags: CapabilitiesV104Flags::empty(),
        });
        self.send(&GfxPdu::CapabilitiesConfirm(confirm));
    }

    /// Creates the surface and maps it to the window.
    fn open(&mut self, pixel_format: PixelFormat) {
        self.confirm_capabilities();
        self.send(&GfxPdu::CreateSurface(CreateSurfacePdu {
            surface_id: 1,
            width: WIDTH,
            height: HEIGHT,
            pixel_format,
        }));
        self.frame(&[map(WIDTH, HEIGHT)]);
    }

    fn send(&mut self, pdu: &GfxPdu) {
        self.client
            .process(0, &wrap_uncompressed(&encode_vec(pdu).expect("the PDU encodes")))
            .expect("the client processes the PDU");
        for update in self.client.drain_window_updates() {
            self.apply(&update);
        }
    }

    fn frame(&mut self, commands: &[GfxPdu]) {
        let timestamp = Timestamp {
            milliseconds: 0,
            seconds: 0,
            minutes: 0,
            hours: 0,
        };
        self.send(&GfxPdu::StartFrame(StartFramePdu { timestamp, frame_id: 1 }));
        for command in commands {
            self.send(command);
        }
        self.send(&GfxPdu::EndFrame(EndFramePdu { frame_id: 1 }));
    }

    fn repaint(&mut self) {
        assert!(self.client.repaint_window(WINDOW_ID));
        for update in self.client.drain_window_updates() {
            self.apply(&update);
        }
    }

    fn apply(&mut self, update: &WindowUpdate) {
        let stride = usize::from(update.width) * 4;
        if self.size != (update.width, update.height) {
            self.size = (update.width, update.height);
            self.canvas = vec![0; stride * usize::from(update.height)];
        }
        let region = &update.region;
        let row = |y: u16, left: u16| usize::from(y) * stride + usize::from(left) * 4;
        let bytes = usize::from(region.right - region.left) * 4;
        if let Some(picture) = &update.picture {
            assert!(update.data.is_empty() && update.scroll_rows.is_empty());
            self.pictures += 1;
            self.paint(picture, region);
        } else if !update.scroll_rows.is_empty() {
            let old = self.canvas.clone();
            for (y, &source) in (region.top..region.bottom).zip(&update.scroll_rows) {
                let (to, from) = (row(y, region.left), row(source, region.left));
                self.canvas[to..to + bytes].copy_from_slice(&old[from..from + bytes]);
            }
        } else {
            for (y, pixels) in (region.top..region.bottom).zip(update.data.chunks_exact(bytes)) {
                let to = row(y, region.left);
                self.canvas[to..to + bytes].copy_from_slice(pixels);
            }
            if let Some(scrolls) = update.track_scrolls() {
                self.scrolls = Some(scrolls);
            }
        }
    }

    /// Paints a picture as `WindowPicture` documents.
    fn paint(&mut self, picture: &WindowPicture, bounds: &ExclusiveRectangle) {
        let source = picture
            .picture
            .as_any()
            .downcast_ref::<Picture>()
            .expect("a picture of the decoder");
        let rgba = source.frame.to_rgba();
        let (width, height) = (usize::from(self.size.0), usize::from(self.size.1));
        let mut painted = vec![false; width * height];
        for region in &picture.regions {
            assert!(bounds.left <= region.left && bounds.top <= region.top);
            assert!(region.right <= bounds.right && region.bottom <= bounds.bottom);
            for y in usize::from(region.top)..usize::from(region.bottom) {
                for x in usize::from(region.left)..usize::from(region.right) {
                    assert!(
                        !core::mem::replace(&mut painted[y * width + x], true),
                        "regions overlap"
                    );
                    let column = x * usize::from(picture.mapped.0) / width;
                    let line = y * usize::from(picture.mapped.1) / height;
                    let from = (line * usize::from(PICTURE.0) + column) * 4;
                    let to = (y * width + x) * 4;
                    self.canvas[to..to + 3].copy_from_slice(&rgba.data()[from..from + 3]);
                    if picture.opaque {
                        self.canvas[to + 3] = 0xFF;
                    }
                }
            }
        }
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

fn picture(seed: u8, regions: &[ExclusiveRectangle]) -> GfxPdu {
    let quality = QuantQuality {
        quantization_parameter: 22,
        progressive: false,
        quality: 100,
    };
    let stream = Avc420BitmapStream {
        rectangles: regions.to_vec(),
        quant_qual_vals: vec![quality; regions.len()],
        data: &[seed],
    };
    wire(
        Codec1Type::Avc420,
        rect(0, 0, WIDTH, HEIGHT),
        encode_vec(&stream).expect("the stream encodes"),
    )
}

fn tile(area: &ExclusiveRectangle, seed: u8) -> GfxPdu {
    let pixels = usize::from(area.right - area.left) * usize::from(area.bottom - area.top);
    let data = (0..pixels * 4)
        .map(|index| (index * 7 + usize::from(seed)).to_le_bytes()[0])
        .collect();
    wire(Codec1Type::Uncompressed, area.clone(), data)
}

/// MS-RDPEGFX 2.2.4.3: one run of `value` over the whole rectangle.
fn alpha(area: &ExclusiveRectangle, value: u8) -> GfxPdu {
    let pixels = u32::from(area.right - area.left) * u32::from(area.bottom - area.top);
    let mut data = vec![0x4C, 0x41, 0x01, 0x00, value, 0xFF, 0xFF, 0xFF];
    data.extend(pixels.to_le_bytes());
    wire(Codec1Type::Alpha, area.clone(), data)
}

fn fill(area: &ExclusiveRectangle, value: u8) -> GfxPdu {
    GfxPdu::SolidFill(SolidFillPdu {
        surface_id: 1,
        fill_pixel: Color {
            b: value,
            g: 20,
            r: 200,
            xa: 255,
        },
        rectangles: vec![area.clone()],
    })
}

fn copy(source: &ExclusiveRectangle, to: (u16, u16)) -> GfxPdu {
    GfxPdu::SurfaceToSurface(SurfaceToSurfacePdu {
        source_surface_id: 1,
        destination_surface_id: 1,
        source_rectangle: source.clone(),
        destination_points: vec![Point { x: to.0, y: to.1 }],
    })
}

fn store(area: &ExclusiveRectangle) -> GfxPdu {
    GfxPdu::SurfaceToCache(SurfaceToCachePdu {
        surface_id: 1,
        cache_key: 1,
        cache_slot: 1,
        source_rectangle: area.clone(),
    })
}

fn paste(to: (u16, u16)) -> GfxPdu {
    GfxPdu::CacheToSurface(CacheToSurfacePdu {
        cache_slot: 1,
        surface_id: 1,
        destination_points: vec![Point { x: to.0, y: to.1 }],
    })
}

fn map(target_width: u16, target_height: u16) -> GfxPdu {
    GfxPdu::MapSurfaceToScaledWindow(MapSurfaceToScaledWindowPdu {
        surface_id: 1,
        window_id: WINDOW_ID,
        mapped_width: u32::from(WIDTH - 6),
        mapped_height: u32::from(HEIGHT - 4),
        target_width: u32::from(target_width),
        target_height: u32::from(target_height),
    })
}

fn any_rect() -> impl Strategy<Value = ExclusiveRectangle> {
    (0..WIDTH, 0..HEIGHT).prop_flat_map(|(left, top)| {
        (left + 1..=WIDTH, top + 1..=HEIGHT).prop_map(move |(right, bottom)| rect(left, top, right, bottom))
    })
}

/// Large enough to be worth a picture alone.
fn large_rect() -> impl Strategy<Value = ExclusiveRectangle> {
    (0..12u16, 0..12u16, 0..12u16, 0..12u16)
        .prop_map(|(left, top, right, bottom)| rect(left, top, WIDTH - right, HEIGHT - bottom))
}

fn any_point() -> impl Strategy<Value = (u16, u16)> {
    (0..WIDTH, 0..HEIGHT)
}

fn command() -> impl Strategy<Value = GfxPdu> {
    let regions = (large_rect(), prop::collection::vec(any_rect(), 0..3)).prop_map(|(large, mut others)| {
        others.push(large);
        others
    });
    prop_oneof![
        4 => (any::<u8>(), regions).prop_map(|(seed, regions)| picture(seed, &regions)),
        2 => (any::<u8>(), prop::collection::vec(any_rect(), 1..4)).prop_map(|(seed, regions)| picture(seed, &regions)),
        2 => (any_rect(), any::<u8>()).prop_map(|(area, seed)| tile(&area, seed)),
        1 => (any_rect(), any::<u8>()).prop_map(|(area, value)| alpha(&area, value)),
        1 => (any_rect(), any::<u8>()).prop_map(|(area, value)| fill(&area, value)),
        2 => (any_rect(), any_point()).prop_map(|(area, to)| copy(&area, to)),
        // The shape of a scroll, which can reach the client as a move of rows.
        2 => (1u16..60, any::<bool>()).prop_map(|(rows, up)| {
            let (from, to) = if up { (rows, 0) } else { (0, rows) };
            copy(&rect(0, from, WIDTH - 6, from + HEIGHT - 4 - rows), (0, to))
        }),
        1 => any_rect().prop_map(|area| store(&area)),
        1 => any_point().prop_map(paste),
        1 => (0u16..9, 0u16..9).prop_map(|(width, height)| map(WIDTH + width, HEIGHT + height)),
    ]
}

/// The same command for the second surface, which can take the window over.
fn on_second_surface(mut command: GfxPdu) -> GfxPdu {
    match &mut command {
        GfxPdu::WireToSurface1(pdu) => pdu.surface_id = 2,
        GfxPdu::SolidFill(pdu) => pdu.surface_id = 2,
        GfxPdu::SurfaceToSurface(pdu) => pdu.destination_surface_id = 2,
        GfxPdu::SurfaceToCache(pdu) => pdu.surface_id = 2,
        GfxPdu::CacheToSurface(pdu) => pdu.surface_id = 2,
        GfxPdu::MapSurfaceToScaledWindow(pdu) => pdu.surface_id = 2,
        _ => unreachable!("not a command of this test"),
    }
    command
}

#[derive(Debug, Clone)]
enum Step {
    Frame(Vec<GfxPdu>),
    Repaint,
}

fn step() -> impl Strategy<Value = Step> {
    prop_oneof![
        6 => prop::collection::vec(command(), 1..5).prop_map(Step::Frame),
        3 => prop::collection::vec((command(), any::<bool>()), 1..5).prop_map(|commands| {
            Step::Frame(
                commands
                    .into_iter()
                    .map(|(command, second)| if second { on_second_surface(command) } else { command })
                    .collect(),
            )
        }),
        1 => Just(Step::Repaint),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// A client that paints pictures ends each frame with the pixels of one that receives them.
    // oracle: property both windows show the same after every frame
    #[test]
    fn painting_pictures_shows_what_receiving_their_pixels_does(
        steps in prop::collection::vec(step(), 1..8),
        format in prop::sample::select(vec![PixelFormat::XRgb, PixelFormat::ARgb]),
        second_format in prop::sample::select(vec![PixelFormat::XRgb, PixelFormat::ARgb]),
    ) {
        let mut pixels = Session::new(false, format);
        let mut pictures = Session::new(true, format);
        for session in [&mut pixels, &mut pictures] {
            session.send(&GfxPdu::CreateSurface(CreateSurfacePdu {
                surface_id: 2,
                width: WIDTH,
                height: HEIGHT,
                pixel_format: second_format,
            }));
        }
        for (index, step) in steps.iter().enumerate() {
            for session in [&mut pixels, &mut pictures] {
                match step {
                    Step::Frame(commands) => session.frame(commands),
                    Step::Repaint => session.repaint(),
                }
            }
            prop_assert_eq!(pixels.size, pictures.size);
            let wrong = pixels.canvas.chunks_exact(4).zip(pictures.canvas.chunks_exact(4)).position(|(a, b)| a != b);
            let width = usize::from(pixels.size.0);
            prop_assert_eq!(wrong.map(|at| (index, at % width, at / width)), None);
        }
        prop_assert_eq!(pixels.pictures, 0);
    }
}

// oracle: mutant pictures are converted although nothing needs their pixels
#[test]
fn a_video_with_other_paints_around_and_over_it_is_never_converted() {
    let mut session = Session::new(true, PixelFormat::ARgb);
    for seed in 0..20 {
        session.frame(&[
            tile(&rect(0, 0, WIDTH, 8), seed),
            picture(seed, &[rect(0, 8, 256, HEIGHT), rect(264, 8, WIDTH, HEIGHT)]),
            tile(&rect(100, 250, 300, 270), seed),
        ]);
    }

    assert_eq!(session.pictures, 20);
    assert_eq!(session.reads.load(Ordering::Relaxed), 0);
}

// oracle: mutant a small picture costs a pass of the GPU
#[test]
fn a_small_picture_arrives_as_pixels() {
    let mut session = Session::new(true, PixelFormat::XRgb);

    session.frame(&[picture(3, &[rect(10, 10, 74, 74)])]);

    // Naming the same few pixels again does not make it a large one.
    session.frame(&[picture(4, &vec![rect(10, 10, 74, 74); 100])]);

    assert_eq!(session.pictures, 0);
    // The decoder does not have to share those that name too few pixels.
    assert_eq!(session.reads.load(Ordering::Relaxed), 1);
}

// oracle: spec MS-RDPEGFX §2.2.2.15 (the surface becomes visible on the output with what it shows)
#[test]
fn a_surface_that_moves_to_the_output_takes_its_pictures_along() {
    let output = |pictures: bool| {
        let mut session = Session::new(pictures, PixelFormat::XRgb);
        session.send(&GfxPdu::ResetGraphics(ResetGraphicsPdu {
            width: u32::from(WIDTH),
            height: u32::from(HEIGHT),
            monitors: vec![],
        }));
        session.frame(&[picture(4, &[rect(0, 0, WIDTH, HEIGHT)])]);
        let map = MapSurfaceToOutputPdu {
            surface_id: 1,
            output_origin_x: 0,
            output_origin_y: 0,
        };
        // The second picture never reaches the window.
        session.frame(&[picture(9, &[rect(0, 0, WIDTH, 280)]), GfxPdu::MapSurfaceToOutput(map)]);
        let updates = session.client.drain_output();
        updates
            .into_iter()
            .map(|update| (update.region, update.data))
            .collect::<Vec<_>>()
    };

    let expected = output(false);

    assert!(!expected.is_empty());
    assert_eq!(output(true), expected);
}

// oracle: mutant paints cut pictures into any number of parts
#[test]
fn many_small_paints_over_a_picture_convert_it_once() {
    let play = |pictures: bool| {
        let mut session = Session::new(pictures, PixelFormat::XRgb);
        let everything = [rect(0, 0, WIDTH, HEIGHT)];
        let dots: Vec<_> = (0..400u16)
            .map(|index| {
                let (x, y) = (index % 25 * 20 + 3, index / 25 * 18 + 5);
                fill(&rect(x, y, x + 2, y + 2), index.to_le_bytes()[0])
            })
            .collect();
        session.frame(&[picture(5, &everything)]);
        session.frame(&dots);
        // The client does not have this one yet when the paints cut it.
        session.frame(&[vec![picture(6, &everything)], dots].concat());
        session
    };

    let session = play(true);

    assert_eq!(session.canvas, play(false).canvas);
    assert_eq!(session.reads.load(Ordering::Relaxed), 2);
}

/// The pictures that a client with this decoder still gets while it holds all of them.
fn pictures_of_a_slow_client(decoder: Decoder, frames: usize) -> usize {
    let mut session = Session::with_decoder(decoder, true, PixelFormat::XRgb);
    let mut waiting = Vec::new();
    for frame in 0..frames {
        if frame == frames / 4 {
            // The channel starts over, and the client still holds its pictures.
            session.client.close(0);
            session.client.start(0).expect("the channel opens");
            session.open(PixelFormat::XRgb);
        }
        for command in [
            picture(1, &[rect(0, 0, WIDTH, HEIGHT)]),
            GfxPdu::EndFrame(EndFramePdu { frame_id: 1 }),
        ] {
            session
                .client
                .process(0, &wrap_uncompressed(&encode_vec(&command).expect("the PDU encodes")))
                .expect("the client processes the PDU");
        }
        let updates = session.client.drain_window_updates().into_iter();
        waiting.extend(updates.filter_map(|update| update.picture));
    }
    waiting.len()
}

// oracle: mutant pictures in updates that the client did not take, or from before a reset, do not count
#[test]
fn a_client_that_falls_behind_holds_a_bounded_number_of_pictures() {
    let decoder = Decoder {
        allocated: Some(16 << 20),
        ..Decoder::default()
    };

    assert_eq!(pictures_of_a_slow_client(decoder, 40), 16);
}

// oracle: mutant a picture counts each time that the decoder returns it
#[test]
fn a_picture_that_returns_counts_once() {
    let decoder = Decoder {
        allocated: Some(200 << 20),
        repeats: true,
        ..Decoder::default()
    };

    assert_eq!(pictures_of_a_slow_client(decoder, 20), 20);
}

// oracle: mutant pictures of a surface that lost its window are painted over the next one,
// or a surface that still draws to its old window gets the wrong order or alpha
#[test]
fn a_window_that_changes_surfaces_looks_the_same_with_pictures() {
    let everything = [rect(0, 0, WIDTH, HEIGHT)];
    let part = [rect(20, 20, 90, 90)];
    let below = [rect(0, 30, WIDTH, HEIGHT)];
    let delete = GfxPdu::DeleteSurface(DeleteSurfacePdu { surface_id: 1 });
    let GfxPdu::MapSurfaceToScaledWindow(mut remap) = map(WIDTH, HEIGHT) else {
        unreachable!("the command maps a window");
    };
    remap.surface_id = 2;
    let remap = GfxPdu::MapSurfaceToScaledWindow(remap);
    let next = |seed, regions: &[ExclusiveRectangle]| {
        let GfxPdu::WireToSurface1(mut next) = picture(seed, regions) else {
            unreachable!("the command draws a picture");
        };
        next.surface_id = 2;
        GfxPdu::WireToSurface1(next)
    };
    let old = |value| fill(&part[0], value);
    let cases = [
        vec![vec![picture(5, &everything), remap.clone()]],
        vec![vec![
            picture(5, &everything),
            remap.clone(),
            next(6, &everything),
            old(3),
        ]],
        vec![vec![remap.clone(), old(3), next(6, &everything)]],
        vec![vec![remap.clone(), next(6, &part), old(3)], vec![next(7, &everything)]],
        vec![
            vec![remap.clone(), next(6, &everything), old(3)],
            vec![next(7, &everything)],
        ],
        vec![vec![remap.clone(), old(3)], vec![remap.clone(), next(7, &everything)]],
        // The window keeps what a surface drew there until the next one paints over it.
        vec![vec![remap.clone(), old(3)], vec![delete.clone()]],
        vec![vec![remap.clone(), old(3)], vec![delete.clone(), next(7, &below)]],
        vec![
            vec![remap, old(3)],
            vec![delete, next(7, &everything)],
            vec![next(8, &everything)],
        ],
    ];
    for (case, frames) in cases.iter().enumerate() {
        for format in [PixelFormat::XRgb, PixelFormat::ARgb] {
            let play = |pictures: bool| {
                let mut session = Session::new(pictures, PixelFormat::XRgb);
                session.send(&GfxPdu::CreateSurface(CreateSurfacePdu {
                    surface_id: 2,
                    width: WIDTH,
                    height: HEIGHT,
                    pixel_format: format,
                }));
                for commands in frames {
                    session.frame(commands);
                }
                session.canvas
            };
            assert!(play(true) == play(false), "case {case}, {format:?}");
        }
    }
}

// oracle: mutant a window gets pixels forever after a paint from its previous surface
#[test]
fn a_window_gets_pictures_again_once_it_paints_over_its_previous_surface() {
    let GfxPdu::MapSurfaceToScaledWindow(mut remap) = map(WIDTH, HEIGHT) else {
        unreachable!("the command maps a window");
    };
    remap.surface_id = 2;
    let GfxPdu::WireToSurface1(mut next) = picture(7, &[rect(0, 0, WIDTH, 280)]) else {
        unreachable!("the command draws a picture");
    };
    next.surface_id = 2;
    let next = GfxPdu::WireToSurface1(next);
    let pictures = |late: &ExclusiveRectangle, then: &dyn Fn(&mut Session)| {
        let mut session = Session::new(true, PixelFormat::XRgb);
        session.send(&GfxPdu::CreateSurface(CreateSurfacePdu {
            surface_id: 2,
            width: WIDTH,
            height: HEIGHT,
            pixel_format: PixelFormat::ARgb,
        }));
        session.frame(&[GfxPdu::MapSurfaceToScaledWindow(remap.clone()), fill(late, 3)]);
        then(&mut session);
        [(); 3].map(|()| {
            session.frame(core::slice::from_ref(&next));
            session.pictures
        })
    };

    let inside = rect(20, 20, 90, 90);
    let tiles = [rect(0, 0, 60, 100), rect(60, 0, 100, 100)].map(|tile| on_second_surface(fill(&tile, 9)));

    assert_eq!(pictures(&inside, &|_| ()), [0, 1, 2]);
    assert_eq!(pictures(&rect(20, 285, 90, 295), &|_| ()), [1, 2, 3], "it is elsewhere");
    assert_eq!(pictures(&inside, &|session| session.frame(&tiles)), [1, 2, 3]);
    assert_eq!(pictures(&inside, &|session| session.frame(&tiles[..1])), [0, 1, 2]);
    assert_eq!(pictures(&inside, &Session::repaint), [1, 2, 3]);
}

// oracle: mutant any paint of the previous surface converts the pictures of the window
#[test]
fn a_paint_beside_a_picture_does_not_convert_it() {
    let GfxPdu::MapSurfaceToScaledWindow(mut remap) = map(WIDTH, HEIGHT) else {
        unreachable!("the command maps a window");
    };
    remap.surface_id = 2;
    let mut session = Session::new(true, PixelFormat::XRgb);
    session.send(&GfxPdu::CreateSurface(CreateSurfacePdu {
        surface_id: 2,
        width: WIDTH,
        height: HEIGHT,
        pixel_format: PixelFormat::ARgb,
    }));
    session.frame(&[GfxPdu::MapSurfaceToScaledWindow(remap)]);

    for seed in 0..5 {
        let video = on_second_surface(picture(seed, &[rect(0, 0, WIDTH, 280)]));
        session.frame(&[video, fill(&rect(0, 280, WIDTH, HEIGHT), seed)]);
    }

    assert_eq!(session.pictures, 5);
    assert_eq!(session.reads.load(Ordering::Relaxed), 0);
}

// oracle: capture Windows 11 on a slow connection goes on with a surface of half the size, while the
// window already shows pictures
#[test]
fn pictures_go_on_when_the_resolution_drops() {
    let play = |pictures: bool| {
        let mut session = Session::new(pictures, PixelFormat::XRgb);
        session.frame(&[picture(1, &[rect(0, 0, WIDTH, HEIGHT)])]);
        session.send(&GfxPdu::CreateSurface(CreateSurfacePdu {
            surface_id: 2,
            width: WIDTH,
            height: HEIGHT,
            pixel_format: PixelFormat::XRgb,
        }));
        session.frame(&[
            GfxPdu::MapSurfaceToScaledWindow(MapSurfaceToScaledWindowPdu {
                surface_id: 2,
                window_id: WINDOW_ID,
                mapped_width: u32::from(WIDTH) * 2 - 34,
                mapped_height: u32::from(HEIGHT) * 2 - 23,
                target_width: u32::from(WIDTH) * 2,
                target_height: u32::from(HEIGHT) * 2,
            }),
            GfxPdu::DeleteSurface(DeleteSurfacePdu { surface_id: 1 }),
        ]);
        for seed in 2..5 {
            session.frame(&[on_second_surface(picture(seed, &[rect(0, 0, WIDTH, HEIGHT)]))]);
        }
        session
    };

    let shown = play(true);

    assert_eq!(shown.pictures, 4);
    assert_eq!(shown.size, (WIDTH * 2, HEIGHT * 2));
    assert!(shown.canvas == play(false).canvas);
}

// oracle: mutant queued pictures cost nothing
#[test]
fn a_backlog_of_pictures_ends_with_the_last_one() {
    let play = |pictures: bool, seeds: &[u8]| {
        let mut session = Session::new(pictures, PixelFormat::XRgb);
        for &seed in seeds {
            for command in [
                picture(seed, &[rect(0, 0, WIDTH, HEIGHT)]),
                GfxPdu::EndFrame(EndFramePdu { frame_id: 1 }),
            ] {
                let bytes = wrap_uncompressed(&encode_vec(&command).expect("the PDU encodes"));
                session.client.process(0, &bytes).expect("the client processes the PDU");
            }
        }
        let mut queued = 0;
        loop {
            let updates = session.client.drain_window_updates();
            if updates.is_empty() {
                return (session.canvas, queued);
            }
            queued += updates.iter().filter(|update| update.picture.is_some()).count();
            for update in updates {
                session.apply(&update);
            }
        }
    };

    let seeds: Vec<_> = (0..=255u8).cycle().take(1000).collect();
    let (canvas, queued) = play(true, &seeds);

    // Each picture replaces all of the window.
    assert_eq!(canvas, play(false, &seeds[999..]).0);
    let paint = usize::from(WIDTH) * usize::from(HEIGHT) * 4;
    assert!(queued * paint <= 512 << 20, "{queued} pictures");
}

/// The desktop as a client paints it, from the output alone or also from the window that stands for it.
struct Desktop {
    session: Session,
    has_window: bool,
}

impl Desktop {
    fn new(has_window: bool, formats: [PixelFormat; 2]) -> Self {
        let mut session = Session::unopened(Decoder::default(), |client| {
            client
                .with_window_pictures(true)
                .with_output_window(has_window.then_some(WINDOW_ID))
        });
        session.confirm_capabilities();
        session.send(&GfxPdu::ResetGraphics(ResetGraphicsPdu {
            width: u32::from(WIDTH),
            height: u32::from(HEIGHT),
            monitors: vec![],
        }));
        for (surface_id, pixel_format) in [1, 2].into_iter().zip(formats) {
            session.send(&GfxPdu::CreateSurface(CreateSurfacePdu {
                surface_id,
                width: WIDTH,
                height: HEIGHT,
                pixel_format,
            }));
        }
        session.size = (WIDTH, HEIGHT);
        session.canvas = [0, 0, 0, 255].repeat(usize::from(WIDTH) * usize::from(HEIGHT));
        Self { session, has_window }
    }

    fn frame(&mut self, commands: &[GfxPdu]) {
        let end = GfxPdu::EndFrame(EndFramePdu { frame_id: 1 });
        for command in commands.iter().chain([&end]) {
            let bytes = wrap_uncompressed(&encode_vec(command).expect("the PDU encodes"));
            self.session
                .client
                .process(0, &bytes)
                .expect("the client processes the PDU");
        }
    }

    /// Like `composite_graphics_pipeline`, first the output and then the windows.
    fn paint(&mut self) {
        let stride = usize::from(WIDTH) * 4;
        for update in self.session.client.drain_output() {
            let region = update.region;
            let bytes = usize::from(region.right - region.left) * 4;
            for (y, pixels) in (region.top..region.bottom).zip(update.data.chunks_exact(bytes)) {
                let to = usize::from(y) * stride + usize::from(region.left) * 4;
                self.session.canvas[to..to + bytes].copy_from_slice(pixels);
            }
        }
        for update in self.session.client.drain_window_updates() {
            if update.window_id == WINDOW_ID {
                assert!(self.has_window);
                self.session.apply(&update);
            }
        }
        // The output has no alpha.
        self.session.canvas.chunks_exact_mut(4).for_each(|pixel| pixel[3] = 255);
    }
}

fn to_output(surface_id: u16, origin: (u32, u32), target: (u16, u16)) -> GfxPdu {
    GfxPdu::MapSurfaceToScaledOutput(MapSurfaceToScaledOutputPdu {
        surface_id,
        output_origin_x: origin.0,
        output_origin_y: origin.1,
        target_width: u32::from(target.0),
        target_height: u32::from(target.1),
    })
}

/// With `overlay`, the second surface only covers a part of the first one, and can go away. Otherwise either
/// covers the desktop, so every pixel always belongs to a surface.
fn output_command(overlay: bool) -> impl Strategy<Value = Vec<GfxPdu>> {
    let draw = (command(), any::<bool>())
        .prop_filter("windows have their own test", |(command, _)| {
            !matches!(command, GfxPdu::MapSurfaceToScaledWindow(_))
        })
        .prop_map(|(command, second)| vec![if second { on_second_surface(command) } else { command }]);
    let full = |id| vec![to_output(id, (0, 0), (WIDTH, HEIGHT))];
    let second = if overlay {
        prop_oneof![
            Just(vec![to_output(2, (30, 20), (WIDTH, HEIGHT))]),
            Just(vec![to_output(2, (0, 0), (WIDTH, HEIGHT - 40))]),
            // The output shows it until the first surface paints there again.
            Just(vec![
                GfxPdu::DeleteSurface(DeleteSurfacePdu { surface_id: 2 }),
                GfxPdu::CreateSurface(CreateSurfacePdu {
                    surface_id: 2,
                    width: WIDTH,
                    height: HEIGHT,
                    pixel_format: PixelFormat::XRgb,
                }),
            ]),
            Just(vec![
                GfxPdu::DeleteSurface(DeleteSurfacePdu { surface_id: 2 }),
                GfxPdu::CreateSurface(CreateSurfacePdu {
                    surface_id: 2,
                    width: WIDTH,
                    height: HEIGHT,
                    pixel_format: PixelFormat::XRgb,
                }),
                to_output(1, (0, 0), (WIDTH, HEIGHT)),
            ]),
        ]
        .boxed()
    } else {
        Just(full(2)).boxed()
    };
    prop_oneof![8 => draw, 1 => Just(full(1)), 1 => second]
}

// oracle: mutant the desktop arrives as pixels of the output, or keeps an alpha
#[test]
fn a_desktop_as_a_window_gets_pictures_and_row_copies() {
    let mut desktop = Desktop::new(true, [PixelFormat::ARgb; 2]);
    let mut updates = |commands: &[GfxPdu]| {
        desktop.frame(commands);
        assert!(desktop.session.client.drain_output().is_empty());
        desktop.session.client.drain_window_updates()
    };

    let first = updates(&[to_output(1, (0, 0), (WIDTH, HEIGHT))]);
    assert_eq!(first.len(), 1);
    assert_eq!(
        (first[0].window_id, first[0].width, first[0].height),
        (WINDOW_ID, WIDTH, HEIGHT)
    );
    assert!(first[0].data.chunks_exact(4).all(|pixel| pixel[3] == 255));
    let _scrolls = first[0].track_scrolls().expect("a full paint");

    let scroll = updates(&[copy(&rect(0, 20, WIDTH, HEIGHT), (0, 0))]);
    assert_eq!(scroll[0].scroll_rows.first(), Some(&20));

    for seed in 0..3 {
        let video = updates(&[
            picture(seed, &[rect(0, 0, WIDTH, 280)]),
            alpha(&rect(0, 280, WIDTH, HEIGHT), 9),
        ]);
        assert!(
            video
                .iter()
                .any(|update| update.picture.as_ref().is_some_and(|picture| picture.opaque))
        );
        let pixels = video.iter().flat_map(|update| update.data.chunks_exact(4));
        assert!(pixels.into_iter().all(|pixel| pixel[3] == 255));
    }
    assert_eq!(desktop.session.reads.load(Ordering::Relaxed), 0);
}

// oracle: mutant updates for the previous size of the desktop arrive after its reset
#[test]
fn a_desktop_as_a_window_follows_the_output() {
    let mut desktop = Desktop::new(true, [PixelFormat::XRgb; 2]);
    desktop.frame(&[
        to_output(1, (0, 0), (WIDTH, HEIGHT)),
        picture(1, &[rect(0, 0, WIDTH, HEIGHT)]),
    ]);
    let (width, height) = (WIDTH * 2, HEIGHT * 2);

    // Windows then draws at half the resolution.
    desktop.frame(&[
        GfxPdu::ResetGraphics(ResetGraphicsPdu {
            width: u32::from(width),
            height: u32::from(height),
            monitors: vec![],
        }),
        to_output(2, (0, 0), (width, height)),
        GfxPdu::DeleteSurface(DeleteSurfacePdu { surface_id: 1 }),
        on_second_surface(picture(2, &[rect(0, 0, WIDTH, HEIGHT)])),
    ]);

    assert!(
        desktop.session.client.drain_output().is_empty(),
        "the window has all of it"
    );
    let updates = desktop.session.client.drain_window_updates();
    assert!(!updates.is_empty());
    assert!(
        updates
            .iter()
            .all(|update| (update.width, update.height) == (width, height))
    );
    assert!(updates.last().is_some_and(|update| update.picture.is_some()));
}

// oracle: mutant only the next change arrives, or a picture, which needs what the client painted before the reset
#[test]
fn a_desktop_as_a_window_arrives_again_after_a_reset_to_the_same_size() {
    let mut desktop = Desktop::new(true, [PixelFormat::XRgb; 2]);
    desktop.frame(&[to_output(1, (0, 0), (WIDTH, HEIGHT))]);
    desktop.frame(&[picture(1, &[rect(0, 0, WIDTH, HEIGHT)])]);
    desktop.paint();

    let reset = GfxPdu::ResetGraphics(ResetGraphicsPdu {
        width: u32::from(WIDTH),
        height: u32::from(HEIGHT),
        monitors: vec![],
    });
    let bytes = wrap_uncompressed(&encode_vec(&reset).expect("the PDU encodes"));
    desktop
        .session
        .client
        .process(0, &bytes)
        .expect("the client processes the PDU");
    let updates = desktop.session.client.drain_window_updates();
    assert_eq!(updates.len(), 1);
    assert_eq!(updates[0].region, rect(0, 0, WIDTH, HEIGHT));
    assert!(updates[0].picture.is_none());
    desktop.frame(&[picture(2, &[rect(0, 0, WIDTH, HEIGHT)])]);
    let next = desktop.session.client.drain_window_updates();
    assert!(next.iter().all(|update| update.picture.is_some()));
}

// oracle: mutant the desktop never becomes a window again
#[test]
fn a_desktop_is_a_window_while_one_surface_covers_it() {
    let mut desktop = Desktop::new(true, [PixelFormat::XRgb; 2]);
    let mut kinds = |commands: &[GfxPdu]| {
        desktop.frame(commands);
        let client = &mut desktop.session.client;
        (
            !client.drain_output().is_empty(),
            !client.drain_window_updates().is_empty(),
        )
    };

    assert_eq!(kinds(&[to_output(1, (0, 0), (WIDTH, HEIGHT))]), (false, true));
    assert_eq!(kinds(&[to_output(2, (100, 0), (WIDTH, HEIGHT))]), (true, false));
    assert_eq!(kinds(&[fill(&rect(0, 0, 50, 50), 1)]), (true, false));
    // What it covered is still to see.
    let delete = GfxPdu::DeleteSurface(DeleteSurfacePdu { surface_id: 2 });
    assert_eq!(kinds(&[delete]), (false, false));
    assert_eq!(kinds(&[to_output(1, (0, 0), (WIDTH, HEIGHT))]), (false, true));
    assert_eq!(kinds(&[fill(&rect(0, 0, 50, 50), 2)]), (false, true));
}

// oracle: mutant switching between the window and the output shows a frame before its end, or loses the window
#[test]
fn a_desktop_leaves_its_window_only_for_what_the_output_shows() {
    let everything = rect(0, 0, WIDTH, HEIGHT);
    let mut desktop = Desktop::new(true, [PixelFormat::XRgb; 2]);
    desktop.frame(&[to_output(1, (0, 0), (WIDTH, HEIGHT)), fill(&everything, 1)]);
    desktop.paint();

    // A window that cannot be shown changes nothing.
    let mut unpresentable = map(WIDTH, HEIGHT);
    if let GfxPdu::MapSurfaceToScaledWindow(map) = &mut unpresentable {
        map.window_id = WINDOW_ID + 1;
        map.target_width = 0;
    }
    desktop.frame(&[unpresentable, fill(&rect(0, 0, 9, 9), 2)]);
    assert!(desktop.session.client.drain_output().is_empty());
    assert_eq!(desktop.session.client.drain_window_updates().len(), 1);

    // The frame of the second surface is still open.
    for command in [fill(&everything, 3), to_output(2, (30, 20), (WIDTH, HEIGHT))] {
        let bytes = wrap_uncompressed(&encode_vec(&command).expect("the PDU encodes"));
        desktop
            .session
            .client
            .process(0, &bytes)
            .expect("the client processes the PDU");
    }
    assert!(desktop.session.client.drain_output().is_empty());
    assert!(desktop.session.client.drain_window_updates().is_empty());
    desktop.frame(&[]);
    let shown = desktop.session.client.drain_output();
    assert_eq!(shown[0].region, everything);
    assert_eq!(shown[0].data[0], 200, "the red of the fill");
}

// oracle: mutant a surface that goes away in the frame that brings another one takes a finished frame along
#[test]
fn a_desktop_keeps_a_finished_frame_that_the_client_did_not_take_yet() {
    let play = |has_window: bool, leave: &GfxPdu| {
        let mut desktop = Desktop::new(has_window, [PixelFormat::XRgb; 2]);
        desktop.frame(&[to_output(1, (0, 0), (WIDTH, HEIGHT))]);
        desktop.paint();
        desktop.frame(&[fill(&rect(0, 0, WIDTH, HEIGHT), 1)]);
        desktop.frame(&[to_output(2, (30, 20), (WIDTH, HEIGHT)), leave.clone()]);
        desktop.paint();
        desktop.session.canvas
    };

    for leave in [
        GfxPdu::DeleteSurface(DeleteSurfacePdu { surface_id: 1 }),
        to_output(1, (400, 200), (WIDTH, HEIGHT)),
    ] {
        assert!(play(true, &leave) == play(false, &leave));
    }
}

// oracle: mutant only the surface that was deleted last leaves something behind
#[test]
fn a_desktop_keeps_what_other_surfaces_left_behind() {
    let delete = |surface_id| GfxPdu::DeleteSurface(DeleteSurfacePdu { surface_id });
    let mut to_window = map(WIDTH, HEIGHT);
    if let GfxPdu::MapSurfaceToScaledWindow(map) = &mut to_window {
        map.surface_id = 3;
        map.window_id = WINDOW_ID + 1;
    }
    let play = |has_window: bool, leave: &GfxPdu| {
        let mut desktop = Desktop::new(has_window, [PixelFormat::XRgb; 2]);
        desktop.session.send(&GfxPdu::CreateSurface(CreateSurfacePdu {
            surface_id: 3,
            width: WIDTH,
            height: HEIGHT,
            pixel_format: PixelFormat::XRgb,
        }));
        let on = |id, value| match fill(&rect(0, 0, WIDTH, HEIGHT), value) {
            GfxPdu::SolidFill(mut pdu) => {
                pdu.surface_id = id;
                GfxPdu::SolidFill(pdu)
            }
            pdu => pdu,
        };
        let full = |id| to_output(id, (0, 0), (WIDTH, HEIGHT));
        for commands in [
            vec![on(1, 1), full(1)],
            vec![on(2, 2), full(2)],
            vec![on(3, 3), to_output(3, (30, 20), (WIDTH, HEIGHT))],
            vec![leave.clone()],
            vec![delete(1)],
        ] {
            desktop.frame(&commands);
            desktop.paint();
        }
        desktop.session.canvas
    };

    for leave in [delete(3), to_window] {
        assert!(play(true, &leave) == play(false, &leave));
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// A desktop that arrives as a window ends each frame with the pixels of one that arrives as the output.
    // oracle: property both desktops show the same after every frame
    #[test]
    fn a_desktop_looks_the_same_as_a_window(
        frames in any::<bool>().prop_flat_map(|overlay| {
            prop::collection::vec(prop::collection::vec(output_command(overlay), 1..5), 1..9)
        }),
        formats in prop::sample::select(vec![[PixelFormat::XRgb; 2], [PixelFormat::ARgb; 2], [PixelFormat::ARgb, PixelFormat::XRgb]]),
        is_slow in any::<bool>(),
    ) {
        let mut output = Desktop::new(false, formats);
        let mut window = Desktop::new(true, formats);
        for desktop in [&mut output, &mut window] {
            desktop.frame(&[to_output(1, (0, 0), (WIDTH, HEIGHT))]);
        }
        for (index, commands) in frames.iter().enumerate() {
            for desktop in [&mut output, &mut window] {
                desktop.frame(&commands.concat());
                if !is_slow {
                    desktop.paint();
                }
            }
            if !is_slow {
                let difference = output.session.canvas.iter().zip(&window.session.canvas).position(|(a, b)| a != b);
                let place = difference.map(|at| (at / 4 % usize::from(WIDTH), at / 4 / usize::from(WIDTH)));
                prop_assert_eq!(place, None, "frame {}", index);
            }
        }
        for desktop in [&mut output, &mut window] {
            desktop.paint();
        }
        prop_assert!(output.session.canvas == window.session.canvas);
    }
}
