//! Client-side surface compositor for the Graphics Pipeline (EGFX).
//!
//! MS-RDPEGFX surfaces are persistent pixel canvases: the server creates them,
//! writes decoded bitmaps into sub-rectangles, fills and scrolls regions, caches
//! tiles, and maps surfaces onto the graphics output. A client that only decodes
//! `WireToSurface1` or `WireToSurface2` bitmaps and forwards the remaining surface commands renders
//! incorrectly against any server that uses them (GNOME Remote Desktop and
//! Windows both do).
//!
//! [`Compositor`] holds the surface and cache pixel state, applies each command
//! into it, and accumulates the regions of the *output* that changed. Updates are
//! committed per logical frame (`EndFrame`) and drained by the consumer, so a
//! partially-built frame is never observed.
//!
//! All canvases are stored as tightly-packed RGBA8888, matching
//! [`BitmapUpdate`](crate::client::BitmapUpdate) and the session's decoded image,
//! so a drained region is ready to blit without conversion.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::{Arc, Weak};

use ironrdp_graphics::alpha::{self, AlphaDecodeError, AlphaRun};
use ironrdp_pdu::geometry::ExclusiveRectangle;
use tracing::debug;

use crate::cache::{CACHE_BYTES, CachedBitmap};
use crate::decode::{SharedPicture, Yuv420View};
use crate::pdu::{Color, PixelFormat, Point};

const BYTES_PER_PIXEL: usize = 4;
/// Bound the search for independent paints before a scroll.
const MAX_SCROLL_PREFIX: usize = 64;

/// Smallest number of pixels to deliver as a picture. Converting fewer costs less than another pass of a GPU.
const MIN_PICTURE_PIXELS: usize = 128 * 1024;

/// Most pictures to keep for a surface. Each holds memory of the decoder.
const MAX_SURFACE_PICTURES: usize = 4;

/// Upper bound on the memory of the pictures that surfaces, updates and the client hold together.
const MAX_PICTURE_BYTES: usize = 256 * 1024 * 1024;

/// Most rectangles that the pictures of a surface can still cover, which bounds the work for each paint over them.
const MAX_PICTURE_RECTANGLES: usize = 128;

/// Upper bound on a surface edge, in pixels.
///
/// Larger than any real display dimension (8K is 7680x4320); its purpose is to
/// bound the per-surface allocation so a malformed or hostile `CreateSurface`
/// cannot request an unbounded buffer.
const MAX_SURFACE_DIM: u16 = 16384;
const MAX_OUTPUT_DIM: u16 = 32766;

/// Upper bound on the pixel bytes the compositor will hold at once for surfaces and what is drawn
/// from them. The bitmap cache has [`CACHE_BYTES`] of its own.
///
/// [`MAX_SURFACE_DIM`] bounds one allocation, which is not the property that
/// matters: surfaces are keyed by `u16`, so a peer that stays under the per-edge
/// limit can still ask for tens of thousands of them.
/// This bounds the total instead.
///
/// 512 MiB is chosen against what a real session needs rather than as a round
/// number. A RemoteApp session has a surface for the desktop and one for each window. For a tablet
/// with 2832 x 1993 pixels and room for two apps side by side, that is 64 MiB for the desktop and
/// up to 38 MiB for each app that is open, with the picture its video codec refers to. After a
/// change of the desktop's size, Windows creates the new surfaces before it deletes the old ones.
/// The 1 GiB single-surface case (16384*16384*4) stays impossible to reach.
#[cfg_attr(feature = "__test", visibility::make(pub))]
const MAX_COMPOSITOR_BYTES: usize = 512 * 1024 * 1024;

/// A rectangular region of the graphics output whose pixels changed within a frame.
///
/// `region` is in output space (after a surface-to-output mapping), using the
/// egfx exclusive-rectangle convention (`right`/`bottom` are one past the edge).
/// `data` is tightly-packed RGBA8888, row-major, exactly
/// `region.width() * region.height() * 4` bytes.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct OutputUpdate {
    /// Changed region, in output-buffer coordinates.
    pub region: ExclusiveRectangle,
    /// RGBA8888 pixels for `region`, row-major.
    pub data: Vec<u8>,
}

/// A completed RGBA8888 output region, borrowing an unscaled surface when possible.
///
/// Rows are top-down.
/// The first pixel is at offset zero and the last row ends after its last pixel.
/// Rows can have padding.
/// Copy `(region.right - region.left) * 4` bytes at each multiple of `stride`.
#[derive(Debug)]
#[non_exhaustive]
pub struct OutputView<'a> {
    /// Changed output region, with exclusive right and bottom edges.
    pub region: ExclusiveRectangle,
    /// Byte distance between adjacent row starts.
    pub stride: usize,
    /// RGBA8888 pixels, borrowed from a surface or owned by a snapshot.
    pub data: Cow<'a, [u8]>,
}

/// How [`WindowUpdate::data`] stores each pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum WindowPixelFormat {
    /// Red, green, blue and straight alpha bytes.
    #[default]
    Rgba,
    /// Blue, green, red and alpha bytes, with the colors multiplied by alpha, as window systems compose them.
    PremultipliedBgra,
}

/// A decoded picture to paint in place of [`WindowUpdate::data`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct WindowPicture {
    /// The picture, whose color transform is the one of [`Yuv420Frame::to_rgba`].
    ///
    /// [`Yuv420Frame::to_rgba`]: crate::decode::Yuv420Frame::to_rgba
    pub picture: Arc<dyn SharedPicture>,
    /// The parts of the window to paint, in window coordinates. They do not overlap.
    pub regions: Vec<ExclusiveRectangle>,
    /// The width and height of the picture's top-left part that fills the window, sampled at the nearest neighbor:
    /// column `x` of the window shows column `x * mapped.0 / width` of the picture, rounded down, and rows alike.
    pub mapped: (u16, u16),
    /// Whether the painted pixels are opaque. Otherwise they keep the alpha that the window has there,
    /// which a client with premultiplied pixels ([`WindowUpdate::format`]) multiplies the new colors by.
    pub opaque: bool,
}

/// A rectangular region of a RemoteApp window whose pixels changed within a frame.
///
/// Produced for surfaces the server mapped to a RAIL window with
/// [2.2.2.20] RDPGFX_MAP_SURFACE_TO_WINDOW_PDU or
/// [2.2.2.23] RDPGFX_MAP_SURFACE_TO_SCALED_WINDOW_PDU instead of to the graphics
/// output. `region` is in window coordinates, relative to the window's top-left
/// corner.
///
/// An update has one of three forms:
/// - pixels, with `data` tightly packed for `region` in [`format`](Self::format);
/// - a row copy, with `scroll_rows`, for a consumer that opted into [them](Self::track_scrolls);
/// - a [picture](Self::picture), for a client that asked for those.
///
/// Apply the updates of a window in order. Row copies and pictures use what earlier ones left there.
///
/// The alpha channel is opaque
/// unless the server set the surface's alpha with the Alpha codec, because [3.3.5.1]
/// ignores the alpha of every other codec for window-mapped surfaces.
///
/// [2.2.2.20]: https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rdpegfx/2ec1357c-ee65-4d9b-89f3-8fc49348c92a
/// [2.2.2.23]: https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rdpegfx/22fc0ec7-38ce-4d9d-ad6d-93a0e9f3c38c
/// [3.3.5.1]: https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rdpegfx/3fdfcd8d-ec4f-4b7a-8e0d-0385a840ec81
#[derive(Debug, Clone)]
#[non_exhaustive]
#[expect(
    clippy::partial_pub_fields,
    reason = "The opt-in handle is private to the compositor and must not be synthesized by clients"
)]
pub struct WindowUpdate {
    /// The RAIL window the surface is mapped to.
    pub window_id: u64,
    /// Width of the window content the surface is presented at.
    pub width: u16,
    /// Height of the window content the surface is presented at.
    pub height: u16,
    /// Changed region, in window coordinates.
    pub region: ExclusiveRectangle,
    /// Pixels for `region`, row-major. Empty for a row copy or a picture.
    pub data: Vec<u8>,
    /// The format of `data`, and of the bitmap that `picture` is painted into.
    pub format: WindowPixelFormat,
    /// What to paint instead of `data`, for a client that asked for pictures. `region` then bounds what changes.
    pub picture: Option<WindowPicture>,
    /// For a vertical scroll, the absolute source row for each destination row,
    /// in order from top to bottom. Read from the previous bitmap at the same X.
    /// Empty for pixels or a picture.
    pub scroll_rows: Vec<u16>,
    offer: Weak<()>,
}

/// Retain this with the window bitmap to accept row copies after a full paint.
/// Dropping it stops future copies. Already queued copies still arrive in order.
#[derive(Debug)]
pub struct WindowScrollSubscription {
    _lifetime: Arc<()>,
}

impl WindowUpdate {
    /// Window content that reaches the client by another path than a graphics pipeline surface,
    /// such as a shared memory buffer, so that it is presented the same way.
    ///
    /// `data` is [`WindowPixelFormat::Rgba`].
    pub fn new(window_id: u64, width: u16, height: u16, region: ExclusiveRectangle, data: Vec<u8>) -> Self {
        Self {
            window_id,
            width,
            height,
            region,
            data,
            format: WindowPixelFormat::Rgba,
            picture: None,
            scroll_rows: Vec::new(),
            offer: Weak::new(),
        }
    }

    /// Opt into compact vertical scrolls after retaining this complete paint.
    /// The consumer must apply all subsequent updates for this window in order.
    /// Other consumers continue receiving ordinary pixel data.
    pub fn track_scrolls(&self) -> Option<WindowScrollSubscription> {
        Some(WindowScrollSubscription {
            _lifetime: self.offer.upgrade()?,
        })
    }

    // Charge row copies and pictures as the equivalent paint to keep queued work bounded.
    fn charge(&self) -> usize {
        if let Some(picture) = &self.picture {
            // A large picture can shrink to a few pixels, but the update stays.
            let paint = picture.regions.iter().map(area).sum::<usize>() * BYTES_PER_PIXEL;
            paint.max(size_of::<Self>() + picture.regions.len() * size_of::<ExclusiveRectangle>())
        } else if self.scroll_rows.is_empty() {
            self.data.len()
        } else {
            usize::from(self.region.right - self.region.left) * self.scroll_rows.len() * BYTES_PER_PIXEL
        }
    }
}

/// A surface-space rectangle that changed within the frame being built.
///
/// One PDU can carry 65,535 rectangles or destination points.
/// Copying at every command could turn that PDU into thousands of full-surface buffers.
/// Commit the final surface pixels at `EndFrame` so the consumer paints each change once.
#[derive(Debug, Clone)]
struct DirtyRegion {
    surface_id: u16,
    /// Already clipped to the surface, so materialization can trust it.
    rect: ExclusiveRectangle,
}

/// A persistent client surface: a pixel canvas and its optional output mapping.
#[derive(Debug)]
struct Surface {
    /// First pending descriptor for this canvas.
    /// Earlier ones under the same ID refer to a deleted canvas.
    /// None until the first successful append, then zero after its first frame.
    /// This keeps deletion independent of the number of pending regions and the descriptors compact.
    first_dirty: Option<usize>,
    width: u16,
    height: u16,
    /// RGBA8888, `width * height * 4` bytes.
    data: Vec<u8>,
    /// Output mapping if this surface is visible on the graphics output, else `None`.
    mapping: Option<OutputMapping>,
    /// RAIL window mapping if this surface is presented in a RemoteApp window, else `None`.
    window: Option<WindowMapping>,
    /// Where a surface that had the window before drew over this one, in window coordinates.
    ///
    /// The window has the alpha of that surface there until this one paints over it.
    foreign: Vec<ExclusiveRectangle>,
    /// What the budget refused to paint of that window, from completed frames. The server does
    /// not send it again.
    missed: Option<ExclusiveRectangle>,
    /// What it refused to note while the server draws a frame, which `EndFrame` adds to `missed`.
    unrecorded: Option<ExclusiveRectangle>,
    /// SolidFill uses the original pixel format even after a separate alpha update.
    pixel_format: PixelFormat,
    /// Whether the end of the frame paints all of it on the output, for what [`Compositor::output_window`] showed.
    owes_output: bool,
    /// Whether this surface's alpha channel is its own: an ARGB surface's from its creation,
    /// starting transparent, and an XRGB surface's once an Alpha codec command, or a copy of
    /// pixels that had alpha, set it, starting from opaque.
    ///
    /// INVARIANT: until it is set, window updates are opaque; once set, every pixel's
    /// alpha byte holds the surface's alpha.
    has_alpha: bool,
    /// Pictures that `data` lacks, from the oldest to the newest.
    ///
    /// INVARIANT: `data` is outdated exactly within their rectangles, which do not overlap.
    /// Whoever reads or keeps old pixels there calls [`Self::settle`] first, and whoever replaces them [`Self::discard`].
    pictures: Vec<DeferredPicture>,
}

/// A picture whose pixels are not in its surface yet.
#[derive(Debug)]
struct DeferredPicture {
    picture: Arc<dyn SharedPicture>,
    /// What it still shows of the surface.
    rects: Vec<ExclusiveRectangle>,
    /// Whether the client has it, or gets it with the end of this frame.
    delivered: bool,
}

/// A surface-to-window mapping: the surface's top-left `mapped_width` by
/// `mapped_height` pixels presented at `target_width` by `target_height`.
#[derive(Debug, Clone, Copy)]
struct WindowMapping {
    window_id: u64,
    mapped_width: u16,
    mapped_height: u16,
    target_width: u16,
    target_height: u16,
    /// Whether this stands for the output ([`Compositor::output_window`]), which has no alpha.
    is_output: bool,
}

impl WindowMapping {
    /// Clip source edges before scaling so adjacent tiles share their target edge.
    fn target_rect(self, source: &ExclusiveRectangle) -> ExclusiveRectangle {
        let edge = |value: u16, mapped, target: u16| {
            u16::try_from(scaled_edge(value.min(mapped), mapped, u32::from(target))).unwrap_or(target)
        };
        ExclusiveRectangle {
            left: edge(source.left, self.mapped_width, self.target_width),
            top: edge(source.top, self.mapped_height, self.target_height),
            right: edge(source.right, self.mapped_width, self.target_width),
            bottom: edge(source.bottom, self.mapped_height, self.target_height),
        }
    }

    /// Validates a mapping against its surface size.
    ///
    /// INVARIANT: every dimension of a returned mapping is nonzero, the mapped area
    /// lies within the surface, the target is at most `MAX_OUTPUT_DIM` on each edge, and a
    /// full-target window update fits the compositor's memory budget.
    fn new(
        window_id: u64,
        (surface_width, surface_height): (u16, u16),
        (mapped_width, mapped_height): (u32, u32),
        (target_width, target_height): (u32, u32),
    ) -> Option<Self> {
        let mapped_width = u16::try_from(mapped_width).ok()?;
        let mapped_height = u16::try_from(mapped_height).ok()?;
        let target_width = u16::try_from(target_width).ok()?;
        let target_height = u16::try_from(target_height).ok()?;
        let within_limits = (1..=surface_width).contains(&mapped_width)
            && (1..=surface_height).contains(&mapped_height)
            && Compositor::materializable_output_size(u32::from(target_width), u32::from(target_height)).is_some();

        within_limits.then_some(Self {
            window_id,
            mapped_width,
            mapped_height,
            target_width,
            target_height,
            is_output: false,
        })
    }
}

/// A surface-to-output mapping, including the scaled output dimensions.
#[derive(Debug, Clone, Copy)]
struct OutputMapping {
    origin: (u32, u32),
    target_width: u32,
    target_height: u32,
    /// When the surface was mapped, and when it was drawn last, by [`Compositor::output_steps`].
    mapped_at: u64,
    drawn_at: u64,
}

/// Why the output takes its surface back from [`Compositor::output_window`].
#[derive(Debug, Clone, Copy)]
enum ReleaseOutput {
    /// The output starts empty.
    Reset,
    /// Another surface comes over it.
    Other,
    /// The surface itself goes away or moves, so this is the last chance to show it.
    Leaves,
}

impl Surface {
    /// Whether the output shows this surface, also through the window that stands for it.
    fn is_on_output(&self) -> bool {
        self.mapping.is_some() || self.window.is_some_and(|window| window.is_output)
    }

    /// Whether the client shows the alpha of this surface. MS-RDPEGFX 3.3.5.1: only the Alpha codec
    /// changes it then.
    fn shows_alpha(&self) -> bool {
        self.has_alpha && self.window.is_some_and(|window| !window.is_output)
    }

    /// Read a target-space window region from the final surface.
    fn window_pixels(&self, window: WindowMapping, region: &ExclusiveRectangle, format: WindowPixelFormat) -> Vec<u8> {
        // MS-RDPEGFX 3.3.5.1: only the Alpha codec gives a window-mapped surface its alpha.
        let finish_row = match (format, self.shows_alpha()) {
            (WindowPixelFormat::Rgba, true) => |_: &mut [u8]| {},
            (WindowPixelFormat::Rgba, false) => make_opaque,
            (WindowPixelFormat::PremultipliedBgra, true) => premultiply_bgra,
            (WindowPixelFormat::PremultipliedBgra, false) => make_opaque_bgra,
        };
        let target_width = u32::from(window.target_width);
        let target_height = u32::from(window.target_height);
        if window.target_width == window.mapped_width && window.target_height == window.mapped_height {
            copy_region_rows(
                &self.data,
                self.width,
                region.left,
                region.top,
                region.right - region.left,
                region.bottom - region.top,
                finish_row,
            )
        } else {
            copy_scaled_region_rows(
                &self.data,
                self.width,
                (window.mapped_width, window.mapped_height),
                OutputMapping {
                    origin: (0, 0),
                    target_width,
                    target_height,
                    mapped_at: 0,
                    drawn_at: 0,
                },
                region,
                finish_row,
            )
        }
    }

    /// Forgets what the pictures show within `rect`, before other pixels replace it.
    fn discard(&mut self, rect: &ExclusiveRectangle) {
        for picture in &mut self.pictures {
            subtract(&mut picture.rects, rect);
        }
        self.pictures.retain(|picture| !picture.rects.is_empty());
    }

    /// Converts what the pictures show within `rect` into `data`. Leaves pictures of the open frame with `delivered`.
    fn settle(&mut self, rect: &ExclusiveRectangle, delivered: bool) {
        let stride = usize::from(self.width) * BYTES_PER_PIXEL;
        // MS-RDPEGFX 3.3.5.1: see `Compositor::apply_bitmap`.
        let keep_alpha = self.shows_alpha();
        for picture in self
            .pictures
            .iter_mut()
            .filter(|picture| picture.delivered || !delivered)
        {
            let parts: Vec<_> = picture
                .rects
                .iter()
                .filter_map(|part| intersection(part, rect))
                .collect();
            if parts.is_empty() {
                continue;
            }
            picture.picture.read(&mut |view| {
                for part in &parts {
                    let start = usize::from(part.top) * stride + usize::from(part.left) * BYTES_PER_PIXEL;
                    if let Some(out) = self.data.get_mut(start..) {
                        view.region_to_rgba_rows(part, out, stride, keep_alpha);
                    }
                }
            });
            subtract(&mut picture.rects, rect);
        }
        self.pictures.retain(|picture| !picture.rects.is_empty());
    }

    /// Keeps the work for each paint bounded.
    fn bound_foreign(&mut self) {
        if MAX_PICTURE_RECTANGLES < self.foreign.len() {
            let mut bounds = None;
            self.foreign.drain(..).for_each(|rect| extend(&mut bounds, &rect));
            self.foreign.extend(bounds);
        }
    }

    /// Whether paints cut the pictures into more parts than are worth keeping.
    fn is_fragmented(&self) -> bool {
        MAX_PICTURE_RECTANGLES < self.pictures.iter().map(|picture| picture.rects.len()).sum::<usize>()
    }

    fn settle_all(&mut self) {
        self.settle(&whole(self.width, self.height), false);
    }

    /// Project one clipped surface rectangle into the output.
    /// Both drains and the reservation at EndFrame must agree on the exact pixel count.
    fn project(
        &self,
        rect: &ExclusiveRectangle,
        width: u16,
        height: u16,
    ) -> Option<(OutputMapping, ExclusiveRectangle, usize)> {
        let mapping = self.mapping?;
        let edge = |at, source, target, origin: u32, limit: u16| {
            let mapped = if u32::from(source) == target {
                u32::from(at)
            } else {
                scaled_edge(at, source, target)
            };
            u16::try_from(origin.saturating_add(mapped))
                .unwrap_or(u16::MAX)
                .min(limit)
        };
        let x = |v| edge(v, self.width, mapping.target_width, mapping.origin.0, width);
        let y = |v| edge(v, self.height, mapping.target_height, mapping.origin.1, height);
        let region = ExclusiveRectangle {
            left: x(rect.left),
            top: y(rect.top),
            right: x(rect.right),
            bottom: y(rect.bottom),
        };
        if !(region.left < region.right && region.top < region.bottom) {
            return None;
        }
        let len = pixel_data_len(region.right - region.left, region.bottom - region.top)?;
        Some((mapping, region, len))
    }

    fn unscaled(&self, mapping: OutputMapping) -> bool {
        mapping.target_width == u32::from(self.width) && mapping.target_height == u32::from(self.height)
    }

    /// Sets [`Self::has_alpha`], keeping its invariant.
    fn admit_alpha(&mut self) {
        if !self.has_alpha {
            make_opaque(&mut self.data);
            self.has_alpha = true;
        }
    }

    /// A mutable view of this surface's pixel buffer, for the blit/fill helpers.
    fn canvas_mut(&mut self) -> CanvasMut<'_> {
        CanvasMut {
            data: &mut self.data,
            width: self.width,
            height: self.height,
        }
    }
}

/// A mutable view of an RGBA8888 canvas: its pixel buffer and dimensions.
struct CanvasMut<'a> {
    data: &'a mut [u8],
    width: u16,
    height: u16,
}

/// A cached bitmap tile (MS-RDPEGFX 3.3.1.4 bitmap cache, filled by `SurfaceToCache`, 2.2.2.6).
#[derive(Debug)]
struct CachedTile {
    /// Server-assigned key, kept so the tile can be saved to the persistent cache (3.3.1.5).
    cache_key: u64,
    width: u16,
    height: u16,
    /// RGBA8888, `width * height * 4` bytes.
    data: Vec<u8>,
    /// Whether the tile's alpha bytes hold alpha: it came from a surface whose alpha was set, or
    /// from the persistent cache with a pixel that is not opaque. A tile from a surface without
    /// alpha is stored opaque, so neither a paste nor a saved copy of it carries alpha its source
    /// did not have. Windows refills a window's surface after a graphics reset largely from cached
    /// tiles, whose alpha (its frame's edges) the Alpha codec does not send again.
    has_alpha: bool,
    /// Value of [`Compositor::use_clock`] when the tile was last stored or pasted, so the
    /// persistent cache can keep the most recently used tiles first.
    last_used: u64,
}

/// A snapshot copied from a completed frame, in paint order.
#[derive(Debug)]
struct Snapshot {
    update: OutputUpdate,
    /// The copy used space freed after EndFrame and must yield to later commands.
    optional: bool,
}

/// Client-side EGFX surface compositor.
///
/// Applies surface commands into persistent RGBA8888 buffers and accumulates the
/// output regions that change. The
/// [`GraphicsPipelineClient`](crate::client::GraphicsPipelineClient) feeds it each
/// command and drains completed frames via [`drain_output`](Self::drain_output).
#[derive(Debug, Default)]
#[cfg_attr(feature = "__test", doc(hidden), visibility::make(pub))]
pub(crate) struct Compositor {
    surfaces: BTreeMap<u16, Surface>,
    cache: BTreeMap<u16, CachedTile>,
    /// Advances on every cache store or paste; orders cache tiles by recency.
    use_clock: u64,
    /// Pixel bytes in `cache`, at most [`CACHE_BYTES`]. Apart from `allocated_bytes`: the server
    /// stores a tile once and pastes it from then on, so one that is refused because of what
    /// surfaces take at the moment would leave every later paste of it undrawn.
    cached_bytes: usize,
    /// Pixel bytes and dirty descriptors charged against [`MAX_COMPOSITOR_BYTES`].
    /// The running total keeps the check before each allocation O(1).
    allocated_bytes: usize,
    /// The part of `allocated_bytes` reserved beside surfaces ([`Self::reserve_for_surface`]).
    reserved_bytes: usize,
    output_width: u16,
    output_height: u16,
    /// Whether the server drew something since the last `EndFrame`, even if that was not recorded.
    drawing: bool,
    /// Regions dirtied since the last `EndFrame`, invisible until commit.
    frame: Vec<DirtyRegion>,
    /// At most one paint can copy previous window rows. Keep its index and source row
    /// here so desktop and window descriptors still fit the same reservation.
    pending_scroll: Option<(usize, u16)>,
    /// Deltas from completed frames, awaiting drain.
    ready: Vec<Snapshot>,
    /// Bytes that can be reclaimed from optional snapshots in `ready`.
    optional_bytes: usize,
    /// Bound reclamation to one pass over the queue between drains.
    reclaimed: bool,
    /// Desktop regions in paint order, valid until the next write.
    committed: Vec<DirtyRegion>,
    /// Bytes admitted for an owned desktop snapshot at EndFrame.
    /// The charge covers the larger of this sum and the live descriptors.
    snapshot_bytes: usize,
    /// Window deltas from completed frames, awaiting drain.
    ready_windows: Vec<WindowUpdate>,
    /// The surface that each window was mapped to last. Only this one may paint it late.
    owners: BTreeMap<u64, u16>,
    /// The mapping holds one strong reference. Only a consumer retaining a
    /// full paint holds another. Undelivered updates have weak references.
    scrolls: BTreeMap<u64, (u16, Arc<()>)>,
    window_format: WindowPixelFormat,
    /// The window that stands for the output while one surface covers all of it.
    output_window: Option<u64>,
    /// Counts how often a surface was mapped to the output or drawn there.
    output_steps: u64,
    /// When a surface that left the output was drawn there last. The output can still show that.
    leftover_at: u64,
    /// Whether the client paints pictures itself.
    window_pictures: bool,
    /// Pictures that a surface, an update or the client may still hold, with their size in bytes.
    live_pictures: Vec<(Weak<dyn SharedPicture>, usize)>,
}

impl Compositor {
    #[cfg_attr(feature = "__test", visibility::make(pub))]
    pub(crate) fn set_window_pixel_format(&mut self, format: WindowPixelFormat) {
        self.window_format = format;
    }

    pub(crate) fn set_output_window(&mut self, window_id: Option<u64>) {
        self.output_window = window_id;
    }

    #[cfg_attr(feature = "__test", visibility::make(pub))]
    pub(crate) fn set_window_pictures(&mut self, enabled: bool) {
        self.window_pictures = enabled;
    }

    /// Whether [`Self::defer_picture`] can take a picture for these regions of a surface.
    pub(crate) fn takes_pictures(&self, surface_id: u16, regions: &[ExclusiveRectangle]) -> bool {
        if !self.window_pictures
            || MAX_PICTURE_RECTANGLES < regions.len()
            || regions.iter().map(area).fold(0, usize::saturating_add) < MIN_PICTURE_PIXELS
        {
            return false;
        }
        let Some(surface) = self.surfaces.get(&surface_id) else {
            return false;
        };
        let Some(window) = surface.window else {
            return false;
        };
        // A picture keeps the alpha of the window, so that has to be the one of the surface. An opaque
        // surface can still get an alpha before the picture is delivered.
        let has_other_alpha = regions.iter().any(|region| {
            let painted = window.target_rect(region);
            surface
                .foreign
                .iter()
                .any(|foreign| intersection(&painted, foreign).is_some())
        });
        self.owners.get(&window.window_id) == Some(&surface_id)
            && !has_other_alpha
            && surface.missed.is_none()
            && surface.unrecorded.is_none()
    }

    /// Keep `regions` of a picture for the client to paint, in place of converting them.
    ///
    /// Returns `false` for a picture that is not worth it, without a change.
    pub(crate) fn defer_picture(
        &mut self,
        surface_id: u16,
        regions: &[ExclusiveRectangle],
        picture: &Arc<dyn SharedPicture>,
    ) -> bool {
        if !self.takes_pictures(surface_id, regions) {
            return false;
        }
        let Some(surface) = self.surfaces.get(&surface_id) else {
            return false;
        };
        let bounds = whole(surface.width.min(picture.width()), surface.height.min(picture.height()));
        let mut rects = Vec::with_capacity(regions.len());
        for region in regions.iter().filter_map(|region| intersection(region, &bounds)) {
            // The server can name a pixel twice.
            subtract(&mut rects, &region);
            rects.push(region);
            if MAX_PICTURE_RECTANGLES < rects.len() {
                return false;
            }
        }
        if rects.iter().map(area).sum::<usize>() < MIN_PICTURE_PIXELS {
            return false;
        }
        self.live_pictures.retain(|(picture, _)| 0 < picture.strong_count());
        let shared = Arc::downgrade(picture);
        // A decoder can return the same picture again.
        if !self.live_pictures.iter().any(|(live, _)| live.ptr_eq(&shared)) {
            let size = picture.allocated_bytes();
            let live = self.live_pictures.iter().map(|(_, size)| size).sum::<usize>();
            if MAX_PICTURE_BYTES.saturating_sub(live) < size {
                return false;
            }
            self.live_pictures.push((shared, size));
        }
        for rect in &rects {
            self.discard(
                surface_id,
                rect.left,
                rect.top,
                rect.right - rect.left,
                rect.bottom - rect.top,
            );
        }
        let Some(surface) = self.surfaces.get_mut(&surface_id) else {
            return false;
        };
        surface.pictures.push(DeferredPicture {
            picture: Arc::clone(picture),
            rects,
            delivered: false,
        });
        if surface.is_fragmented() {
            self.settle_undelivered(surface_id);
        } else if MAX_SURFACE_PICTURES < surface.pictures.len() {
            // A client already has the oldest, unless this frame has them all.
            if surface.pictures[0].delivered {
                let oldest = surface.pictures.remove(0);
                let newer = core::mem::replace(&mut surface.pictures, vec![oldest]);
                surface.settle_all();
                surface.pictures = newer;
            } else {
                self.settle_undelivered(surface_id);
            }
        }
        self.drawing = true;
        true
    }

    /// Converts all pictures of a surface, and paints those that the client does not have yet.
    fn settle_undelivered(&mut self, surface_id: u16) {
        let Some(surface) = self.surfaces.get_mut(&surface_id) else {
            return;
        };
        let missing: Vec<_> = surface
            .pictures
            .iter()
            .filter(|picture| !picture.delivered)
            .flat_map(|picture| picture.rects.iter().cloned())
            .collect();
        surface.settle_all();
        for rect in missing {
            self.record_dirty(
                surface_id,
                rect.left,
                rect.top,
                rect.right - rect.left,
                rect.bottom - rect.top,
            );
        }
    }

    /// Converts what pictures show within `rect` of a surface, before something reads it.
    ///
    /// The client gets what it still lacks of them as pixels.
    fn settle(&mut self, surface_id: u16, rect: &ExclusiveRectangle) {
        let Some(surface) = self.surfaces.get_mut(&surface_id) else {
            return;
        };
        if surface.pictures.is_empty() {
            return;
        }
        let missing: Vec<_> = surface
            .pictures
            .iter()
            .filter(|picture| !picture.delivered)
            .flat_map(|picture| picture.rects.iter().filter_map(|part| intersection(part, rect)))
            .collect();
        surface.settle(rect, false);
        let is_fragmented = surface.is_fragmented();
        for rect in missing {
            self.record_dirty(
                surface_id,
                rect.left,
                rect.top,
                rect.right - rect.left,
                rect.bottom - rect.top,
            );
        }
        if is_fragmented {
            self.settle_undelivered(surface_id);
        }
    }

    /// Forgets what pictures show in an area of a surface, before other pixels replace it.
    fn discard(&mut self, surface_id: u16, x: u16, y: u16, w: u16, h: u16) {
        let Some(surface) = self.surfaces.get_mut(&surface_id) else {
            return;
        };
        if surface.pictures.is_empty() {
            return;
        }
        surface.discard(&ExclusiveRectangle {
            left: x,
            top: y,
            right: x.saturating_add(w),
            bottom: y.saturating_add(h),
        });
        if surface.is_fragmented() {
            self.settle_undelivered(surface_id);
        }
    }

    /// Queue the pictures of the frame that ends, over its paints.
    fn deliver_pictures(&mut self) {
        let waiting: Vec<_> = self
            .surfaces
            .iter()
            .filter(|(_, surface)| surface.pictures.iter().any(|picture| !picture.delivered))
            .map(|(id, _)| *id)
            .collect();
        for id in waiting {
            self.deliver_surface_pictures(id);
        }
    }

    fn deliver_surface_pictures(&mut self, id: u16) {
        let Some(surface) = self.surfaces.get_mut(&id) else {
            return;
        };
        let Some(window) = surface.window else {
            return;
        };
        let opaque = !surface.shows_alpha();
        // The budget refused a paint of this frame, which can have the alpha that a picture is to keep.
        let mut is_refused = surface.missed.is_some();
        let mut updates = Vec::new();
        for deferred in surface.pictures.iter_mut().filter(|picture| !picture.delivered) {
            deferred.delivered = true;
            let mut source = None;
            let mut bounds = None;
            let mut regions = Vec::with_capacity(deferred.rects.len());
            for rect in &deferred.rects {
                let target = window.target_rect(rect);
                if target.left < target.right && target.top < target.bottom {
                    extend(&mut source, rect);
                    extend(&mut bounds, &target);
                    regions.push(target);
                }
            }
            let (Some(source), Some(region)) = (source, bounds) else {
                continue;
            };
            let mut update = WindowUpdate::new(
                window.window_id,
                window.target_width,
                window.target_height,
                region,
                Vec::new(),
            );
            update.format = self.window_format;
            update.picture = Some(WindowPicture {
                picture: Arc::clone(&deferred.picture),
                regions,
                mapped: (window.mapped_width, window.mapped_height),
                opaque,
            });
            updates.push((source, update));
        }
        let mapped = whole(window.mapped_width, window.mapped_height);
        for (source, update) in updates {
            // Painting a picture is work for the client like any other paint of its size.
            if !is_refused && self.charge(update.charge()) {
                self.ready_windows.push(update);
                continue;
            }
            is_refused = true;
            self.scrolls.remove(&window.window_id);
            if let Some(surface) = self.surfaces.get_mut(&id) {
                surface.settle_all();
                if let Some(rect) = intersection(&source, &mapped) {
                    extend(&mut surface.missed, &rect);
                }
            }
        }
    }

    /// Discard channel pixels while retaining the last announced output extent.
    pub(crate) fn reset_protocol(&mut self) {
        *self = Self {
            output_width: self.output_width,
            output_height: self.output_height,
            window_format: self.window_format,
            output_window: self.output_window,
            window_pictures: self.window_pictures,
            // The client can still hold these.
            live_pictures: core::mem::take(&mut self.live_pictures),
            ..Self::default()
        };
    }

    pub(crate) fn materializable_output_size(width: u32, height: u32) -> Option<(u16, u16)> {
        let width = u16::try_from(width).ok()?;
        let height = u16::try_from(height).ok()?;
        let byte_len = usize::from(width)
            .checked_mul(usize::from(height))?
            .checked_mul(BYTES_PER_PIXEL)?;

        (width != 0
            && height != 0
            && width <= MAX_OUTPUT_DIM
            && height <= MAX_OUTPUT_DIM
            && byte_len <= MAX_COMPOSITOR_BYTES)
            .then_some((width, height))
    }

    /// Handle `ResetGraphics`: set the output size and drop the output deltas not yet
    /// drained. Surfaces, window deltas and the bitmap cache are kept.
    ///
    /// [3.3.5.14] Processing an RDPGFX_RESET_GRAPHICS_PDU message has the client resize the
    /// Graphics Output Buffer and nothing more, so surfaces outlive it, with the codec buffers
    /// reserved beside them. Windows deletes the surfaces it replaces with `DeleteSurface` after
    /// the reset and keeps drawing into the others, such as a RemoteApp window's, so a surface
    /// dropped here makes its next command fail as one for an unknown surface. A window delta is
    /// drawn into its window rather than the output, so the new output does not change it either.
    ///
    /// What a reset keeps stays charged against [`MAX_COMPOSITOR_BYTES`] until the server deletes
    /// it, so a server that creates a surface's replacement before deleting the surface needs room
    /// for both. A creation past the budget is refused like any other, and the surface's commands
    /// draw nothing.
    ///
    /// Output deltas produced before the reset are discarded, including committed ones
    /// the consumer has not drained yet: a payload may carry `EndFrame` and
    /// `ResetGraphics` together, and those deltas were clipped against the previous
    /// output, so painting them into the new one repaints stale pixels and, after a
    /// shrink, addresses a region the new output no longer contains.
    ///
    /// The bitmap cache ([3.3.1.4] Bitmap Cache) is not part of the graphics output and survives a
    /// reset: [3.3.5.14] only resizes the Graphics Output Buffer, and cache
    /// slots are released by `EvictCacheEntry`, a cache import or the end of the
    /// channel. Windows sends a `ResetGraphics` for every desktop resize and
    /// then keeps pasting toolbars, icons and text from slots it filled before the
    /// reset, so dropping them here leaves those regions black until something
    /// forces a fresh upload.
    ///
    /// [3.3.1.4]: https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rdpegfx/d1c1540f-9bc7-4344-81e0-3cce6b845f86
    /// [3.3.5.14]: https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rdpegfx/f39e0c2d-004e-400e-8ef2-7f52d1f62d49
    #[cfg_attr(feature = "__test", visibility::make(pub))]
    pub(crate) fn reset(&mut self, width: u32, height: u32) {
        let previous = (self.output_width, self.output_height);
        self.output_width = u16::try_from(width).unwrap_or(u16::MAX);
        self.output_height = u16::try_from(height).unwrap_or(u16::MAX);
        if previous != (self.output_width, self.output_height) {
            // Its surface does not cover the new output, and its updates have the previous size.
            self.release_output_window(ReleaseOutput::Reset);
        } else if let Some(window_id) = self.output_window {
            // A client paints all of its output again after a reset, and this is where it gets the desktop from.
            self.repaint_window(window_id);
        }
        // Retire only committed desktop deltas clipped to the previous output.
        // Pending draws belong to their surfaces and window updates have independent bounds.
        self.ready = Vec::new();
        self.optional_bytes = 0;
        self.reclaimed = false;
        self.committed = Vec::new();
        self.snapshot_bytes = 0;
        // The charge is counted again from what the reset keeps.
        let kept_bytes = self.surfaces.values().map(|surface| surface.data.len()).sum::<usize>()
            + self.reserved_bytes
            + self.ready_windows.iter().map(WindowUpdate::charge).sum::<usize>()
            + self.frame.len() * size_of::<DirtyRegion>();
        self.allocated_bytes = kept_bytes;
    }

    /// Reserve only free space, without displacing any queued output.
    fn charge_free(allocated: &mut usize, len: usize) -> bool {
        if let Some(total) = allocated.checked_add(len)
            && total <= MAX_COMPOSITOR_BYTES
        {
            *allocated = total;
            true
        } else {
            false
        }
    }

    /// Allocate without displacing any region admitted for copying at EndFrame.
    /// Retain optional output if relinquishing it would not save the allocation.
    fn try_charge(&mut self, len: usize) -> bool {
        if Self::charge_free(&mut self.allocated_bytes, len) {
            return true;
        }
        let free = MAX_COMPOSITOR_BYTES - self.allocated_bytes;
        let descriptors = self.committed.len() * size_of::<DirtyRegion>();
        let reclaimable = descriptors.saturating_sub(self.snapshot_bytes) + self.optional_bytes;
        if reclaimable < len - free {
            return false;
        }
        if self.optional_bytes != 0 {
            let bytes = core::mem::take(&mut self.optional_bytes);
            self.ready.retain(|snapshot| !snapshot.optional);
            self.release(bytes);
            self.reclaimed = true;
            debug!(bytes, "Released optional output copies for a later graphics command");
            if Self::charge_free(&mut self.allocated_bytes, len) {
                return true;
            }
        }

        // The excess descriptor charge covers the remaining shortfall.
        // Pay for this command before attempting any optional copies.
        let (frame, snapshot) = self.take_committed();
        let charged = Self::charge_free(&mut self.allocated_bytes, len);
        self.materialize_desktop(frame, snapshot);
        charged
    }

    fn charge(&mut self, len: usize) -> bool {
        if self.try_charge(len) {
            return true;
        }
        debug!(
            len,
            allocated = self.allocated_bytes,
            budget = MAX_COMPOSITOR_BYTES,
            "compositor allocation refused: budget exhausted"
        );
        false
    }

    /// Release a charge taken by [`Self::charge`].
    fn release(&mut self, len: usize) {
        // Saturating rather than wrapping: an accounting slip must not underflow
        // into a huge budget that disables the limit entirely.
        self.allocated_bytes = self.allocated_bytes.saturating_sub(len);
    }

    /// Reserve `len` bytes for a buffer kept beside surface `id`, such as a codec's reference picture.
    ///
    /// Refused when the compositor holds no canvas for the surface (it was too large or over budget)
    /// or the reservation would exceed the budget. A `ResetGraphics` keeps the reservation, as it
    /// keeps the surface, and a protocol reset releases every reservation, so the owner drops these
    /// buffers then; otherwise it returns the bytes with [`Self::release_reservation`].
    #[cfg_attr(feature = "__test", visibility::make(pub))]
    pub(crate) fn reserve_for_surface(&mut self, id: u16, len: usize) -> bool {
        let reserved = self.surfaces.contains_key(&id) && self.charge(len);
        if reserved {
            self.reserved_bytes += len;
        }
        reserved
    }

    /// Return bytes reserved with [`Self::reserve_for_surface`].
    #[cfg_attr(feature = "__test", visibility::make(pub))]
    pub(crate) fn release_reservation(&mut self, len: usize) {
        self.reserved_bytes = self.reserved_bytes.saturating_sub(len);
        self.release(len);
    }

    /// Handle `CreateSurface`: allocate a zeroed RGBA8888 canvas.
    ///
    /// Surfaces beyond [`MAX_SURFACE_DIM`] on either edge are skipped rather than
    /// allocated; subsequent commands targeting them become no-ops (the metadata
    /// tracked by the client is unaffected).
    ///
    /// An ARGB surface's pixels have valid alpha ([2.2.1.4] RDPGFX_PIXELFORMAT), which a codec other
    /// than the Alpha codec leaves as it is ([3.3.5.1] Processing an RDPGFX_WIRE_TO_SURFACE_PDU_1
    /// message), so the surface keeps its own alpha from the start, and a window drawn from it shows
    /// nothing where the server has drawn nothing. Windows maps a layered window's surface, such as
    /// the overlay it shows while a window is dragged, and draws only part of it; the rest must not
    /// cover the windows beneath.
    ///
    /// [2.2.1.4]: https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rdpegfx/80afb419-0cd5-49f8-8256-f77cc1787ec9
    /// [3.3.5.1]: https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rdpegfx/3fdfcd8d-ec4f-4b7a-8e0d-0385a840ec81
    #[cfg_attr(feature = "__test", visibility::make(pub))]
    pub(crate) fn create_surface(&mut self, id: u16, width: u16, height: u16, pixel_format: PixelFormat) {
        self.snapshot_committed();
        // Release first: `BTreeMap::insert` drops any surface already under this id,
        // so re-creating one must not charge twice for the same slot.
        // A refused re-creation also drops the previous canvas, so its commands become no-ops.
        self.delete_surface(id);

        if width == 0 || height == 0 || width > MAX_SURFACE_DIM || height > MAX_SURFACE_DIM {
            return;
        }
        let len = usize::from(width) * usize::from(height) * BYTES_PER_PIXEL;

        if !self.charge(len) {
            return;
        }

        self.surfaces.insert(
            id,
            Surface {
                first_dirty: None,
                width,
                height,
                data: vec![0; len],
                mapping: None,
                window: None,
                foreign: Vec::new(),
                missed: None,
                unrecorded: None,
                owes_output: false,
                pixel_format,
                has_alpha: pixel_format == PixelFormat::ARgb,
                pictures: Vec::new(),
            },
        );
    }

    /// Whether surface `id` has pixels: it was created and not refused.
    pub(crate) fn has_surface(&self, id: u16) -> bool {
        self.surfaces.contains_key(&id)
    }

    /// Call this before a surface leaves its window, so there are no more owners than surfaces.
    fn release_window(&mut self, id: u16) {
        if let Some(window) = self.surfaces.get(&id).and_then(|surface| surface.window)
            && self.owners.get(&window.window_id) == Some(&id)
        {
            self.owners.remove(&window.window_id);
        }
    }

    // A remap or a missed update invalidates the consumer's previous bitmap.
    fn forget_scrolls(&mut self, id: u16) {
        if let Some(mapping) = self.surfaces.get(&id).and_then(|s| s.window)
            && self
                .scrolls
                .get(&mapping.window_id)
                .is_some_and(|(owner, _)| *owner == id)
        {
            self.scrolls.remove(&mapping.window_id);
        }
    }

    /// Handle `DeleteSurface`.
    #[cfg_attr(feature = "__test", visibility::make(pub))]
    pub(crate) fn delete_surface(&mut self, id: u16) {
        self.leave_output_window(id);
        self.forget_scrolls(id);
        self.release_window(id);
        self.snapshot_committed();
        if let Some(surface) = self.surfaces.remove(&id) {
            self.release(surface.data.len());
            if let Some(mapping) = surface.mapping {
                self.leftover_at = self.leftover_at.max(mapping.drawn_at);
                self.restore_output_window();
            }
        }
    }

    /// Handle `MapSurfaceToOutput`: record the mapping and make the surface's
    /// current contents visible at `(origin_x, origin_y)`.
    #[cfg_attr(feature = "__test", visibility::make(pub))]
    pub(crate) fn map_surface(&mut self, id: u16, origin_x: u32, origin_y: u32) {
        let Some((width, height)) = self.surfaces.get(&id).map(|surface| (surface.width, surface.height)) else {
            return;
        };

        self.map_surface_scaled(id, origin_x, origin_y, u32::from(width), u32::from(height));
    }

    /// Handle `MapSurfaceToScaledOutput`: record the scaled mapping and make the
    /// surface's current contents visible at `(origin_x, origin_y)`.
    #[cfg_attr(feature = "__test", visibility::make(pub))]
    pub(crate) fn map_surface_scaled(
        &mut self,
        id: u16,
        origin_x: u32,
        origin_y: u32,
        target_width: u32,
        target_height: u32,
    ) {
        if self.map_surface_to_output_window(id, (origin_x, origin_y), (target_width, target_height)) {
            return;
        }
        self.leave_output_window(id);
        self.release_output_window(ReleaseOutput::Other);
        self.output_steps += 1;
        // Only windows have pictures.
        self.settle_undelivered(id);
        self.forget_scrolls(id);
        self.release_window(id);
        self.snapshot_committed();
        let mapping = OutputMapping {
            origin: (origin_x, origin_y),
            target_width,
            target_height,
            mapped_at: self.output_steps,
            drawn_at: self.output_steps,
        };
        let Some(surface) = self.surfaces.get_mut(&id) else {
            return;
        };
        surface.mapping = Some(mapping);
        surface.window = None;
        surface.missed = None;
        let (w, h) = (surface.width, surface.height);
        // The whole surface becomes visible at its new origin.
        self.record_dirty(id, 0, 0, w, h);
    }

    /// Presents a surface as [`Self::output_window`], if it covers the output and is alone there.
    fn map_surface_to_output_window(&mut self, id: u16, origin: (u32, u32), target: (u32, u32)) -> bool {
        let Some(window_id) = self.output_window else {
            return false;
        };
        let covers_output = origin == (0, 0) && target == (self.output_width.into(), self.output_height.into());
        let is_alone = self
            .surfaces
            .iter()
            .all(|(other, surface)| *other == id || !surface.is_on_output());
        let Some(surface) = self.surfaces.get(&id).filter(|_| covers_output && is_alone) else {
            return false;
        };
        let mapped = (surface.width.into(), surface.height.into());
        self.map_surface_to(id, window_id, mapped, target, true)
    }

    /// Returns to the output window once a single surface covers the output, and all others that drew there did so
    /// before it was mapped. Windows can map the new surface of a desktop that changes its size before it deletes
    /// the previous one.
    fn restore_output_window(&mut self) {
        if self.output_window.is_none() {
            return;
        }
        let mut mapped = self
            .surfaces
            .iter()
            .filter_map(|(id, surface)| Some((*id, surface.mapping?)));
        if let (Some((id, last)), None) = (mapped.next(), mapped.next())
            && self.leftover_at < last.mapped_at
        {
            let target = (last.target_width, last.target_height);
            self.map_surface_to_output_window(id, last.origin, target);
        }
    }

    /// Leaves on the output what a surface shows there, before it goes away.
    fn leave_output_window(&mut self, id: u16) {
        let Some(surface) = self.surfaces.get_mut(&id) else {
            return;
        };
        if surface.window.is_some_and(|window| window.is_output) {
            self.release_output_window(ReleaseOutput::Leaves);
        } else if core::mem::take(&mut surface.owes_output) {
            let rect = whole(surface.width, surface.height);
            self.snapshot_committed();
            self.materialize_desktop(vec![DirtyRegion { surface_id: id, rect }], 0);
        }
    }

    /// Returns the surface of the output window to the output, with what the window shows.
    fn release_output_window(&mut self, why: ReleaseOutput) {
        let Some(window_id) = self.output_window else {
            return;
        };
        let Some(id) = self
            .surfaces
            .iter()
            .find(|(_, surface)| surface.window.is_some_and(|window| window.is_output))
            .map(|(id, _)| *id)
        else {
            return;
        };
        self.forget_scrolls(id);
        self.release_window(id);
        self.snapshot_committed();
        let now = self.output_steps;
        let Some(surface) = self.surfaces.get_mut(&id) else {
            return;
        };
        surface.settle_all();
        if let Some(window) = surface.window.take() {
            surface.mapping = Some(OutputMapping {
                origin: (0, 0),
                target_width: window.target_width.into(),
                target_height: window.target_height.into(),
                mapped_at: now,
                drawn_at: now,
            });
        }
        surface.missed = None;
        surface.owes_output = matches!(why, ReleaseOutput::Other);
        let rect = whole(surface.width, surface.height);
        // The client would paint these after the output.
        let mut dropped = 0;
        self.ready_windows.retain(|update| {
            let is_kept = update.window_id != window_id;
            dropped += if is_kept { 0 } else { update.charge() };
            is_kept
        });
        self.release(dropped);
        match why {
            ReleaseOutput::Reset => {}
            // The frame that is open can still draw to it, and must not show before its end.
            ReleaseOutput::Other => self.record_dirty(id, rect.left, rect.top, rect.right, rect.bottom),
            ReleaseOutput::Leaves => self.materialize_desktop(vec![DirtyRegion { surface_id: id, rect }], 0),
        }
    }

    /// Handle `MapSurfaceToWindow` and `MapSurfaceToScaledWindow`: present the surface's
    /// top-left `mapped_width` by `mapped_height` pixels in a RemoteApp window, scaled to
    /// `target_width` by `target_height`, instead of on the graphics output.
    ///
    /// A mapped area that is empty or larger than the surface, or a target that is
    /// empty or beyond the output size limit, cannot be presented, so the mapping is
    /// ignored and the surface keeps its previous output or window mapping.
    /// MS-RDPEGFX 3.3.5.20 and 3.3.5.23 define no rejection for such values; keeping
    /// the earlier association, as FreeRDP's client does when it refuses an oversized
    /// mapping, leaves the surface visible until the server maps it again.
    #[cfg_attr(feature = "__test", visibility::make(pub))]
    pub(crate) fn map_surface_to_window(&mut self, id: u16, window_id: u64, mapped: (u32, u32), target: (u32, u32)) {
        if self.output_window == Some(window_id) {
            debug!(id, window_id, "Ignoring a window with the ID of the output");
            return;
        }
        let is_presentable = self.surfaces.get(&id).is_some_and(|surface| {
            WindowMapping::new(window_id, (surface.width, surface.height), mapped, target).is_some()
        });
        if is_presentable {
            self.leave_output_window(id);
        }
        self.map_surface_to(id, window_id, mapped, target, false);
    }

    /// Returns whether the mapping can be presented.
    fn map_surface_to(
        &mut self,
        id: u16,
        window_id: u64,
        mapped: (u32, u32),
        target: (u32, u32),
        is_output: bool,
    ) -> bool {
        self.snapshot_committed();
        // What the previous surface drew comes before the whole window is painted from this one.
        if let Some(previous) = self.owners.get(&window_id).copied()
            && previous != id
        {
            self.settle_undelivered(previous);
        }
        let Some(surface) = self.surfaces.get_mut(&id) else {
            return false;
        };
        let Some(window) = WindowMapping::new(window_id, (surface.width, surface.height), mapped, target) else {
            debug!(
                id,
                window_id,
                ?mapped,
                ?target,
                "Surface window mapping cannot be presented"
            );
            return false;
        };
        let window = WindowMapping { is_output, ..window };
        if let Some(previous) = surface.window
            && self
                .scrolls
                .get(&previous.window_id)
                .is_some_and(|(owner, _)| *owner == id)
        {
            self.scrolls.remove(&previous.window_id);
        }
        if let Some(previous) = surface.window
            && self.owners.get(&previous.window_id) == Some(&id)
        {
            self.owners.remove(&previous.window_id);
        }
        self.scrolls.remove(&window_id);
        if let Some(mapping) = surface.mapping.take() {
            // The output can still show it.
            self.leftover_at = self.leftover_at.max(mapping.drawn_at);
        }
        surface.window = Some(window);
        surface.foreign.clear();
        // The window is painted as a whole, and never late from the surface that it had before.
        surface.missed = None;
        self.owners.insert(window_id, id);
        // The mapped area becomes visible in its window.
        self.record_dirty(id, 0, 0, window.mapped_width, window.mapped_height);
        true
    }

    /// Write a decoded RGBA8888 bitmap into a surface sub-rectangle (the output of
    /// a `WireToSurface1` or `WireToSurface2` decode) and record the resulting output delta.
    ///
    /// `rgba` is expected to be `dest.width() * dest.height() * 4` bytes; short or
    /// long buffers are handled defensively by the row-wise blit.
    #[cfg_attr(feature = "__test", visibility::make(pub))]
    pub(crate) fn apply_bitmap(&mut self, surface_id: u16, dest: &ExclusiveRectangle, rgba: &[u8]) {
        self.snapshot_committed();
        let x = dest.left;
        let y = dest.top;
        let w = dest.right.saturating_sub(dest.left);
        let h = dest.bottom.saturating_sub(dest.top);
        if pixel_data_len(w, h).is_some_and(|len| len <= rgba.len()) {
            self.discard(surface_id, x, y, w, h);
        } else {
            // The missing rows keep their pixels.
            self.settle(surface_id, dest);
        }
        if let Some(surface) = self.surfaces.get_mut(&surface_id) {
            if surface.shows_alpha() {
                // MS-RDPEGFX 3.3.5.1: a non-Alpha codec copies only the color channels into a
                // window-mapped surface, leaving the alpha the Alpha codec set.
                blit_color_region(surface.canvas_mut(), x, y, w, h, rgba);
            } else {
                blit_region(surface.canvas_mut(), x, y, w, h, rgba);
            }
        }
        self.record_dirty(surface_id, x, y, w, h);
    }

    /// Convert `source` of a decoded picture into a surface at `(x, y)`, like [`Self::apply_bitmap`] with its RGBA pixels.
    pub(crate) fn apply_yuv420(
        &mut self,
        surface_id: u16,
        (x, y): (u16, u16),
        source: &ExclusiveRectangle,
        picture: Yuv420View<'_>,
    ) {
        self.snapshot_committed();
        let w = source.right.min(picture.width()).saturating_sub(source.left);
        let h = source.bottom.min(picture.height()).saturating_sub(source.top);
        self.discard(surface_id, x, y, w, h);
        if let Some(surface) = self.surfaces.get_mut(&surface_id) {
            let visible = ExclusiveRectangle {
                left: source.left,
                top: source.top,
                right: source.left + w.min(surface.width.saturating_sub(x)),
                bottom: source.top + h.min(surface.height.saturating_sub(y)),
            };
            let stride = usize::from(surface.width) * BYTES_PER_PIXEL;
            let start = usize::from(y) * stride + usize::from(x) * BYTES_PER_PIXEL;
            // MS-RDPEGFX 3.3.5.1: see `apply_bitmap`.
            let keep_alpha = surface.shows_alpha();
            if let Some(out) = surface.data.get_mut(start..) {
                picture.region_to_rgba_rows(&visible, out, stride, keep_alpha);
            }
        }
        self.record_dirty(surface_id, x, y, w, h);
    }

    /// Replace the alpha channel of a surface sub-rectangle with an `ALPHACODEC_BITMAP_STREAM`
    /// (an `RDPGFX_CODECID_ALPHA` `WireToSurface1`), leaving its color channels untouched
    /// (MS-RDPEGFX 3.3.5.1).
    ///
    /// Runs are written straight into the surface, clipped to it, so a stream describing far
    /// more pixels than the surface holds costs no allocation.
    ///
    /// Returns the destination clipped to the surface with its RGBA pixels after the update, or
    /// `None` when the surface does not exist or the destination lies outside it.
    #[cfg_attr(feature = "__test", visibility::make(pub))]
    pub(crate) fn apply_alpha(
        &mut self,
        surface_id: u16,
        dest: &ExclusiveRectangle,
        stream: &[u8],
    ) -> Result<Option<(ExclusiveRectangle, Vec<u8>)>, AlphaDecodeError> {
        self.snapshot_committed();
        // The pixels to return need their colors too.
        self.settle(surface_id, dest);
        let x = dest.left;
        let y = dest.top;
        let w = dest.right.saturating_sub(dest.left);
        let h = dest.bottom.saturating_sub(dest.top);

        let Some(surface) = self.surfaces.get_mut(&surface_id) else {
            // Validate anyway, so a malformed command is reported the same either way.
            alpha::decode(stream, w, h, |_, _| {})?;
            return Ok(None);
        };
        surface.admit_alpha();
        let mut canvas = surface.canvas_mut();
        alpha::decode(stream, w, h, |first_pixel, run| {
            write_alpha_run(&mut canvas, (x, y, w), first_pixel, run);
        })?;

        let right = dest.right.min(surface.width);
        let bottom = dest.bottom.min(surface.height);
        let composited = (x < right && y < bottom).then(|| {
            let data = copy_region(&surface.data, surface.width, x, y, right - x, bottom - y);
            (
                ExclusiveRectangle {
                    left: x,
                    top: y,
                    right,
                    bottom,
                },
                data,
            )
        });

        self.record_dirty(surface_id, x, y, w, h);
        Ok(composited)
    }

    /// Fill each rectangle using the target surface's pixel format (MS-RDPEGFX 3.3.5.4).
    #[cfg_attr(feature = "__test", visibility::make(pub))]
    pub(crate) fn solid_fill(&mut self, surface_id: u16, color: &Color, rects: &[ExclusiveRectangle]) {
        self.snapshot_committed();
        let Some(surface) = self.surfaces.get(&surface_id) else {
            return;
        };
        let alpha = match surface.pixel_format {
            PixelFormat::ARgb => color.xa,
            PixelFormat::XRgb => 0xFF,
        };
        let px = [color.r, color.g, color.b, alpha];
        for rect in rects {
            let x = rect.left;
            let y = rect.top;
            let w = rect.right.saturating_sub(rect.left);
            let h = rect.bottom.saturating_sub(rect.top);
            self.discard(surface_id, x, y, w, h);
            if let Some(surface) = self.surfaces.get_mut(&surface_id) {
                fill_region(surface.canvas_mut(), x, y, w, h, px);
            }
            self.record_dirty(surface_id, x, y, w, h);
        }
    }

    /// Copy a rectangle from one surface to points on another (`SurfaceToSurface`;
    /// a copy or an on-screen scroll when source and destination are the same
    /// surface). The source region is read once; each destination point receives a
    /// copy.
    #[cfg_attr(feature = "__test", visibility::make(pub))]
    pub(crate) fn surface_to_surface(
        &mut self,
        src_id: u16,
        dst_id: u16,
        src_rect: &ExclusiveRectangle,
        dst_points: &[Point],
    ) {
        self.snapshot_committed();
        self.settle(src_id, src_rect);
        let Some(src) = self.surfaces.get_mut(&src_id) else {
            return;
        };
        // Clamp the copy to the source surface: the tile is exactly the valid
        // source pixels, so a malformed rectangle can't drive an oversized
        // allocation. It is deliberately not charged against the budget, since it
        // can be no larger than the source surface, which is, bounding the peak at
        // two surfaces rather than leaving it open.
        let w = src_rect
            .right
            .saturating_sub(src_rect.left)
            .min(src.width.saturating_sub(src_rect.left));
        let h = src_rect
            .bottom
            .saturating_sub(src_rect.top)
            .min(src.height.saturating_sub(src_rect.top));
        // A single in-place scroll needs no intermediate tile. Copy rows
        // in overlap-safe order; copy_within handles horizontal overlap.
        if src_id == dst_id
            && let [point] = dst_points
        {
            let w = w.min(src.width.saturating_sub(point.x));
            let h = h.min(src.height.saturating_sub(point.y));
            if w == 0 || h == 0 {
                return;
            }
            self.discard(src_id, point.x, point.y, w, h);
            let Some(src) = self.surfaces.get_mut(&src_id) else {
                return;
            };
            let stride = usize::from(src.width) * BYTES_PER_PIXEL;
            let bytes = usize::from(w) * BYTES_PER_PIXEL;
            for i in 0..h {
                let row = if point.y > src_rect.top { h - 1 - i } else { i };
                let from = usize::from(src_rect.top + row) * stride + usize::from(src_rect.left) * BYTES_PER_PIXEL;
                let to = usize::from(point.y + row) * stride + usize::from(point.x) * BYTES_PER_PIXEL;
                src.data.copy_within(from..from + bytes, to);
            }
            // A toolbar repaint can precede a scroll without changing any of its source rows.
            // Bound the scan and keep at most one row copy at the head of a frame, the largest one:
            // Windows can move a scroll bar before its page.
            let prior = self.frame.len();
            let can_scroll = prior <= MAX_SCROLL_PREFIX
                && point.x == src_rect.left
                && point.y != src_rect.top
                && self.frame.iter().all(|d| {
                    d.surface_id == src_id
                        && (d.rect.bottom <= src_rect.top
                            || src_rect.bottom <= d.rect.top
                            || d.rect.right <= src_rect.left
                            || src_rect.right <= d.rect.left)
                })
                && src.window.is_some_and(|m| {
                    let shown = |rect: &ExclusiveRectangle| {
                        let rect = m.target_rect(rect);
                        u32::from(rect.right - rect.left) * u32::from(rect.bottom - rect.top)
                    };
                    let target = ExclusiveRectangle {
                        left: point.x,
                        top: point.y,
                        right: point.x + w,
                        bottom: point.y + h,
                    };
                    let is_largest = self
                        .pending_scroll
                        .is_none_or(|(index, _)| shown(&self.frame[index].rect) < shown(&target));
                    // Upscaling represents every source row at least once in the target.
                    is_largest
                        && m.mapped_height <= m.target_height
                        && src_rect.top + h <= m.mapped_height
                        && self
                            .scrolls
                            .get(&m.window_id)
                            .is_some_and(|(id, offer)| *id == src_id && Arc::strong_count(offer) > 1)
                });
            self.record_dirty(dst_id, point.x, point.y, w, h);
            if can_scroll && self.frame.len() == prior + 1 {
                self.pending_scroll = Some((prior, src_rect.top));
            }
            return;
        }
        // Multiple destinations must all see the original source.
        let mut tile = copy_region(&src.data, src.width, src_rect.left, src_rect.top, w, h);
        let tile_has_alpha = src.has_alpha;
        for point in dst_points {
            self.discard(dst_id, point.x, point.y, w, h);
        }

        if let Some(dst) = self.surfaces.get_mut(&dst_id) {
            // A pixel without valid alpha (2.2.1.4) lands opaque, whatever its alpha byte holds.
            if tile_has_alpha {
                dst.admit_alpha();
            } else if dst.has_alpha {
                make_opaque(&mut tile);
            }
            for point in dst_points {
                blit_region(dst.canvas_mut(), point.x, point.y, w, h, &tile);
            }
        }
        for point in dst_points {
            self.record_dirty(dst_id, point.x, point.y, w, h);
        }
    }

    /// Copy a surface rectangle into a cache slot (`SurfaceToCache`). The cache is
    /// off-screen, so this produces no output delta.
    #[cfg_attr(feature = "__test", visibility::make(pub))]
    pub(crate) fn surface_to_cache(
        &mut self,
        surface_id: u16,
        cache_slot: u16,
        cache_key: u64,
        src_rect: &ExclusiveRectangle,
    ) {
        // Size the tile in a scope that ends the surface borrow, so the budget calls
        // below can take `&mut self` while the charge still precedes the allocation.
        let (w, h) = {
            let Some(surface) = self.surfaces.get(&surface_id) else {
                return;
            };
            // Clamp to the source surface so a malformed rectangle can't drive an
            // oversized allocation.
            let w = src_rect
                .right
                .saturating_sub(src_rect.left)
                .min(surface.width.saturating_sub(src_rect.left));
            let h = src_rect
                .bottom
                .saturating_sub(src_rect.top)
                .min(surface.height.saturating_sub(src_rect.top));
            (w, h)
        };

        // An empty source holds no bitmap to cache, so the slot keeps what it had.
        if w == 0 || h == 0 {
            return;
        }
        let len = usize::from(w) * usize::from(h) * BYTES_PER_PIXEL;

        // Charged before `copy_region`, not around the insert: the copy is the
        // allocation, so checking afterwards would still let a peer drive the
        // transient the budget exists to prevent.
        if !self.claim_slot(cache_slot, len) {
            return;
        }

        self.settle(
            surface_id,
            &ExclusiveRectangle {
                left: src_rect.left,
                top: src_rect.top,
                right: src_rect.left + w,
                bottom: src_rect.top + h,
            },
        );

        // Nothing above removes a surface, so this lookup cannot fail. Handle it by
        // releasing rather than unwrapping: a charge without a matching insert would
        // leak budget permanently, which is a worse failure than a skipped tile.
        let Some(surface) = self.surfaces.get(&surface_id) else {
            self.cached_bytes -= len;
            return;
        };

        let mut data = copy_region(&surface.data, surface.width, src_rect.left, src_rect.top, w, h);
        let has_alpha = surface.has_alpha;
        if !has_alpha {
            make_opaque(&mut data);
        }
        self.fill_slot(cache_slot, cache_key, w, h, data, has_alpha);
    }

    /// Store a tile read back from the persistent cache into a slot the server assigned it in
    /// `CacheImportReply` (3.3.5.17). Returns whether the tile was stored: a malformed tile, or
    /// one the budget cannot hold, leaves the slot empty.
    pub(crate) fn import_cache_entry(
        &mut self,
        cache_slot: u16,
        cache_key: u64,
        width: u16,
        height: u16,
        data: Vec<u8>,
    ) -> bool {
        if width == 0 || height == 0 || pixel_data_len(width, height) != Some(data.len()) {
            return false;
        }

        if !self.claim_slot(cache_slot, data.len()) {
            return false;
        }
        let has_alpha = data.chunks_exact(BYTES_PER_PIXEL).any(|pixel| pixel[3] != 0xFF);
        self.fill_slot(cache_slot, cache_key, width, height, data, has_alpha);
        true
    }

    /// Empty a cache slot and charge `len` bytes for its new tile, or refuse if the cache would
    /// exceed the size that a server can use (3.3.1.4), leaving the slot empty.
    ///
    /// The slot is released first, for the same reason as `create_surface`: `BTreeMap::insert`
    /// drops whatever occupied it, so caching repeatedly into one slot must not accumulate charge.
    fn claim_slot(&mut self, cache_slot: u16, len: usize) -> bool {
        self.evict_cache_entry(cache_slot);
        let fits = len <= CACHE_BYTES - self.cached_bytes;
        if fits {
            self.cached_bytes += len;
        } else {
            debug!(
                len,
                cached = self.cached_bytes,
                "Bitmap cache entry refused: the cache is full"
            );
        }
        fits
    }

    /// Store a tile in a slot claimed with [`Self::claim_slot`], as the most recently used.
    fn fill_slot(&mut self, cache_slot: u16, cache_key: u64, width: u16, height: u16, data: Vec<u8>, has_alpha: bool) {
        let last_used = self.tick();
        self.cache.insert(
            cache_slot,
            CachedTile {
                cache_key,
                width,
                height,
                data,
                has_alpha,
                last_used,
            },
        );
    }

    /// Every cached tile, most recently used first, for saving to the persistent cache.
    #[cfg_attr(feature = "__test", visibility::make(pub))]
    pub(crate) fn cache_entries(&self) -> Vec<CachedBitmap<'_>> {
        let mut tiles: Vec<&CachedTile> = self.cache.values().collect();
        tiles.sort_by_key(|tile| core::cmp::Reverse(tile.last_used));
        tiles
            .into_iter()
            .map(|tile| CachedBitmap {
                cache_key: tile.cache_key,
                width: tile.width,
                height: tile.height,
                data: &tile.data,
            })
            .collect()
    }

    fn tick(&mut self) -> u64 {
        self.use_clock = self.use_clock.wrapping_add(1);
        self.use_clock
    }

    /// Render a cached tile onto a surface at each destination point
    /// (`CacheToSurface`).
    #[cfg_attr(feature = "__test", visibility::make(pub))]
    pub(crate) fn cache_to_surface(&mut self, cache_slot: u16, surface_id: u16, dst_points: &[Point]) {
        self.snapshot_committed();
        let Some((w, h)) = self.cache.get(&cache_slot).map(|tile| (tile.width, tile.height)) else {
            return;
        };
        for point in dst_points {
            self.discard(surface_id, point.x, point.y, w, h);
        }
        let now = self.tick();
        let Some(tile) = self.cache.get_mut(&cache_slot) else {
            return;
        };
        tile.last_used = now;

        // `cache` and `surfaces` are disjoint fields, so the tile stays borrowed
        // across the blits rather than being copied to satisfy the borrow checker.
        // Recording is what needs all of `&mut self`, so it follows in its own loop
        // once the tile borrow has ended.
        if let Some(surface) = self.surfaces.get_mut(&surface_id) {
            if tile.has_alpha {
                surface.admit_alpha();
            }
            for point in dst_points {
                blit_region(surface.canvas_mut(), point.x, point.y, w, h, &tile.data);
            }
        }
        for point in dst_points {
            self.record_dirty(surface_id, point.x, point.y, w, h);
        }
    }

    /// Evict a cache slot (`EvictCacheEntry`).
    #[cfg_attr(feature = "__test", visibility::make(pub))]
    pub(crate) fn evict_cache_entry(&mut self, cache_slot: u16) {
        if let Some(tile) = self.cache.remove(&cache_slot) {
            self.cached_bytes -= tile.data.len();
        }
    }

    /// Preserve delivery order when the budget could refuse any of the paints.
    /// Overlaps cost bytes for every occurrence until the tiles have been joined.
    fn window_paints_fit(&self, paints: &[DirtyRegion]) -> bool {
        let Some(window) = self.surfaces.get(&paints[0].surface_id).and_then(|s| s.window) else {
            return false;
        };
        paints
            .iter()
            .try_fold(MAX_COMPOSITOR_BYTES - self.allocated_bytes, |remaining, d| {
                let r = window.target_rect(&d.rect);
                remaining.checked_sub(pixel_data_len(r.right - r.left, r.bottom - r.top)?)
            })
            .is_some()
    }

    /// Commit the current frame's deltas (`EndFrame`), making them drainable.
    ///
    /// Only the final surface state matters.
    /// Preserve it until the consumer drains it, or snapshot it before a later command can change it.
    #[cfg_attr(feature = "__test", visibility::make(pub))]
    pub(crate) fn end_frame(&mut self) {
        self.drawing = false;
        for surface in self.surfaces.values_mut() {
            surface.owes_output = false;
            if let Some(rect) = surface.unrecorded.take()
                && surface.window.is_some()
            {
                extend(&mut surface.missed, &rect);
            }
        }
        if self.frame.is_empty() {
            self.deliver_pictures();
            return;
        }
        self.snapshot_committed();
        let mut frame = core::mem::take(&mut self.frame);
        // Retire all descriptors before admitting snapshots, just as the eager drain did.
        // Desktop and RemoteApp share one budget even though the consumer drains them separately.
        self.release(frame.len() * size_of::<DirtyRegion>());
        let mut snapshot = 0;
        let mut borrow_only = false;
        let start = self.ready_windows.len();
        // A scroll can only follow paints of that same canvas. Rotate before
        // filtering, while the descriptor index still refers to the wire order.
        let scroll = self.pending_scroll.take().and_then(|(index, top)| {
            let id = frame[index].surface_id;
            let surface = self.surfaces.get(&id)?;
            if surface.first_dirty != Some(0) || surface.window.is_none() {
                return None;
            }
            if index != 0 {
                if !self.window_paints_fit(&frame[..=index]) {
                    return None;
                }
                frame[..=index].rotate_right(1);
            }
            Some((id, top))
        });

        let mut next_index = 0;
        frame.retain(|dirty| {
            let index = next_index;
            next_index += 1;
            let Some(surface) = self.surfaces.get_mut(&dirty.surface_id) else {
                return false;
            };
            // INVARIANT: the rectangle was clipped against this very canvas.
            // A recycled ID can otherwise pair an old row with a narrower stride.
            if surface.first_dirty.is_none_or(|first| index < first) {
                return false;
            }
            surface.first_dirty = Some(0);
            true
        });

        // Admit desktop snapshots and window paints in wire order. Only runs of
        // paints reading the same final window canvas may be joined.
        let mut kept = 0;
        let mut index = 0;
        while index < frame.len() {
            let dirty = &frame[index];
            let surface = &self.surfaces[&dirty.surface_id];
            if let Some(window) = surface.window {
                let id = dirty.surface_id;
                let first = index;
                index += 1;
                let scroll_from = scroll.filter(|_| first == 0).map(|(_, top)| top);
                if scroll_from.is_none() {
                    while index < frame.len() && frame[index].surface_id == id {
                        index += 1;
                    }
                }
                let run = &mut frame[first..index];
                let paints = if run.len() >= 8 && self.window_paints_fit(run) {
                    merge_window_tiles(run)
                } else {
                    &*run
                };
                for paint in paints {
                    self.materialize_window(paint, window, scroll_from);
                }
                continue;
            }
            index += 1;
            let Some((mapping, _, len)) = surface.project(&dirty.rect, self.output_width, self.output_height) else {
                continue;
            };
            let unscaled = surface.unscaled(mapping);
            if self.try_charge(len) {
                snapshot += len;
            } else if unscaled {
                // A direct row view can still present this region without a copy.
                borrow_only = true;
            } else {
                continue;
            }
            frame.swap(kept, index - 1);
            kept += 1;
        }

        // Only the first write can be a scroll. A later refused paint invalidates
        // the retained image and may overlap that scroll. Its original charge
        // already covers a complete pixel copy of the destination.
        if let Some((id, _)) = scroll
            && let Some(update) = self.ready_windows.get_mut(start)
            && !update.scroll_rows.is_empty()
            && !self.scrolls.contains_key(&update.window_id)
            && let Some(surface) = self.surfaces.get_mut(&id)
            && let Some(window) = surface.window
        {
            surface.settle(&whole(surface.width, surface.height), true);
            update.scroll_rows = Vec::new();
            update.data = surface.window_pixels(window, &update.region, update.format);
        }
        frame.truncate(kept);
        // A paint can have older pixels beneath a picture of the same frame, never newer ones.
        self.deliver_pictures();

        // Prefer the cheaper representation for tiny updates.
        // Borrowing can save a repaint that would be too large to copy.
        // Keep its descriptors only if they fit alongside the admitted snapshots.
        let descriptors = frame.len() * size_of::<DirtyRegion>();
        if descriptors > snapshot && (!borrow_only || !self.charge(descriptors - snapshot)) {
            self.materialize_desktop(frame, snapshot);
            return;
        }
        // Clipping can remove most or all of a frame without reducing the allocation.
        // Keep spare slots only when the snapshot reservation already covers them.
        if frame.is_empty() {
            return;
        }
        let paid_slots = descriptors.max(snapshot) / size_of::<DirtyRegion>();
        if paid_slots < frame.capacity() {
            frame.shrink_to_fit();
        }
        self.snapshot_bytes = snapshot;
        self.committed = frame;
    }

    /// Release any excess descriptor charge.
    /// The caller owns the reservation for copying pixels and must spend or release it.
    fn take_committed(&mut self) -> (Vec<DirtyRegion>, usize) {
        let frame = core::mem::take(&mut self.committed);
        let snapshot = core::mem::take(&mut self.snapshot_bytes);
        self.release((frame.len() * size_of::<DirtyRegion>()).saturating_sub(snapshot));
        (frame, snapshot)
    }

    /// Two frames can share one DVC message.
    /// Once another command writes or remaps a surface, earlier output must no longer borrow its pixels.
    fn snapshot_committed(&mut self) {
        if self.committed.is_empty() {
            return;
        }
        let (frame, snapshot) = self.take_committed();
        self.materialize_desktop(frame, snapshot);
    }

    /// Release the queue charge, including any copies that could still be reclaimed.
    fn take_snapshots(&mut self) -> (Vec<Snapshot>, usize) {
        let drained = core::mem::take(&mut self.ready);
        let bytes = drained.iter().map(|snapshot| snapshot.update.data.len()).sum();
        self.optional_bytes = 0;
        self.reclaimed = false;
        self.release(bytes);
        (drained, bytes)
    }

    /// Take all committed output updates, leaving the pending set empty.
    #[cfg_attr(feature = "__test", visibility::make(pub))]
    pub(crate) fn drain_output(&mut self) -> Vec<OutputUpdate> {
        self.snapshot_committed();
        let (snapshots, _) = self.take_snapshots();
        snapshots.into_iter().map(|s| s.update).collect()
    }

    /// Borrow unscaled rows from a completed frame without a second full-desktop allocation.
    /// Older snapshots are yielded in paint order.
    #[cfg_attr(feature = "__test", visibility::make(pub))]
    pub(crate) fn drain_output_views(&mut self) -> impl Iterator<Item = OutputView<'_>> {
        let (snapshots, bytes) = self.take_snapshots();
        let (frame, mut reserved) = self.take_committed();
        self.release(reserved);
        // Optional views may only use spare work.
        // Even overlapping requests must leave room for all the repaints admitted in wire order.
        let mut spare = MAX_COMPOSITOR_BYTES.saturating_sub(bytes + reserved);
        let mut reported_drop = false;
        let owned = snapshots.into_iter().map(|Snapshot { update, .. }| OutputView {
            stride: usize::from(update.region.right - update.region.left) * BYTES_PER_PIXEL,
            region: update.region,
            data: Cow::Owned(update.data),
        });
        let surfaces = &self.surfaces;
        let (width, height) = (self.output_width, self.output_height);
        owned.chain(frame.into_iter().filter_map(move |dirty| {
            let surface = surfaces.get(&dirty.surface_id)?;
            let (mapping, region, len) = surface.project(&dirty.rect, width, height)?;
            let unscaled = surface.unscaled(mapping);
            if !Self::spend_snapshot(&mut reserved, len) {
                if !unscaled || spare < len {
                    if !reported_drop {
                        debug!(
                            len,
                            spare, unscaled, "Skipped an output view after exhausting the frame budget"
                        );
                        reported_drop = true;
                    }
                    return None;
                }
                spare -= len;
            }
            let w = usize::from(region.right - region.left);
            let h = usize::from(region.bottom - region.top);
            let (stride, data) = if unscaled {
                let stride = usize::from(surface.width) * BYTES_PER_PIXEL;
                let start = usize::from(dirty.rect.top) * stride + usize::from(dirty.rect.left) * BYTES_PER_PIXEL;
                let end = start + (h - 1) * stride + w * BYTES_PER_PIXEL;
                (stride, Cow::Borrowed(surface.data.get(start..end)?))
            } else {
                let pixels = copy_scaled_region(
                    &surface.data,
                    surface.width,
                    (surface.width, surface.height),
                    mapping,
                    &region,
                );
                (w * BYTES_PER_PIXEL, Cow::Owned(pixels))
            };
            Some(OutputView { region, stride, data })
        }))
    }

    /// Take all committed window updates, leaving the pending set empty.
    ///
    /// What the budget refused before follows once there is room. All of that shares one allowance,
    /// and as many rows go as fit, so a window larger than the free space arrives over several calls.
    #[cfg_attr(feature = "__test", visibility::make(pub))]
    pub(crate) fn drain_window_updates(&mut self) -> Vec<WindowUpdate> {
        let mut drained = self.take_window_updates();
        // Not while the server draws the next frame there.
        if self.drawing {
            return drained;
        }
        let missed: Vec<_> = self
            .surfaces
            .iter_mut()
            .filter_map(|(id, surface)| {
                let (missed, window) = (surface.missed.take()?, surface.window?);
                (self.owners.get(&window.window_id) == Some(id)).then_some((*id, window, missed))
            })
            .collect();
        for (surface_id, window, missed) in missed {
            self.paint_late(surface_id, window, missed);
        }
        drained.append(&mut self.take_window_updates());
        drained
    }

    /// Paint the whole window again with the next [`Self::drain_window_updates`] outside of a frame.
    /// Returns whether it has a surface.
    #[cfg_attr(feature = "__test", visibility::make(pub))]
    pub(crate) fn repaint_window(&mut self, window_id: u64) -> bool {
        let Some(surface) = self.owners.get(&window_id).and_then(|id| self.surfaces.get_mut(id)) else {
            return false;
        };
        let Some(window) = surface.window else {
            return false;
        };
        surface.missed = Some(ExclusiveRectangle {
            left: 0,
            top: 0,
            right: window.mapped_width,
            bottom: window.mapped_height,
        });
        true
    }

    /// Whether another call of [`Self::drain_window_updates`] can have more to paint, even if the
    /// server sends nothing. If one returns nothing, there is no room for it yet.
    #[cfg_attr(feature = "__test", visibility::make(pub))]
    pub(crate) fn has_late_paints(&self) -> bool {
        !self.drawing
            && self.surfaces.iter().any(|(id, surface)| {
                surface.missed.is_some()
                    && surface
                        .window
                        .is_some_and(|window| self.owners.get(&window.window_id) == Some(id))
            })
    }

    /// Queue as many rows of `missed` as fit, and keep the rest.
    fn paint_late(&mut self, surface_id: u16, window: WindowMapping, mut missed: ExclusiveRectangle) {
        let mut rows = missed.bottom - missed.top;
        while missed.top < missed.bottom {
            rows = rows.min(missed.bottom - missed.top);
            let rect = ExclusiveRectangle {
                bottom: missed.top + rows,
                ..missed
            };
            let target = window.target_rect(&rect);
            let len = usize::from(target.right.saturating_sub(target.left))
                * usize::from(target.bottom.saturating_sub(target.top))
                * BYTES_PER_PIXEL;
            if len > MAX_COMPOSITOR_BYTES - self.allocated_bytes {
                if rows == 1 {
                    if let Some(surface) = self.surfaces.get_mut(&surface_id) {
                        extend(&mut surface.missed, &missed);
                    }
                    return;
                }
                rows = rows.div_ceil(2);
                continue;
            }
            self.note_window_paint(surface_id, window, &rect);
            self.materialize_window(&DirtyRegion { surface_id, rect }, window, None);
            missed.top += rows;
        }
    }

    fn take_window_updates(&mut self) -> Vec<WindowUpdate> {
        let taken = core::mem::take(&mut self.ready_windows);
        let released = taken.iter().map(WindowUpdate::charge).sum();
        self.release(released);
        taken
    }

    /// INVARIANT: Both drains visit rectangles in `EndFrame` order with the original mapping.
    /// A skipped region needed more than all the free space when it was considered.
    /// Its length therefore exceeds the sum reserved for all later regions.
    /// This recovers the decision without growing each dirty descriptor.
    fn spend_snapshot(remaining: &mut usize, len: usize) -> bool {
        if let Some(rest) = remaining.checked_sub(len) {
            *remaining = rest;
            true
        } else {
            false
        }
    }

    /// Copy admitted pixels before a write or an owned drain.
    /// A cache eviction can free room for additional copies.
    /// Those copies must leave room for all later repaints admitted at `EndFrame`.
    fn materialize_desktop(&mut self, frame: Vec<DirtyRegion>, mut reserved: usize) {
        let mut dropped = 0;
        for dirty in frame {
            let Some(surface) = self.surfaces.get(&dirty.surface_id) else {
                continue;
            };
            let Some((mapping, region, len)) = surface.project(&dirty.rect, self.output_width, self.output_height)
            else {
                continue;
            };
            let optional = !Self::spend_snapshot(&mut reserved, len);
            if optional {
                if self.reclaimed || !Self::charge_free(&mut self.allocated_bytes, len) {
                    dropped += 1;
                    continue;
                }
                self.optional_bytes += len;
            }
            let data = if surface.unscaled(mapping) {
                copy_region(
                    &surface.data,
                    surface.width,
                    dirty.rect.left,
                    dirty.rect.top,
                    region.right - region.left,
                    region.bottom - region.top,
                )
            } else {
                copy_scaled_region(
                    &surface.data,
                    surface.width,
                    (surface.width, surface.height),
                    mapping,
                    &region,
                )
            };
            self.ready.push(Snapshot {
                update: OutputUpdate { region, data },
                optional,
            });
        }
        self.release(reserved);
        if dropped != 0 {
            debug!(dropped, "Skipped borrowed regions without a snapshot reservation");
        }
    }

    /// Copy the pixels for one dirty region of a window-mapped surface into the
    /// drainable window queue, clipped to the mapped area.
    fn materialize_window(&mut self, dirty: &DirtyRegion, window: WindowMapping, scroll_from: Option<u16>) {
        let region = window.target_rect(&dirty.rect);
        let target_height = u32::from(window.target_height);
        let w = region.right.saturating_sub(region.left);
        let h = region.bottom.saturating_sub(region.top);
        let Some(len) = pixel_data_len(w, h) else {
            return;
        };
        if len == 0 {
            return;
        }
        if !self.charge(len) {
            self.scrolls.remove(&window.window_id);
            if let Some(surface) = self.surfaces.get_mut(&dirty.surface_id) {
                extend(&mut surface.missed, &dirty.rect);
            }
            return;
        }

        if self
            .scrolls
            .get(&window.window_id)
            .is_some_and(|(id, _)| *id != dirty.surface_id)
        {
            self.scrolls.remove(&window.window_id);
        }
        if let Some(top) = scroll_from
            && let Some((_, offer)) = self.scrolls.get(&window.window_id)
            && Arc::strong_count(offer) > 1
        {
            // Invert the exact nearest-neighbor sampling grid. A fixed target
            // offset would shift repeated rows at fractional scale factors.
            let mut rows = Vec::with_capacity(usize::from(h));
            for y in region.top..region.bottom {
                let sampled = u32::from(y) * u32::from(window.mapped_height) / target_height;
                let original = sampled + u32::from(top) - u32::from(dirty.rect.top);
                let row = (original * target_height).div_ceil(u32::from(window.mapped_height));
                rows.push(u16::try_from(row).unwrap_or(u16::MAX));
            }
            self.ready_windows.push(WindowUpdate {
                window_id: window.window_id,
                width: window.target_width,
                height: window.target_height,
                region,
                scroll_rows: rows,
                data: Vec::new(),
                format: self.window_format,
                picture: None,
                offer: Weak::new(),
            });
            return;
        }
        let Some(surface) = self.surfaces.get_mut(&dirty.surface_id) else {
            self.release(len);
            return;
        };
        // Merged tiles and late paints can reach beyond what was drawn.
        surface.settle(&dirty.rect, true);
        if surface.is_fragmented() {
            surface.settle(&whole(surface.width, surface.height), true);
        }
        let data = surface.window_pixels(window, &region, self.window_format);
        let mut update = WindowUpdate::new(
            window.window_id,
            window.target_width,
            window.target_height,
            region,
            data,
        );
        update.format = self.window_format;
        if w == window.target_width && h == window.target_height && len >= 256 * 1024 {
            let (_, offer) = self
                .scrolls
                .entry(window.window_id)
                .or_insert_with(|| (dirty.surface_id, Arc::new(())));
            update.offer = Arc::downgrade(offer);
        }
        self.ready_windows.push(update);
    }

    /// Keeps [`Surface::foreign`] for a paint of `source`, before it is recorded.
    fn note_window_paint(&mut self, surface_id: u16, window: WindowMapping, source: &ExclusiveRectangle) {
        let Some(&owner) = self.owners.get(&window.window_id) else {
            return;
        };
        let painted = window.target_rect(source);
        // Outside of the mapped area, nothing reaches the window.
        if area(&painted) == 0 {
            return;
        }
        let Some(surface) = self.surfaces.get_mut(&owner) else {
            return;
        };
        if owner == surface_id {
            subtract(&mut surface.foreign, &painted);
            surface.bound_foreign();
            return;
        }
        // A surface that had the window before can still draw there, over a picture of the next one.
        let target = |window: WindowMapping| (window.target_width, window.target_height);
        let painted = match surface.window {
            Some(own) if target(own) != target(window) => whole(own.target_width, own.target_height),
            _ => painted,
        };
        let is_over_picture = surface.window.is_some_and(|own| {
            surface
                .pictures
                .iter()
                .filter(|picture| !picture.delivered)
                .flat_map(|picture| &picture.rects)
                .any(|rect| intersection(&own.target_rect(rect), &painted).is_some())
        });
        if is_over_picture {
            // This paints for the owner, which can clear the mark, so the mark comes after it.
            self.settle_undelivered(owner);
        }
        if let Some(surface) = self.surfaces.get_mut(&owner) {
            subtract(&mut surface.foreign, &painted);
            surface.foreign.push(painted);
            surface.bound_foreign();
        }
    }

    /// Record that a surface-space rectangle changed, for materialization at
    /// `EndFrame`.
    ///
    /// A no-op if the surface is gone. The rectangle is clipped to the surface here,
    /// while the surface is already in hand, so a malformed server rectangle can
    /// shrink the update to empty but never reads out of range.
    fn record_dirty(&mut self, surface_id: u16, sx: u16, sy: u16, sw: u16, sh: u16) {
        let Some(mut surface) = self.surfaces.get(&surface_id) else {
            return;
        };
        if self.window_pictures
            && let Some(window) = surface.window
        {
            self.note_window_paint(
                surface_id,
                window,
                &ExclusiveRectangle {
                    left: sx,
                    top: sy,
                    right: sx.saturating_add(sw),
                    bottom: sy.saturating_add(sh),
                },
            );
            let Some(same) = self.surfaces.get(&surface_id) else {
                return;
            };
            surface = same;
        }
        let first_dirty = surface.first_dirty;
        let is_on_output = surface.mapping.is_some();
        let left = sx.min(surface.width);
        let top = sy.min(surface.height);
        let right = sx.saturating_add(sw).min(surface.width);
        let bottom = sy.saturating_add(sh).min(surface.height);
        if right <= left || bottom <= top {
            return;
        }
        self.drawing = true;
        let rect = ExclusiveRectangle {
            left,
            top,
            right,
            bottom,
        };
        if is_on_output && self.output_window.is_some() {
            self.output_steps += 1;
            if let Some(mapping) = self
                .surfaces
                .get_mut(&surface_id)
                .and_then(|surface| surface.mapping.as_mut())
            {
                mapping.drawn_at = self.output_steps;
            }
        }

        // Repeated paints of one region are the cheap half of the amplification
        // deferral addresses: a PDU naming the same rectangle 65,535 times collapses
        // to a single entry. Comparing against only the previous entry keeps this
        // O(1); it is a repeat filter, not region coalescing.
        if let Some(last) = self.frame.last()
            && first_dirty.is_some()
            && last.surface_id == surface_id
            && covers(&last.rect, &rect)
        {
            // A small correction inside a large scroll is cheaper as a separate paint.
            // If it cannot be queued, EndFrame falls back to the final bitmap.
            let area = |r: &ExclusiveRectangle| u32::from(r.right - r.left) * u32::from(r.bottom - r.top);
            if self
                .pending_scroll
                .is_none_or(|(index, _)| index + 1 != self.frame.len())
            {
                return;
            }
            if area(&last.rect) < 64 * 64 || area(&rect) * 2 >= area(&last.rect) {
                self.pending_scroll = None;
                return;
            }
        }

        // The filter above only collapses consecutive repeats, so alternating
        // rectangles still land one entry each and the frame stays open until the
        // peer sends `EndFrame`. Charging the entry puts that growth under the same
        // ceiling as the pixel buffers. The entry is larger than the four-byte
        // `RDPGFX_POINT16` that can create it.
        if !self.charge(size_of::<DirtyRegion>()) {
            self.forget_scrolls(surface_id);
            if let Some(surface) = self.surfaces.get_mut(&surface_id) {
                extend(&mut surface.unrecorded, &rect);
            }
            return;
        }
        if first_dirty.is_none() {
            let surface = self.surfaces.get_mut(&surface_id).expect("surface still present");
            surface.first_dirty = Some(self.frame.len());
        }
        self.frame.push(DirtyRegion { surface_id, rect });
    }

    // Memory accounting probes for the portable compositor tests.
    #[cfg(feature = "__test")]
    pub const DESCRIPTOR_BYTES: usize = size_of::<DirtyRegion>();

    #[cfg(feature = "__test")]
    pub fn allocated_bytes(&self) -> usize {
        self.allocated_bytes
    }

    #[cfg(feature = "__test")]
    pub fn committed_storage_bytes(&self) -> usize {
        self.committed.capacity() * Self::DESCRIPTOR_BYTES
    }

    #[cfg(feature = "__test")]
    pub fn snapshot_storage_bytes(&self) -> usize {
        self.ready.capacity() * size_of::<Snapshot>()
    }
}

/// Join complete rows, then stack rows of equal width, in the existing frame allocation.
/// The two passes preserve the exact union, including gaps, at every mapping scale.
fn merge_window_tiles(mut tiles: &mut [DirtyRegion]) -> &[DirtyRegion] {
    for vertical in [false, true] {
        let edges = |r: &ExclusiveRectangle| {
            if vertical {
                (r.left, r.right, r.top, r.bottom)
            } else {
                (r.top, r.bottom, r.left, r.right)
            }
        };
        tiles.sort_unstable_by_key(|tile| edges(&tile.rect));
        let mut last = 0;
        for next in 1..tiles.len() {
            let (start, end, _, limit) = edges(&tiles[last].rect);
            let (a, b, from, to) = edges(&tiles[next].rect);
            if (start, end) == (a, b) && from <= limit {
                if vertical {
                    tiles[last].rect.bottom = limit.max(to);
                } else {
                    tiles[last].rect.right = limit.max(to);
                }
            } else {
                last += 1;
                tiles.swap(last, next);
            }
        }
        tiles = &mut tiles[..=last];
    }
    tiles
}

/// Grow `area` to include `rect`.
fn extend(area: &mut Option<ExclusiveRectangle>, rect: &ExclusiveRectangle) {
    *area = Some(match area.take() {
        Some(area) => ExclusiveRectangle {
            left: area.left.min(rect.left),
            top: area.top.min(rect.top),
            right: area.right.max(rect.right),
            bottom: area.bottom.max(rect.bottom),
        },
        None => rect.clone(),
    });
}

fn whole(width: u16, height: u16) -> ExclusiveRectangle {
    ExclusiveRectangle {
        left: 0,
        top: 0,
        right: width,
        bottom: height,
    }
}

/// The pixels in `rect`, which is not inverted.
fn area(rect: &ExclusiveRectangle) -> usize {
    usize::from(rect.right.saturating_sub(rect.left)) * usize::from(rect.bottom.saturating_sub(rect.top))
}

/// What two rectangles have in common, or `None` if that is nothing.
fn intersection(a: &ExclusiveRectangle, b: &ExclusiveRectangle) -> Option<ExclusiveRectangle> {
    let common = ExclusiveRectangle {
        left: a.left.max(b.left),
        top: a.top.max(b.top),
        right: a.right.min(b.right),
        bottom: a.bottom.min(b.bottom),
    };
    (common.left < common.right && common.top < common.bottom).then_some(common)
}

/// Cuts `hole` out of rectangles that do not overlap, and leaves up to four parts of each.
fn subtract(rects: &mut Vec<ExclusiveRectangle>, hole: &ExclusiveRectangle) {
    if rects.iter().all(|rect| intersection(rect, hole).is_none()) {
        return;
    }
    let mut rest = Vec::with_capacity(rects.len() + 3);
    for rect in rects.drain(..) {
        let Some(common) = intersection(&rect, hole) else {
            rest.push(rect);
            continue;
        };
        let parts = [
            (rect.left, rect.top, rect.right, common.top),
            (rect.left, common.top, common.left, common.bottom),
            (common.right, common.top, rect.right, common.bottom),
            (rect.left, common.bottom, rect.right, rect.bottom),
        ];
        rest.extend(
            parts
                .into_iter()
                .filter(|(left, top, right, bottom)| left < right && top < bottom)
                .map(|(left, top, right, bottom)| ExclusiveRectangle {
                    left,
                    top,
                    right,
                    bottom,
                }),
        );
    }
    *rects = rest;
}

/// Whether `outer` fully contains `inner`, both in the exclusive convention.
fn covers(outer: &ExclusiveRectangle, inner: &ExclusiveRectangle) -> bool {
    outer.left <= inner.left && outer.top <= inner.top && outer.right >= inner.right && outer.bottom >= inner.bottom
}

/// Return the target-space edge for a source-space edge with nearest-neighbor
/// scaling. Rounding up means a dirty source rectangle covers every output pixel
/// that samples from it.
fn scaled_edge(source_edge: u16, source_length: u16, target_length: u32) -> u32 {
    if source_length == 0 {
        return 0;
    }

    let scaled = (u64::from(source_edge) * u64::from(target_length)).div_ceil(u64::from(source_length));
    u32::try_from(scaled).unwrap_or(u32::MAX)
}

/// Return the byte length of a tightly-packed RGBA8888 rectangle.
fn pixel_data_len(width: u16, height: u16) -> Option<usize> {
    usize::from(width)
        .checked_mul(usize::from(height))?
        .checked_mul(BYTES_PER_PIXEL)
}

/// Set every pixel's alpha byte to opaque.
fn make_opaque(pixels: &mut [u8]) {
    for pixel in pixels.chunks_exact_mut(BYTES_PER_PIXEL) {
        pixel[3] = 0xFF;
    }
}

fn make_opaque_bgra(pixels: &mut [u8]) {
    for pixel in pixels.chunks_exact_mut(BYTES_PER_PIXEL) {
        // Reverse RGBA to ABGR, then move the alpha byte back to the end.
        let rgba = u32::from_le_bytes(*pixel.first_chunk().expect("four-byte pixel"));
        let bgra = rgba.swap_bytes().rotate_right(8) | 0xFF00_0000;
        pixel.copy_from_slice(&bgra.to_le_bytes());
    }
}

fn premultiply_bgra(pixels: &mut [u8]) {
    // Most of a window with rounded corners or a shadow is opaque.
    for run in pixels.chunks_mut(64 * BYTES_PER_PIXEL) {
        // Whole pixels let the compiler vectorize the check.
        let common = run.chunks_exact(BYTES_PER_PIXEL).fold(u32::MAX, |bits, pixel| {
            bits & u32::from_le_bytes(*pixel.first_chunk().expect("four-byte pixel"))
        });
        if 0xFF00_0000 <= common {
            make_opaque_bgra(run);
            continue;
        }
        for pixel in run.chunks_exact_mut(BYTES_PER_PIXEL) {
            let [r, g, b, a] = *pixel.first_chunk().expect("four-byte pixel");
            // Rounded division by 255, as shifts so that the compiler can vectorize the loop.
            let premultiply = |color: u8| {
                let product = u16::from(color) * u16::from(a) + 128;
                ((product + (product >> 8)) >> 8).to_le_bytes()[0]
            };
            pixel.copy_from_slice(&[premultiply(b), premultiply(g), premultiply(r), a]);
        }
    }
}

/// Copy a sub-rectangle out of an RGBA8888 canvas into a tightly-packed buffer.
///
/// Rows that fall outside the source (short buffer, out-of-range rect) are padded
/// with zeroes so the result is always `w * h * 4` bytes. Callers must bound
/// `w`/`h` to the source surface, since the returned buffer is allocated at that
/// size regardless of how much source actually exists.
fn copy_region(src: &[u8], src_width: u16, x: u16, y: u16, w: u16, h: u16) -> Vec<u8> {
    copy_region_rows(src, src_width, x, y, w, h, |_| {})
}

/// Like [`copy_region`], and passes each row to `finish_row` while it is still in the cache.
fn copy_region_rows(src: &[u8], src_width: u16, x: u16, y: u16, w: u16, h: u16, finish_row: fn(&mut [u8])) -> Vec<u8> {
    let src_stride = usize::from(src_width) * BYTES_PER_PIXEL;
    let row_bytes = usize::from(w) * BYTES_PER_PIXEL;
    let mut out = Vec::with_capacity(row_bytes * usize::from(h));
    for row in 0..usize::from(h) {
        let src_y = usize::from(y) + row;
        let start = src_y * src_stride + usize::from(x) * BYTES_PER_PIXEL;
        let end = start + row_bytes;
        if end <= src.len() {
            out.extend_from_slice(&src[start..end]);
        } else {
            out.resize(out.len() + row_bytes, 0);
        }
        let copied = out.len() - row_bytes;
        finish_row(&mut out[copied..]);
    }
    out
}

/// Scale a target-space rectangle from the top-left `src_width` by `src_height`
/// pixels of an RGBA8888 canvas `stride_width` pixels wide, using nearest
/// neighbor sampling.
fn copy_scaled_region(
    src: &[u8],
    stride_width: u16,
    src_size: (u16, u16),
    mapping: OutputMapping,
    output_rect: &ExclusiveRectangle,
) -> Vec<u8> {
    copy_scaled_region_rows(src, stride_width, src_size, mapping, output_rect, |_| {})
}

/// Like [`copy_scaled_region`], and passes each row to `finish_row` while it is still in the cache.
fn copy_scaled_region_rows(
    src: &[u8],
    stride_width: u16,
    (src_width, src_height): (u16, u16),
    mapping: OutputMapping,
    output_rect: &ExclusiveRectangle,
    finish_row: fn(&mut [u8]),
) -> Vec<u8> {
    let width = output_rect.right.saturating_sub(output_rect.left);
    let height = output_rect.bottom.saturating_sub(output_rect.top);
    let Some(len) = pixel_data_len(width, height) else {
        return Vec::new();
    };
    let target_left = u32::from(output_rect.left).saturating_sub(mapping.origin.0);
    let target_top = u32::from(output_rect.top).saturating_sub(mapping.origin.1);
    let source_columns = (0..width)
        .map(|x| {
            usize::from(
                u16::try_from(
                    (u64::from(target_left) + u64::from(x)) * u64::from(src_width) / u64::from(mapping.target_width),
                )
                .unwrap_or(u16::MAX),
            )
        })
        .collect::<Vec<_>>();

    // Slight scaling to a tile boundary produces long runs of adjacent
    // samples. Copy these in bulk without changing the server's sampling
    // grid. Keep the per-pixel path for small tiles and short runs.
    let mut runs: Vec<core::ops::Range<usize>> = Vec::new();
    let max_runs = usize::from(width) / 8;
    if max_runs > 0 {
        for &column in &source_columns {
            if let Some(last) = runs.last_mut().filter(|r| r.end == column) {
                last.end += 1;
            } else if runs.len() == max_runs {
                runs.clear();
                break;
            } else {
                runs.push(column..column + 1);
            }
        }
    }

    // A truncated final pixel counts as missing, just like a pixel past the end.
    #[expect(
        clippy::incompatible_msrv,
        reason = "slice::as_chunks is available in the pinned Rust 1.94 toolchain"
    )]
    let (pixels, _) = src.as_chunks::<BYTES_PER_PIXEL>();
    let mut out = Vec::with_capacity(len / BYTES_PER_PIXEL);
    let mut previous_source_y = None;
    // INVARIANT: Each completed row appends exactly `width` pixels, including any zero padding.
    for y in 0..height {
        let source_y = u16::try_from(
            (u64::from(target_top) + u64::from(y)) * u64::from(src_height) / u64::from(mapping.target_height),
        )
        .unwrap_or(u16::MAX);
        if previous_source_y == Some(source_y) {
            out.extend_from_within(out.len() - usize::from(width)..);
            continue;
        }
        previous_source_y = Some(source_y);

        let source_row_offset = usize::from(source_y) * usize::from(stride_width);
        if !runs.is_empty() {
            for range in &runs {
                let start = source_row_offset + range.start;
                let end = source_row_offset + range.end;
                if let Some(run) = pixels.get(start..end) {
                    out.extend_from_slice(run);
                } else {
                    out.extend((start..end).map(|offset| pixels.get(offset).copied().unwrap_or_default()));
                }
            }
        } else {
            out.extend(
                source_columns
                    .iter()
                    .map(|&column| pixels.get(source_row_offset + column).copied().unwrap_or_default()),
            );
        }
        let copied = out.len() - usize::from(width);
        finish_row(out[copied..].as_flattened_mut());
    }

    out.into_flattened()
}

/// Write a tightly-packed RGBA8888 buffer into a sub-rectangle of a canvas,
/// clipping to the canvas bounds.
fn blit_region(dst: CanvasMut<'_>, x: u16, y: u16, w: u16, h: u16, src: &[u8]) {
    let dst_stride = usize::from(dst.width) * BYTES_PER_PIXEL;
    let src_stride = usize::from(w) * BYTES_PER_PIXEL;
    let copy_cols = usize::from(w).min(usize::from(dst.width).saturating_sub(usize::from(x)));
    let copy_rows = usize::from(h).min(usize::from(dst.height).saturating_sub(usize::from(y)));
    let copy_bytes = copy_cols * BYTES_PER_PIXEL;
    if copy_bytes == 0 {
        return;
    }
    for row in 0..copy_rows {
        let dst_y = usize::from(y) + row;
        let dstart = dst_y * dst_stride + usize::from(x) * BYTES_PER_PIXEL;
        let sstart = row * src_stride;
        if dstart + copy_bytes <= dst.data.len() && sstart + copy_bytes <= src.len() {
            dst.data[dstart..dstart + copy_bytes].copy_from_slice(&src[sstart..sstart + copy_bytes]);
        }
    }
}

/// Write one alpha run of a `w`-pixel-wide rectangle at `(x, y)` into the alpha bytes of a canvas,
/// clipping to the canvas. `first_pixel` is the run's row-major index within the rectangle.
#[inline]
fn write_alpha_run(dst: &mut CanvasMut<'_>, (x, y, w): (u16, u16, u16), first_pixel: usize, run: AlphaRun<'_>) {
    let width = usize::from(w);
    if width == 0 {
        return;
    }
    let stride = usize::from(dst.width) * BYTES_PER_PIXEL;
    let visible_cols = usize::from(dst.width.saturating_sub(x));
    let visible_rows = usize::from(dst.height.saturating_sub(y));
    if visible_cols == 0 || visible_rows == 0 {
        return;
    }

    let mut row = first_pixel / width;
    let mut col = first_pixel % width;
    let mut offset = 0usize;
    let len = run.len();
    while offset < len && row < visible_rows {
        let count = (width - col).min(len - offset);
        if col < visible_cols {
            let visible = count.min(visible_cols - col);
            let start = (usize::from(y) + row) * stride + (usize::from(x) + col) * BYTES_PER_PIXEL;
            let end = (start + visible * BYTES_PER_PIXEL).min(dst.data.len());
            let Some(bytes) = dst.data.get_mut(start..end) else {
                break;
            };
            let pixels = bytes.chunks_exact_mut(BYTES_PER_PIXEL);
            match run {
                AlphaRun::Values(values) => {
                    for (pixel, &value) in pixels.zip(&values[offset..]) {
                        pixel[3] = value;
                    }
                }
                AlphaRun::Fill { value, .. } => {
                    for pixel in pixels {
                        pixel[3] = value;
                    }
                }
            }
        }
        // Clipped pixels still consume their positions in the run.
        offset += count;
        row += 1;
        col = 0;
    }
}

/// Like [`blit_region`], but writes only the red, green and blue channels, keeping the
/// canvas's alpha.
fn blit_color_region(dst: CanvasMut<'_>, x: u16, y: u16, w: u16, h: u16, src: &[u8]) {
    let dst_stride = usize::from(dst.width) * BYTES_PER_PIXEL;
    let src_stride = usize::from(w) * BYTES_PER_PIXEL;
    let copy_cols = usize::from(w).min(usize::from(dst.width).saturating_sub(usize::from(x)));
    let copy_rows = usize::from(h).min(usize::from(dst.height).saturating_sub(usize::from(y)));
    let copy_bytes = copy_cols * BYTES_PER_PIXEL;
    if copy_bytes == 0 {
        return;
    }

    for (row, src_row) in src.chunks(src_stride).take(copy_rows).enumerate() {
        let dst_start = (usize::from(y) + row) * dst_stride + usize::from(x) * BYTES_PER_PIXEL;
        let Some(dst_row) = dst.data.get_mut(dst_start..) else {
            break;
        };
        let len = copy_bytes.min(src_row.len()).min(dst_row.len());
        let dst_pixels = dst_row[..len].chunks_exact_mut(BYTES_PER_PIXEL);
        let src_pixels = src_row[..len].chunks_exact(BYTES_PER_PIXEL);
        // Merge whole RGBA words so the compiler can vectorize adjacent pixels.
        for (dst_pixel, src_pixel) in dst_pixels.zip(src_pixels) {
            let rgb = u32::from_le_bytes(*src_pixel.first_chunk().expect("four-byte pixel")) & 0x00FF_FFFF;
            let alpha = u32::from_le_bytes(*dst_pixel.first_chunk().expect("four-byte pixel")) & 0xFF00_0000;
            dst_pixel.copy_from_slice(&(rgb | alpha).to_le_bytes());
        }
        // A short buffer may still contain all three color bytes of the last pixel.
        if len % BYTES_PER_PIXEL == 3 {
            dst_row[len - 3..len].copy_from_slice(&src_row[len - 3..len]);
        }
    }
}

/// Fill a sub-rectangle of a canvas with a single RGBA8888 pixel, clipping to the
/// canvas bounds.
fn fill_region(dst: CanvasMut<'_>, x: u16, y: u16, w: u16, h: u16, px: [u8; 4]) {
    let stride_pixels = usize::from(dst.width);
    let copy_cols = usize::from(w.min(dst.width.saturating_sub(x)));
    let copy_rows = usize::from(h.min(dst.height.saturating_sub(y)));
    if copy_cols == 0 || copy_rows == 0 {
        return;
    }

    let start = (usize::from(y) * stride_pixels + usize::from(x)) * BYTES_PER_PIXEL;
    let Some(data) = dst.data.get_mut(start..) else {
        return;
    };

    // A vertical line needs only one store per stride, without a separate fill loop for each row.
    if copy_cols == 1 {
        for pixel in data
            .chunks_exact_mut(BYTES_PER_PIXEL)
            .step_by(stride_pixels)
            .take(copy_rows)
        {
            pixel.copy_from_slice(&px);
        }
        return;
    }

    for row in data.chunks_mut(stride_pixels * BYTES_PER_PIXEL).take(copy_rows) {
        for pixel in row.chunks_exact_mut(BYTES_PER_PIXEL).take(copy_cols) {
            pixel.copy_from_slice(&px);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(left: u16, top: u16, right: u16, bottom: u16) -> ExclusiveRectangle {
        ExclusiveRectangle {
            left,
            top,
            right,
            bottom,
        }
    }

    // oracle: mutant treating a tile-aligned target as padding and skipping genuine scaling
    #[test]
    fn scaled_windows_match_the_wire_sampling_grid_including_partial_updates() {
        for (w, h, tw, th) in [
            (205, 205, 256, 256),
            (249, 243, 256, 256),
            (123, 59, 128, 64),
            (128, 64, 127, 63),
        ] {
            let mut c = Compositor::default();
            c.create_surface(1, 256, 256, PixelFormat::XRgb);
            let data: Vec<u8> = (0..=255u8)
                .flat_map(|y| (0..=255u8).flat_map(move |x| [x, y, 0, 255]))
                .collect();
            c.apply_bitmap(1, &rect(0, 0, 256, 256), &data);
            c.map_surface_to_window(1, 7, (w, h), (tw, th));
            for partial in [false, true] {
                if partial {
                    c.record_dirty(1, 17, 11, 239, 245);
                }
                c.end_frame();
                let updates = c.drain_window_updates();
                assert_eq!(updates.len(), 1);
                let update = &updates[0];
                assert_eq!((u32::from(update.width), u32::from(update.height)), (tw, th));
                let x0 = if partial { (17 * tw).div_ceil(w) } else { 0 };
                let y0 = if partial { (11 * th).div_ceil(h) } else { 0 };
                let region = &update.region;
                assert_eq!(
                    [region.left, region.top, region.right, region.bottom].map(u32::from),
                    [x0, y0, tw, th]
                );
                let expected = (y0..th).flat_map(|y| {
                    (x0..tw).flat_map(move |x| {
                        [
                            u8::try_from(x * w / tw).expect("source column"),
                            u8::try_from(y * h / th).expect("source row"),
                            0,
                            255,
                        ]
                    })
                });
                assert!(update.data.iter().copied().eq(expected));
            }
        }
    }

    // oracle: mutant copying overlapping rows in the wrong order or failing to clip a destination
    #[test]
    fn in_place_scroll_matches_a_snapshot_in_both_directions_and_at_clipped_edges() {
        let source: Vec<u8> = (0..80).collect();
        for (sx, sy, dx, dy) in [(0, 0, 1, 1), (1, 1, 0, 0), (0, 0, 1, 0), (1, 0, 0, 2), (0, 0, 7, 3)] {
            let mut c = Compositor::default();
            c.create_surface(1, 5, 4, PixelFormat::ARgb);
            c.surfaces.get_mut(&1).unwrap().data.clone_from(&source);
            c.surface_to_surface(1, 1, &rect(sx, sy, 6, 5), &[Point { x: dx, y: dy }]);
            let mut expected = source.clone();
            for row in 0..4 - sy.max(dy) {
                for col in 0..5u16.saturating_sub(sx.max(dx)) {
                    let from = usize::from((sy + row) * 5 + sx + col) * 4;
                    let to = usize::from((dy + row) * 5 + dx + col) * 4;
                    expected[to..to + 4].copy_from_slice(&source[from..from + 4]);
                }
            }
            assert_eq!(c.surfaces[&1].data, expected);
        }
    }

    // oracle: mutant reading the first destination as the source of the second copy
    #[test]
    fn multiple_destinations_copy_the_original_pixels() {
        let mut c = Compositor::default();
        c.create_surface(1, 5, 1, PixelFormat::XRgb);
        let surface = c.surfaces.get_mut(&1).unwrap();
        surface.data = (1..=5).flat_map(|v| [v; 4]).collect();
        c.surface_to_surface(1, 1, &rect(0, 0, 2, 1), &[Point { x: 1, y: 0 }, Point { x: 3, y: 0 }]);
        let values: Vec<_> = c.surfaces[&1].data.chunks_exact(4).map(|p| p[0]).collect();
        assert_eq!(values, [1, 1, 2, 1, 2]);
    }

    #[test]
    #[ignore = "release benchmark for a RemoteApp scroll on a Retina screen"]
    #[expect(clippy::print_stderr, reason = "The opt-in benchmark reports its measured timings")]
    fn measure_window_scroll() {
        use std::time::Instant;

        for compact in [false, true] {
            let mut c = Compositor::default();
            c.create_surface(1, 2112, 2176, PixelFormat::XRgb);
            c.map_surface_to_window(1, 7, (2080, 2117), (2112, 2176));
            c.end_frame();
            let initial = c.drain_window_updates();
            let _subscription = compact.then(|| initial[0].track_scrolls().expect("full paint"));
            drop(initial);
            let mut samples = Vec::new();
            for _ in 0..61 {
                let start = Instant::now();
                c.surface_to_surface(1, 1, &rect(24, 214, 2044, 2098), &[Point { x: 24, y: 164 }]);
                c.end_frame();
                let updates = c.drain_window_updates();
                samples.push(start.elapsed());
                assert_eq!(updates.len(), 1);
                assert_eq!(!updates[0].scroll_rows.is_empty(), compact);
                core::hint::black_box(updates);
            }
            samples.sort();
            eprintln!(
                "RemoteApp scroll (compact={compact}), median {:?}, p95 {:?}",
                samples[30], samples[57]
            );
        }
    }

    /// A translucent bitmap on a window-mapped surface drains one window update
    /// with alpha forced to 0xFF.
    // oracle: spec MS-RDPEGFX §3.3.5.1 (a non-Alpha codec's alpha is ignored for a window-mapped surface)
    #[test]
    fn window_updates_are_opaque() {
        let mut c = Compositor::default();
        c.create_surface(1, 1, 1, PixelFormat::XRgb);
        c.map_surface_to_window(1, 7, (1, 1), (1, 1));
        c.end_frame();
        let _ = c.drain_window_updates();

        c.apply_bitmap(1, &rect(0, 0, 1, 1), &[0x10, 0x20, 0x30, 0x40]);
        c.end_frame();
        let updates = c.drain_window_updates();

        assert_eq!(updates.len(), 1);
        assert_eq!(updates[0].data, [0x10, 0x20, 0x30, 0xFF]);
    }

    /// Alpha set by the Alpha codec reaches the window, and later color-only bitmaps keep it.
    // oracle: spec MS-RDPEGFX §3.3.5.1 (the Alpha codec updates only the target's alpha; other
    // codecs copy only red, green and blue into a window-mapped surface) and §2.2.4.3 (raw stream)
    #[test]
    fn window_updates_carry_alpha_codec_values() {
        let mut c = Compositor::default();
        c.create_surface(1, 2, 1, PixelFormat::XRgb);
        c.map_surface_to_window(1, 7, (2, 1), (2, 1));
        c.apply_bitmap(1, &rect(0, 0, 2, 1), &[0x10, 0x20, 0x30, 0xFF, 0x40, 0x50, 0x60, 0xFF]);
        // ALPHACODEC_BITMAP_STREAM: alphaSig 0x414C, compressed 0, one byte for the first pixel.
        c.apply_alpha(1, &rect(0, 0, 1, 1), &[0x4C, 0x41, 0x00, 0x00, 0x80])
            .unwrap();
        c.end_frame();
        let _ = c.drain_window_updates();

        c.apply_bitmap(1, &rect(0, 0, 2, 1), &[0x11, 0x21, 0x31, 0x00, 0x41, 0x51, 0x61, 0x00]);
        c.end_frame();
        let updates = c.drain_window_updates();

        assert_eq!(updates.len(), 1);
        assert_eq!(updates[0].data, [0x11, 0x21, 0x31, 0x80, 0x41, 0x51, 0x61, 0xFF]);
    }

    /// The alpha a window's last updates give its top-left pixel.
    fn alpha_at_origin(updates: &[WindowUpdate]) -> Option<u8> {
        updates
            .iter()
            .rev()
            .find(|update| update.region.left == 0 && update.region.top == 0)
            .map(|update| update.data[3])
    }

    /// A window surface with a translucent top-left pixel, cached in slot 3.
    fn surface_with_translucent_pixel_cached(c: &mut Compositor) {
        c.create_surface(1, 2, 1, PixelFormat::XRgb);
        c.map_surface_to_window(1, 7, (2, 1), (2, 1));
        c.apply_bitmap(1, &rect(0, 0, 2, 1), &[0x10, 0x20, 0x30, 0xFF, 0x40, 0x50, 0x60, 0xFF]);
        c.apply_alpha(1, &rect(0, 0, 1, 1), &[0x4C, 0x41, 0x00, 0x00, 0x80])
            .unwrap();
        c.surface_to_cache(1, 3, 0, &rect(0, 0, 1, 1));
    }

    /// A cached tile keeps its alpha when pasted into a new surface that the Alpha codec reaches
    /// only afterwards and elsewhere, as when Windows refills a window's surface from cached
    /// tiles after a graphics reset.
    // oracle: spec MS-RDPEGFX §3.3.5.6 and §3.3.5.7 (SurfaceToCache and CacheToSurface copy pixels with SRCCOPY,
    // alpha included; §3.3.5.1 ignores only a codec's alpha)
    #[test]
    fn a_pasted_tile_keeps_its_alpha_when_the_alpha_codec_comes_later() {
        let mut c = Compositor::default();
        surface_with_translucent_pixel_cached(&mut c);
        c.create_surface(2, 2, 1, PixelFormat::XRgb);
        c.map_surface_to_window(2, 7, (2, 1), (2, 1));
        c.cache_to_surface(3, 2, &[Point { x: 0, y: 0 }]);
        c.apply_bitmap(2, &rect(1, 0, 2, 1), &[0x41, 0x51, 0x61, 0xFF]);
        c.apply_alpha(2, &rect(1, 0, 2, 1), &[0x4C, 0x41, 0x00, 0x00, 0xFF])
            .unwrap();
        c.end_frame();

        assert_eq!(alpha_at_origin(&c.drain_window_updates()), Some(0x80));
    }

    /// A copy from a surface with alpha brings that alpha along, before any Alpha codec command
    /// reaches the destination.
    // oracle: spec MS-RDPEGFX §3.3.5.5 (SurfaceToSurface copies pixels with SRCCOPY, alpha included; §3.3.5.1
    // ignores only a codec's alpha)
    #[test]
    fn a_copy_from_a_surface_with_alpha_keeps_its_alpha() {
        let mut c = Compositor::default();
        surface_with_translucent_pixel_cached(&mut c);
        c.create_surface(2, 2, 1, PixelFormat::XRgb);
        c.map_surface_to_window(2, 7, (2, 1), (2, 1));
        c.surface_to_surface(1, 2, &rect(0, 0, 1, 1), &[Point { x: 0, y: 0 }]);
        c.end_frame();

        assert_eq!(alpha_at_origin(&c.drain_window_updates()), Some(0x80));
    }

    /// A tile from the persistent cache whose every pixel is opaque leaves a window surface opaque,
    /// as before any Alpha codec command.
    // oracle: mutant every imported tile treated as carrying alpha
    #[test]
    fn an_opaque_imported_tile_pastes_without_alpha() {
        let mut c = Compositor::default();
        c.create_surface(2, 1, 1, PixelFormat::XRgb);
        c.map_surface_to_window(2, 7, (1, 1), (1, 1));
        assert!(c.import_cache_entry(4, 0, 1, 1, vec![0x10, 0x20, 0x30, 0xFF]));
        c.cache_to_surface(4, 2, &[Point { x: 0, y: 0 }]);
        c.apply_bitmap(2, &rect(0, 0, 1, 1), &[0x10, 0x20, 0x30, 0x00]);
        c.end_frame();
        assert_eq!(alpha_at_origin(&c.drain_window_updates()), Some(0xFF));
    }

    /// A tile from the persistent cache with a pixel that is not opaque carries alpha.
    // oracle: mutant no imported tile treated as carrying alpha
    #[test]
    fn a_translucent_imported_tile_pastes_its_alpha() {
        let mut c = Compositor::default();
        c.create_surface(2, 1, 1, PixelFormat::XRgb);
        c.map_surface_to_window(2, 7, (1, 1), (1, 1));
        assert!(c.import_cache_entry(5, 0, 1, 1, vec![0x10, 0x20, 0x30, 0x40]));
        c.cache_to_surface(5, 2, &[Point { x: 0, y: 0 }]);
        c.end_frame();
        assert_eq!(alpha_at_origin(&c.drain_window_updates()), Some(0x40));
    }

    /// An ARGB window surface shows nothing where the server drew nothing, and a color codec
    /// leaves its alpha alone; the Alpha codec shows the pixels it reaches. Windows draws only
    /// a band of the overlay it maps over the desktop while a window is dragged.
    #[test]
    fn an_argb_window_surface_shows_only_what_its_alpha_shows() {
        let mut c = Compositor::default();
        c.create_surface(1, 2, 1, PixelFormat::ARgb);
        c.map_surface_to_window(1, 7, (2, 1), (2, 1));
        c.end_frame();
        let updates = c.drain_window_updates();
        // oracle: mutant an ARGB surface that starts opaque (the spec leaves a new surface's contents open)
        assert_eq!(updates[0].data[3], 0, "nothing drawn, nothing shown");
        assert_eq!(updates[0].data[7], 0);

        c.apply_bitmap(1, &rect(0, 0, 2, 1), &[0x10, 0x20, 0x30, 0xFF, 0x40, 0x50, 0x60, 0xFF]);
        c.apply_alpha(1, &rect(0, 0, 1, 1), &[0x4C, 0x41, 0x00, 0x00, 0x80])
            .unwrap();
        c.end_frame();
        let updates = c.drain_window_updates();

        // oracle: spec MS-RDPEGFX §3.3.5.1 (only the Alpha codec updates a window-mapped surface's alpha)
        assert_eq!(
            updates.last().expect("a window update").data,
            [0x10, 0x20, 0x30, 0x80, 0x40, 0x50, 0x60, 0x00],
            "the Alpha codec's pixel shows, the color-only one stays transparent"
        );
    }

    // oracle: spec MS-RDPEGFX §§2.2.1.3, 3.2.5.4 and 3.3.5.4 (SolidFill uses the target pixel format).
    #[test]
    fn solid_fill_uses_the_created_pixel_format_even_after_an_alpha_update() {
        for (format, expected) in [(PixelFormat::ARgb, 0x40), (PixelFormat::XRgb, 0xFF)] {
            let mut c = Compositor::default();
            c.create_surface(1, 1, 1, format);
            c.map_surface_to_window(1, 7, (1, 1), (1, 1));
            c.apply_alpha(1, &rect(0, 0, 1, 1), &[0x4C, 0x41, 0x00, 0x00, 0x80])
                .unwrap();
            c.solid_fill(
                1,
                &Color {
                    r: 0x11,
                    g: 0x22,
                    b: 0x33,
                    xa: 0x40,
                },
                &[rect(0, 0, 1, 1)],
            );
            c.end_frame();
            let updates = c.drain_window_updates();
            assert_eq!(
                updates.last().expect("a window update").data,
                [0x11, 0x22, 0x33, expected]
            );
        }
    }

    /// An XRGB window surface stays opaque where the server drew nothing.
    // oracle: spec MS-RDPEGFX §2.2.1.4 (PIXEL_FORMAT_XRGB_8888 has no valid alpha)
    #[test]
    fn an_xrgb_window_surface_is_opaque_where_nothing_was_drawn() {
        let mut c = Compositor::default();
        c.create_surface(1, 1, 1, PixelFormat::XRgb);
        c.map_surface_to_window(1, 7, (1, 1), (1, 1));
        c.end_frame();

        assert_eq!(c.drain_window_updates()[0].data[3], 0xFF);
    }

    /// A copy from a surface without alpha, straight or through the cache, lands opaque on a
    /// window surface with alpha, whatever the source's alpha bytes held.
    // oracle: spec MS-RDPEGFX §2.2.1.4 (an XRGB pixel has no valid alpha, so it cannot make a pixel transparent)
    #[test]
    fn a_copy_without_alpha_lands_opaque() {
        let mut c = Compositor::default();
        c.create_surface(1, 1, 1, PixelFormat::XRgb);
        c.create_surface(2, 2, 1, PixelFormat::ARgb);
        c.map_surface_to_window(2, 7, (2, 1), (2, 1));
        c.surface_to_surface(1, 2, &rect(0, 0, 1, 1), &[Point { x: 0, y: 0 }]);
        c.surface_to_cache(1, 3, 0, &rect(0, 0, 1, 1));
        c.cache_to_surface(3, 2, &[Point { x: 1, y: 0 }]);
        c.end_frame();

        let updates = c.drain_window_updates();
        let pixels = &updates.last().expect("a window update").data;
        assert_eq!((pixels[3], pixels[7]), (0xFF, 0xFF));
    }

    /// A tile cached from a surface without alpha is saved opaque, so importing it back does not
    /// make it carry alpha.
    // oracle: spec MS-RDPEGFX §2.2.1.4 (an XRGB pixel has no valid alpha)
    #[test]
    fn a_saved_tile_without_alpha_imports_without_alpha() {
        let mut c = Compositor::default();
        c.create_surface(1, 2, 2, PixelFormat::XRgb);
        c.surface_to_cache(1, 3, 9, &rect(0, 0, 2, 2));
        let saved = c.cache_entries()[0].data.to_vec();

        let mut next = Compositor::default();
        assert!(next.import_cache_entry(3, 9, 2, 2, saved));
        next.create_surface(2, 2, 2, PixelFormat::XRgb);
        next.map_surface_to_window(2, 7, (2, 2), (2, 2));
        next.cache_to_surface(3, 2, &[Point { x: 0, y: 0 }]);
        next.end_frame();
        assert_eq!(alpha_at_origin(&next.drain_window_updates()), Some(0xFF));
    }

    /// An imported tile carries alpha exactly when one of its pixels is not opaque, for every
    /// alpha byte in either pixel of a two-pixel tile.
    // oracle: mutant an imported tile's alpha read from one pixel only, or from a threshold
    #[test]
    fn an_imported_tile_carries_alpha_for_any_pixel_that_is_not_opaque() {
        for pixel in 0..2 {
            for alpha in 0..=u8::MAX {
                let mut c = Compositor::default();
                c.create_surface(2, 2, 1, PixelFormat::XRgb);
                c.map_surface_to_window(2, 7, (2, 1), (2, 1));
                let mut data = vec![0x10, 0x20, 0x30, 0xFF, 0x40, 0x50, 0x60, 0xFF];
                data[pixel * BYTES_PER_PIXEL + 3] = alpha;
                assert!(c.import_cache_entry(1, 0, 2, 1, data));
                c.cache_to_surface(1, 2, &[Point { x: 0, y: 0 }]);
                c.end_frame();

                let updates = c.drain_window_updates();
                let pasted = updates[0].data[pixel * BYTES_PER_PIXEL + 3];
                assert_eq!(pasted, alpha, "pixel {pixel}, alpha {alpha}");
            }
        }
    }

    /// A mapped surface filled with a solid color drains one output update, in
    /// output coordinates, with the expected pixels.
    #[test]
    fn solid_fill_on_mapped_surface_drains_output() {
        let mut c = Compositor::default();
        c.reset(200, 100);
        c.create_surface(1, 64, 64, PixelFormat::XRgb);
        c.map_surface(1, 10, 20);
        // map made the (zeroed) surface visible; commit and discard that delta.
        c.end_frame();
        let _ = c.drain_output();

        c.solid_fill(
            1,
            &Color {
                b: 0x33,
                g: 0x22,
                r: 0x11,
                xa: 0,
            },
            &[rect(0, 0, 4, 2)],
        );
        c.end_frame();
        let updates = c.drain_output();

        assert_eq!(updates.len(), 1);
        let u = &updates[0];
        assert_eq!(
            (u.region.left, u.region.top, u.region.right, u.region.bottom),
            (10, 20, 14, 22)
        );
        assert_eq!(u.data.len(), 4 * 2 * BYTES_PER_PIXEL);
        assert_eq!(&u.data[0..4], &[0x11, 0x22, 0x33, 0xFF]);
    }

    #[test]
    fn scaled_surface_materializes_nearest_neighbor_pixels_and_dirty_bounds() {
        let mut c = Compositor::default();
        c.reset(10, 10);
        c.create_surface(1, 2, 2, PixelFormat::XRgb);
        c.apply_bitmap(
            1,
            &rect(0, 0, 2, 2),
            &[
                0x10, 0x11, 0x12, 0xFF, 0x20, 0x21, 0x22, 0xFF, 0x30, 0x31, 0x32, 0xFF, 0x40, 0x41, 0x42, 0xFF,
            ],
        );
        c.end_frame();

        c.map_surface_scaled(1, 4, 3, 3, 3);
        c.end_frame();
        let updates = c.drain_output();
        assert_eq!(updates.len(), 1);
        assert_eq!(updates[0].region, rect(4, 3, 7, 6));
        assert_eq!(
            updates[0].data,
            [
                0x10, 0x11, 0x12, 0xFF, 0x10, 0x11, 0x12, 0xFF, 0x20, 0x21, 0x22, 0xFF, 0x10, 0x11, 0x12, 0xFF, 0x10,
                0x11, 0x12, 0xFF, 0x20, 0x21, 0x22, 0xFF, 0x30, 0x31, 0x32, 0xFF, 0x30, 0x31, 0x32, 0xFF, 0x40, 0x41,
                0x42, 0xFF,
            ]
        );

        c.solid_fill(
            1,
            &Color {
                b: 0x53,
                g: 0x52,
                r: 0x51,
                xa: 0,
            },
            &[rect(1, 1, 2, 2)],
        );
        c.end_frame();
        let updates = c.drain_output();
        assert_eq!(updates.len(), 1);
        assert_eq!(updates[0].region, rect(6, 5, 7, 6));
        assert_eq!(updates[0].data, [0x51, 0x52, 0x53, 0xFF]);
    }

    #[test]
    fn scaled_mapping_clips_without_discarding_other_output() {
        let mut c = Compositor::default();
        c.reset(8, 8);
        c.create_surface(1, 2, 2, PixelFormat::XRgb);
        c.create_surface(2, 1, 1, PixelFormat::XRgb);
        c.map_surface(2, 0, 0);
        c.end_frame();
        c.map_surface_scaled(1, 6, 5, 3, 3);
        c.end_frame();

        let updates = c.drain_output();
        assert_eq!(updates.len(), 2);
        assert_eq!(updates[0].region, rect(0, 0, 1, 1));
        assert_eq!(updates[1].region, rect(6, 5, 8, 8));
    }

    #[test]
    fn oversized_scaled_mapping_preserves_the_wire_scale_factor() {
        let mut c = Compositor::default();
        c.reset(u32::from(u16::MAX), 1);
        c.create_surface(1, 2, 1, PixelFormat::XRgb);
        c.apply_bitmap(1, &rect(0, 0, 2, 1), &[0x10, 0x11, 0x12, 0xFF, 0x20, 0x21, 0x22, 0xFF]);
        c.end_frame();

        c.map_surface_scaled(1, 0, 0, u32::MAX, 1);
        c.end_frame();
        let updates = c.drain_output();

        assert_eq!(updates.len(), 1);
        assert_eq!(updates[0].region, rect(0, 0, u16::MAX, 1));
        assert_eq!(&updates[0].data[0..4], &[0x10, 0x11, 0x12, 0xFF]);
        assert_eq!(
            &updates[0].data[updates[0].data.len() - BYTES_PER_PIXEL..],
            &[0x10, 0x11, 0x12, 0xFF]
        );
    }

    #[test]
    fn zero_scale_mapping_produces_no_output() {
        let mut c = Compositor::default();
        c.reset(8, 8);
        c.create_surface(1, 2, 2, PixelFormat::XRgb);
        c.map_surface_scaled(1, 0, 0, 0, 2);
        c.end_frame();

        assert!(c.drain_output().is_empty());
    }

    /// Deltas only become drainable after `EndFrame`.
    #[test]
    fn frame_is_atomic() {
        let mut c = Compositor::default();
        c.reset(200, 100);
        c.create_surface(1, 16, 16, PixelFormat::XRgb);
        c.map_surface(1, 0, 0);
        c.end_frame();
        let _ = c.drain_output();

        c.solid_fill(
            1,
            &Color {
                b: 1,
                g: 2,
                r: 3,
                xa: 0,
            },
            &[rect(0, 0, 8, 8)],
        );
        // Not committed yet.
        assert!(c.drain_output().is_empty());
        c.end_frame();
        assert_eq!(c.drain_output().len(), 1);
    }

    /// An unmapped surface produces no output.
    #[test]
    fn unmapped_surface_produces_no_output() {
        let mut c = Compositor::default();
        c.reset(200, 100);
        c.create_surface(1, 16, 16, PixelFormat::XRgb);
        c.solid_fill(
            1,
            &Color {
                b: 1,
                g: 2,
                r: 3,
                xa: 0,
            },
            &[rect(0, 0, 8, 8)],
        );
        c.end_frame();
        assert!(c.drain_output().is_empty());
    }

    /// `apply_bitmap` writes into the surface and drains the mapped region.
    #[test]
    fn apply_bitmap_composites_and_drains() {
        let mut c = Compositor::default();
        c.reset(64, 64);
        c.create_surface(1, 32, 32, PixelFormat::XRgb);
        c.map_surface(1, 0, 0);
        c.end_frame();
        let _ = c.drain_output();

        let px = vec![0xAAu8; 2 * 2 * BYTES_PER_PIXEL];
        c.apply_bitmap(1, &rect(4, 4, 6, 6), &px);
        c.end_frame();
        let updates = c.drain_output();
        assert_eq!(updates.len(), 1);
        assert_eq!(
            (
                updates[0].region.left,
                updates[0].region.top,
                updates[0].region.right,
                updates[0].region.bottom
            ),
            (4, 4, 6, 6)
        );
        assert_eq!(&updates[0].data[0..4], &[0xAA, 0xAA, 0xAA, 0xAA]);
    }

    /// A cache round-trip (surface -> cache -> other surface) reproduces the pixels.
    #[test]
    fn cache_round_trip() {
        let mut c = Compositor::default();
        c.reset(128, 128);
        c.create_surface(1, 16, 16, PixelFormat::XRgb);
        c.create_surface(2, 16, 16, PixelFormat::XRgb);
        c.map_surface(2, 0, 0);
        c.end_frame();
        let _ = c.drain_output();

        c.solid_fill(
            1,
            &Color {
                b: 0x10,
                g: 0x20,
                r: 0x30,
                xa: 0,
            },
            &[rect(0, 0, 8, 8)],
        );
        c.surface_to_cache(1, 7, 0, &rect(0, 0, 8, 8));
        c.cache_to_surface(7, 2, &[Point { x: 2, y: 2 }]);
        c.end_frame();

        let updates = c.drain_output();
        // One update on surface 2 (surface 1 is unmapped, so its fill drained nothing).
        assert_eq!(updates.len(), 1);
        let u = &updates[0];
        assert_eq!(
            (u.region.left, u.region.top, u.region.right, u.region.bottom),
            (2, 2, 10, 10)
        );
        assert_eq!(&u.data[0..4], &[0x30, 0x20, 0x10, 0xFF]);
    }

    /// A destination rectangle larger than the surface is clipped, not panicked.
    #[test]
    fn oversized_rect_is_clipped() {
        let mut c = Compositor::default();
        c.reset(64, 64);
        c.create_surface(1, 8, 8, PixelFormat::XRgb);
        c.map_surface(1, 0, 0);
        c.end_frame();
        let _ = c.drain_output();

        c.solid_fill(
            1,
            &Color {
                b: 1,
                g: 2,
                r: 3,
                xa: 0,
            },
            &[rect(0, 0, 1000, 1000)],
        );
        c.end_frame();
        let updates = c.drain_output();
        assert_eq!(updates.len(), 1);
        // Clipped to the 8x8 surface.
        assert_eq!((updates[0].region.right, updates[0].region.bottom), (8, 8));
    }

    /// A surface outlives `ResetGraphics`, mapping and all: only its `DeleteSurface` removes it.
    // oracle: spec MS-RDPEGFX §3.3.5.14 - a reset only resizes the Graphics Output Buffer
    // oracle: reference FreeRDP/FreeRDP@23aa571c67f5:libfreerdp/gdi/gfx.c gdi_ResetGraphics keeps every surface
    #[test]
    fn a_surface_outlives_a_reset() {
        let mut c = Compositor::default();
        c.reset(64, 64);
        c.create_surface(1, 16, 16, PixelFormat::XRgb);
        c.map_surface(1, 0, 0);
        c.end_frame();
        let _ = c.drain_output();
        c.reset(32, 32);

        c.solid_fill(
            1,
            &Color {
                b: 1,
                g: 2,
                r: 3,
                xa: 0,
            },
            &[rect(0, 0, 8, 8)],
        );
        c.end_frame();
        let updates = c.drain_output();
        assert_eq!(updates.len(), 1, "the kept surface still draws into the output");

        c.delete_surface(1);
        c.solid_fill(
            1,
            &Color {
                b: 1,
                g: 2,
                r: 3,
                xa: 0,
            },
            &[rect(0, 0, 8, 8)],
        );
        c.end_frame();
        assert!(c.drain_output().is_empty(), "a deleted surface draws nothing");
    }

    /// A window update committed before `ResetGraphics` is still drained after it: it is drawn into
    /// its window, which the new output size does not change.
    // oracle: spec MS-RDPEGFX §3.3.5.14 (a reset resizes only the Graphics Output Buffer)
    #[test]
    fn a_reset_keeps_window_updates_not_yet_drained() {
        let mut c = Compositor::default();
        c.create_surface(1, 1, 1, PixelFormat::XRgb);
        c.map_surface_to_window(1, 7, (1, 1), (1, 1));
        c.end_frame();
        let _ = c.drain_window_updates();

        c.apply_bitmap(1, &rect(0, 0, 1, 1), &[0x10, 0x20, 0x30, 0xFF]);
        c.end_frame();
        c.reset(32, 32);

        let updates = c.drain_window_updates();
        assert_eq!(updates.len(), 1);
        assert_eq!(updates[0].window_id, 7);
    }

    // oracle: mutant a reset that drops a kept window update's charge, or a drain that leaves it
    #[test]
    fn a_window_update_a_reset_keeps_stays_charged_until_drained() {
        let mut c = Compositor::default();
        c.create_surface(1, 1, 1, PixelFormat::XRgb);
        c.map_surface_to_window(1, 7, (1, 1), (1, 1));
        c.end_frame();
        let _ = c.drain_window_updates();
        let surface_bytes = c.allocated_bytes;

        c.apply_bitmap(1, &rect(0, 0, 1, 1), &[0x10, 0x20, 0x30, 0xFF]);
        c.end_frame();
        let charged = c.allocated_bytes;
        assert!(surface_bytes < charged);
        c.reset(32, 32);
        assert_eq!(c.allocated_bytes, charged, "the reset kept the update's charge");

        let _ = c.drain_window_updates();
        assert_eq!(c.allocated_bytes, surface_bytes, "the drain released it");
    }

    // oracle: mutant a reset that drops a reservation its owner still holds
    #[test]
    fn a_reset_keeps_a_reservation_charged_until_its_release() {
        let mut c = Compositor::default();
        c.create_surface(1, 1, 1, PixelFormat::XRgb);
        let surface_bytes = c.allocated_bytes;
        assert!(c.reserve_for_surface(1, 16));

        c.reset(32, 32);
        assert_eq!(c.allocated_bytes, surface_bytes + 16);

        c.release_reservation(16);
        assert_eq!(c.allocated_bytes, surface_bytes);
    }

    /// The surfaces a reset keeps stay charged, so a reset cannot reopen the budget for more.
    // oracle: mutant a reset that releases the charges of the surfaces it keeps
    #[test]
    fn a_reset_keeps_charging_the_surfaces_it_keeps() {
        const EDGE: u16 = 4096; // 4096 * 4096 * 4 == 64 MiB
        let per_surface = usize::from(EDGE) * usize::from(EDGE) * BYTES_PER_PIXEL;
        let fit = u16::try_from(MAX_COMPOSITOR_BYTES / per_surface).unwrap();

        let mut c = Compositor::default();
        c.reset(1920, 1080);
        for id in 0..fit {
            c.create_surface(id, EDGE, EDGE, PixelFormat::XRgb);
        }
        c.reset(1280, 720);

        assert_eq!(c.allocated_bytes, usize::from(fit) * per_surface);
        c.create_surface(fit, EDGE, EDGE, PixelFormat::XRgb);
        assert!(!c.has_surface(fit), "the surface crossing the budget is still refused");
    }

    /// A `SurfaceToSurface` source rectangle larger than the source surface is
    /// clamped to it, so the copied tile is bounded (no oversized allocation).
    #[test]
    fn oversized_source_rect_is_clamped_to_source() {
        let mut c = Compositor::default();
        c.reset(128, 128);
        c.create_surface(1, 8, 8, PixelFormat::XRgb);
        c.create_surface(2, 64, 64, PixelFormat::XRgb);
        c.map_surface(2, 0, 0);
        c.end_frame();
        let _ = c.drain_output();

        // Source rectangle wildly exceeds surface 1 (8x8); it must clamp to 8x8.
        c.surface_to_surface(1, 2, &rect(0, 0, 60000, 60000), &[Point { x: 0, y: 0 }]);
        c.end_frame();
        let updates = c.drain_output();
        assert_eq!(updates.len(), 1);
        assert_eq!((updates[0].region.right, updates[0].region.bottom), (8, 8));
        assert_eq!(updates[0].data.len(), 8 * 8 * BYTES_PER_PIXEL);
    }

    /// A single surface at the per-edge limit is 1 GiB, which the aggregate budget
    /// must refuse outright. The edge limit alone never did.
    #[test]
    fn a_surface_larger_than_the_budget_is_refused() {
        let mut c = Compositor::default();
        c.reset(1920, 1080);
        c.create_surface(1, MAX_SURFACE_DIM, MAX_SURFACE_DIM, PixelFormat::XRgb);

        assert!(c.surfaces.is_empty(), "a 1 GiB surface must not be allocated");
        assert_eq!(c.allocated_bytes, 0);
    }

    /// Surfaces that each fit are still refused once their total would not.
    /// Bounding one allocation is not the property that matters when the peer
    /// chooses how many to ask for.
    #[test]
    fn surfaces_are_refused_once_the_total_would_exceed_the_budget() {
        const EDGE: u16 = 4096; // 4096 * 4096 * 4 == 64 MiB
        let per_surface = usize::from(EDGE) * usize::from(EDGE) * BYTES_PER_PIXEL;
        let fit = MAX_COMPOSITOR_BYTES / per_surface;

        let mut c = Compositor::default();
        c.reset(1920, 1080);

        for id in 0..u16::try_from(fit).unwrap() {
            c.create_surface(id, EDGE, EDGE, PixelFormat::XRgb);
        }
        assert_eq!(c.surfaces.len(), fit, "every surface within budget must be allocated");

        c.create_surface(u16::try_from(fit).unwrap(), EDGE, EDGE, PixelFormat::XRgb);
        assert_eq!(c.surfaces.len(), fit, "the surface crossing the budget must be refused");
        assert!(c.allocated_bytes <= MAX_COMPOSITOR_BYTES);
    }

    /// Deleting a surface returns its bytes, so the budget is a live figure rather
    /// than a high-water mark that permanently poisons the session.
    #[test]
    fn deleting_a_surface_releases_its_charge() {
        const EDGE: u16 = 4096;
        let mut c = Compositor::default();
        c.reset(1920, 1080);

        c.create_surface(1, EDGE, EDGE, PixelFormat::XRgb);
        let charged = c.allocated_bytes;
        assert!(charged > 0);

        c.delete_surface(1);
        assert_eq!(c.allocated_bytes, 0, "the charge must be released on delete");

        // And the freed budget is usable again.
        c.create_surface(2, EDGE, EDGE, PixelFormat::XRgb);
        assert_eq!(c.allocated_bytes, charged);
    }

    /// `BTreeMap::insert` drops whatever was under the id, so re-creating a surface
    /// must not charge twice for one slot. Without the release this leaks budget
    /// until the compositor refuses everything.
    #[test]
    fn recreating_a_surface_does_not_double_charge() {
        const EDGE: u16 = 4096;
        let mut c = Compositor::default();
        c.reset(1920, 1080);

        c.create_surface(1, EDGE, EDGE, PixelFormat::XRgb);
        let once = c.allocated_bytes;

        for _ in 0..8 {
            c.create_surface(1, EDGE, EDGE, PixelFormat::XRgb);
        }

        assert_eq!(c.allocated_bytes, once, "re-creating one id must not accumulate charge");
        assert_eq!(c.surfaces.len(), 1);
    }

    /// `ResetGraphics` keeps the surfaces and the cache, and so their charges.
    // oracle: spec MS-RDPEGFX §3.3.5.14 (what the reset keeps: it resizes only the Graphics Output Buffer)
    // oracle: mutant a reset that releases the kept surfaces' or the cache's charge (the charge assertions)
    #[test]
    fn reset_keeps_the_surface_and_cache_charges() {
        const EDGE: u16 = 4096;
        let per_surface = usize::from(EDGE) * usize::from(EDGE) * BYTES_PER_PIXEL;
        let mut c = Compositor::default();
        c.reset(1920, 1080);
        c.create_surface(1, EDGE, EDGE, PixelFormat::XRgb);
        c.create_surface(2, EDGE, EDGE, PixelFormat::XRgb);

        c.reset(1920, 1080);
        assert_eq!(c.allocated_bytes, 2 * per_surface, "the kept surfaces stay charged");
        c.delete_surface(1);
        c.delete_surface(2);
        assert_eq!(c.allocated_bytes, 0, "deleting them releases the charge");

        c.create_surface(1, 16, 16, PixelFormat::XRgb);
        c.map_surface(1, 0, 0);
        c.surface_to_cache(1, 7, 0, &rect(0, 0, 16, 16));
        c.end_frame();
        let _ = c.drain_output();
        let cached = c.cache[&7].data.len();
        assert!(cached > 0);

        c.reset(1920, 1080);
        assert_eq!(c.cache.len(), 1, "reset keeps the bitmap cache");
        assert_eq!(c.cached_bytes, cached, "the cache stays charged");
        assert_eq!(
            c.allocated_bytes,
            16 * 16 * BYTES_PER_PIXEL,
            "the kept surface stays charged"
        );

        // The kept tile is still usable on a surface created after the reset.
        c.create_surface(2, 16, 16, PixelFormat::XRgb);
        c.map_surface(2, 0, 0);
        c.cache_to_surface(7, 2, &[Point { x: 0, y: 0 }]);
        c.end_frame();
        assert_eq!(
            c.drain_output().len(),
            1,
            "a cache paste after the reset still produces output"
        );
    }

    /// A desktop resize keeps every tile: the server pastes them into the surfaces it creates
    /// after it, and does not upload them again.
    // oracle: mutant a reset that drops a cache over the 16 MB of `SMALL_CACHE`
    #[test]
    fn reset_keeps_a_cache_over_the_small_cache_cap() {
        const EDGE: u16 = 2048; // 16 MiB per surface, and per full-surface tile
        let mut c = Compositor::default();
        c.reset(1920, 1080);
        c.create_surface(1, EDGE, EDGE, PixelFormat::XRgb);
        for slot in 0..2 {
            c.surface_to_cache(1, slot, 0, &rect(0, 0, EDGE, EDGE));
        }
        c.reset(1920, 1080);
        assert_eq!(c.cache.len(), 2);
    }

    /// Cache slots are a second allocation pool keyed by `u16`, which holds no more than a server
    /// can use, whatever the surfaces take.
    // oracle: spec MS-RDPEGFX §3.3.1.4
    #[test]
    fn cache_entries_are_refused_once_the_cache_is_full() {
        const EDGE: u16 = 2048; // 16 MiB per surface, and per full-surface tile
        let mut c = Compositor::default();
        c.reset(1920, 1080);
        c.create_surface(1, EDGE, EDGE, PixelFormat::XRgb);
        let after_surface = c.allocated_bytes;
        let slots_that_fit = CACHE_BYTES / after_surface;

        for slot in 0..u16::try_from(slots_that_fit).unwrap() + 2 {
            c.surface_to_cache(1, slot, 0, &rect(0, 0, EDGE, EDGE));
        }
        assert_eq!(c.cache.len(), slots_that_fit, "the tiles past the cap must be refused");
        assert!(c.cached_bytes <= CACHE_BYTES);
        assert_eq!(c.allocated_bytes, after_surface, "tiles take nothing from the surfaces");
    }

    /// What a consumer shows of window 7 after painting `updates`, `width` pixels wide.
    fn paint_window(shown: &mut [u8], width: u16, updates: &[WindowUpdate]) {
        for update in updates {
            let r = &update.region;
            let row_bytes = usize::from(r.right - r.left) * BYTES_PER_PIXEL;
            for (row, y) in update.data.chunks_exact(row_bytes).zip(r.top..r.bottom) {
                let start = (usize::from(y) * usize::from(width) + usize::from(r.left)) * BYTES_PER_PIXEL;
                shown[start..start + row_bytes].copy_from_slice(row);
            }
        }
    }

    const GRAY: Color = Color {
        b: 0x20,
        g: 0x20,
        r: 0x20,
        xa: 0,
    };

    /// Windows sends a tile that repeats, such as a plain background, once and pastes it from
    /// then on. A tile that is not kept leaves every later paste of it black.
    // oracle: mutant the cache charged against the budget of the surfaces
    #[test]
    fn repeated_tiles_arrive_while_surfaces_fill_the_budget() {
        let mut c = Compositor::default();
        c.create_surface(1, 128, 64, PixelFormat::XRgb);
        c.map_surface_to_window(1, 7, (128, 64), (128, 64));
        c.end_frame();
        let _ = c.drain_window_updates();
        // Room for what the window shows, but not for a tile too.
        let room = 128 * 64 * BYTES_PER_PIXEL + 4 * size_of::<DirtyRegion>();
        assert!(c.reserve_for_surface(1, MAX_COMPOSITOR_BYTES - c.allocated_bytes - room));
        let filler = room - 64 * 64 * BYTES_PER_PIXEL + 1;
        assert!(c.reserve_for_surface(1, filler));
        c.solid_fill(1, &GRAY, &[rect(0, 0, 64, 64)]);
        c.surface_to_cache(1, 3, 0, &rect(0, 0, 64, 64));
        c.release_reservation(filler);
        c.cache_to_surface(3, 1, &[Point { x: 64, y: 0 }]);
        c.end_frame();

        let mut shown = vec![0; 128 * 64 * BYTES_PER_PIXEL];
        paint_window(&mut shown, 128, &c.drain_window_updates());
        assert!(shown.chunks_exact(4).all(|pixel| pixel == [0x20, 0x20, 0x20, 0xFF]));
    }

    /// A paint that does not fit is late, not lost: the server does not send it again.
    // oracle: mutant forgetting a refused window paint
    #[test]
    fn a_window_paint_over_the_budget_arrives_once_there_is_room() {
        let mut c = Compositor::default();
        c.create_surface(1, 64, 64, PixelFormat::XRgb);
        c.map_surface_to_window(1, 7, (64, 64), (64, 64));
        c.end_frame();
        let _ = c.drain_window_updates();
        let filler = MAX_COMPOSITOR_BYTES - c.allocated_bytes - size_of::<DirtyRegion>();
        assert!(c.reserve_for_surface(1, filler));
        c.solid_fill(1, &GRAY, &[rect(0, 0, 64, 64)]);
        c.end_frame();
        let mut shown = vec![0; 64 * 64 * BYTES_PER_PIXEL];
        paint_window(&mut shown, 64, &c.drain_window_updates());
        assert!(c.allocated_bytes <= MAX_COMPOSITOR_BYTES);

        c.release_reservation(filler);
        paint_window(&mut shown, 64, &c.drain_window_updates());
        assert!(shown.chunks_exact(4).all(|pixel| pixel == [0x20, 0x20, 0x20, 0xFF]));
        assert!(c.drain_window_updates().is_empty(), "it arrives once");
        assert_eq!(c.allocated_bytes, 64 * 64 * BYTES_PER_PIXEL);
    }

    /// A window that missed a paint while the budget was full, and the reservation that filled it.
    fn window_with_a_missed_paint(width: u16, height: u16) -> (Compositor, usize) {
        let mut c = Compositor::default();
        c.create_surface(1, width, height, PixelFormat::XRgb);
        let size = (u32::from(width), u32::from(height));
        c.map_surface_to_window(1, 7, size, size);
        c.end_frame();
        let _ = c.drain_window_updates();
        let filler = MAX_COMPOSITOR_BYTES - c.allocated_bytes - size_of::<DirtyRegion>();
        assert!(c.reserve_for_surface(1, filler));
        c.solid_fill(1, &GRAY, &[rect(0, 0, width, height)]);
        c.end_frame();
        assert!(c.drain_window_updates().is_empty());
        (c, filler)
    }

    /// A gray picture, 512 pixels wide.
    #[derive(Debug)]
    struct Gray(u16);

    impl SharedPicture for Gray {
        fn width(&self) -> u16 {
            512
        }

        fn height(&self) -> u16 {
            self.0
        }

        fn allocated_bytes(&self) -> usize {
            512 * usize::from(self.0) * 3 / 2
        }

        fn read(&self, read: &mut dyn FnMut(Yuv420View<'_>)) {
            let pixels = 512 * usize::from(self.0);
            let (luma, chroma) = (vec![0x80; pixels], vec![0x80; pixels / 4]);
            let picture = crate::decode::Yuv420Frame::new(512, self.0, luma, 512, chroma.clone(), chroma, 256);
            read(picture.expect("the planes fit").view());
        }

        fn as_any(&self) -> &dyn core::any::Any {
            self
        }
    }

    // oracle: mutant a picture keeps the alpha of a window that waits for a new one
    #[test]
    fn a_picture_does_not_pass_a_missed_paint() {
        const PART: usize = 512 * 256 * BYTES_PER_PIXEL;
        let mut c = Compositor::default();
        c.set_window_pictures(true);
        c.create_surface(1, 512, 512, PixelFormat::ARgb);
        c.map_surface_to_window(1, 7, (512, 512), (512, 512));
        c.end_frame();
        let _ = c.drain_window_updates();
        // Enough for the picture, but not for the paint before it.
        let filler = MAX_COMPOSITOR_BYTES - c.allocated_bytes - PART - 4 * size_of::<DirtyRegion>();
        assert!(c.reserve_for_surface(1, filler));
        let part = [rect(0, 0, 512, 256)];
        let picture: Arc<dyn SharedPicture> = Arc::new(Gray(512));

        let opaque = Color { xa: 0xFF, ..GRAY };
        c.solid_fill(1, &opaque, &[rect(0, 0, 512, 512)]);
        assert!(c.defer_picture(1, &part, &picture));
        c.end_frame();

        assert!(!c.takes_pictures(1, &part), "until the window has its paint");
        c.release_reservation(filler);
        let updates = c.drain_window_updates();
        assert!(updates.iter().all(|update| update.picture.is_none()));
        let mut shown = vec![0; 512 * 512 * BYTES_PER_PIXEL];
        paint_window(&mut shown, 512, &updates);
        let (top, bottom) = shown.split_at(PART);
        assert!(top.chunks_exact(4).all(|pixel| pixel == [0x80, 0x80, 0x80, 0xFF]));
        assert!(bottom.chunks_exact(4).all(|pixel| pixel == [0x20, 0x20, 0x20, 0xFF]));
        assert!(c.takes_pictures(1, &part));
    }

    // oracle: mutant what a surface draws outside of its mapped area marks the window
    #[test]
    fn a_hidden_paint_of_the_previous_surface_leaves_pictures_alone() {
        let mut c = Compositor::default();
        c.set_window_pictures(true);
        for id in [1, 2] {
            c.create_surface(id, 512, 512, PixelFormat::XRgb);
        }
        // Another size than the next mapping, where a visible paint would mark the whole window.
        c.map_surface_to_window(1, 7, (500, 500), (400, 400));
        c.map_surface_to_window(2, 7, (512, 512), (512, 512));
        c.end_frame();
        let _ = c.drain_window_updates();
        let everything = [rect(0, 0, 512, 512)];
        let picture: Arc<dyn SharedPicture> = Arc::new(Gray(512));

        assert!(c.defer_picture(2, &everything, &picture));
        c.solid_fill(1, &GRAY, &[rect(500, 0, 512, 512)]);
        c.end_frame();

        let updates = c.drain_window_updates();
        assert_eq!(updates.iter().filter(|update| update.picture.is_some()).count(), 1);
        assert!(c.takes_pictures(2, &everything));
        c.solid_fill(1, &GRAY, &[rect(490, 0, 512, 512)]);
        assert!(!c.takes_pictures(2, &everything), "a part of it is visible");
    }

    // oracle: mutant one picture that does not fit holds back those before it
    #[test]
    fn a_refused_picture_leaves_the_ones_before_it_alone() {
        let mut c = Compositor::default();
        c.set_window_pictures(true);
        c.create_surface(1, 512, 1024, PixelFormat::XRgb);
        c.map_surface_to_window(1, 7, (512, 1024), (512, 1024));
        c.end_frame();
        let _ = c.drain_window_updates();
        let (small, large) = (rect(0, 0, 512, 256), rect(0, 256, 512, 1024));
        let first: Arc<dyn SharedPicture> = Arc::new(Gray(512));
        let second: Arc<dyn SharedPicture> = Arc::new(Gray(1024));
        let filler = MAX_COMPOSITOR_BYTES - c.allocated_bytes - 512 * 512 * BYTES_PER_PIXEL;
        assert!(c.reserve_for_surface(1, filler));

        assert!(c.defer_picture(1, core::slice::from_ref(&small), &first));
        assert!(c.defer_picture(1, &[large], &second));
        c.end_frame();
        let updates = c.take_window_updates();
        assert_eq!(updates.len(), 1);
        assert!(updates[0].picture.is_some() && updates[0].region == small);

        c.release_reservation(filler);
        let late = c.drain_window_updates();
        assert!(
            late.iter()
                .all(|update| update.picture.is_none() && 256 <= update.region.top)
        );
        let bytes = late.iter().map(|update| update.data.len()).sum::<usize>();
        assert_eq!(bytes, 512 * 768 * BYTES_PER_PIXEL);
    }

    // oracle: mutant a queue of pictures for a tiny window is free
    #[test]
    fn a_picture_that_shrinks_to_a_pixel_still_costs_its_update() {
        let mut c = Compositor::default();
        c.set_window_pictures(true);
        c.create_surface(1, 512, 512, PixelFormat::XRgb);
        c.map_surface_to_window(1, 7, (512, 512), (1, 1));
        c.end_frame();
        let _ = c.drain_window_updates();
        let before = c.allocated_bytes;
        let picture: Arc<dyn SharedPicture> = Arc::new(Gray(512));

        assert!(c.defer_picture(1, &[rect(0, 0, 512, 512)], &picture));
        c.end_frame();

        assert!(before + size_of::<WindowUpdate>() < c.allocated_bytes);
        assert_eq!(c.drain_window_updates().len(), 1);
        assert_eq!(c.allocated_bytes, before);
    }

    // oracle: mutant retrying only the whole window, which never fits
    #[test]
    fn a_missed_paint_arrives_in_parts_if_the_window_does_not_fit() {
        const ROW: usize = 64 * BYTES_PER_PIXEL;
        let (mut c, filler) = window_with_a_missed_paint(64, 512);
        assert!(c.has_late_paints());
        // The descriptor of the refused paint is free again, but that is less than a row.
        c.release_reservation(5 * ROW);
        let mut shown = vec![0; 512 * ROW];
        let mut calls = 0;
        while c.has_late_paints() {
            let updates = c.drain_window_updates();
            let bytes: usize = updates.iter().map(|update| update.data.len()).sum();
            assert!(
                (ROW..=5 * ROW + size_of::<DirtyRegion>()).contains(&bytes),
                "{bytes} bytes"
            );
            paint_window(&mut shown, 64, &updates);
            calls += 1;
        }
        assert!((103..512).contains(&calls), "{calls} calls");
        assert!(shown.chunks_exact(4).all(|pixel| pixel == [0x20, 0x20, 0x20, 0xFF]));
        assert!(c.drain_window_updates().is_empty());
        c.release_reservation(filler - 5 * ROW);
        assert_eq!(c.allocated_bytes, 512 * ROW);
    }

    // oracle: mutant painting the surface that a window had before over its new one
    #[test]
    fn a_missed_paint_is_not_for_a_window_with_a_new_surface() {
        let (mut c, filler) = window_with_a_missed_paint(8, 8);
        // Another one that is not complete yet, and could not be recorded either.
        assert!(c.reserve_for_surface(1, MAX_COMPOSITOR_BYTES - c.allocated_bytes));
        c.solid_fill(1, &GRAY, &[rect(0, 0, 8, 8)]);
        c.release_reservation(filler);
        c.create_surface(2, 8, 8, PixelFormat::XRgb);
        c.map_surface_to_window(2, 7, (8, 8), (8, 8));
        c.end_frame();
        assert!(!c.has_late_paints());
        let mut shown = vec![1; 8 * 8 * BYTES_PER_PIXEL];
        paint_window(&mut shown, 8, &c.drain_window_updates());
        assert!(shown.chunks_exact(4).all(|pixel| pixel == [0, 0, 0, 0xFF]));
    }

    // oracle: mutant painting only what changed since the last drain
    #[test]
    fn a_window_can_be_painted_again() {
        let mut c = Compositor::default();
        c.create_surface(1, 8, 8, PixelFormat::XRgb);
        c.map_surface_to_window(1, 7, (8, 8), (8, 8));
        c.solid_fill(1, &GRAY, &[rect(0, 0, 8, 8)]);
        c.end_frame();
        let _ = c.drain_window_updates();
        assert!(c.repaint_window(7));
        // Not between the commands of a frame.
        c.solid_fill(1, &GRAY, &[rect(0, 0, 1, 1)]);
        assert!(c.drain_window_updates().is_empty());
        c.end_frame();
        let mut shown = vec![0; 8 * 8 * BYTES_PER_PIXEL];
        paint_window(&mut shown, 8, &c.drain_window_updates());
        assert!(shown.chunks_exact(4).all(|pixel| pixel == [0x20, 0x20, 0x20, 0xFF]));
        assert!(!c.repaint_window(8), "it has no surface");
        c.delete_surface(1);
        assert!(!c.repaint_window(7));
    }

    // oracle: mutant keeping an owner for each window that a surface ever had
    #[test]
    fn a_surface_owns_one_window_at_a_time() {
        let mut c = Compositor::default();
        c.create_surface(1, 1, 1, PixelFormat::XRgb);
        for window_id in 0..100 {
            c.map_surface_to_window(1, window_id, (1, 1), (1, 1));
        }
        assert_eq!(c.owners.len(), 1);
        c.map_surface(1, 0, 0);
        assert!(c.owners.is_empty());
    }

    // oracle: mutant forgetting a write whose region could not be recorded, or showing it before EndFrame
    #[test]
    fn an_unrecorded_write_arrives_after_its_frame() {
        let (mut c, filler) = window_with_a_missed_paint(8, 8);
        assert!(c.reserve_for_surface(1, MAX_COMPOSITOR_BYTES - c.allocated_bytes));
        let white = Color {
            b: 0xFF,
            g: 0xFF,
            r: 0xFF,
            xa: 0,
        };
        c.solid_fill(1, &white, &[rect(0, 0, 8, 8)]);
        assert!(c.frame.is_empty(), "there was no room to record it");
        c.release_reservation(filler);
        assert!(c.drain_window_updates().is_empty(), "the frame is not complete");
        c.end_frame();
        let mut shown = vec![0; 8 * 8 * BYTES_PER_PIXEL];
        paint_window(&mut shown, 8, &c.drain_window_updates());
        assert!(shown.iter().all(|&byte| byte == 0xFF));
    }

    /// The cache twin of the surface double-charge: repeatedly caching into one slot
    /// replaces the tile, so it must not accumulate charge.
    #[test]
    fn recaching_into_one_slot_does_not_double_charge() {
        const EDGE: u16 = 2048;
        let mut c = Compositor::default();
        c.reset(1920, 1080);
        c.create_surface(1, EDGE, EDGE, PixelFormat::XRgb);

        c.surface_to_cache(1, 7, 0, &rect(0, 0, EDGE, EDGE));
        let once = c.cached_bytes;

        for _ in 0..8 {
            c.surface_to_cache(1, 7, 0, &rect(0, 0, EDGE, EDGE));
        }

        assert_eq!(c.cached_bytes, once, "one slot must hold one charge");
        assert_eq!(c.cache.len(), 1);
    }

    /// Evicting a slot returns its bytes, so a session that cycles the cache does not
    /// ratchet the budget upward.
    #[test]
    fn evicting_a_cache_entry_releases_its_charge() {
        const EDGE: u16 = 2048;
        let mut c = Compositor::default();
        c.reset(1920, 1080);
        c.create_surface(1, EDGE, EDGE, PixelFormat::XRgb);
        let empty = c.cached_bytes;

        c.surface_to_cache(1, 7, 0, &rect(0, 0, EDGE, EDGE));
        assert!(c.cached_bytes > empty);

        c.evict_cache_entry(7);
        assert_eq!(
            c.cached_bytes, empty,
            "eviction must return the tile's bytes to the cache's budget"
        );
    }

    /// Every destination point receives the cached pixels. The blits share one
    /// borrow of the tile and one surface lookup, so this pins that the loop still
    /// paints each point rather than only the first.
    #[test]
    fn cache_to_surface_paints_every_destination_point() {
        let mut c = Compositor::default();
        c.reset(128, 128);
        c.create_surface(1, 16, 16, PixelFormat::XRgb);
        c.create_surface(2, 16, 16, PixelFormat::XRgb);
        c.map_surface(2, 0, 0);
        c.end_frame();
        let _ = c.drain_output();

        c.solid_fill(
            1,
            &Color {
                b: 0x10,
                g: 0x20,
                r: 0x30,
                xa: 0,
            },
            &[rect(0, 0, 8, 8)],
        );
        c.surface_to_cache(1, 7, 0, &rect(0, 0, 8, 8));
        c.cache_to_surface(7, 2, &[Point { x: 0, y: 0 }, Point { x: 8, y: 8 }]);
        c.end_frame();

        let updates = c.drain_output();
        assert_eq!(updates.len(), 2, "each destination point produces its own delta");
        for update in &updates {
            assert_eq!(&update.data[0..4], &[0x30, 0x20, 0x10, 0xFF]);
        }
        assert_eq!(
            (updates[1].region.left, updates[1].region.top),
            (8, 8),
            "the second point must be painted, not skipped"
        );
    }

    /// A PDU that names one rectangle repeatedly queues one delta, not one per
    /// entry: `rectCount` is a `u16`, so eager copies would amplify a small
    /// payload into 65,535 full-region buffers.
    #[test]
    fn repeated_paints_of_one_region_queue_a_single_delta() {
        let mut c = Compositor::default();
        c.reset(1920, 1080);
        c.create_surface(1, 512, 512, PixelFormat::XRgb);
        c.map_surface(1, 0, 0);
        c.end_frame();
        let _ = c.drain_output();

        let color = Color {
            b: 0x11,
            g: 0x22,
            r: 0x33,
            xa: 0,
        };
        let repeated = vec![rect(0, 0, 512, 512); 4096];
        c.solid_fill(1, &color, &repeated);
        c.end_frame();

        let updates = c.drain_output();
        assert_eq!(updates.len(), 1, "identical rectangles must collapse to one delta");
    }

    /// A region painted twice within one frame yields one delta with the final color at `EndFrame`.
    #[test]
    fn deferred_pixels_carry_the_frames_final_state() {
        let mut c = Compositor::default();
        c.reset(1920, 1080);
        c.create_surface(1, 16, 16, PixelFormat::XRgb);
        c.map_surface(1, 0, 0);
        c.end_frame();
        let _ = c.drain_output();

        let first = Color {
            b: 0x01,
            g: 0x02,
            r: 0x03,
            xa: 0,
        };
        let second = Color {
            b: 0xF1,
            g: 0xF2,
            r: 0xF3,
            xa: 0,
        };
        c.solid_fill(1, &first, &[rect(0, 0, 8, 8)]);
        c.solid_fill(1, &second, &[rect(0, 0, 8, 8)]);
        c.end_frame();

        let updates = c.drain_output();
        assert_eq!(updates.len(), 1);
        assert_eq!(&updates[0].data[0..4], &[0xF3, 0xF2, 0xF1, 0xFF]);
    }

    /// Deferral reads the surface as it stands at commit, so a surface deleted
    /// mid-frame contributes nothing: its output region is repainted by whatever
    /// maps there next.
    #[test]
    fn a_surface_deleted_mid_frame_contributes_no_delta() {
        let mut c = Compositor::default();
        c.reset(1920, 1080);
        c.create_surface(1, 16, 16, PixelFormat::XRgb);
        c.map_surface(1, 0, 0);
        c.end_frame();
        let _ = c.drain_output();

        c.solid_fill(
            1,
            &Color {
                b: 0x11,
                g: 0x22,
                r: 0x33,
                xa: 0,
            },
            &[rect(0, 0, 8, 8)],
        );
        c.delete_surface(1);
        c.end_frame();

        assert!(c.drain_output().is_empty());
    }

    // oracle: mutant sorting overlapping paints under a budget that only fits one complete window
    #[test]
    fn window_tiles_preserve_paint_order_when_the_run_exceeds_the_budget() {
        let mut c = Compositor::default();
        c.create_surface(1, 256, 256, PixelFormat::XRgb);
        c.map_surface_to_window(1, 7, (256, 256), (512, 512));
        c.end_frame();
        let _ = c.drain_window_updates();
        // Only the private compositor can set this exact budget without allocating hundreds of megabytes.
        let reserve = MAX_COMPOSITOR_BYTES - c.allocated_bytes - 512 * 512 * BYTES_PER_PIXEL;
        assert!(c.reserve_for_surface(1, reserve));
        c.record_dirty(1, 128, 0, 128, 256);
        for i in 0..8 {
            c.record_dirty(1, i, 0, 128 - i, 240 + i);
        }
        c.end_frame();
        let updates = c.drain_window_updates();
        assert_eq!(updates[0].region, rect(256, 0, 512, 512));
    }

    // oracle: mutant leaving stale scrolled pixels when an overlapping correction exceeds the remaining budget
    #[test]
    fn scroll_preserves_final_pixels_when_a_later_paint_exceeds_the_budget() {
        let mut c = Compositor::default();
        c.create_surface(1, 256, 256, PixelFormat::XRgb);
        c.map_surface_to_window(1, 7, (256, 256), (256, 256));
        c.end_frame();
        let _subscription = c.drain_window_updates()[0].track_scrolls().expect("full paint");
        // Leave space for the scroll alone. Only the private compositor can
        // set this exact budget without allocating hundreds of megabytes.
        let bytes = 200 * 100 * BYTES_PER_PIXEL;
        let reserve = MAX_COMPOSITOR_BYTES - c.allocated_bytes - bytes;
        assert!(c.reserve_for_surface(1, reserve));
        c.surface_to_surface(1, 1, &rect(0, 10, 200, 110), &[Point { x: 0, y: 0 }]);
        c.apply_bitmap(1, &rect(199, 0, 201, 1), &[1, 2, 3, 0, 4, 5, 6, 0]);
        c.end_frame();
        assert_eq!(c.allocated_bytes, MAX_COMPOSITOR_BYTES);
        let updates = c.drain_window_updates();
        assert_eq!(updates.len(), 2, "the correction follows once the scroll is out");
        assert!(updates[0].scroll_rows.is_empty());
        assert_eq!(updates[0].data.len(), bytes);
        assert_eq!(&updates[0].data[796..800], &[1, 2, 3, 255]);
        assert_eq!(updates[1].region, rect(199, 0, 201, 1));
        assert_eq!(updates[1].data, [1, 2, 3, 255, 4, 5, 6, 255]);
        assert_eq!(c.allocated_bytes, MAX_COMPOSITOR_BYTES - bytes);
    }

    /// Distinct rectangles still materialize one copy each, so the queue is
    /// charged against the same budget as the surfaces and refuses past it.
    #[test]
    fn queued_deltas_are_refused_once_they_would_exceed_the_budget() {
        const EDGE: u16 = 4096; // 4096 * 4096 * 4 == 64 MiB
        let mut c = Compositor::default();
        c.reset(u32::from(EDGE), u32::from(EDGE));
        c.create_surface(1, EDGE, EDGE, PixelFormat::XRgb);
        c.map_surface(1, 0, 0);
        c.end_frame();
        let _ = c.drain_output();

        // Neither rectangle contains the other, so the repeat filter keeps all of them
        // as distinct dirty regions. Each is one pixel row short of the surface.
        let rects: Vec<_> = (0..MAX_COMPOSITOR_BYTES / (128 << 20))
            .flat_map(|_| [rect(0, 0, EDGE, EDGE - 1), rect(0, 1, EDGE, EDGE)])
            .collect();
        c.solid_fill(1, &GRAY, &rects);
        c.end_frame();

        // 64 MiB of surface leaves room for all but one of the deltas, each one row
        // short of 64 MiB. An exact count also proves the repeat filter left all
        // regions distinct rather than collapsing them.
        let updates = c.drain_output();
        assert_eq!(
            updates.len(),
            MAX_COMPOSITOR_BYTES / (64 << 20) - 1,
            "the queue must refuse deltas once the shared budget is exhausted"
        );
        assert!(c.allocated_bytes <= MAX_COMPOSITOR_BYTES);
    }

    /// The repeat filter only collapses consecutive repeats, so a peer that never
    /// sends `EndFrame` can alternate two rectangles and add a dirty entry per
    /// rectangle indefinitely. The entries are charged, so that growth stops at the
    /// budget instead of running to exhaustion.
    #[test]
    fn alternating_dirty_rectangles_stop_at_the_budget() {
        const ENTRY: usize = size_of::<DirtyRegion>();
        const FIT: usize = 64;
        let mut c = Compositor::default();
        c.reset(64, 64);
        c.create_surface(1, 64, 64, PixelFormat::XRgb);

        // Spend the budget down to a known headroom rather than allocating 512 MiB
        // of surfaces to reach it, so the loop below stays short.
        let reserve = MAX_COMPOSITOR_BYTES - c.allocated_bytes - FIT * ENTRY;
        assert!(c.charge(reserve));

        // Neither rectangle contains the other, so every one of these survives the
        // repeat filter and reaches the push. No `EndFrame` in between: this is the
        // single unbounded frame the filter cannot collapse.
        let black = Color {
            b: 0,
            g: 0,
            r: 0,
            xa: 0,
        };
        for _ in 0..FIT {
            c.solid_fill(1, &black, &[rect(0, 0, 64, 63), rect(0, 1, 64, 64)]);
        }

        assert_eq!(c.frame.len(), FIT, "the frame must stop growing at the budget");
        assert_eq!(c.allocated_bytes, MAX_COMPOSITOR_BYTES);
    }

    /// Draining hands the pixels to the consumer, so the queue's charge returns to
    /// the budget rather than ratcheting it upward frame after frame.
    #[test]
    fn draining_releases_the_queue_charge() {
        let mut c = Compositor::default();
        c.reset(1920, 1080);
        c.create_surface(1, 512, 512, PixelFormat::XRgb);
        let surface_only = c.allocated_bytes;

        c.map_surface(1, 0, 0);
        c.end_frame();
        assert!(c.allocated_bytes > surface_only, "the queued delta must be charged");

        let _ = c.drain_output();
        assert_eq!(
            c.allocated_bytes, surface_only,
            "draining must return the delta's bytes to the budget"
        );
    }

    /// A payload may carry `EndFrame` and `ResetGraphics` together, since `process`
    /// handles every PDU in it before the consumer can drain. Deltas committed
    /// before the reset were clipped against the previous output, so they must not
    /// survive into the new one.
    #[test]
    fn reset_discards_deltas_committed_before_it() {
        let mut c = Compositor::default();
        c.reset(4096, 4096);
        c.create_surface(1, 2048, 2048, PixelFormat::XRgb);
        c.map_surface(1, 2048, 2048);
        c.end_frame();
        // oracle: spec MS-RDPEGFX 3.3.5.12 commits updated mapped surfaces on EndFrame.
        assert!(
            !c.committed.is_empty(),
            "the mapped surface must have committed a delta"
        );

        // Shrinking the output is the case that matters: the queued region sits
        // outside the new bounds entirely.
        c.reset(1920, 1080);
        assert!(c.drain_output().is_empty(), "pre-reset deltas must not be drainable");
        // oracle: mutant a reset that releases the kept surface's charge
        assert_eq!(
            c.allocated_bytes,
            2048 * 2048 * BYTES_PER_PIXEL,
            "only the kept surface stays charged"
        );
    }
}
