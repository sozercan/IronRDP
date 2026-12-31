//! AVC444 and AVC444v2 view combination
//!
//! An AVC444 picture travels as two YUV 4:2:0 pictures decoded by one H.264 decoder
//! ([MS-RDPEGFX] 2.2.4.5, "RFX_AVC444_BITMAP_STREAM"): the main view carries luma and
//! subsampled chroma, and the auxiliary view carries the remaining chroma samples.
//! [`Yuv444Frame`] holds the combined picture of one surface. A luma-only or chroma-only
//! update combines with what earlier updates left, as [MS-RDPEGFX] 3.3.8.3.2 ("YUV420p
//! Stream Combination for YUV444 mode") and 3.3.8.3.3 ("YUV420p Stream Combination for
//! YUV444v2 mode") require.
//!
//! The same type splits a picture into the two views on the encoding side.
//!
//! [MS-RDPEGFX]: https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rdpegfx/da5c75f9-cd99-450c-98c4-014a496942b0

use ironrdp_pdu::geometry::ExclusiveRectangle;

use crate::decode::{DecoderResult, Yuv420Frame};

/// Pixel alignment of H.264 macroblocks, to which views are padded.
const MACROBLOCK: usize = 16;

/// Largest change the reverse chroma filter may make before it is applied ([MS-RDPEGFX] 3.3.8.3.2).
///
/// [MS-RDPEGFX]: https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rdpegfx/da5c75f9-cd99-450c-98c4-014a496942b0
const REVERSE_FILTER_THRESHOLD: u8 = 30;

/// How the auxiliary view packs the chroma samples the main view leaves out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Avc444Layout {
    /// `RFX_AVC444_BITMAP_STREAM`: odd chroma rows interleaved per macroblock ([MS-RDPEGFX] 3.3.8.3.2).
    ///
    /// [MS-RDPEGFX]: https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rdpegfx/da5c75f9-cd99-450c-98c4-014a496942b0
    V1,
    /// `RFX_AVC444V2_BITMAP_STREAM`: odd chroma columns side by side ([MS-RDPEGFX] 3.3.8.3.3).
    ///
    /// [MS-RDPEGFX]: https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rdpegfx/da5c75f9-cd99-450c-98c4-014a496942b0
    V2,
}

/// A YUV 4:4:4 picture in the MS-RDPEGFX color space
///
/// The planes are padded to whole macroblocks.
/// Between the reverse chroma filter's inputs, the even-row, even-column chroma sample holds
/// the main view's subsampled value, and the filter runs when the picture is converted to RGBA.
#[derive(Clone)]
pub struct Yuv444Frame {
    width: u16,
    height: u16,
    /// Bytes per plane row, `width` rounded up to a whole macroblock.
    stride: usize,
    /// INVARIANT: `y`, `u` and `v` are `stride * rows` bytes, and `rows` is `height` rounded up to a whole macroblock.
    rows: usize,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
}

impl Yuv444Frame {
    /// Creates a black picture.
    pub fn new(width: u16, height: u16) -> Self {
        let stride = usize::from(width).next_multiple_of(MACROBLOCK);
        let rows = usize::from(height).next_multiple_of(MACROBLOCK);
        let size = stride * rows;
        Self {
            width,
            height,
            stride,
            rows,
            y: vec![0; size],
            u: vec![128; size],
            v: vec![128; size],
        }
    }

    /// Converts tightly packed RGBA pixels with the forward transform of [MS-RDPEGFX] 3.3.8.3.1
    /// ("Color Conversion").
    ///
    /// Like a decoded picture, the even-row, even-column chroma samples hold their 2x2 block's
    /// average, which [`Self::to_rgba`] reverses.
    ///
    /// Returns `None` when `rgba` is shorter than `width * height * 4` bytes.
    ///
    /// [MS-RDPEGFX]: https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rdpegfx/da5c75f9-cd99-450c-98c4-014a496942b0
    pub fn from_rgba(rgba: &[u8], width: u16, height: u16) -> Option<Self> {
        let row_bytes = usize::from(width) * 4;
        if rgba.len() < row_bytes * usize::from(height) {
            return None;
        }
        let mut frame = Self::new(width, height);
        if row_bytes == 0 {
            return Some(frame);
        }
        for (row, pixels) in rgba.chunks_exact(row_bytes).take(usize::from(height)).enumerate() {
            let line = row * frame.stride;
            for (col, pixel) in pixels.chunks_exact(4).enumerate() {
                let (y, u, v) = rgb_to_yuv(pixel[0], pixel[1], pixel[2]);
                frame.y[line + col] = y;
                frame.u[line + col] = u;
                frame.v[line + col] = v;
            }
        }
        for row in (0..frame.rows).step_by(2) {
            for col in (0..frame.stride).step_by(2) {
                let at = row * frame.stride + col;
                let below = at + frame.stride;
                frame.u[at] = average(frame.u[at], frame.u[at + 1], frame.u[below], frame.u[below + 1]);
                frame.v[at] = average(frame.v[at], frame.v[at + 1], frame.v[below], frame.v[below + 1]);
            }
        }
        Some(frame)
    }

    /// Bytes [`Self::new`] allocates for a `width` by `height` picture.
    pub fn allocation_size(width: u16, height: u16) -> usize {
        let plane = usize::from(width).next_multiple_of(MACROBLOCK) * usize::from(height).next_multiple_of(MACROBLOCK);
        plane // Y
            + plane // U
            + plane // V
    }

    /// Bytes this picture holds.
    pub fn allocated_bytes(&self) -> usize {
        self.y.len() + self.u.len() + self.v.len()
    }

    /// Picture width in pixels.
    pub fn width(&self) -> u16 {
        self.width
    }

    /// Picture height in pixels.
    pub fn height(&self) -> u16 {
        self.height
    }

    /// Takes luma and subsampled chroma from a main view, within `rects`.
    ///
    /// Inside the rectangles the picture becomes the 4:2:0 picture of the view until an
    /// auxiliary view covers them, as for macroblocks in a received luma subframe. Luma is
    /// taken within the rectangles only; chroma for every 2x2 block they touch, since a
    /// block shares its subsampled value.
    pub fn apply_main_view(&mut self, view: &Yuv420Frame, rects: &[ExclusiveRectangle]) {
        for rect in rects {
            let Some(area) = self.chroma_block_area(rect) else {
                continue;
            };
            let luma_rows = usize::from(rect.top)..usize::from(rect.bottom.min(self.height));
            let luma_left = usize::from(rect.left);
            for row in area.top..area.bottom {
                let (Some(luma), Some(u), Some(v)) = (view.luma_row(row), view.u_row(row / 2), view.v_row(row / 2))
                else {
                    break;
                };
                let line = row * self.stride;
                let right = area.right.min(luma.len());
                if right <= area.left {
                    break;
                }
                let luma_right = right.min(usize::from(rect.right));
                if luma_rows.contains(&row) && luma_left < luma_right {
                    self.y[line + luma_left..line + luma_right].copy_from_slice(&luma[luma_left..luma_right]);
                }
                // Each chroma sample covers two neighboring columns, including both
                // sides of a pair split by the rectangle edge.
                let target = line + area.left..line + right;
                repeat_chroma(&mut self.u[target.clone()], &u[area.left / 2..]);
                repeat_chroma(&mut self.v[target], &v[area.left / 2..]);
            }
        }
    }

    /// Takes the chroma samples the main view leaves out from an auxiliary view, within `rects`.
    ///
    /// The luma and subsampled chroma are the ones the main views left there.
    pub fn apply_auxiliary_view(&mut self, layout: Avc444Layout, view: &Yuv420Frame, rects: &[ExclusiveRectangle]) {
        for rect in rects {
            let Some(area) = self.chroma_block_area(rect) else {
                continue;
            };
            match layout {
                Avc444Layout::V1 => self.apply_auxiliary_v1(view, &area),
                Avc444Layout::V2 => self.apply_auxiliary_v2(view, &area),
            }
        }
    }

    /// Converts `rect` to tightly packed RGBA with the reverse transform of [MS-RDPEGFX]
    /// 3.3.8.3.1 ("Color Conversion"), after the reverse chroma filter of 3.3.8.3.2.
    ///
    /// `rect` is clipped to the picture.
    ///
    /// [MS-RDPEGFX]: https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rdpegfx/da5c75f9-cd99-450c-98c4-014a496942b0
    pub fn to_rgba(&self, rect: &ExclusiveRectangle) -> Vec<u8> {
        let mut rgba = Vec::new();
        self.to_rgba_into(rect, &mut rgba);
        rgba
    }

    /// Converts like [`Self::to_rgba`], into `rgba` so that its allocation can serve the next picture.
    pub fn to_rgba_into(&self, rect: &ExclusiveRectangle, rgba: &mut Vec<u8>) {
        let right = usize::from(rect.right.min(self.width));
        let bottom = usize::from(rect.bottom.min(self.height));
        let (left, top) = (usize::from(rect.left), usize::from(rect.top));
        if !(left < right && top < bottom) {
            rgba.clear();
            return;
        }
        let width = right - left;
        rgba.resize(width * (bottom - top) * 4, 0);
        // Filter whole chroma pairs, even when the rectangle cuts through one.
        // INVARIANT: the planes are padded to even dimensions, so both columns
        // and the row below every even row are present.
        let offset = left % 2;
        let span = (offset + width).next_multiple_of(2);
        let mut chroma = vec![0; span * 2];
        let (cb, cr) = chroma.split_at_mut(span);
        for (row, out) in (top..bottom).zip(rgba.chunks_exact_mut(width * 4)) {
            let line = row * self.stride;
            let luma = &self.y[line + left..line + right];
            if row % 2 == 0 {
                let start = line + left - offset;
                filter_row(cb, &self.u[start..], self.stride);
                filter_row(cr, &self.v[start..], self.stride);
                convert_row(luma, &cb[offset..], &cr[offset..], out);
            } else {
                convert_row(
                    luma,
                    &self.u[line + left..line + right],
                    &self.v[line + left..line + right],
                    out,
                );
            }
        }
    }

    /// Splits the picture into its main and auxiliary views.
    ///
    /// Both views cover the padded picture. The main view carries the average of each 2x2
    /// chroma block, held in its even-row, even-column sample, which the reverse chroma filter
    /// undoes.
    pub fn split(&self, layout: Avc444Layout) -> DecoderResult<(Yuv420Frame, Yuv420Frame)> {
        let (half_stride, half_rows) = (self.stride / 2, self.rows / 2);
        let mut main_u = vec![0; half_stride * half_rows];
        let mut main_v = vec![0; half_stride * half_rows];
        for row in 0..half_rows {
            for col in 0..half_stride {
                let at = 2 * row * self.stride + 2 * col;
                main_u[row * half_stride + col] = self.u[at];
                main_v[row * half_stride + col] = self.v[at];
            }
        }

        let mut aux_y = vec![0; self.stride * self.rows];
        let mut aux_u = vec![0; half_stride * half_rows];
        let mut aux_v = vec![0; half_stride * half_rows];
        match layout {
            Avc444Layout::V1 => {
                // B4 and B5: in each macroblock row, auxiliary luma rows 0 to 7 carry the odd U
                // rows and rows 8 to 15 the odd V rows.
                for aux_row in 0..self.rows {
                    let macroblock = aux_row - aux_row % MACROBLOCK;
                    let within = aux_row % MACROBLOCK;
                    let (plane, row) = if within < MACROBLOCK / 2 {
                        (&self.u, macroblock + 2 * within + 1)
                    } else {
                        (&self.v, macroblock + 2 * (within - MACROBLOCK / 2) + 1)
                    };
                    aux_y[aux_row * self.stride..][..self.stride]
                        .copy_from_slice(&plane[row * self.stride..][..self.stride]);
                }
                // B6 and B7: odd columns of even rows.
                for row in 0..half_rows {
                    for col in 0..half_stride {
                        let at = 2 * row * self.stride + 2 * col + 1;
                        aux_u[row * half_stride + col] = self.u[at];
                        aux_v[row * half_stride + col] = self.v[at];
                    }
                }
            }
            Avc444Layout::V2 => {
                // B4 and B5: odd U columns, then odd V columns.
                for row in 0..self.rows {
                    for col in 0..half_stride {
                        let at = row * self.stride + 2 * col + 1;
                        aux_y[row * self.stride + col] = self.u[at];
                        aux_y[row * self.stride + half_stride + col] = self.v[at];
                    }
                }
                // B6 to B9: every other even column of odd rows.
                let quarter_stride = self.stride / 4;
                for row in 0..half_rows {
                    for col in 0..quarter_stride {
                        let at = (2 * row + 1) * self.stride + 4 * col;
                        let out = row * half_stride + col;
                        aux_u[out] = self.u[at];
                        aux_u[out + quarter_stride] = self.v[at];
                        aux_v[out] = self.u[at + 2];
                        aux_v[out + quarter_stride] = self.v[at + 2];
                    }
                }
            }
        }

        let (width, height) = self.padded_size()?;
        let main = Yuv420Frame::new(width, height, self.y.clone(), self.stride, main_u, main_v, half_stride)?;
        let aux = Yuv420Frame::new(width, height, aux_y, self.stride, aux_u, aux_v, half_stride)?;
        Ok((main, aux))
    }

    fn apply_auxiliary_v1(&mut self, view: &Yuv420Frame, area: &Area) {
        for row in area.top..area.bottom {
            let line = row * self.stride;
            if row % 2 == 1 {
                // B4 and B5: the whole odd row comes from one auxiliary luma row, U from the first
                // half of its macroblock row and V from the second.
                let u_row = row - row % MACROBLOCK + (row % MACROBLOCK) / 2;
                let (Some(u), Some(v)) = (view.luma_row(u_row), view.luma_row(u_row + MACROBLOCK / 2)) else {
                    continue;
                };
                let right = area.right.min(u.len());
                if right <= area.left {
                    continue;
                }
                self.u[line + area.left..line + right].copy_from_slice(&u[area.left..right]);
                self.v[line + area.left..line + right].copy_from_slice(&v[area.left..right]);
            } else {
                // B6 and B7: odd columns of even rows.
                let (Some(u), Some(v)) = (view.u_row(row / 2), view.v_row(row / 2)) else {
                    continue;
                };
                copy_odd_columns(&mut self.u[line..], area, u);
                copy_odd_columns(&mut self.v[line..], area, v);
            }
        }
    }

    fn apply_auxiliary_v2(&mut self, view: &Yuv420Frame, area: &Area) {
        let half_width = v2_view_width(view) / 2;
        let quarter_width = half_width / 2;
        for row in area.top..area.bottom {
            let line = row * self.stride;
            // B4 and B5: odd columns, U on the left half of the auxiliary luma row and V on the right.
            if let Some(luma) = view.luma_row(row).filter(|luma| half_width <= luma.len()) {
                let (u, v) = luma.split_at(half_width);
                copy_odd_columns(&mut self.u[line..], area, &u[..v.len()]);
                copy_odd_columns(&mut self.v[line..], area, v);
            }
            if row % 2 == 0 {
                continue;
            }
            // B6 to B9: even columns of odd rows, multiples of four from the auxiliary U plane and
            // the others from the auxiliary V plane, each with U on the left and V on the right.
            let (Some(first), Some(second)) = (view.u_row(row / 2), view.v_row(row / 2)) else {
                continue;
            };
            // Only copy columns for which both halves of the row are present.
            if let (Some(v0), Some(v2)) = (first.get(quarter_width..), second.get(quarter_width..)) {
                copy_even_columns(&mut self.u[line..], area, &first[..v0.len()], &second[..v2.len()]);
                copy_even_columns(&mut self.v[line..], area, v0, v2);
            }
        }
    }

    /// The part of `rect` inside the picture, widened to whole 2x2 chroma blocks.
    ///
    /// INVARIANT: the returned area is within `stride` columns and `rows` rows.
    fn chroma_block_area(&self, rect: &ExclusiveRectangle) -> Option<Area> {
        let left = usize::from(rect.left) & !1;
        let top = usize::from(rect.top) & !1;
        let right = usize::from(rect.right.min(self.width)).next_multiple_of(2);
        let bottom = usize::from(rect.bottom.min(self.height)).next_multiple_of(2);
        (left < right && top < bottom).then_some(Area {
            left,
            top,
            right,
            bottom,
        })
    }

    fn padded_size(&self) -> DecoderResult<(u16, u16)> {
        let (Ok(width), Ok(height)) = (u16::try_from(self.stride), u16::try_from(self.rows)) else {
            return Err(crate::decode::DecoderError::msg(
                "padded AVC444 picture exceeds 65535 pixels",
            ));
        };
        Ok((width, height))
    }
}

impl core::fmt::Debug for Yuv444Frame {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Yuv444Frame")
            .field("width", &self.width)
            .field("height", &self.height)
            .finish_non_exhaustive()
    }
}

pub(crate) fn convert_row(y: &[u8], u: &[u8], v: &[u8], out: &mut [u8]) {
    // Explicit channel stores let the compiler interleave four vectors directly into RGBA.
    for ((pixel, &luma), (&cb, &cr)) in out.chunks_exact_mut(4).zip(y).zip(u.iter().zip(v)) {
        [pixel[0], pixel[1], pixel[2], pixel[3]] = yuv_to_rgba(luma, cb, cr);
    }
}

/// Like [`convert_row`], but writes only the red, green and blue channels, and keeps the alpha in `out`.
pub(crate) fn convert_row_colors(y: &[u8], u: &[u8], v: &[u8], out: &mut [u8]) {
    const RUN: usize = 256;
    let samples = y.chunks(RUN).zip(u.chunks(RUN)).zip(v.chunks(RUN));
    for (out, ((y, u), v)) in out.chunks_mut(4 * RUN).zip(samples) {
        // Most runs of a translucent window are opaque, and `convert_row` leaves those opaque in half the time.
        let common = out.chunks_exact(4).fold(u32::MAX, |bits, pixel| {
            bits & u32::from_le_bytes(*pixel.first_chunk().expect("four-byte pixel"))
        });
        if 0xFF00_0000 <= common {
            convert_row(y, u, v, out);
            continue;
        }
        for ((pixel, &luma), (&cb, &cr)) in out.chunks_exact_mut(4).zip(y).zip(u.iter().zip(v)) {
            // Whole words let the compiler vectorize the merge.
            let color = u32::from_le_bytes(yuv_to_rgba(luma, cb, cr)) & 0x00FF_FFFF;
            let alpha = u32::from_le_bytes(*pixel.first_chunk().expect("four-byte pixel")) & 0xFF00_0000;
            pixel.copy_from_slice(&(color | alpha).to_le_bytes());
        }
    }
}

fn filter_row(dest: &mut [u8], plane: &[u8], stride: usize) {
    let (row, below) = plane.split_at(stride);
    let samples = row.chunks_exact(2).zip(below.chunks_exact(2));
    for (pair, (src, down)) in dest.chunks_exact_mut(2).zip(samples) {
        let sample = reverse_filter(src[0], src[1], down[0], down[1]);
        pair.copy_from_slice(&[sample, src[1]]);
    }
}

// Use packed words for the chroma writes so the compiler can vectorize contiguous
// stores, even when replacing just the odd or even columns of a retained picture.
pub(crate) fn repeat_chroma(dest: &mut [u8], source: &[u8]) {
    let mut pairs = dest.chunks_exact_mut(2);
    let count = pairs.len();
    for (pair, &sample) in pairs.by_ref().zip(source) {
        pair.copy_from_slice(&(u16::from(sample) * 0x0101).to_le_bytes());
    }
    if let [pixel] = pairs.into_remainder() {
        *pixel = source[count];
    }
}

/// Like [`repeat_chroma`] for both planes, from `source` with a U and a V sample in turn.
pub(crate) fn repeat_interleaved_chroma(cb: &mut [u8], cr: &mut [u8], source: &[u8]) {
    let planes = cb.chunks_exact_mut(2).zip(cr.chunks_exact_mut(2));
    for ((cb, cr), sample) in planes.zip(source.chunks_exact(2)) {
        cb.copy_from_slice(&(u16::from(sample[0]) * 0x0101).to_le_bytes());
        cr.copy_from_slice(&(u16::from(sample[1]) * 0x0101).to_le_bytes());
    }
    if cb.len() % 2 == 1 {
        // The last pixel is alone with its sample, which starts at the same index.
        let last = cb.len() - 1;
        cb[last] = source[last];
        cr[last] = source[last + 1];
    }
}

fn copy_odd_columns(dest: &mut [u8], area: &Area, source: &[u8]) {
    let pairs = dest[area.left..area.right].chunks_exact_mut(2);
    for (pair, &sample) in pairs.zip(source.iter().skip(area.left / 2)) {
        let pair: &mut [u8; 2] = pair.try_into().expect("two-byte chunk");
        *pair = ((u16::from_le_bytes(*pair) & 0x00ff) | (u16::from(sample) << 8)).to_le_bytes();
    }
}

fn copy_even_columns(dest: &mut [u8], area: &Area, first: &[u8], second: &[u8]) {
    let right = area.right.min(first.len().min(second.len()) * 4);
    if right <= area.left {
        return;
    }
    // Each group of four starts with a sample from the first plane, then one
    // from the second two columns later.
    // A region can start or end mid-group.
    let left = area.left.next_multiple_of(4);
    if area.left < left {
        dest[area.left] = second[area.left / 4];
    }
    let mut groups = dest[left..right].chunks_exact_mut(4);
    for ((group, &a), &b) in groups.by_ref().zip(&first[left / 4..]).zip(&second[left / 4..]) {
        let group: &mut [u8; 4] = group.try_into().expect("four-byte chunk");
        *group = ((u32::from_le_bytes(*group) & 0xff00_ff00) | u32::from(a) | (u32::from(b) << 16)).to_le_bytes();
    }
    if let [pixel, _] = groups.into_remainder() {
        *pixel = first[right / 4];
    }
}

/// A pixel rectangle with exclusive `right` and `bottom`.
struct Area {
    left: usize,
    top: usize,
    right: usize,
    bottom: usize,
}

/// The view width W of [MS-RDPEGFX] 3.3.8.3.3, which places V after U in AVC444v2 auxiliary rows.
///
/// Coded H.264 pictures are whole macroblocks wide, and some decoders report the width after
/// cropping, so the decoded width is rounded up to a whole macroblock.
///
/// [MS-RDPEGFX]: https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rdpegfx/da5c75f9-cd99-450c-98c4-014a496942b0
// UNTESTED: that Windows servers place V at the coded picture width over two. The tests split
// views with this same width, so they cannot catch a server using another one (FreeRDP rounds the
// surface width to 32 instead). A wrong width shows as wrong colors on surfaces whose width is an
// odd number of macroblocks; check such a surface against a Windows server when changing this.
fn v2_view_width(view: &Yuv420Frame) -> usize {
    usize::from(view.width()).next_multiple_of(MACROBLOCK)
}

/// Recovers an even-row, even-column chroma sample from the main view's 2x2 average and the
/// block's other three samples ([MS-RDPEGFX] 3.3.8.3.2).
///
/// A change below the threshold is quantization noise, so the average is kept.
///
/// [MS-RDPEGFX]: https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rdpegfx/da5c75f9-cd99-450c-98c4-014a496942b0
fn reverse_filter(average: u8, right: u8, below: u8, diagonal: u8) -> u8 {
    let value = 4 * i16::from(average) - i16::from(right) - i16::from(below) - i16::from(diagonal);
    let reversed = value.clamp(0, 255).to_le_bytes()[0];
    if reversed.abs_diff(average) < REVERSE_FILTER_THRESHOLD {
        average
    } else {
        reversed
    }
}

fn average(a: u8, b: u8, c: u8, d: u8) -> u8 {
    clamp_channel((i32::from(a) + i32::from(b) + i32::from(c) + i32::from(d) + 2) >> 2)
}

/// Converts a pixel with the reverse transform of [MS-RDPEGFX] 3.3.8.3.1 ("Color Conversion").
///
/// [MS-RDPEGFX]: https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rdpegfx/da5c75f9-cd99-450c-98c4-014a496942b0
fn yuv_to_rgba(y: u8, u: u8, v: u8) -> [u8; 4] {
    // Factor 403 and 475 as 512 minus a small coefficient so all products fit in signed
    // 16-bit lanes, including green whose largest magnitude is (48 + 120) * 128.
    // Adding integral terms after the arithmetic shift preserves the exact rounding.
    let u = i16::from(u) - 128;
    let v = i16::from(v) - 128;
    let channel = |offset: i16| (i16::from(y) + offset).clamp(0, 255).to_le_bytes()[0];
    [
        channel(2 * v + ((-109 * v) >> 8)),
        channel((-48 * u - 120 * v) >> 8),
        channel(2 * u + ((-37 * u) >> 8)),
        0xFF,
    ]
}

/// Converts a pixel with the forward transform of [MS-RDPEGFX] 3.3.8.3.1 ("Color Conversion").
///
/// [MS-RDPEGFX]: https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rdpegfx/da5c75f9-cd99-450c-98c4-014a496942b0
fn rgb_to_yuv(r: u8, g: u8, b: u8) -> (u8, u8, u8) {
    let (r, g, b) = (i32::from(r), i32::from(g), i32::from(b));
    (
        clamp_channel((54 * r + 183 * g + 18 * b) >> 8),
        clamp_channel(((-29 * r - 99 * g + 128 * b) >> 8) + 128),
        clamp_channel(((128 * r - 116 * g - 12 * b) >> 8) + 128),
    )
}

fn clamp_channel(value: i32) -> u8 {
    // The clamped value is its own low byte.
    let [low, ..] = value.clamp(0, 255).to_le_bytes();
    low
}
