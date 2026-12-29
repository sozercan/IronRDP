#![cfg_attr(doc, doc = include_str!("../README.md"))]
#![doc(html_logo_url = "https://cdnweb.devolutions.net/images/projects/devolutions/logos/devolutions-icon-shadow.svg")]
#![allow(clippy::arithmetic_side_effects)] // FIXME: remove

pub mod alpha;
pub mod clearcodec;
pub mod color_conversion;
pub mod diff;
pub mod dwt;
pub mod dwt_extrapolate;
pub mod image_processing;
pub mod nscodec;
pub mod pointer;
pub mod progressive;
pub mod quantization;
pub mod rdp6;
pub mod rectangle_processing;
pub mod rfx;
pub mod rle;
pub mod rlgr;
pub mod srl;
pub mod subband_reconstruction;
pub mod zgfx;

mod bit_reader;

#[cfg(feature = "__test")]
pub use bit_reader::BitReader;

/// # Panics
///
/// Panics if `input.len()` is not 4096 (64 * 46).
pub fn rfx_encode_component(
    input: &mut [i16],
    output: &mut [u8],
    quant: &ironrdp_pdu::codecs::rfx::Quant,
    mode: ironrdp_pdu::codecs::rfx::EntropyAlgorithm,
) -> Result<usize, rlgr::RlgrError> {
    const LL3_START: usize = 64 * 64 - 8 * 8;

    assert_eq!(input.len(), 64 * 64);

    if input[1..] == input[..input.len() - 1] {
        // A constant plane has zero detail at every DWT level and keeps its value throughout LL3.
        input[..LL3_START].fill(0);
    } else {
        let mut temp = [0; 64 * 64];
        dwt::encode(input, &mut temp);
    }

    quantization::encode(input, quant);
    subband_reconstruction::encode(&mut input[LL3_START..]);
    rlgr::encode(mode, input, output)
}
