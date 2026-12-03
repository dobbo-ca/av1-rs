//! The intra encoder: bit writing, OBU framing and headers, the mirror of the decoder's parsers;
//! the range encoder and symbol costs.

mod bitwriter;
mod cost;
mod headers;
mod symbol;

/// The sample layout of an image.
#[allow(dead_code)] // only the header tests use it until the encoder entry point lands
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// Three planes, chroma halved in both directions.
    Yuv420,
    /// Three planes of full size.
    Yuv444,
    /// One plane.
    Mono,
}
