//! The intra encoder: bit writing, OBU framing and headers, the mirror of the decoder's parsers.
#![allow(dead_code)]

mod bitwriter;
mod headers;

/// The sample layout of an image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// Three planes, chroma halved in both directions.
    Yuv420,
    /// Three planes of full size.
    Yuv444,
    /// One plane.
    Mono,
}
