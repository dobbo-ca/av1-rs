//! The intra encoder: the public entry point ([`encode`]), the tile and block syntax with the
//! reconstruction, bit writing, OBU framing and headers (the mirror of the decoder's parsers),
//! the range encoder and symbol costs, the forward transforms, quantization and the
//! coefficient syntax.

mod api;
mod bitwriter;
mod coefw;
mod cost;
mod fdct;
mod headers;
mod quantize;
mod symbol;
mod tile;

#[cfg(feature = "fuzzing")]
pub use api::DebugHooks;
#[cfg(feature = "fuzzing")]
pub(crate) use api::encode_frame;
pub use api::{EncodeOptions, Encoded, Image, Speed, encode};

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
