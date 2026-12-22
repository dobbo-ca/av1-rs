//! The intra encoder: the public entry point ([`encode`]), the tile and block syntax with the
//! reconstruction, bit writing, OBU framing and headers (the mirror of the decoder's parsers),
//! the range encoder and symbol costs, the forward transforms, quantization, the coefficient
//! syntax and the RD searches of the modes, the partition and the transforms.

mod api;
mod bitwriter;
mod blocks;
mod coefw;
mod cost;
pub(crate) mod fdct;
mod filters;
pub(crate) mod headers;
mod inter;
mod mode;
mod motion;
#[cfg(any(test, feature = "unstable-video"))]
mod noise;
mod partition;
pub(crate) mod quantize;
pub(crate) mod rdo;
pub(crate) mod symbol;
mod tile;
mod txfm;
#[cfg(feature = "unstable-video")]
mod video;

#[cfg(feature = "fuzzing")]
pub(crate) use api::encode_frame;
#[cfg(feature = "fuzzing")]
pub use api::{DebugHooks, Prune};
pub use api::{
    EncodeOptions, Encoded, Image, Speed, VideoTiming, choose_level, choose_level_depth, encode,
    encode_with_metadata,
};
#[cfg(feature = "unstable-video")]
pub use video::{Hierarchy, RateCap, Unit, VideoEncoder, VideoFormat, VideoFrame, VideoOptions};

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
