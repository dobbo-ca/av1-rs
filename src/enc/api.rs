//! The public entry point of the encoder: the input checks, the headers and the temporal unit.

use super::Layout;
use super::bitwriter::{BitWriter, write_obu};
use super::headers::{
    FrameParams, SeqParams, av1c, check_seq, frame_header, min_tile_layout, sequence_header,
};
use super::tile::TileEncoder;
use crate::bits::BitReader;
use crate::cdf::CdfContext;
use crate::consts::{OBU_FRAME, OBU_SEQUENCE_HEADER};
use crate::error::Error;
use crate::frame::FrameState;
use crate::header::{FrameHeader, RefState};
use crate::ledger::Ledger;
use crate::seq::SequenceHeader;
use crate::{ColorInfo, Limits};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// An image to encode: samples, not RGB (colour conversion is the caller's).
#[derive(Debug, Clone, Copy)]
pub struct Image<'a> {
    /// Width in luma samples, 1 to 65536.
    pub width: u32,
    /// Height in luma samples, 1 to 65536.
    pub height: u32,
    /// 8 or 10.
    pub bit_depth: u8,
    pub layout: Layout,
    /// Y, U, V, one `u16` per sample at every bit depth; U and V empty for [`Layout::Mono`].
    /// Plane `p` holds `rows` rows of `cols` samples, row `y` starting at
    /// `planes[p][y * strides[p]]`, where `cols` x `rows` is the luma size for Y and 4:4:4
    /// chroma, and half of it rounded up for 4:2:0 chroma.
    pub planes: [&'a [u16]; 3],
    /// The row stride of each plane, in samples, at least the plane width.
    pub strides: [usize; 3],
    /// The colour description written to the sequence header as given.
    pub color: ColorInfo,
}

/// How hard the encoder searches. It changes the search, never the bitstream format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Speed {
    Slow,
    #[default]
    Default,
    Fast,
}

/// What to encode and how.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodeOptions {
    /// 0 (smallest) to 100 (best, still lossy); default 75.
    pub quality: u8,
    pub speed: Speed,
    /// `true` (default): a still picture (`still_picture` and `reduced_still_picture_header`
    /// 1), as AVIF uses. `false`: a full sequence header and a shown key frame.
    pub still_picture: bool,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            quality: 75,
            speed: Speed::Default,
            still_picture: true,
        }
    }
}

/// The result of [`encode`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Encoded {
    /// One temporal unit (spec Section 5 format): a temporal delimiter OBU, the sequence header
    /// OBU and the frame OBU.
    pub obus: Vec<u8>,
    /// The whole sequence header OBU, the same bytes as in `obus`: with `av1c` it is what an
    /// AVIF `av1C` box needs (`configOBUs`).
    pub sequence_header: Vec<u8>,
    /// The first four bytes of an `av1C` box (AV1-ISOBMFF 2.3.3).
    pub av1c: [u8; 4],
}

impl Encoded {
    /// `obus` without its temporal delimiter: an ISOBMFF sample or AVIF item.
    pub fn sample(&self) -> &[u8] {
        self.obus.get(2..).unwrap_or_default()
    }
}

/// Test hooks of the encoder (feature `fuzzing`, `av1::fuzzing::encode_debug`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DebugHooks {
    /// Sets the cancel flag after this many superblock rows (counted over all tiles).
    pub cancel_after_sb_rows: Option<u32>,
    /// `DC_PRED`, the largest transform size and `DCT_DCT` for every block.
    pub fixed_modes: bool,
    /// `PARTITION_NONE` at 64x64 plus the forced splits at the frame edges.
    #[allow(dead_code)] // every decision is fixed until the partition search (Task 8)
    pub fixed_partition: bool,
}

/// `base_q_idx` of `quality` (0..=100): 100 gives 1, 0 gives 255.
fn base_q_idx(quality: u8) -> u8 {
    (255 - u32::from(quality.min(100)) * 254 / 100) as u8
}

/// The `InvalidInput` checks of an image and its options. The sizes are checked first, so the
/// plane checks run on a valid size and bit depth.
fn check_input(img: &Image<'_>, opts: &EncodeOptions, seq: &SeqParams) -> Result<(), Error> {
    if opts.quality > 100 {
        return Err(Error::InvalidInput("quality above 100"));
    }
    check_seq(seq)?;
    let max = (1u16 << img.bit_depth) - 1;
    let sub = usize::from(img.layout == Layout::Yuv420);
    let num_planes = if img.layout == Layout::Mono { 1 } else { 3 };
    for p in 0..3 {
        let (plane, stride) = (img.planes[p], img.strides[p]);
        if p >= num_planes {
            if !plane.is_empty() {
                return Err(Error::InvalidInput("U or V plane not empty for Mono"));
            }
            continue;
        }
        let s = if p == 0 { 0 } else { sub };
        let w = (img.width as usize + s) >> s;
        let h = (img.height as usize + s) >> s;
        if stride < w {
            return Err(Error::InvalidInput("stride below the plane width"));
        }
        let need = stride
            .checked_mul(h - 1)
            .and_then(|n| n.checked_add(w))
            .ok_or(Error::InvalidInput("plane size overflows"))?;
        let plane = plane
            .get(..need)
            .ok_or(Error::InvalidInput("plane too short"))?;
        if plane
            .chunks(stride)
            .any(|row| row.iter().take(w).any(|&v| v > max))
        {
            return Err(Error::InvalidInput("sample above (1 << bit_depth) - 1"));
        }
    }
    Ok(())
}

/// Encodes `img` as one AV1 key frame.
///
/// The size limits of `limits` are checked before anything else, the input next, and every
/// working buffer is charged to `max_alloc` before it is allocated. Cancel is checked once per
/// superblock row of each tile.
///
/// # Errors
/// `WidthLimit`, `HeightLimit`, `PixelLimit` for an image over `limits`; `InvalidInput` for an
/// image or options the encoder cannot encode (a size outside 1..=65536, a bit depth other
/// than 8 or 10, a plane too short or a stride below its width, a sample above
/// `(1 << bit_depth) - 1`, U or V not empty for `Mono`, `quality` above 100, a colour
/// description `color_config` cannot carry); `AllocLimit`, `OutOfMemory`; `Cancelled`.
pub fn encode(
    img: &Image<'_>,
    opts: &EncodeOptions,
    limits: &Limits,
    cancel: &AtomicBool,
) -> Result<Encoded, Error> {
    encode_frame(img, opts, limits, cancel, &DebugHooks::default()).map(|(e, _, _)| e)
}

/// [`encode`] with test hooks; also returns the frame state, whose `CurrFrame` is the
/// reconstruction, and the sum of the RD cost of the coded blocks.
pub(crate) fn encode_frame(
    img: &Image<'_>,
    opts: &EncodeOptions,
    limits: &Limits,
    cancel: &AtomicBool,
    hooks: &DebugHooks,
) -> Result<(Encoded, FrameState, u64), Error> {
    // Nothing is read or allocated for an image over the limits.
    if img.width > limits.max_width {
        return Err(Error::WidthLimit);
    }
    if img.height > limits.max_height {
        return Err(Error::HeightLimit);
    }
    if u64::from(img.width) * u64::from(img.height) > limits.max_pixels {
        return Err(Error::PixelLimit);
    }
    let sp = SeqParams {
        width: img.width,
        height: img.height,
        bit_depth: img.bit_depth,
        layout: img.layout,
        color: img.color,
        still_picture: opts.still_picture,
    };
    check_input(img, opts, &sp)?;
    let fp = FrameParams {
        base_q_idx: base_q_idx(opts.quality),
        delta_q_u_dc: 0,
        delta_q_u_ac: 0,
        // Loop filter and CDEF off.
        loop_filter_level: [0; 4],
        loop_filter_sharpness: 0,
        cdef_damping_minus_3: 0,
        cdef_bits: 0,
        cdef_y: [0; 8],
        cdef_uv: [0; 8],
        tiles: min_tile_layout(img.width, img.height),
    };
    let seq_payload = sequence_header(&sp)?;
    let mut w = BitWriter::new();
    frame_header(&mut w, &sp, &fp)?;
    // byte_alignment( ) after the frame header of an OBU_FRAME (spec 5.10).
    w.f(((8 - w.bit_len() % 8) % 8) as u32, 0);
    let header = w.into_bytes();

    // The decoder's view of the headers just written, which the decoder processes take.
    let seq = SequenceHeader::parse(&seq_payload, 0)?;
    let fh = FrameHeader::parse(
        &mut BitReader::new(&header),
        &seq,
        &mut RefState::default(),
        0,
        0,
    )?;
    let ledger = Arc::new(Ledger::default());
    ledger.reset(limits.max_alloc, 0)?;
    let mut fs = FrameState::new(&fh, &seq, &ledger)?;
    let mut frame_cdf = CdfContext::new_boxed();
    frame_cdf.init_non_coeff_cdfs();
    frame_cdf.init_coeff_cdfs(fh.base_q_idx);

    let ti = &fh.tile_info;
    let num_tiles = ti
        .tile_cols
        .checked_mul(ti.tile_rows)
        .ok_or(Error::AllocLimit)?;
    ledger.reserve(num_tiles.saturating_mul(size_of::<Vec<u8>>()))?;
    let mut tiles: Vec<Vec<u8>> = Vec::new();
    tiles
        .try_reserve_exact(num_tiles)
        .map_err(|_| Error::OutOfMemory)?;
    let mut sb_rows = 0;
    let mut rd_cost = 0u64;
    // Tiles run one after the other on the calling thread.
    for t in 0..num_tiles {
        let (row, col) = (t / ti.tile_cols, t % ti.tile_cols);
        let mut te = TileEncoder::new(row, col, &frame_cdf, &mut fs, &fh, &seq, img)?;
        te.fixed_modes = hooks.fixed_modes;
        let (bytes, rd) = te.encode_tile(cancel, hooks.cancel_after_sb_rows, &mut sb_rows)?;
        tiles.push(bytes);
        rd_cost = rd_cost.saturating_add(rd);
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(Error::Cancelled);
    }

    // frame_obu( ): the header, then tile_group_obu( ). With more than one tile:
    // tile_start_and_end_present_flag 0 and byte_alignment( ) (one zero byte), then
    // tile_size_minus_1 in TileSizeBytes (4, as the header writes) before every tile but the
    // last.
    let tile_bytes: usize = tiles.iter().map(|t| t.len().saturating_add(4)).sum();
    let payload_len = header.len().saturating_add(1).saturating_add(tile_bytes);
    let seq_obu_len = seq_payload.len().saturating_add(2);
    // The frame payload, then `obus` (the payload with up to 2 + 5 header bytes, the sequence
    // header OBU and the temporal delimiter).
    let total = payload_len
        .saturating_mul(2)
        .saturating_add(seq_obu_len.saturating_mul(2))
        .saturating_add(16);
    ledger.reserve(total)?;
    let mut payload = Vec::new();
    payload
        .try_reserve_exact(payload_len)
        .map_err(|_| Error::OutOfMemory)?;
    payload.extend_from_slice(&header);
    if num_tiles > 1 {
        payload.push(0);
    }
    for (i, t) in tiles.iter().enumerate() {
        if i + 1 < num_tiles {
            let size = u32::try_from(t.len().saturating_sub(1))
                .map_err(|_| Error::InvalidInput("tile too large"))?;
            payload.extend_from_slice(&size.to_le_bytes());
        }
        payload.extend_from_slice(t);
    }
    let mut sequence_header = Vec::new();
    write_obu(&mut sequence_header, OBU_SEQUENCE_HEADER, &seq_payload)?;
    let mut obus = Vec::new();
    obus.try_reserve_exact(
        sequence_header
            .len()
            .saturating_add(payload.len())
            .saturating_add(10),
    )
    .map_err(|_| Error::OutOfMemory)?;
    // The temporal delimiter OBU: obu_type 2, obu_has_size_field, size 0.
    obus.extend_from_slice(&[0x12, 0x00]);
    obus.extend_from_slice(&sequence_header);
    write_obu(&mut obus, OBU_FRAME, &payload)?;
    let encoded = Encoded {
        obus,
        sequence_header,
        av1c: av1c(&sp)?,
    };
    Ok((encoded, fs, rd_cost))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tile::PADDING_CHECKS;

    /// Every tile of the odd-size encodes passes the padding check of the decoder's exit
    /// process (spec 8.2.4): a symbol the encoder writes and the decoder does not read, or the
    /// reverse, at the end of a tile fails it even where the decoded samples agree. Decoded on
    /// one thread, which records the checks.
    #[test]
    fn tile_exit_padding() {
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let limits = Limits {
            max_threads: 1,
            ..Limits::default()
        };
        let cancel = AtomicBool::new(false);
        for (w, h) in [(1u32, 1u32), (1, 65), (65, 1), (63, 63), (130, 67)] {
            for layout in [Layout::Yuv420, Layout::Yuv444, Layout::Mono] {
                for bit_depth in [8u8, 10] {
                    let sub = usize::from(layout == Layout::Yuv420);
                    let np = if layout == Layout::Mono { 1 } else { 3 };
                    let max = (1u64 << bit_depth) - 1;
                    let mut planes: Vec<Vec<u16>> = Vec::new();
                    let mut strides = [0usize; 3];
                    for (p, stride) in strides.iter_mut().enumerate().take(np) {
                        let s = if p == 0 { 0 } else { sub };
                        let (pw, ph) = ((w as usize + s) >> s, (h as usize + s) >> s);
                        *stride = pw;
                        let plane = (0..pw * ph).map(|_| {
                            x ^= x << 13;
                            x ^= x >> 7;
                            x ^= x << 17;
                            (x % (max + 1)) as u16
                        });
                        planes.push(plane.collect());
                    }
                    let mut pl: [&[u16]; 3] = [&[]; 3];
                    for (d, p) in pl.iter_mut().zip(&planes) {
                        *d = p;
                    }
                    let img = Image {
                        width: w,
                        height: h,
                        bit_depth,
                        layout,
                        planes: pl,
                        strides,
                        color: ColorInfo {
                            color_primaries: 2,
                            transfer_characteristics: 2,
                            matrix_coefficients: 2,
                            color_range: false,
                            chroma_sample_position: 0,
                        },
                    };
                    for quality in [75, 100] {
                        let opts = EncodeOptions {
                            quality,
                            still_picture: bit_depth == 8,
                            ..EncodeOptions::default()
                        };
                        let enc = encode(&img, &opts, &limits, &cancel).unwrap();
                        PADDING_CHECKS.with(|v| v.borrow_mut().clear());
                        let frames = crate::decode(
                            &enc.obus,
                            crate::Format::Section5,
                            &crate::Options::default(),
                            &limits,
                            &cancel,
                        )
                        .unwrap();
                        assert_eq!(frames.len(), 1);
                        let checks = PADDING_CHECKS.with(|v| v.take());
                        let what = format!("{w}x{h} {layout:?} {bit_depth}-bit q {quality}");
                        assert!(!checks.is_empty(), "{what}: no tile decoded");
                        assert!(checks.iter().all(|&ok| ok), "{what}: {checks:?}");
                    }
                }
            }
        }
    }
}
