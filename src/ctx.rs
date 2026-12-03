//! The CDF selection of spec 9.3 for the block syntax elements that both the decoder
//! (`crate::tile`, `crate::coef`) and the encoder (`crate::enc`) code: one implementation, so
//! the encoder writes each symbol with the context the decoder derives. Each function takes the
//! frame state or context arrays it reads and the block position. Also `partition_blocks`,
//! the blocks a partition codes in coding order, and `get_tx_size`, which
//! both sides need to walk the transform blocks of a block, `get_tx_set` and the intra
//! transform type symbol maps, and the prediction inputs of a transform block that both sides
//! derive: `BlockDecoded` with `haveAboveRt` / `haveBelowLft`, `get_filter_type` and
//! `compute_tx_type`.
//!
//! The padded levels array behind the `coeff_base` and `coeff_br` contexts ([`LevelCtx`]) is
//! ported from dav1d's `src/recon_tmpl.c` (`decode_coefs`; Copyright 2018-2019, VideoLAN and
//! dav1d authors, Copyright 2018-2019, Two Orioles, LLC; BSD-2-Clause, see NOTICE and
//! docs/dependencies.md).

use crate::cdf::CdfContext;
use crate::consts::*;
use crate::frame::FrameState;
use crate::tables::{
    ADJUSTED_TX_SIZE, BLOCK_HEIGHT, BLOCK_WIDTH, MAX_TX_SIZE_RECT, MI_HEIGHT_LOG2, MI_WIDTH_LOG2,
    MODE_TO_TXFM, NUM_4X4_BLOCKS_WIDE, PARTITION_SUBSIZE, SIG_REF_DIFF_OFFSET, SUBSAMPLED_SIZE,
    TX_HEIGHT, TX_SIZE_SQR, TX_SIZE_SQR_UP, TX_WIDTH, TX_WIDTH_LOG2,
};
use crate::tile::fill_cols;

/// `Intra_Mode_Context` (spec 9.3, `intra_frame_y_mode`).
const INTRA_MODE_CONTEXT: [usize; INTRA_MODES] = [0, 1, 2, 3, 4, 4, 4, 4, 3, 0, 1, 2, 0];

/// Index into the per-mode-info arrays of `fs`.
fn mi_idx(fs: &FrameState, row: usize, col: usize) -> usize {
    row * fs.mi_cols + col
}

/// The `ctx` of the `partition`, `split_or_horz` and `split_or_vert` CDF selection.
pub(crate) fn partition_ctx(
    fs: &FrameState,
    r: usize,
    c: usize,
    b_size: usize,
    avail_u: bool,
    avail_l: bool,
) -> usize {
    let bsl = MI_WIDTH_LOG2[b_size];
    let above = avail_u && MI_WIDTH_LOG2[usize::from(fs.mi_sizes[mi_idx(fs, r - 1, c)])] < bsl;
    let left = avail_l && MI_HEIGHT_LOG2[usize::from(fs.mi_sizes[mi_idx(fs, r, c - 1)])] < bsl;
    usize::from(left) * 2 + usize::from(above)
}

/// The `partition` CDF of a block of size `b_size` for context `ctx`.
pub(crate) fn partition_cdf(cdf: &mut CdfContext, b_size: usize, ctx: usize) -> &mut [u16] {
    match MI_WIDTH_LOG2[b_size] {
        1 => &mut cdf.partition_w8_cdf[ctx][..],
        2 => &mut cdf.partition_w16_cdf[ctx][..],
        3 => &mut cdf.partition_w32_cdf[ctx][..],
        4 => &mut cdf.partition_w64_cdf[ctx][..],
        _ => &mut cdf.partition_w128_cdf[ctx][..],
    }
}

/// The CDF of `split_or_horz` (`horz` true) or `split_or_vert` (spec 9.3), made from the
/// `partition` CDF `row` of the block: symbol 1 is `PARTITION_SPLIT`. The caller codes with it
/// and drops it.
pub(crate) fn split_or_cdf(row: &[u16], b_size: usize, horz: bool) -> [u16; 3] {
    let p = |x: usize| -> i32 {
        let a = i32::from(row.get(x).copied().unwrap_or(0));
        let b = i32::from(row.get(x - 1).copied().unwrap_or(0));
        a - b
    };
    let mut psum = if horz {
        p(PARTITION_VERT)
            + p(PARTITION_SPLIT)
            + p(PARTITION_HORZ_A)
            + p(PARTITION_VERT_A)
            + p(PARTITION_VERT_B)
    } else {
        p(PARTITION_HORZ)
            + p(PARTITION_SPLIT)
            + p(PARTITION_HORZ_A)
            + p(PARTITION_HORZ_B)
            + p(PARTITION_VERT_A)
    };
    if b_size != BLOCK_128X128 {
        psum += if horz {
            p(PARTITION_VERT_4)
        } else {
            p(PARTITION_HORZ_4)
        };
    }
    [((1 << 15) - psum) as u16, 1 << 15, 0]
}

/// What spec 5.11.4 `decode_partition( r, c, bSize )` visits for `partition`, in coding order,
/// as (row, column, size): the four `decode_partition( )` calls of `PARTITION_SPLIT`, else the
/// `decode_block( )` calls. The second value is how many of the entries are used: a block the
/// spec skips past the last row or column of mode info (`mi_rows`, `mi_cols`) is left out. The
/// caller has checked that the partition is allowed for `b_size`.
pub(crate) fn partition_blocks(
    partition: usize,
    r: usize,
    c: usize,
    b_size: usize,
    mi_rows: usize,
    mi_cols: usize,
) -> ([(usize, usize, usize); 4], usize) {
    let h = NUM_4X4_BLOCKS_WIDE[b_size] >> 1;
    let q = h >> 1;
    let sub = PARTITION_SUBSIZE[partition][b_size];
    let split = PARTITION_SUBSIZE[PARTITION_SPLIT][b_size];
    let z = (0, 0, 0);
    match partition {
        PARTITION_NONE => ([(r, c, sub), z, z, z], 1),
        PARTITION_HORZ => (
            [(r, c, sub), (r + h, c, sub), z, z],
            1 + usize::from(r + h < mi_rows),
        ),
        PARTITION_VERT => (
            [(r, c, sub), (r, c + h, sub), z, z],
            1 + usize::from(c + h < mi_cols),
        ),
        PARTITION_SPLIT => (
            [
                (r, c, sub),
                (r, c + h, sub),
                (r + h, c, sub),
                (r + h, c + h, sub),
            ],
            4,
        ),
        PARTITION_HORZ_A => ([(r, c, split), (r, c + h, split), (r + h, c, sub), z], 3),
        PARTITION_HORZ_B => (
            [(r, c, sub), (r + h, c, split), (r + h, c + h, split), z],
            3,
        ),
        PARTITION_VERT_A => ([(r, c, split), (r + h, c, split), (r, c + h, sub), z], 3),
        PARTITION_VERT_B => (
            [(r, c, sub), (r, c + h, split), (r + h, c + h, split), z],
            3,
        ),
        PARTITION_HORZ_4 => (
            [
                (r, c, sub),
                (r + q, c, sub),
                (r + q * 2, c, sub),
                (r + q * 3, c, sub),
            ],
            3 + usize::from(r + q * 3 < mi_rows),
        ),
        _ => (
            [
                (r, c, sub),
                (r, c + q, sub),
                (r, c + q * 2, sub),
                (r, c + q * 3, sub),
            ],
            3 + usize::from(c + q * 3 < mi_cols),
        ),
    }
}

/// The `ctx` of the `skip` CDF selection: the skip flags of the block above and to the left.
pub(crate) fn skip_ctx(fs: &FrameState, r: usize, c: usize, avail_u: bool, avail_l: bool) -> usize {
    let mut ctx = 0;
    if avail_u {
        ctx += usize::from(fs.skips[mi_idx(fs, r - 1, c)]);
    }
    if avail_l {
        ctx += usize::from(fs.skips[mi_idx(fs, r, c - 1)]);
    }
    ctx
}

/// The `(abovectx, leftctx)` of the `intra_frame_y_mode` CDF selection.
pub(crate) fn intra_y_mode_ctx(
    fs: &FrameState,
    r: usize,
    c: usize,
    avail_u: bool,
    avail_l: bool,
) -> (usize, usize) {
    let above_mode = if avail_u {
        usize::from(fs.y_modes[mi_idx(fs, r - 1, c)])
    } else {
        DC_PRED
    };
    let left_mode = if avail_l {
        usize::from(fs.y_modes[mi_idx(fs, r, c - 1)])
    } else {
        DC_PRED
    };
    (
        INTRA_MODE_CONTEXT[above_mode.min(INTRA_MODES - 1)],
        INTRA_MODE_CONTEXT[left_mode.min(INTRA_MODES - 1)],
    )
}

/// Whether `uv_mode` uses the CFL-allowed CDF (spec 5.11.7 `CflAllowed`).
pub(crate) fn cfl_allowed(lossless: bool, mi_size: usize, ssx: usize, ssy: usize) -> bool {
    if lossless {
        SUBSAMPLED_SIZE[mi_size][ssx][ssy] == BLOCK_4X4
    } else {
        BLOCK_WIDTH[mi_size].max(BLOCK_HEIGHT[mi_size]) <= 32
    }
}

/// The `ctx` of the `tx_depth` CDF selection (spec 9.3) for the block at (`r`, `c`).
/// `get_above_tx_width` and `get_left_tx_height` are evaluated at the block's own row and
/// column, where a skipped inter neighbour has already been handled by the `IsInters` test.
pub(crate) fn tx_depth_ctx(
    fs: &FrameState,
    r: usize,
    c: usize,
    avail_u: bool,
    avail_l: bool,
    max_rect_tx_size: usize,
) -> usize {
    let max_tx_width = TX_WIDTH[max_rect_tx_size];
    let max_tx_height = TX_HEIGHT[max_rect_tx_size];
    let above_w = if avail_u {
        let i = mi_idx(fs, r - 1, c);
        if fs.is_inters[i] {
            BLOCK_WIDTH[usize::from(fs.mi_sizes[i])]
        } else {
            TX_WIDTH[usize::from(fs.tx_sizes[i])]
        }
    } else {
        0
    };
    let left_h = if avail_l {
        let i = mi_idx(fs, r, c - 1);
        if fs.is_inters[i] {
            BLOCK_HEIGHT[usize::from(fs.mi_sizes[i])]
        } else {
            TX_HEIGHT[usize::from(fs.tx_sizes[i])]
        }
    } else {
        0
    };
    usize::from(above_w >= max_tx_width) + usize::from(left_h >= max_tx_height)
}

/// Spec 5.11.37 `get_tx_size( plane, txSz )` for a block of size `mi_size`; (`ssx`, `ssy`)
/// is the subsampling of `plane`.
pub(crate) fn get_tx_size(
    mi_size: usize,
    plane: usize,
    tx_sz: usize,
    ssx: usize,
    ssy: usize,
) -> usize {
    if plane == 0 {
        return tx_sz;
    }
    let uv_tx = MAX_TX_SIZE_RECT[SUBSAMPLED_SIZE[mi_size][ssx][ssy]];
    if TX_WIDTH[uv_tx] == 64 || TX_HEIGHT[uv_tx] == 64 {
        if TX_WIDTH[uv_tx] == 16 {
            return TX_16X32;
        }
        if TX_HEIGHT[uv_tx] == 16 {
            return TX_32X16;
        }
        return TX_32X32;
    }
    uv_tx
}

/// The `tx_depth` CDF of a block with `MaxTxDepth` `max_tx_depth` for context `ctx`.
pub(crate) fn tx_depth_cdf(cdf: &mut CdfContext, max_tx_depth: usize, ctx: usize) -> &mut [u16] {
    match max_tx_depth {
        4 => &mut cdf.tx_64x64_cdf[ctx][..],
        3 => &mut cdf.tx_32x32_cdf[ctx][..],
        2 => &mut cdf.tx_16x16_cdf[ctx][..],
        _ => &mut cdf.tx_8x8_cdf[ctx][..],
    }
}

/// `Tx_Type_Intra_Inv_Set1` (spec 5.11.47).
pub(crate) const TX_TYPE_INTRA_INV_SET1: [usize; 7] =
    [IDTX, DCT_DCT, V_DCT, H_DCT, ADST_ADST, ADST_DCT, DCT_ADST];

/// `Tx_Type_Intra_Inv_Set2` (spec 5.11.47).
pub(crate) const TX_TYPE_INTRA_INV_SET2: [usize; 5] =
    [IDTX, DCT_DCT, ADST_ADST, ADST_DCT, DCT_ADST];

/// `Coeff_Base_Pos_Ctx_Offset` (spec 9.3, `coeff_base`).
const COEFF_BASE_POS_CTX_OFFSET: [usize; 3] = [
    SIG_COEF_CONTEXTS_2D,
    SIG_COEF_CONTEXTS_2D + 5,
    SIG_COEF_CONTEXTS_2D + 10,
];

/// `Mag_Ref_Offset_With_Tx_Class` (spec 9.3, `coeff_br`): `[ row, col ]` offsets. The decoder
/// reads the first three `Sig_Ref_Diff_Offset` entries instead, which are the same (tested).
#[cfg(test)]
const MAG_REF_OFFSET_WITH_TX_CLASS: [[[usize; 2]; 3]; 3] = [
    [[0, 1], [1, 0], [1, 1]],
    [[0, 1], [1, 0], [0, 2]],
    [[0, 1], [1, 0], [2, 0]],
];

/// `Coeff_Base_Ctx_Offset[ TX_SIZES_ALL ][ 5 ][ 5 ]` (spec 9.3, `coeff_base`).
const COEFF_BASE_CTX_OFFSET: [[[u8; 5]; 5]; TX_SIZES_ALL] = [
    [
        [0, 1, 6, 6, 0],
        [1, 6, 6, 21, 0],
        [6, 6, 21, 21, 0],
        [6, 21, 21, 21, 0],
        [0, 0, 0, 0, 0],
    ],
    [
        [0, 1, 6, 6, 21],
        [1, 6, 6, 21, 21],
        [6, 6, 21, 21, 21],
        [6, 21, 21, 21, 21],
        [21, 21, 21, 21, 21],
    ],
    [
        [0, 1, 6, 6, 21],
        [1, 6, 6, 21, 21],
        [6, 6, 21, 21, 21],
        [6, 21, 21, 21, 21],
        [21, 21, 21, 21, 21],
    ],
    [
        [0, 1, 6, 6, 21],
        [1, 6, 6, 21, 21],
        [6, 6, 21, 21, 21],
        [6, 21, 21, 21, 21],
        [21, 21, 21, 21, 21],
    ],
    [
        [0, 1, 6, 6, 21],
        [1, 6, 6, 21, 21],
        [6, 6, 21, 21, 21],
        [6, 21, 21, 21, 21],
        [21, 21, 21, 21, 21],
    ],
    [
        [0, 11, 11, 11, 0],
        [11, 11, 11, 11, 0],
        [6, 6, 21, 21, 0],
        [6, 21, 21, 21, 0],
        [21, 21, 21, 21, 0],
    ],
    [
        [0, 16, 6, 6, 21],
        [16, 16, 6, 21, 21],
        [16, 16, 21, 21, 21],
        [16, 16, 21, 21, 21],
        [0, 0, 0, 0, 0],
    ],
    [
        [0, 11, 11, 11, 11],
        [11, 11, 11, 11, 11],
        [6, 6, 21, 21, 21],
        [6, 21, 21, 21, 21],
        [21, 21, 21, 21, 21],
    ],
    [
        [0, 16, 6, 6, 21],
        [16, 16, 6, 21, 21],
        [16, 16, 21, 21, 21],
        [16, 16, 21, 21, 21],
        [16, 16, 21, 21, 21],
    ],
    [
        [0, 11, 11, 11, 11],
        [11, 11, 11, 11, 11],
        [6, 6, 21, 21, 21],
        [6, 21, 21, 21, 21],
        [21, 21, 21, 21, 21],
    ],
    [
        [0, 16, 6, 6, 21],
        [16, 16, 6, 21, 21],
        [16, 16, 21, 21, 21],
        [16, 16, 21, 21, 21],
        [16, 16, 21, 21, 21],
    ],
    [
        [0, 11, 11, 11, 11],
        [11, 11, 11, 11, 11],
        [6, 6, 21, 21, 21],
        [6, 21, 21, 21, 21],
        [21, 21, 21, 21, 21],
    ],
    [
        [0, 16, 6, 6, 21],
        [16, 16, 6, 21, 21],
        [16, 16, 21, 21, 21],
        [16, 16, 21, 21, 21],
        [16, 16, 21, 21, 21],
    ],
    [
        [0, 11, 11, 11, 0],
        [11, 11, 11, 11, 0],
        [6, 6, 21, 21, 0],
        [6, 21, 21, 21, 0],
        [21, 21, 21, 21, 0],
    ],
    [
        [0, 16, 6, 6, 21],
        [16, 16, 6, 21, 21],
        [16, 16, 21, 21, 21],
        [16, 16, 21, 21, 21],
        [0, 0, 0, 0, 0],
    ],
    [
        [0, 11, 11, 11, 11],
        [11, 11, 11, 11, 11],
        [6, 6, 21, 21, 21],
        [6, 21, 21, 21, 21],
        [21, 21, 21, 21, 21],
    ],
    [
        [0, 16, 6, 6, 21],
        [16, 16, 6, 21, 21],
        [16, 16, 21, 21, 21],
        [16, 16, 21, 21, 21],
        [16, 16, 21, 21, 21],
    ],
    [
        [0, 11, 11, 11, 11],
        [11, 11, 11, 11, 11],
        [6, 6, 21, 21, 21],
        [6, 21, 21, 21, 21],
        [21, 21, 21, 21, 21],
    ],
    [
        [0, 16, 6, 6, 21],
        [16, 16, 6, 21, 21],
        [16, 16, 21, 21, 21],
        [16, 16, 21, 21, 21],
        [16, 16, 21, 21, 21],
    ],
];

/// Zero columns right of, and zero rows below, the levels of a transform block in
/// `TileDecoder::levels` (dav1d's approach): the largest offset of `Sig_Ref_Diff_Offset`
/// (spec 9.3), so the context reads of `LevelCtx::base_ctx` and `LevelCtx::br_ctx` stay inside
/// the padded block and read zero where the spec skips a position outside the block.
pub(crate) const TX_PAD: usize = 4;

/// The padded levels of the largest coded area (32x32).
pub(crate) const LEVELS_LEN: usize = (32 + TX_PAD) * (32 + TX_PAD);

/// `get_tx_class( txType )` (spec 9.3, `coeff_base`).
pub(crate) fn get_tx_class(tx_type: usize) -> usize {
    match tx_type {
        V_DCT | V_ADST | V_FLIPADST => TX_CLASS_VERT,
        H_DCT | H_ADST | H_FLIPADST => TX_CLASS_HORIZ,
        _ => TX_CLASS_2D,
    }
}

/// The `ctx` of `coeff_base_eob`: `get_coeff_base_ctx( ..., isEob = 1 ) - SIG_COEF_CONTEXTS +
/// SIG_COEF_CONTEXTS_EOB` (spec 9.3), for the scan index `c`.
pub(crate) fn coeff_base_eob_ctx(tx_sz: usize, c: usize) -> usize {
    let adj = ADJUSTED_TX_SIZE[tx_sz];
    let area = TX_HEIGHT[adj] << TX_WIDTH_LOG2[adj];
    if c == 0 {
        0
    } else if c <= area / 8 {
        1
    } else if c <= area / 4 {
        2
    } else {
        3
    }
}

/// The per-block setup of the `coeff_base` and `coeff_br` contexts (spec 9.3): the layout of
/// the padded levels (see [`TX_PAD`]) and the neighbour offsets of the transform class as flat
/// indices, so the coefficient loop does no table lookups for them.
pub(crate) struct LevelCtx {
    /// `bwl`: log2 of the coded width.
    pub bwl: usize,
    /// The row stride of the padded levels.
    pub stride: usize,
    /// `Sig_Ref_Diff_Offset[ txClass ]` as offsets into the levels.
    base_offs: [usize; 5],
    /// `Coeff_Base_Ctx_Offset[ txSz ]`.
    base_ctx_offset: [[u8; 5]; 5],
}

impl LevelCtx {
    pub(crate) fn new(tx_sz: usize, tx_class: usize) -> LevelCtx {
        let bwl = TX_WIDTH_LOG2[ADJUSTED_TX_SIZE[tx_sz]];
        let stride = (1 << bwl) + TX_PAD;
        LevelCtx {
            bwl,
            stride,
            base_offs: SIG_REF_DIFF_OFFSET[tx_class].map(|o| o[0] * stride + o[1]),
            base_ctx_offset: COEFF_BASE_CTX_OFFSET[tx_sz],
        }
    }

    /// The sums of the packed levels (see [`pack_level`]) of the five `Sig_Ref_Diff_Offset`
    /// neighbours of (`row`, `col`) and of the first three of them. The three
    /// `Mag_Ref_Offset_With_Tx_Class` neighbours of `coeff_br` are those first three for every
    /// class (spec 9.3), so one set of loads serves [`LevelCtx::base_ctx`] and
    /// [`LevelCtx::br_ctx`].
    #[inline(always)]
    pub(crate) fn neighbours(&self, levels: &[u8], row: usize, col: usize) -> (usize, usize) {
        let i = row * self.stride + col;
        let at = |k: usize| usize::from(levels[i + self.base_offs[k]]);
        let s3 = at(0) + at(1) + at(2);
        (s3 + at(3) + at(4), s3)
    }

    /// `get_coeff_base_ctx( txSz, plane, x4, y4, pos, c, 0 )` (spec 9.3, `coeff_base`) at
    /// (`row`, `col`) for the transform class `CLASS`, except that the DC position of a 2D
    /// class (context 0, no neighbours) is the caller's. `s5` is the first sum of
    /// [`LevelCtx::neighbours`].
    ///
    /// The spec's `Min( 3, level )` sum S and the plain sum L of the five neighbours give
    /// `s5 = 64 S + L`. When S <= 7, at most two neighbours are 3 or more, so L <= 36 < 64 and
    /// `( s5 + 64 ) >> 7 == ( S + 1 ) >> 1`; when S >= 8, `s5 > 512` and the result is 4.
    #[inline(always)]
    pub(crate) fn base_ctx<const CLASS: usize>(&self, s5: usize, row: usize, col: usize) -> usize {
        let ctx = if s5 > 512 { 4 } else { (s5 + 64) >> 7 };
        if CLASS == TX_CLASS_2D {
            return ctx + usize::from(self.base_ctx_offset[row.min(4)][col.min(4)]);
        }
        let idx = if CLASS == TX_CLASS_VERT { row } else { col };
        ctx + COEFF_BASE_POS_CTX_OFFSET[idx.min(2)]
    }

    /// The `ctx` of `coeff_br` (spec 9.3) at (`row`, `col`). `s3` is the second sum of
    /// [`LevelCtx::neighbours`]: the levels (at most 15, so the spec's `Min( 15, level )` is
    /// the identity) are the low 6 bits of the packed values, and their sum is at most 45, so
    /// it does not carry into the `Min( 3, level )` bits.
    #[inline(always)]
    pub(crate) fn br_ctx<const CLASS: usize>(&self, s3: usize, row: usize, col: usize) -> usize {
        let mag = (((s3 & 63) + 1) >> 1).min(6);
        if row == 0 && col == 0 {
            mag
        } else if CLASS == TX_CLASS_2D {
            if row < 2 && col < 2 {
                mag + 7
            } else {
                mag + 14
            }
        } else if CLASS == TX_CLASS_HORIZ {
            if col == 0 { mag + 7 } else { mag + 14 }
        } else if row == 0 {
            mag + 7
        } else {
            mag + 14
        }
    }
}

/// A level (at most 15) as stored in the padded levels: `level | Min( 3, level ) << 6` (dav1d's
/// way to get the sum of the `Min( 3, level )` of the base context with the same loads as the
/// plain sum of the br context).
#[inline(always)]
pub(crate) fn pack_level(level: usize) -> u8 {
    (level | (level.min(3) << 6)) as u8
}

/// The entries `start..start + n` of an above or left context array that lie inside the plane
/// (index below `max`): the positions the spec's context loops visit.
pub(crate) fn ctx_run(v: &[u8], start: usize, n: usize, max: usize) -> &[u8] {
    v.get(start..start + n.min(max.saturating_sub(start)))
        .unwrap_or_default()
}

/// The `ctx` of `dc_sign` (spec 9.3) from the in-plane runs of `AboveDcContext` and
/// `LeftDcContext`.
pub(crate) fn dc_sign_ctx(above: &[u8], left: &[u8]) -> usize {
    let dc_sign: i32 = above
        .iter()
        .chain(left)
        .map(|&s| i32::from(s == 2) - i32::from(s == 1))
        .sum();
    match dc_sign {
        ..0 => 1,
        0 => 0,
        _ => 2,
    }
}

/// The `( TxSizeSqr + TxSizeSqrUp + 1 ) >> 1` index of the coefficient CDFs (spec 9.3,
/// `all_zero` and the others of `coeffs( )`).
pub(crate) fn tx_sz_ctx(tx_sz: usize) -> usize {
    (TX_SIZE_SQR[tx_sz] + TX_SIZE_SQR_UP[tx_sz] + 1) >> 1
}

/// Spec 5.11.48 `get_tx_set( txSz )`.
pub(crate) fn get_tx_set(tx_sz: usize, is_inter: bool, reduced_tx_set: bool) -> usize {
    let tx_sz_sqr = TX_SIZE_SQR[tx_sz];
    let tx_sz_sqr_up = TX_SIZE_SQR_UP[tx_sz];
    if tx_sz_sqr_up > TX_32X32 {
        return TX_SET_DCTONLY;
    }
    if is_inter {
        return if reduced_tx_set || tx_sz_sqr_up == TX_32X32 {
            TX_SET_INTER_3
        } else if tx_sz_sqr == TX_16X16 {
            TX_SET_INTER_2
        } else {
            TX_SET_INTER_1
        };
    }
    if tx_sz_sqr_up >= TX_32X32 {
        TX_SET_DCTONLY
    } else if reduced_tx_set || tx_sz_sqr == TX_16X16 {
        TX_SET_INTRA_2
    } else {
        TX_SET_INTRA_1
    }
}

/// The `ctx` of `all_zero` (spec 9.3) for a transform block of size `tx_sz` in `plane`, whose
/// block has the residual size `plane_bsize` (`get_plane_residual_size( MiSize, plane )`). The
/// slices are the in-plane runs ([`ctx_run`]) of `AboveLevelContext`, `LeftLevelContext`,
/// `AboveDcContext` and `LeftDcContext` over the transform block.
pub(crate) fn all_zero_ctx(
    plane: usize,
    tx_sz: usize,
    plane_bsize: usize,
    above_level: &[u8],
    left_level: &[u8],
    above_dc: &[u8],
    left_dc: &[u8],
) -> usize {
    let w = TX_WIDTH[tx_sz];
    let h = TX_HEIGHT[tx_sz];
    let bw = BLOCK_WIDTH[plane_bsize];
    let bh = BLOCK_HEIGHT[plane_bsize];
    if plane == 0 {
        let top = above_level.iter().copied().max().unwrap_or(0);
        let left = left_level.iter().copied().max().unwrap_or(0);
        if bw == w && bh == h {
            0
        } else if top == 0 && left == 0 {
            1
        } else if top == 0 || left == 0 {
            2 + usize::from(top.max(left) > 3)
        } else if top.max(left) <= 3 {
            4
        } else if top.min(left) <= 3 {
            5
        } else {
            6
        }
    } else {
        let or = |a: &[u8], b: &[u8]| a.iter().chain(b).fold(0u8, |acc, &v| acc | v);
        let above = or(above_level, above_dc);
        let left = or(left_level, left_dc);
        let mut ctx = usize::from(above != 0) + usize::from(left != 0) + 7;
        if bw * bh > w * h {
            ctx += 3;
        }
        ctx
    }
}

/// `Tx_Type_In_Set_Intra` (spec 5.11.40).
const TX_TYPE_IN_SET_INTRA: [[u8; TX_TYPES]; TX_SET_TYPES_INTRA] = [
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0],
    [1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
];

/// `Tx_Type_In_Set_Inter` (spec 5.11.40).
const TX_TYPE_IN_SET_INTER: [[u8; TX_TYPES]; TX_SET_TYPES_INTER] = [
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
];

/// `is_tx_type_in_set( txSet, txType )` for an intra block (spec 5.11.40); false for a set or
/// type out of range.
pub(crate) fn is_tx_type_in_set(tx_set: usize, tx_type: usize) -> bool {
    TX_TYPE_IN_SET_INTRA
        .get(tx_set)
        .and_then(|s| s.get(tx_type))
        .is_some_and(|&v| v != 0)
}

/// `is_tx_type_in_set( txSet, txType )` for an inter block (spec 5.11.40).
fn is_tx_type_in_set_inter(tx_set: usize, tx_type: usize) -> bool {
    TX_TYPE_IN_SET_INTER[tx_set][tx_type] != 0
}

/// Spec 5.11.40 `compute_tx_type( plane, txSz, blockX, blockY )`, with `blockX` and `blockY`
/// the `x4` and `y4` of the transform block. `luma_tx_type` is `TxTypes[ blockY ][ blockX ]`
/// of the luma transform block just coded (only read when `plane` is 0); `mi_row`, `mi_col`,
/// `uv_mode`, `is_inter` and `lossless` are those of the block. An inter block's chroma reads
/// the luma type back from `fs.tx_types`.
pub(crate) fn compute_tx_type(
    fs: &FrameState,
    plane: usize,
    tx_sz: usize,
    block_x: usize,
    block_y: usize,
    luma_tx_type: usize,
    mi_row: usize,
    mi_col: usize,
    uv_mode: usize,
    is_inter: bool,
    lossless: bool,
    reduced_tx_set: bool,
) -> usize {
    if lossless || TX_SIZE_SQR_UP[tx_sz] > TX_32X32 {
        return DCT_DCT;
    }
    let tx_set = get_tx_set(tx_sz, is_inter, reduced_tx_set);
    if plane == 0 {
        return luma_tx_type;
    }
    if is_inter {
        let x4 = mi_col.max(block_x << fs.subsampling_x);
        let y4 = mi_row.max(block_y << fs.subsampling_y);
        let tx_type = fs
            .tx_types
            .get(mi_idx(fs, y4, x4))
            .map_or(DCT_DCT, |&t| usize::from(t));
        return if is_tx_type_in_set_inter(tx_set, tx_type) {
            tx_type
        } else {
            DCT_DCT
        };
    }
    let tx_type = MODE_TO_TXFM.get(uv_mode).copied().unwrap_or(DCT_DCT);
    if is_tx_type_in_set(tx_set, tx_type) {
        tx_type
    } else {
        DCT_DCT
    }
}

/// `get_filter_type( plane )` (spec 7.11.2.8) of the block at (`mi_row`, `mi_col`), with
/// `avail_u` and `avail_l` those of `plane` (`AvailU` / `AvailUChroma`, `AvailL` /
/// `AvailLChroma`).
pub(crate) fn get_filter_type(
    fs: &FrameState,
    plane: usize,
    mi_row: usize,
    mi_col: usize,
    avail_u: bool,
    avail_l: bool,
) -> bool {
    let ssx = fs.subsampling_x != 0;
    let ssy = fs.subsampling_y != 0;
    let mut above_smooth = false;
    let mut left_smooth = false;
    if avail_u {
        let mut r = mi_row as isize - 1;
        let mut c = mi_col as isize;
        if plane > 0 {
            if ssx && mi_col & 1 == 0 {
                c += 1;
            }
            if ssy && mi_row & 1 != 0 {
                r -= 1;
            }
        }
        above_smooth = is_smooth(fs, r, c, plane);
    }
    if avail_l {
        let mut r = mi_row as isize;
        let mut c = mi_col as isize - 1;
        if plane > 0 {
            if ssx && mi_col & 1 != 0 {
                c -= 1;
            }
            if ssy && mi_row & 1 == 0 {
                r += 1;
            }
        }
        left_smooth = is_smooth(fs, r, c, plane);
    }
    above_smooth || left_smooth
}

/// `is_smooth( row, col, plane )` (spec 7.11.2.8). Every block of an intra frame is intra, so
/// the `RefFrames` test of the spec never returns early. A position outside the frame is not
/// smooth.
fn is_smooth(fs: &FrameState, row: isize, col: isize, plane: usize) -> bool {
    let (Ok(row), Ok(col)) = (usize::try_from(row), usize::try_from(col)) else {
        return false;
    };
    if row >= fs.mi_rows || col >= fs.mi_cols {
        return false;
    }
    let i = mi_idx(fs, row, col);
    let mode = if plane == 0 {
        fs.y_modes.get(i)
    } else {
        fs.uv_modes.get(i)
    };
    matches!(
        mode.map(|&m| usize::from(m)),
        Some(SMOOTH_PRED | SMOOTH_V_PRED | SMOOTH_H_PRED)
    )
}

/// Side of the `BlockDecoded` array: `sbSize4 + 1` entries plus the -1 row and column.
pub(crate) const BD: usize = 35;

/// `BlockDecoded[ plane ][ y ][ x ]` (spec 5.11.3) stored at `[ y + 1 ][ x + 1 ]`; read and
/// written through [`block_decoded_at`] and [`set_block_decoded`].
pub(crate) type BlockDecoded = [[[bool; BD]; BD]; 3];

/// `BlockDecoded[ plane ][ y ][ x ]`; false outside the stored range (`y`, `x` from -1).
pub(crate) fn block_decoded_at(bd: &BlockDecoded, plane: usize, y: i32, x: i32) -> bool {
    let (Ok(y), Ok(x)) = (usize::try_from(y + 1), usize::try_from(x + 1)) else {
        return false;
    };
    bd.get(plane)
        .and_then(|p| p.get(y))
        .and_then(|row| row.get(x))
        .copied()
        .unwrap_or(false)
}

/// Sets `BlockDecoded[ plane ][ y ][ x ]` to `value`; ignored outside the stored range.
pub(crate) fn set_block_decoded(bd: &mut BlockDecoded, plane: usize, y: i32, x: i32, value: bool) {
    let (Ok(y), Ok(x)) = (usize::try_from(y + 1), usize::try_from(x + 1)) else {
        return;
    };
    if let Some(b) = bd
        .get_mut(plane)
        .and_then(|p| p.get_mut(y))
        .and_then(|row| row.get_mut(x))
    {
        *b = value;
    }
}

/// `clear_block_decoded_flags( r, c, sbSize4 )` (spec 5.11.3) in a tile whose mode info ends
/// at `mi_row_end`, `mi_col_end`.
pub(crate) fn clear_block_decoded_flags(
    bd: &mut BlockDecoded,
    fs: &FrameState,
    r: usize,
    c: usize,
    sb_size4: usize,
    mi_row_end: usize,
    mi_col_end: usize,
) {
    for plane in 0..fs.num_planes {
        let (sub_x, sub_y) = if plane > 0 {
            (fs.subsampling_x, fs.subsampling_y)
        } else {
            (0, 0)
        };
        let sb_width4 = ((mi_col_end - c) >> sub_x) as i32;
        let sb_height4 = ((mi_row_end - r) >> sub_y) as i32;
        let ymax = (sb_size4 >> sub_y) as i32;
        let xmax = (sb_size4 >> sub_x) as i32;
        for y in -1..=ymax {
            for x in -1..=xmax {
                let v = (y < 0 && x < sb_width4) || (x < 0 && y < sb_height4);
                set_block_decoded(bd, plane, y, x, v);
            }
        }
        set_block_decoded(bd, plane, ymax, -1, false);
    }
}

/// `subBlockMiRow` and `subBlockMiCol` (spec 5.11.35) of the transform block at (`start_x`,
/// `start_y`) of a plane with subsampling (`sub_x`, `sub_y`).
pub(crate) fn sub_block_mi(
    start_x: usize,
    start_y: usize,
    sub_x: usize,
    sub_y: usize,
    use_128x128_superblock: bool,
) -> (i32, i32) {
    let row = (start_y << sub_y) >> MI_SIZE_LOG2;
    let col = (start_x << sub_x) >> MI_SIZE_LOG2;
    let sb_mask = if use_128x128_superblock { 31 } else { 15 };
    (
        ((row & sb_mask) >> sub_y) as i32,
        ((col & sb_mask) >> sub_x) as i32,
    )
}

/// `haveAboveRt` (spec 5.11.35) of a transform block of size `tx_sz` at `sub_block_mi` (`sb`).
pub(crate) fn have_above_right(
    bd: &BlockDecoded,
    plane: usize,
    sb: (i32, i32),
    tx_sz: usize,
) -> bool {
    let step_x = (TX_WIDTH[tx_sz] >> MI_SIZE_LOG2) as i32;
    block_decoded_at(bd, plane, sb.0 - 1, sb.1 + step_x)
}

/// `haveBelowLft` (spec 5.11.35) of a transform block of size `tx_sz` at `sub_block_mi` (`sb`).
pub(crate) fn have_below_left(
    bd: &BlockDecoded,
    plane: usize,
    sb: (i32, i32),
    tx_sz: usize,
) -> bool {
    let step_y = (TX_HEIGHT[tx_sz] >> MI_SIZE_LOG2) as i32;
    block_decoded_at(bd, plane, sb.0 + step_y, sb.1 - 1)
}

/// The end of spec 5.11.35: `BlockDecoded` set to `value` (true there) for the transform
/// block of size `tx_sz` at `sub_block_mi` (`sb`, not negative).
pub(crate) fn set_tx_block_decoded(
    bd: &mut BlockDecoded,
    plane: usize,
    sb: (i32, i32),
    tx_sz: usize,
    value: bool,
) {
    let step_x = TX_WIDTH[tx_sz] >> MI_SIZE_LOG2;
    let step_y = TX_HEIGHT[tx_sz] >> MI_SIZE_LOG2;
    let (bd_row, bd_col) = (sb.0 as usize + 1, sb.1 as usize + 1);
    let Some(p) = bd.get_mut(plane) else {
        return;
    };
    for r in p.iter_mut().skip(bd_row).take(step_y) {
        let end = (bd_col + step_x).min(r.len());
        fill_cols(&mut r[bd_col.min(end)..end], value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coef::QUANT_LEN;

    // The bounds-checked contexts that the padded-levels ones replaced: the oracle.
    /// `get_coeff_base_ctx( txSz, plane, x4, y4, pos, c, 0 )` (spec 9.3, `coeff_base`) for a
    /// transform class `tx_class`. `quant` holds the levels decoded so far.
    fn coeff_base_ctx_oracle(quant: &[i32], tx_sz: usize, tx_class: usize, pos: usize) -> usize {
        let adj = ADJUSTED_TX_SIZE[tx_sz];
        let bwl = TX_WIDTH_LOG2[adj];
        let width = 1usize << bwl;
        let height = TX_HEIGHT[adj];
        let row = pos >> bwl;
        let col = pos - (row << bwl);
        let mut mag = 0usize;
        for off in &SIG_REF_DIFF_OFFSET[tx_class] {
            let ref_row = row + off[0];
            let ref_col = col + off[1];
            if ref_row < height && ref_col < width {
                mag += quant[(ref_row << bwl) + ref_col].unsigned_abs().min(3) as usize;
            }
        }
        let ctx = ((mag + 1) >> 1).min(4);
        if tx_class == TX_CLASS_2D {
            if row == 0 && col == 0 {
                return 0;
            }
            return ctx + usize::from(COEFF_BASE_CTX_OFFSET[tx_sz][row.min(4)][col.min(4)]);
        }
        let idx = if tx_class == TX_CLASS_VERT { row } else { col };
        ctx + COEFF_BASE_POS_CTX_OFFSET[idx.min(2)]
    }

    /// The `ctx` of `coeff_br` (spec 9.3).
    fn coeff_br_ctx_oracle(quant: &[i32], tx_sz: usize, tx_class: usize, pos: usize) -> usize {
        let adj = ADJUSTED_TX_SIZE[tx_sz];
        let bwl = TX_WIDTH_LOG2[adj];
        let txw = TX_WIDTH[adj];
        let txh = TX_HEIGHT[adj];
        let row = pos >> bwl;
        let col = pos - (row << bwl);
        let mut mag = 0usize;
        for off in &MAG_REF_OFFSET_WITH_TX_CLASS[tx_class] {
            let ref_row = row + off[0];
            let ref_col = col + off[1];
            if ref_row < txh && ref_col < (1 << bwl) {
                mag += quant[ref_row * txw + ref_col]
                    .min((COEFF_BASE_RANGE + NUM_BASE_LEVELS + 1) as i32)
                    as usize;
            }
        }
        let mag = ((mag + 1) >> 1).min(6);
        if pos == 0 {
            mag
        } else if tx_class == TX_CLASS_2D {
            if row < 2 && col < 2 {
                mag + 7
            } else {
                mag + 14
            }
        } else if tx_class == TX_CLASS_HORIZ {
            if col == 0 { mag + 7 } else { mag + 14 }
        } else if row == 0 {
            mag + 7
        } else {
            mag + 14
        }
    }

    /// `LevelCtx::base_ctx` for a runtime class, with the DC context of a 2D class (0) that
    /// `read_levels` applies itself.
    fn base_ctx_of(tx_sz: usize, tx_class: usize, levels: &[u8], row: usize, col: usize) -> usize {
        let lc = LevelCtx::new(tx_sz, tx_class);
        let s5 = lc.neighbours(levels, row, col).0;
        match tx_class {
            TX_CLASS_2D if row == 0 && col == 0 => 0,
            TX_CLASS_2D => lc.base_ctx::<TX_CLASS_2D>(s5, row, col),
            TX_CLASS_HORIZ => lc.base_ctx::<TX_CLASS_HORIZ>(s5, row, col),
            _ => lc.base_ctx::<TX_CLASS_VERT>(s5, row, col),
        }
    }

    /// `LevelCtx::br_ctx` for a runtime class.
    fn br_ctx_of(tx_sz: usize, tx_class: usize, levels: &[u8], row: usize, col: usize) -> usize {
        let lc = LevelCtx::new(tx_sz, tx_class);
        let s3 = lc.neighbours(levels, row, col).1;
        match tx_class {
            TX_CLASS_2D => lc.br_ctx::<TX_CLASS_2D>(s3, row, col),
            TX_CLASS_HORIZ => lc.br_ctx::<TX_CLASS_HORIZ>(s3, row, col),
            _ => lc.br_ctx::<TX_CLASS_VERT>(s3, row, col),
        }
    }

    /// The packed sums equal the spec's sums for every set of neighbour levels 0..=15: the five
    /// of the base context and the first three of the br context.
    #[test]
    fn packed_sums_are_exact() {
        for a in 0..16 {
            for b in 0..16 {
                for c in 0..16 {
                    let s3: usize = [a, b, c].iter().map(|&l| usize::from(pack_level(l))).sum();
                    assert_eq!(s3 & 63, a + b + c);
                    for d in 0..16 {
                        for e in 0..16 {
                            let ls = [a, b, c, d, e];
                            let s5: usize = ls.iter().map(|&l| usize::from(pack_level(l))).sum();
                            let mag: usize = ls.iter().map(|&l| l.min(3)).sum();
                            let want = ((mag + 1) >> 1).min(4);
                            assert_eq!(if s5 > 512 { 4 } else { (s5 + 64) >> 7 }, want);
                        }
                    }
                }
            }
        }
    }

    /// The br neighbours are the first three base neighbours for every class.
    #[test]
    fn br_offsets_are_the_first_base_offsets() {
        for class in 0..3 {
            assert_eq!(
                MAG_REF_OFFSET_WITH_TX_CLASS[class][..],
                SIG_REF_DIFF_OFFSET[class][..3]
            );
        }
    }

    /// The padded-levels contexts equal these bounds-checked ones on random levels (0..=15),
    /// for every transform size and class and every position.
    #[test]
    fn padded_contexts_match_the_oracle() {
        let mut rng = crate::symbol::XorShift(11);
        for tx_sz in 0..TX_SIZES_ALL {
            let adj = ADJUSTED_TX_SIZE[tx_sz];
            let bwl = TX_WIDTH_LOG2[adj];
            let (w, h) = (1usize << bwl, TX_HEIGHT[adj]);
            let stride = w + TX_PAD;
            for tx_class in [TX_CLASS_2D, TX_CLASS_HORIZ, TX_CLASS_VERT] {
                for _ in 0..4 {
                    let mut q = [0i32; QUANT_LEN];
                    let mut levels = [0u8; LEVELS_LEN];
                    for pos in 0..w * h {
                        let v = match rng.next_u32() % 4 {
                            0 => 0,
                            1 => 15,
                            _ => rng.next_u32() % 16,
                        };
                        q[pos] = v as i32;
                        levels[(pos >> bwl) * stride + (pos & (w - 1))] = pack_level(v as usize);
                    }
                    for pos in 0..w * h {
                        let (row, col) = (pos >> bwl, pos & (w - 1));
                        assert_eq!(
                            base_ctx_of(tx_sz, tx_class, &levels, row, col),
                            coeff_base_ctx_oracle(&q, tx_sz, tx_class, pos),
                            "tx_sz {tx_sz} class {tx_class} pos {pos}"
                        );
                        assert_eq!(
                            br_ctx_of(tx_sz, tx_class, &levels, row, col),
                            coeff_br_ctx_oracle(&q, tx_sz, tx_class, pos),
                            "tx_sz {tx_sz} class {tx_class} pos {pos}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn tx_class_of_the_1d_types() {
        assert_eq!(get_tx_class(DCT_DCT), TX_CLASS_2D);
        assert_eq!(get_tx_class(IDTX), TX_CLASS_2D);
        assert_eq!(get_tx_class(V_DCT), TX_CLASS_VERT);
        assert_eq!(get_tx_class(V_FLIPADST), TX_CLASS_VERT);
        assert_eq!(get_tx_class(H_ADST), TX_CLASS_HORIZ);
    }

    #[test]
    fn coeff_base_ctx_4x4() {
        let mut q = [0i32; QUANT_LEN];
        // DC position is always context 0.
        q[1] = 3;
        assert_eq!(coeff_base_ctx_oracle(&q, TX_4X4, TX_CLASS_2D, 0), 0);
        // pos 1 (row 0, col 1): neighbours (0,2) (1,1)... all zero, offset 1.
        assert_eq!(coeff_base_ctx_oracle(&q, TX_4X4, TX_CLASS_2D, 1), 1);
        // pos 5 (row 1, col 1): neighbours 6 and 9 hold 3 and 1: mag 4, ctx 2, offset 6.
        q[6] = 3;
        q[9] = 1;
        assert_eq!(coeff_base_ctx_oracle(&q, TX_4X4, TX_CLASS_2D, 5), 8);
        // Horizontal class, pos 1 (col 1): offset SIG_COEF_CONTEXTS_2D + 5 plus the (0,2) etc.
        // neighbours: (0,2) = q[2] = 0, (1,1) = q[5] = 0, (0,3) .. all zero.
        assert_eq!(
            coeff_base_ctx_oracle(&q, TX_4X4, TX_CLASS_HORIZ, 1),
            SIG_COEF_CONTEXTS_2D + 5
        );
    }

    #[test]
    fn coeff_br_ctx_4x4() {
        let mut q = [0i32; QUANT_LEN];
        q[1] = 40;
        q[4] = 2;
        // DC: mag = min(40, 15) + 2 = 17, (17 + 1) >> 1 = 9, capped at 6.
        assert_eq!(coeff_br_ctx_oracle(&q, TX_4X4, TX_CLASS_2D, 0), 6);
        // pos 1 is in the 2x2 corner: mag from (1,1), (2,0)... all zero except none: 0 + 7.
        assert_eq!(coeff_br_ctx_oracle(&q, TX_4X4, TX_CLASS_2D, 1), 7);
        // pos 10 (row 2, col 2) outside the corner: 14.
        assert_eq!(coeff_br_ctx_oracle(&q, TX_4X4, TX_CLASS_2D, 10), 14);
    }

    #[test]
    fn coeff_base_eob_ctx_4x4() {
        assert_eq!(coeff_base_eob_ctx(TX_4X4, 0), 0);
        assert_eq!(coeff_base_eob_ctx(TX_4X4, 2), 1);
        assert_eq!(coeff_base_eob_ctx(TX_4X4, 3), 2);
        assert_eq!(coeff_base_eob_ctx(TX_4X4, 4), 2);
        assert_eq!(coeff_base_eob_ctx(TX_4X4, 5), 3);
        // 64x64 uses the 32x32 coded area: 1024 / 8 = 128.
        assert_eq!(coeff_base_eob_ctx(TX_64X64, 128), 1);
        assert_eq!(coeff_base_eob_ctx(TX_64X64, 129), 2);
    }

    /// The in-plane runs and the `dc_sign` context built on them equal the spec's loops (visit
    /// `k < n` with `start + k < max`) on random context arrays, starts and plane ends,
    /// including runs that start at or past the plane end.
    #[test]
    fn context_runs_match_the_spec_loops() {
        let mut rng = crate::symbol::XorShift(5);
        for _ in 0..2000 {
            let len = 32 * (1 + rng.next_u32() as usize % 3);
            let v: Vec<u8> = (0..len).map(|_| (rng.next_u32() % 4) as u8).collect();
            let u: Vec<u8> = (0..len).map(|_| (rng.next_u32() % 4) as u8).collect();
            let max = rng.next_u32() as usize % (len + 1);
            let start = rng.next_u32() as usize % (len + 1);
            let n = [1, 2, 4, 8, 16][rng.next_u32() as usize % 5].min(len - start.min(len));
            let spec: Vec<u8> = (0..n)
                .filter(|&k| start + k < max)
                .map(|k| v[start + k])
                .collect();
            assert_eq!(ctx_run(&v, start, n, max), &spec[..]);
            let mut dc_sign = 0i32;
            for k in 0..n {
                if start + k < max {
                    match v[start + k] {
                        1 => dc_sign -= 1,
                        2 => dc_sign += 1,
                        _ => {}
                    }
                }
            }
            for k in 0..n {
                if start + k < max {
                    match u[start + k] {
                        1 => dc_sign -= 1,
                        2 => dc_sign += 1,
                        _ => {}
                    }
                }
            }
            // Spec: 1 when negative, 2 when positive, else 0.
            let want = [1, 0, 2][(dc_sign.signum() + 1) as usize];
            assert_eq!(
                dc_sign_ctx(ctx_run(&v, start, n, max), ctx_run(&u, start, n, max)),
                want
            );
        }
    }
}
