//! The CDF selection of spec 9.3 for the block syntax elements that both the decoder
//! (`crate::tile`) and the encoder (`crate::enc`) code: one implementation, so the encoder
//! writes each symbol with the context the decoder derives. Each function takes the frame state
//! arrays it reads and the block position. Also `get_tx_size`, which both sides need to walk
//! the transform blocks of a block.

use crate::cdf::CdfContext;
use crate::consts::*;
use crate::frame::FrameState;
use crate::tables::{
    BLOCK_HEIGHT, BLOCK_WIDTH, MAX_TX_SIZE_RECT, MI_HEIGHT_LOG2, MI_WIDTH_LOG2, SUBSAMPLED_SIZE,
    TX_HEIGHT, TX_WIDTH,
};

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
