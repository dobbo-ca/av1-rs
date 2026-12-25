//! The coefficient syntax of spec 5.11.39 `coeffs( )` written for the levels of one transform
//! block: the inverse of `crate::coef`, with the CDF selection and the padded levels of
//! `crate::ctx`, so every symbol has the context the decoder derives. [`write_coeffs`] codes
//! it; [`coeff_cost`] walks the same syntax and sums the symbol costs instead.

use super::cost::{MAX_COST, symbol_cost};
use super::quantize::{dq_err, tdist};
use super::symbol::SymbolEncoder;
use crate::cdf::CdfContext;
use crate::coef::{TX_TYPE_INTER_INV_SET1, TX_TYPE_INTER_INV_SET2, TX_TYPE_INTER_INV_SET3};
use crate::consts::*;
use crate::ctx::{
    LEVELS_LEN, LevelCtx, TX_PAD, TX_TYPE_INTRA_INV_SET1, TX_TYPE_INTRA_INV_SET2,
    coeff_base_eob_ctx, get_tx_class, is_tx_type_in_set, pack_level, tx_sz_ctx,
};
use crate::error::Error;
use crate::recon::dq_shift;
use crate::scan::get_scan;
use crate::simd::quant::quantize;
use crate::tables::{ADJUSTED_TX_SIZE, TX_HEIGHT, TX_HEIGHT_LOG2, TX_SIZE_SQR, TX_WIDTH_LOG2};

/// What `coeffs( )` reads besides the levels: the contexts the caller derives from its above
/// and left arrays, and the inputs of `transform_type( )` (spec 5.11.47).
#[derive(Debug, Clone, Copy)]
pub(crate) struct CoefCtx {
    /// The `ctx` of `all_zero` (`crate::ctx::all_zero_ctx`).
    pub all_zero: usize,
    /// The `ctx` of `dc_sign` (`crate::ctx::dc_sign_ctx`).
    pub dc_sign: usize,
    /// `get_tx_set( txSz )` of the block (`crate::ctx::get_tx_set`).
    pub tx_set: usize,
    /// `get_qindex( 1, segment_id )`: the luma type is coded only above 0.
    pub qindex: i32,
    /// The `intraDir` of the transform type CDF: `YMode` (no filter intra).
    pub intra_dir: usize,
    /// `is_inter` of the block: `tx_set` is an inter set and the luma type is `inter_tx_type`.
    pub is_inter: bool,
}

/// Where the syntax goes: the range encoder, or a cost sum.
trait Sink {
    /// The sink only adds costs, so the order of the symbols does not matter: [`code_levels`]
    /// then codes each sign and Golomb part with its level, in one pass.
    const SUM_ONLY: bool = false;
    fn symbol(&mut self, s: usize, cdf: &mut [u16]);
    fn bool(&mut self, b: bool);
    /// A `coeff_base_eob`, `coeff_base` or `coeff_br` symbol, with the precomputed costs `cost`
    /// of the symbols of `cdf` (only [`TabCost`] reads them).
    fn level(&mut self, s: usize, cdf: &mut [u16], _cost: &[u16]) {
        self.symbol(s, cdf);
    }
}

impl Sink for SymbolEncoder {
    fn symbol(&mut self, s: usize, cdf: &mut [u16]) {
        SymbolEncoder::symbol(self, s, cdf);
    }
    fn bool(&mut self, b: bool) {
        SymbolEncoder::bool(self, b);
    }
}

/// The cost in 1/512 bit of the symbols, from the CDFs as they are (no adaptation).
struct Cost(u32);

impl Sink for Cost {
    const SUM_ONLY: bool = true;
    fn symbol(&mut self, s: usize, cdf: &mut [u16]) {
        self.0 = self.0.saturating_add(symbol_cost(cdf, s));
    }
    fn bool(&mut self, _: bool) {
        self.0 = self.0.saturating_add(512);
    }
}

/// As [`Cost`], but the level symbols are read from a [`CostTab`].
struct TabCost(u32);

impl Sink for TabCost {
    const SUM_ONLY: bool = true;
    fn symbol(&mut self, s: usize, cdf: &mut [u16]) {
        self.0 = self.0.saturating_add(symbol_cost(cdf, s));
    }
    fn bool(&mut self, _: bool) {
        self.0 = self.0.saturating_add(512);
    }
    fn level(&mut self, s: usize, _cdf: &mut [u16], cost: &[u16]) {
        self.0 = self
            .0
            .saturating_add(cost.get(s).map_or(MAX_COST, |&c| u32::from(c)));
    }
}

/// The cost in 1/512 bit of every symbol of the level CDFs, laid out as the CDF arrays but
/// without the counter entry: the search reads these while the CDFs are frozen, instead of
/// working out a logarithm per symbol.
pub(crate) struct CostTab {
    base_eob: [[[[u16; 3]; 4]; 2]; 5],
    base: [[[[u16; 4]; 42]; 2]; 5],
    br: [[[[u16; 4]; 21]; 2]; 5],
}

/// What [`write_coeffs`] and the live [`coeff_cost`] pass: never read.
static NO_TAB: CostTab = CostTab::ZERO;

impl CostTab {
    pub(crate) const ZERO: CostTab = CostTab {
        base_eob: [[[[0; 3]; 4]; 2]; 5],
        base: [[[[0; 4]; 42]; 2]; 5],
        br: [[[[0; 4]; 21]; 2]; 5],
    };

    /// Fills the table from the CDFs as they are now. Call it again after they adapt.
    pub(crate) fn build(&mut self, cdf: &CdfContext) {
        let eob = self.base_eob.iter_mut().flatten().flatten();
        fill(eob.zip(cdf.coeff_base_eob_cdf.iter().flatten().flatten()));
        let base = self.base.iter_mut().flatten().flatten();
        fill(base.zip(cdf.coeff_base_cdf.iter().flatten().flatten()));
        let br = self.br.iter_mut().flatten().flatten();
        fill(br.zip(cdf.coeff_br_cdf.iter().flatten().flatten()));
    }
}

/// Sets each cost row from its CDF row (counter entry included, so the top symbol is exact).
fn fill<'a, const N: usize, const M: usize>(
    rows: impl Iterator<Item = (&'a mut [u16; N], &'a [u16; M])>,
) {
    for (costs, cdf) in rows {
        for (s, c) in costs.iter_mut().enumerate() {
            *c = u16::try_from(symbol_cost(cdf, s)).unwrap_or(u16::MAX);
        }
    }
}

/// The largest level the syntax carries: `golomb_length_bit` stops at a length of 20, and the
/// decoder keeps the low 20 bits of a level (spec 5.11.39).
const MAX_LEVEL: u32 = (1 << 20) - 1;

/// Writes `coeffs( plane, startX, startY, txSz )` (spec 5.11.39) for the levels `coefs`
/// (signed, layout of `Quant[ ]`, as `crate::enc::quantize::quantize` makes them) with end of
/// block `eob`, transform type `tx_type` (`PlaneTxType`; for luma also the coded type, which
/// must be in `ctx.tx_set`). Returns the context word the decoder stores for the block:
/// `culLevel` in the low 6 bits, `dcCategory` in the top 2.
///
/// # Errors
/// `Invalid` when the levels are outside what the syntax codes, before anything is written:
/// `eob` past the scan of `tx_size` and `tx_type`, a luma `tx_type` outside `ctx.tx_set`, a
/// zero level at `scan[ eob - 1 ]`, or a level above 2^20 - 1.
///
/// `levels` is scratch for the padded levels, kept by the caller: the used part is cleared here.
pub(crate) fn write_coeffs(
    enc: &mut SymbolEncoder,
    cdf: &mut CdfContext,
    ctx: &CoefCtx,
    coefs: &[i32],
    eob: usize,
    tx_sz: usize,
    tx_type: usize,
    plane: usize,
    levels: &mut [u8; LEVELS_LEN],
) -> Result<u8, Error> {
    let scan = get_scan(tx_sz, tx_type)
        .get(..eob)
        .ok_or(Error::Invalid("eob past the scan"))?;
    let in_set = if ctx.is_inter {
        inter_tx_sym(ctx.tx_set, tx_type).is_some()
    } else {
        is_tx_type_in_set(ctx.tx_set, tx_type)
    };
    if plane == 0 && !in_set {
        return Err(Error::Invalid("luma transform type outside the set"));
    }
    if scan
        .last()
        .is_some_and(|&pos| level_at(coefs, usize::from(pos)) == 0)
    {
        return Err(Error::Invalid("zero level at the end of block"));
    }
    if scan
        .iter()
        .any(|&pos| level_at(coefs, usize::from(pos)) > MAX_LEVEL)
    {
        return Err(Error::Invalid("level above the Golomb limit"));
    }
    Ok(code(
        enc, &NO_TAB, cdf, ctx, coefs, eob, tx_sz, tx_type, plane, levels,
    ))
}

/// The cost in 1/512 bit of [`write_coeffs`] with the same arguments, from the current CDFs,
/// and the context word it would return. `cdf` is not changed. With `tab`, the level symbols
/// cost what it holds, which must have been built from `cdf` as it is now.
pub(crate) fn coeff_cost(
    tab: Option<&CostTab>,
    cdf: &mut CdfContext,
    ctx: &CoefCtx,
    coefs: &[i32],
    eob: usize,
    tx_sz: usize,
    tx_type: usize,
    plane: usize,
    levels: &mut [u8; LEVELS_LEN],
) -> (u32, u8) {
    if let Some(tab) = tab {
        let mut cost = TabCost(0);
        let word = code(
            &mut cost, tab, cdf, ctx, coefs, eob, tx_sz, tx_type, plane, levels,
        );
        return (cost.0, word);
    }
    let mut cost = Cost(0);
    let word = code(
        &mut cost, &NO_TAB, cdf, ctx, coefs, eob, tx_sz, tx_type, plane, levels,
    );
    (cost.0, word)
}

/// The `inter_tx_type` symbol of `tx_type` in the inter set `tx_set` (its index in
/// `Tx_Type_Inter_Inv_Set1` to `Set3`, spec 5.11.47), 0 for `DCT_DCT` in `TX_SET_DCTONLY`;
/// `None` for a type outside the set.
fn inter_tx_sym(tx_set: usize, tx_type: usize) -> Option<usize> {
    let set: &[usize] = match tx_set {
        TX_SET_DCTONLY => &[DCT_DCT],
        TX_SET_INTER_1 => &TX_TYPE_INTER_INV_SET1,
        TX_SET_INTER_2 => &TX_TYPE_INTER_INV_SET2,
        TX_SET_INTER_3 => &TX_TYPE_INTER_INV_SET3,
        _ => return None,
    };
    set.iter().position(|&t| t == tx_type)
}

/// The level of `coefs[ pos ]`, 0 outside.
fn level_at(coefs: &[i32], pos: usize) -> u32 {
    coefs.get(pos).map_or(0, |v| v.unsigned_abs())
}

fn code<S: Sink>(
    s: &mut S,
    tab: &CostTab,
    cdf: &mut CdfContext,
    ctx: &CoefCtx,
    coefs: &[i32],
    eob: usize,
    tx_sz: usize,
    tx_type: usize,
    plane: usize,
    levels: &mut [u8; LEVELS_LEN],
) -> u8 {
    let tx_sz_ctx = tx_sz_ctx(tx_sz);
    let ptype = usize::from(plane > 0);
    s.symbol(
        usize::from(eob == 0),
        &mut cdf.txb_skip_cdf[tx_sz_ctx][ctx.all_zero],
    );
    let scan = get_scan(tx_sz, tx_type);
    let Some(scan) = scan.get(..eob).filter(|v| !v.is_empty()) else {
        return 0;
    };

    // transform_type( ) for luma (spec 5.11.47). Set 1 is only chosen for 4x4 and 8x8
    // squares, set 2 for at most 16x16 (get_tx_set); inter set 1 for a `TX_SIZE_SQR` of at most
    // 8x8 and inter set 3 for one of at most 32x32.
    if plane == 0 && ctx.tx_set != TX_SET_DCTONLY && ctx.qindex > 0 {
        let sqr = TX_SIZE_SQR[tx_sz];
        let sym = |set: &[usize]| set.iter().position(|&t| t == tx_type).unwrap_or(0);
        if ctx.is_inter {
            let sym = inter_tx_sym(ctx.tx_set, tx_type).unwrap_or(0);
            match ctx.tx_set {
                TX_SET_INTER_1 => s.symbol(sym, &mut cdf.inter_tx_type_set1_cdf[sqr]),
                TX_SET_INTER_2 => s.symbol(sym, &mut cdf.inter_tx_type_set2_cdf),
                _ => s.symbol(sym, &mut cdf.inter_tx_type_set3_cdf[sqr]),
            }
        } else if ctx.tx_set == TX_SET_INTRA_1 {
            let row = &mut cdf.intra_tx_type_set1_cdf[sqr][ctx.intra_dir];
            s.symbol(sym(&TX_TYPE_INTRA_INV_SET1), row);
        } else {
            let row = &mut cdf.intra_tx_type_set2_cdf[sqr][ctx.intra_dir];
            s.symbol(sym(&TX_TYPE_INTRA_INV_SET2), row);
        }
    }

    let tx_class = get_tx_class(tx_type);
    code_eob(s, cdf, eob, tx_sz, tx_class, ptype);

    // The levels, last to first, then the signs and Golomb parts first to last.
    let lc = LevelCtx::new(tx_sz, tx_class);
    let eob_ctx = coeff_base_eob_ctx(tx_sz, eob - 1);
    let eob_cdf = &mut cdf.coeff_base_eob_cdf[tx_sz_ctx][ptype][eob_ctx];
    let base_cdfs = &mut cdf.coeff_base_cdf[tx_sz_ctx][ptype];
    let br_cdfs = &mut cdf.coeff_br_cdf[tx_sz_ctx.min(TX_32X32)][ptype];
    let tabs = (
        &tab.base_eob[tx_sz_ctx][ptype][eob_ctx],
        &tab.base[tx_sz_ctx][ptype],
        &tab.br[tx_sz_ctx.min(TX_32X32)][ptype],
    );
    let args = (&lc, scan, coefs);
    // The levels read at most `TX_PAD` rows and columns past a position of the coded
    // `stride x h` block (`SIG_REF_DIFF_OFFSET`: one axis at a time, up to 4, or (1, 1)), so
    // indices stay below `( h + TX_PAD ) * stride`; the rest of the scratch is never read.
    let used = (TX_HEIGHT[ADJUSTED_TX_SIZE[tx_sz]] + TX_PAD) * lc.stride;
    levels[..used].fill(0);
    let dc_cdf = &mut cdf.dc_sign_cdf[ptype][ctx.dc_sign];
    let (mut cul_level, mut dc_category) = match tx_class {
        TX_CLASS_2D => code_levels::<TX_CLASS_2D, S>(
            s, args, levels, eob_cdf, base_cdfs, br_cdfs, tabs, dc_cdf,
        ),
        TX_CLASS_HORIZ => code_levels::<TX_CLASS_HORIZ, S>(
            s, args, levels, eob_cdf, base_cdfs, br_cdfs, tabs, dc_cdf,
        ),
        _ => code_levels::<TX_CLASS_VERT, S>(
            s, args, levels, eob_cdf, base_cdfs, br_cdfs, tabs, dc_cdf,
        ),
    };
    if !S::SUM_ONLY {
        for &pos in scan {
            let pos = usize::from(pos);
            let level = level_at(coefs, pos);
            if level == 0 {
                continue;
            }
            let negative = coefs.get(pos).is_some_and(|&v| v < 0);
            dc_category |= code_sign(s, dc_cdf, pos, negative, level);
            cul_level = cul_level.saturating_add(level);
        }
    }
    cul_level.min(63) as u8 | (dc_category << 6)
}

/// The sign of the nonzero level `level` at position `pos` (`dc_sign` with `dc_cdf` at position
/// 0) and its Golomb part. Returns the `dcCategory` it gives: 0 but at position 0.
#[inline(always)]
fn code_sign<S: Sink>(
    s: &mut S,
    dc_cdf: &mut [u16],
    pos: usize,
    negative: bool,
    level: u32,
) -> u8 {
    let mut dc_category = 0;
    if pos == 0 {
        s.symbol(usize::from(negative), dc_cdf);
        dc_category = if negative { 1 } else { 2 };
    } else {
        s.bool(negative);
    }
    let golomb_min = (NUM_BASE_LEVELS + COEFF_BASE_RANGE) as u32;
    if level > golomb_min {
        // golomb_length_bit zeros, a one, then the bits of x below its top bit.
        let x = level - golomb_min;
        let length = 32 - x.leading_zeros();
        for _ in 1..length {
            s.bool(false);
        }
        s.bool(true);
        for i in (0..length - 1).rev() {
            s.bool((x >> i) & 1 == 1);
        }
    }
    dc_category
}

/// `eob_pt`, `eob_extra` and the `eob_extra_bit` bools of `eob` (at least 1).
fn code_eob<S: Sink>(
    s: &mut S,
    cdf: &mut CdfContext,
    eob: usize,
    tx_sz: usize,
    tx_class: usize,
    ptype: usize,
) {
    let eob_multisize = TX_WIDTH_LOG2[tx_sz].min(5) + TX_HEIGHT_LOG2[tx_sz].min(5) - 4;
    let ectx = usize::from(tx_class != TX_CLASS_2D);
    let eob_pt = (usize::BITS - (eob - 1).leading_zeros()) as usize + 1;
    let sym = eob_pt - 1;
    match eob_multisize {
        0 => s.symbol(sym, &mut cdf.eob_pt_16_cdf[ptype][ectx]),
        1 => s.symbol(sym, &mut cdf.eob_pt_32_cdf[ptype][ectx]),
        2 => s.symbol(sym, &mut cdf.eob_pt_64_cdf[ptype][ectx]),
        3 => s.symbol(sym, &mut cdf.eob_pt_128_cdf[ptype][ectx]),
        4 => s.symbol(sym, &mut cdf.eob_pt_256_cdf[ptype][ectx]),
        5 => s.symbol(sym, &mut cdf.eob_pt_512_cdf[ptype]),
        _ => s.symbol(sym, &mut cdf.eob_pt_1024_cdf[ptype]),
    }
    if eob_pt >= 3 {
        let extra = eob - (1 << (eob_pt - 2)) - 1;
        s.symbol(
            (extra >> (eob_pt - 3)) & 1,
            &mut cdf.eob_extra_cdf[tx_sz_ctx(tx_sz)][ptype][eob_pt - 3],
        );
        for i in 1..eob_pt - 2 {
            s.bool((extra >> (eob_pt - 3 - i)) & 1 == 1);
        }
    }
}

/// The `coeff_base_eob`, `coeff_base` and `coeff_br` symbols of `scan` (`eob` positions of
/// `coefs`) from the last to the first, for the transform class `CLASS`: the mirror of
/// `crate::coef::read_levels`, with the same padded levels for the contexts.
/// With [`Sink::SUM_ONLY`] also codes the signs and Golomb parts (see [`code_sign`]) and returns
/// the sum of the levels and the `dcCategory`; else returns zeros.
fn code_levels<const CLASS: usize, S: Sink>(
    s: &mut S,
    (lc, scan, coefs): (&LevelCtx, &[u16], &[i32]),
    levels: &mut [u8; LEVELS_LEN],
    eob_cdf: &mut [u16; 4],
    base_cdfs: &mut [[u16; 5]; 42],
    br_cdfs: &mut [[u16; 5]; 21],
    (eob_cost, base_costs, br_costs): (&[u16; 3], &[[u16; 4]; 42], &[[u16; 4]; 21]),
    dc_cdf: &mut [u16],
) -> (u32, u8) {
    let (mut cul_level, mut dc_category) = (0u32, 0u8);
    let last = scan.len() - 1;
    for (c, &pos) in scan.iter().enumerate().rev() {
        let pos = usize::from(pos);
        let full = level_at(coefs, pos);
        let level = full.min(15) as usize;
        let row = pos >> lc.bwl;
        let col = pos - (row << lc.bwl);
        let (s5, s3) = lc.neighbours(&levels[..], row, col);
        if c == last {
            s.level(level.clamp(1, 3) - 1, eob_cdf, eob_cost);
        } else {
            // The DC of a 2D class has context 0.
            let ctx = if c == 0 && CLASS == TX_CLASS_2D {
                0
            } else {
                lc.base_ctx::<CLASS>(s5, row, col)
            };
            s.level(level.min(3), &mut base_cdfs[ctx], &base_costs[ctx]);
        }
        if level > NUM_BASE_LEVELS {
            // coeff_br in steps of at most 3 up to 15 (COEFF_BASE_RANGE / ( BR_CDF_SIZE - 1 )).
            let br_ctx = lc.br_ctx::<CLASS>(s3, row, col);
            let (br_cdf, br_cost) = (&mut br_cdfs[br_ctx], &br_costs[br_ctx]);
            let mut rem = level - NUM_BASE_LEVELS - 1;
            for _ in 0..COEFF_BASE_RANGE / (BR_CDF_SIZE - 1) {
                let k = rem.min(BR_CDF_SIZE - 1);
                s.level(k, br_cdf, br_cost);
                rem -= k;
                if k < BR_CDF_SIZE - 1 {
                    break;
                }
            }
        }
        levels[row * lc.stride + col] = pack_level(level);
        if S::SUM_ONLY && full != 0 {
            let negative = coefs.get(pos).is_some_and(|&v| v < 0);
            dc_category |= code_sign(s, dc_cdf, pos, negative, full);
            cul_level = cul_level.saturating_add(full);
        }
    }
    (cul_level, dc_category)
}

/// Whether [`quantize_rd`] also runs in the search calls at `Slow` and `Default` (`false`: only
/// in the calls that write, so the search ranks on dead-zone levels).
pub(crate) const RDOQ_SEARCH: bool = false;
/// Whether the search at `Slow` and `Default` codes the winning luma transforms and chroma
/// modes of each block once more with [`quantize_rd`], so the cost the partition search
/// compares and the reconstruction later blocks predict from are those of RDOQ.
pub(crate) const RDOQ_FINAL: bool = true;
/// With [`RDOQ_FINAL`], whether that luma pass searches the transform types again.
pub(crate) const RDOQ_FINAL_TYPES: bool = false;
/// The multiplier of [`rdoq`] in 1/16 of the RD search's `lambda`.
pub(crate) const RDOQ_LAMBDA_SIXTEENTHS: u64 = 16;
/// The largest nearest level that [`rdoq`] also tries as 0 (one below the nearest level is
/// always tried).
pub(crate) const RDOQ_ZERO_MAX: u32 = 2;
/// Whether [`rdoq`] moves the end of block down (to 0 included) when that is cheaper.
pub(crate) const RDOQ_TRIM: bool = true;

/// The cost in `rows[ i ]` of symbol `s`, [`MAX_COST`] outside.
fn tab_cost<const N: usize>(rows: &[[u16; N]], i: usize, s: usize) -> u32 {
    rows.get(i)
        .and_then(|r| r.get(s))
        .map_or(MAX_COST, |&c| u32::from(c))
}

/// `x` as `i64`, saturated.
fn signed(x: u64) -> i64 {
    i64::try_from(x).unwrap_or(i64::MAX)
}

/// `D << 11 + lambda * R`: `rd_cost` (`crate::enc::rdo`) for `D` in the domain of
/// `|c| << dqShift` (64 times the squared error in samples) and `R` in 1/512 bit.
fn rd_j(dist: u64, rate: u32, lambda: u64) -> u64 {
    dist.saturating_mul(1 << 11)
        .saturating_add(lambda.saturating_mul(u64::from(rate)))
}

/// Rate-distortion optimised quantization of the `Dequant`-domain values `coefs` into the levels
/// `out`, as `crate::enc::quantize::quantize` takes and writes them, for the cost
/// `D << 11 + lambda * R` (see `rd_j`), with the level symbols costed from `tab` (built from
/// `cdf`) and the other symbols from `cdf`. Returns `eob`, and the rate in 1/512 bit it
/// predicts for its levels before any trimming, without the luma transform type symbol: when
/// nothing is trimmed and the block codes no type, that is [`coeff_cost`] with `tab`.
///
/// Greedy, from the last nonzero nearest level to the first position in scan order: each
/// position keeps the cheapest of its nearest level, the level below it and, when the nearest is
/// at most [`RDOQ_ZERO_MAX`] and the position is not the end of block, 0. Every neighbour the
/// `coeff_base` and `coeff_br` contexts of a position read comes later in the scan, so it is
/// already chosen and each position's own cost is exact. What a choice does to the contexts of
/// the positions chosen after it (earlier in the scan) is not modelled. With [`RDOQ_TRIM`],
/// each nonzero position is also tried as the new end of block (the positions after it zero, its
/// level coded as `coeff_base_eob`, the `eob_pt` of the new end), and so is the all-zero block
/// (without the transform type symbol it saves); the contexts of the positions kept are not
/// redone for the zeroed ones. The `culLevel` and `dcCategory` the block leaves for the
/// contexts of later blocks are not modelled either. [`quantize_rd`] compares the exact cost
/// against the dead zone.
pub(crate) fn rdoq(
    tab: &CostTab,
    cdf: &mut CdfContext,
    ctx: &CoefCtx,
    coefs: &[i32],
    out: &mut [i32],
    dc_q: i32,
    ac_q: i32,
    tx_sz: usize,
    tx_type: usize,
    plane: usize,
    lambda: u64,
    levels: &mut [u8; LEVELS_LEN],
) -> (usize, u32) {
    let scan = get_scan(tx_sz, tx_type);
    let shift = dq_shift(tx_sz);
    let q_at = |pos: usize| i64::from(if pos == 0 { dc_q } else { ac_q }).max(1);
    // The nearest levels and their end of block.
    let mut eob = 0;
    for (c, &pos) in scan.iter().enumerate() {
        let pos = usize::from(pos);
        let (Some(&v), Some(o)) = (coefs.get(pos), out.get_mut(pos)) else {
            continue;
        };
        let q = q_at(pos);
        let level = ((i64::from(v).abs() << shift) + q / 2) / q;
        let level = level.min(i64::from(MAX_LEVEL)) as i32;
        *o = if v < 0 { -level } else { level };
        if level != 0 {
            eob = c + 1;
        }
    }
    let tsc = tx_sz_ctx(tx_sz);
    let ptype = usize::from(plane > 0);
    let skip = &cdf.txb_skip_cdf[tsc][ctx.all_zero];
    let (skip0, skip1) = (symbol_cost(skip, 0), symbol_cost(skip, 1));
    let Some(last) = eob.checked_sub(1) else {
        return (0, skip1);
    };

    let tx_class = get_tx_class(tx_type);
    let eob_rate = |cdf: &mut CdfContext, e: usize| {
        let mut cost = Cost(0);
        code_eob(&mut cost, cdf, e, tx_sz, tx_class, ptype);
        cost.0
    };
    let lc = LevelCtx::new(tx_sz, tx_class);
    let used = (TX_HEIGHT[ADJUSTED_TX_SIZE[tx_sz]] + TX_PAD) * lc.stride;
    if let Some(l) = levels.get_mut(..used) {
        l.fill(0);
    }
    let (eob_costs, base_costs) = (&tab.base_eob[tsc][ptype], &tab.base[tsc][ptype]);
    let br_costs = &tab.br[tsc.min(TX_32X32)][ptype];
    let dc_neg = coefs.first().is_some_and(|&v| v < 0);
    let dc_sign = symbol_cost(&cdf.dc_sign_cdf[ptype][ctx.dc_sign], usize::from(dc_neg));
    // The cost of level `k` with the `coeff_base_eob` context `end` (at the end of block) or
    // else the `coeff_base` context `base_ctx`, the `coeff_br` context `br_ctx` and the sign
    // cost `sign`: `code_levels` and `code` term by term.
    let level_rate = |k: u32, end: Option<usize>, base_ctx: usize, br_ctx: usize, sign: u32| {
        let l = k.min(15) as usize;
        let mut r = match end {
            Some(e) => tab_cost(eob_costs, e, l.clamp(1, 3) - 1),
            None => tab_cost(base_costs, base_ctx, l.min(3)),
        };
        if l > NUM_BASE_LEVELS {
            let mut rem = l - NUM_BASE_LEVELS - 1;
            for _ in 0..COEFF_BASE_RANGE / (BR_CDF_SIZE - 1) {
                let s = rem.min(BR_CDF_SIZE - 1);
                r = r.saturating_add(tab_cost(br_costs, br_ctx, s));
                rem -= s;
                if s < BR_CDF_SIZE - 1 {
                    break;
                }
            }
        }
        if k > 0 {
            r = r.saturating_add(sign);
        }
        let golomb_min = (NUM_BASE_LEVELS + COEFF_BASE_RANGE) as u32;
        if k > golomb_min {
            let length = 32 - (k - golomb_min).leading_zeros();
            r = r.saturating_add(512 * (2 * length - 1));
        }
        r
    };
    let lam = |r: u32| signed(lambda.saturating_mul(u64::from(r)));

    let eob_full = eob_rate(cdf, eob);
    let mut rate = skip0.saturating_add(eob_full);
    // The cost change of zeroing every position after the current one: the distortion of 0
    // there minus the cost of the levels chosen.
    let mut tail = 0i64;
    // The most negative cost change of a new end of block, and that end.
    let mut best = (0i64, eob);
    for c in (0..eob).rev() {
        let Some(pos) = scan.get(c).map(|&p| usize::from(p)) else {
            continue;
        };
        let (Some(&v), Some(o)) = (coefs.get(pos), out.get_mut(pos)) else {
            continue;
        };
        let (q, a) = (q_at(pos), i64::from(v).abs() << shift);
        let near = o.unsigned_abs();
        let row = pos >> lc.bwl;
        let col = pos - (row << lc.bwl);
        let (s5, s3) = lc.neighbours(&levels[..], row, col);
        let (base_ctx, br_ctx) = match tx_class {
            // The DC of a 2D class has context 0.
            TX_CLASS_2D if c == 0 => (0, lc.br_ctx::<TX_CLASS_2D>(s3, row, col)),
            TX_CLASS_2D => (
                lc.base_ctx::<TX_CLASS_2D>(s5, row, col),
                lc.br_ctx::<TX_CLASS_2D>(s3, row, col),
            ),
            TX_CLASS_HORIZ => (
                lc.base_ctx::<TX_CLASS_HORIZ>(s5, row, col),
                lc.br_ctx::<TX_CLASS_HORIZ>(s3, row, col),
            ),
            _ => (
                lc.base_ctx::<TX_CLASS_VERT>(s5, row, col),
                lc.br_ctx::<TX_CLASS_VERT>(s3, row, col),
            ),
        };
        let sign = if pos == 0 { dc_sign } else { 512 };
        let end = (c == last).then(|| coeff_base_eob_ctx(tx_sz, last));
        // The nearest level is nonzero at the end of block, so it is never 0 there.
        let zero_ok = c != last && near <= RDOQ_ZERO_MAX.max(1);
        let mut pick = (u64::MAX, near, 0u32);
        for k in [near, near.saturating_sub(1), 0] {
            if k == 0 && !zero_ok {
                continue;
            }
            let r = level_rate(k, end, base_ctx, br_ctx, sign);
            let d = dq_err(a, q, k, shift);
            let j = rd_j(d.saturating_mul(d), r, lambda);
            if j < pick.0 {
                pick = (j, k, r);
            }
        }
        let (j, k, r) = pick;
        let level = k as i32;
        *o = if v < 0 { -level } else { level };
        if let Some(l) = levels.get_mut(row * lc.stride + col) {
            *l = pack_level(k.min(15) as usize);
        }
        rate = rate.saturating_add(r);
        if RDOQ_TRIM {
            if k > 0 && c != last {
                // This position as the end of block.
                let as_end = level_rate(k, Some(coeff_base_eob_ctx(tx_sz, c)), 0, br_ctx, sign);
                let gain = tail
                    .saturating_add(lam(eob_rate(cdf, c + 1)))
                    .saturating_sub(lam(eob_full))
                    .saturating_add(lam(as_end))
                    .saturating_sub(lam(r));
                if gain < best.0 {
                    best = (gain, c + 1);
                }
            }
            let d0 = dq_err(a, q, 0, shift);
            tail = tail
                .saturating_add(signed(rd_j(d0.saturating_mul(d0), 0, 0)))
                .saturating_sub(signed(j));
        }
    }
    if RDOQ_TRIM {
        let gain = tail
            .saturating_add(lam(skip1))
            .saturating_sub(lam(skip0))
            .saturating_sub(lam(eob_full));
        if gain < best.0 {
            best = (gain, 0);
        }
    }
    for &pos in scan.get(best.1..eob).unwrap_or_default() {
        if let Some(o) = out.get_mut(usize::from(pos)) {
            *o = 0;
        }
    }
    (best.1, rate)
}

/// Quantizes `coefs` into `out` (as `crate::enc::quantize::quantize`) with the levels of the
/// smaller cost `D << 11 + lambda * R` (D from `tdist`, R from [`coeff_cost`] with `tab`) of the
/// dead zone and [`rdoq`], so by that measure RDOQ never costs more than the dead zone. Returns
/// `eob` and the [`coeff_cost`] with `tab` of the levels kept. The arguments are those of
/// [`rdoq`].
pub(crate) fn quantize_rd(
    tab: &CostTab,
    cdf: &mut CdfContext,
    ctx: &CoefCtx,
    coefs: &[i32],
    out: &mut [i32],
    dc_q: i32,
    ac_q: i32,
    tx_sz: usize,
    tx_type: usize,
    plane: usize,
    lambda: u64,
    levels: &mut [u8; LEVELS_LEN],
) -> (usize, (u32, u8)) {
    let scan = get_scan(tx_sz, tx_type);
    let simd = crate::simd::best();
    let eob_dz = quantize(simd, coefs, out, dc_q, ac_q, tx_sz, scan);
    let dz = coeff_cost(
        Some(tab),
        cdf,
        ctx,
        out,
        eob_dz,
        tx_sz,
        tx_type,
        plane,
        levels,
    );
    let j_dz = rd_j(tdist(coefs, out, dc_q, ac_q, tx_sz, scan), dz.0, lambda);
    let (eob, _) = rdoq(
        tab, cdf, ctx, coefs, out, dc_q, ac_q, tx_sz, tx_type, plane, lambda, levels,
    );
    let rq = coeff_cost(Some(tab), cdf, ctx, out, eob, tx_sz, tx_type, plane, levels);
    if rd_j(tdist(coefs, out, dc_q, ac_q, tx_sz, scan), rq.0, lambda) < j_dz {
        return (eob, rq);
    }
    (quantize(simd, coefs, out, dc_q, ac_q, tx_sz, scan), dz)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symbol::{SymbolDecoder, XorShift};

    /// Random levels coded by [`write_coeffs`] and read back by the decoder's coefficient
    /// reader would need a whole tile; here the syntax is checked by reading it with the
    /// symbol decoder in the order of spec 5.11.39: the all_zero flag of every block, and that
    /// [`coeff_cost`] grows with the levels. The full syntax is checked by the
    /// round trips of `tests/encode.rs` and the padding check (`enc::api` tests).
    #[test]
    fn eob_and_cost() {
        let mut rng = XorShift(0xc0ef);
        let mut lv = [0u8; LEVELS_LEN];
        let ctx = CoefCtx {
            all_zero: 1,
            dc_sign: 0,
            tx_set: TX_SET_DCTONLY,
            qindex: 100,
            intra_dir: DC_PRED,
            is_inter: false,
        };
        for tx_sz in 0..TX_SIZES_ALL {
            let mut cdf = CdfContext::new_boxed();
            cdf.init_coeff_cdfs(100);
            let scan = get_scan(tx_sz, DCT_DCT);
            for eob in [0, 1, 2, 3, 5, scan.len() / 2 + 1, scan.len()] {
                let mut coefs = vec![0i32; scan.len()];
                for &pos in &scan[..eob] {
                    coefs[usize::from(pos)] = (rng.next_u32() % 40) as i32 - 20;
                }
                if let Some(&p) = eob.checked_sub(1).and_then(|e| scan.get(e)) {
                    coefs[usize::from(p)] = 50;
                }
                let mut enc = SymbolEncoder::new(false);
                let mut wcdf = cdf.clone();
                let word = write_coeffs(
                    &mut enc, &mut wcdf, &ctx, &coefs, eob, tx_sz, DCT_DCT, 0, &mut lv,
                )
                .unwrap();
                let bytes = enc.finish().unwrap();
                let mut sd = SymbolDecoder::new(&bytes, false).unwrap();
                let mut rcdf = cdf.clone();
                let tsc = tx_sz_ctx(tx_sz);
                let all_zero = sd.read_symbol(&mut rcdf.txb_skip_cdf[tsc][1]) == 1;
                assert_eq!(all_zero, eob == 0, "tx_sz {tx_sz} eob {eob}");
                let before = cdf.clone();
                let (cost, cost_word) = coeff_cost(
                    None, &mut cdf, &ctx, &coefs, eob, tx_sz, DCT_DCT, 0, &mut lv,
                );
                assert!(
                    cdf.coeff_base_cdf == before.coeff_base_cdf
                        && cdf.txb_skip_cdf == before.txb_skip_cdf
                );
                assert!(cost > 0);
                assert_eq!(cost_word, word);
                if eob > 0 {
                    let mut more = coefs.clone();
                    more[0] += 1000;
                    let more_cost =
                        coeff_cost(None, &mut cdf, &ctx, &more, eob, tx_sz, DCT_DCT, 0, &mut lv).0;
                    assert!(more_cost > cost);
                }
            }
        }
    }

    /// Levels outside the syntax are an error and write nothing.
    #[test]
    fn write_contract() {
        let mut ctx = CoefCtx {
            all_zero: 1,
            dc_sign: 0,
            tx_set: TX_SET_INTRA_1,
            qindex: 100,
            intra_dir: DC_PRED,
            is_inter: false,
        };
        let mut cdf = CdfContext::new_boxed();
        cdf.init_coeff_cdfs(100);
        let scan = get_scan(TX_4X4, DCT_DCT);
        let mut coefs = [0i32; 16];
        coefs[usize::from(scan[2])] = 3;
        // Position 0 is first in every scan, so eob = 1 isolates the set check.
        coefs[0] = 1;
        let mut try_write = |ctx: &CoefCtx, coefs: &[i32], eob: usize, tx_type: usize| {
            let mut enc = SymbolEncoder::new(false);
            let before = cdf.txb_skip_cdf;
            let mut lv = [0; LEVELS_LEN];
            let r = write_coeffs(
                &mut enc, &mut cdf, ctx, coefs, eob, TX_4X4, tx_type, 0, &mut lv,
            );
            if r.is_err() {
                // The first symbol (all_zero) adapts its CDF when written.
                assert!(cdf.txb_skip_cdf == before, "nothing written");
            }
            r.is_ok()
        };
        assert!(try_write(&ctx, &coefs, 3, DCT_DCT));
        assert!(!try_write(&ctx, &coefs, 17, DCT_DCT), "eob past the scan");
        assert!(!try_write(&ctx, &coefs, 2, DCT_DCT), "zero at eob - 1");
        assert!(!try_write(&ctx, &coefs, 4, DCT_DCT), "zero at eob - 1");
        assert!(!try_write(&ctx, &coefs, 1, V_ADST), "type outside the set");
        assert!(try_write(&ctx, &coefs, 1, H_DCT), "type in the set");
        ctx.tx_set = TX_SET_INTRA_2;
        assert!(!try_write(&ctx, &coefs, 1, H_DCT), "type outside the set");
        let mut big = coefs;
        big[usize::from(scan[0])] = -(1 << 20);
        assert!(!try_write(&ctx, &big, 3, DCT_DCT), "level above 2^20 - 1");
        big[usize::from(scan[0])] = -((1 << 20) - 1);
        assert!(try_write(&ctx, &big, 3, DCT_DCT));
    }

    /// One `levels` scratch reused over blocks of every size and class, starting from a poisoned
    /// buffer, costs exactly what a fresh zeroed buffer does.
    #[test]
    fn reused_levels_match_fresh() {
        let mut rng = XorShift(0x1e7e1);
        let ctx = CoefCtx {
            all_zero: 1,
            dc_sign: 0,
            tx_set: TX_SET_DCTONLY,
            qindex: 100,
            intra_dir: DC_PRED,
            is_inter: false,
        };
        let mut cdf = CdfContext::new_boxed();
        cdf.init_coeff_cdfs(100);
        let mut shared = [0xffu8; LEVELS_LEN];
        for round in 0..3 {
            for tx_sz in (0..TX_SIZES_ALL).rev() {
                for tx_type in [DCT_DCT, IDTX, V_DCT, H_DCT] {
                    let scan = get_scan(tx_sz, tx_type);
                    let eob = 1 + rng.next_u32() as usize % scan.len();
                    let mut coefs = vec![0i32; scan.len()];
                    for &pos in &scan[..eob] {
                        coefs[usize::from(pos)] = (rng.next_u32() % 40) as i32 - 20;
                    }
                    coefs[usize::from(scan[eob - 1])] = 1 + (rng.next_u32() % 30) as i32;
                    let want = coeff_cost(
                        None,
                        &mut cdf,
                        &ctx,
                        &coefs,
                        eob,
                        tx_sz,
                        tx_type,
                        0,
                        &mut [0; LEVELS_LEN],
                    );
                    let got = coeff_cost(
                        None,
                        &mut cdf,
                        &ctx,
                        &coefs,
                        eob,
                        tx_sz,
                        tx_type,
                        0,
                        &mut shared,
                    );
                    assert_eq!(got, want, "round {round} tx_sz {tx_sz} type {tx_type}");
                }
            }
        }
    }

    /// Random levels for `eob` positions of the scan: up to +-20, the last one non-zero.
    fn random_levels(rng: &mut XorShift, scan: &[u16], eob: usize) -> Vec<i32> {
        let mut coefs = vec![0i32; scan.len()];
        for &pos in &scan[..eob] {
            coefs[usize::from(pos)] = (rng.next_u32() % 41) as i32 - 20;
        }
        coefs[usize::from(scan[eob - 1])] = 1 + (rng.next_u32() % 20) as i32;
        coefs
    }

    /// The table costs and context words equal the live ones for every size, type and plane,
    /// on CDFs of the defaults at several `base_q_idx`, adapted by coded blocks, and on random
    /// level CDFs (zero, clamped and out of order values).
    #[test]
    fn tab_cost_matches_live() {
        let mut rng = XorShift(0x7ab1e);
        let mut lv = [0u8; LEVELS_LEN];
        let ctx = CoefCtx {
            all_zero: 1,
            dc_sign: 0,
            tx_set: TX_SET_DCTONLY,
            qindex: 100,
            intra_dir: DC_PRED,
            is_inter: false,
        };
        let mut states = Vec::new();
        for q in [0, 60, 120, 200, 255] {
            let mut cdf = CdfContext::new_boxed();
            cdf.init_coeff_cdfs(q);
            let mut enc = SymbolEncoder::new(false);
            for _ in 0..50 {
                let tx_sz = rng.next_u32() as usize % TX_SIZES_ALL;
                let plane = rng.next_u32() as usize % 3;
                let tx_type = if plane == 0 { DCT_DCT } else { IDTX };
                let scan = get_scan(tx_sz, tx_type);
                let eob = 1 + rng.next_u32() as usize % scan.len();
                let coefs = random_levels(&mut rng, scan, eob);
                write_coeffs(
                    &mut enc, &mut cdf, &ctx, &coefs, eob, tx_sz, tx_type, plane, &mut lv,
                )
                .unwrap();
            }
            states.push(cdf);
        }
        let mut cdf = CdfContext::new_boxed();
        cdf.init_coeff_cdfs(100);
        for row in cdf.coeff_base_eob_cdf.iter_mut().flatten().flatten() {
            row.fill_with(|| rng.next_u32() as u16);
        }
        for row in cdf.coeff_base_cdf.iter_mut().flatten().flatten() {
            row.fill_with(|| rng.next_u32() as u16);
        }
        for row in cdf.coeff_br_cdf.iter_mut().flatten().flatten() {
            row.fill_with(|| rng.next_u32() as u16);
        }
        states.push(cdf);
        let mut tab = CostTab::ZERO;
        for (i, cdf) in states.iter_mut().enumerate() {
            tab.build(cdf);
            for tx_sz in 0..TX_SIZES_ALL {
                for tx_type in [DCT_DCT, IDTX, V_DCT, H_DCT] {
                    for plane in 0..3 {
                        let scan = get_scan(tx_sz, tx_type);
                        let eob = 1 + rng.next_u32() as usize % scan.len();
                        let coefs = random_levels(&mut rng, scan, eob);
                        let live = coeff_cost(
                            None, cdf, &ctx, &coefs, eob, tx_sz, tx_type, plane, &mut lv,
                        );
                        let fast = coeff_cost(
                            Some(&tab),
                            cdf,
                            &ctx,
                            &coefs,
                            eob,
                            tx_sz,
                            tx_type,
                            plane,
                            &mut lv,
                        );
                        assert_eq!(
                            fast, live,
                            "state {i} tx_sz {tx_sz} type {tx_type} plane {plane}"
                        );
                    }
                }
            }
        }
    }

    /// The contexts of the RDOQ tests: no transform type symbol (DCT only set).
    const CTX: CoefCtx = CoefCtx {
        all_zero: 1,
        dc_sign: 0,
        tx_set: TX_SET_DCTONLY,
        qindex: 100,
        intra_dir: DC_PRED,
        is_inter: false,
    };

    /// The types of the RDOQ tests (every class) and the plane each is written for.
    const TYPES: [(usize, usize); 4] = [(DCT_DCT, 0), (IDTX, 1), (V_DCT, 1), (H_DCT, 2)];

    /// The coefficient CDFs of the defaults at several `base_q_idx`, each adapted by a few
    /// coded blocks.
    fn adapted_cdfs(rng: &mut XorShift) -> Vec<Box<CdfContext>> {
        let mut lv = [0u8; LEVELS_LEN];
        let mut states = Vec::new();
        for q in [0, 60, 120, 200, 255] {
            let mut cdf = CdfContext::new_boxed();
            cdf.init_coeff_cdfs(q);
            let mut enc = SymbolEncoder::new(false);
            for _ in 0..8 {
                let tx_sz = rng.next_u32() as usize % TX_SIZES_ALL;
                let (tx_type, plane) = TYPES[rng.next_u32() as usize % TYPES.len()];
                let scan = get_scan(tx_sz, tx_type);
                let eob = 1 + rng.next_u32() as usize % scan.len();
                let coefs = random_levels(rng, scan, eob);
                write_coeffs(
                    &mut enc, &mut cdf, &CTX, &coefs, eob, tx_sz, tx_type, plane, &mut lv,
                )
                .unwrap();
            }
            states.push(cdf);
        }
        states
    }

    /// Random `Dequant`-domain values for the `scan` positions: a quarter 0, the rest up to
    /// +-10, +-30 or +-600 (levels past the Golomb threshold at q 40). Half the blocks end
    /// after 1 to 3 positions.
    fn random_coefs(rng: &mut XorShift, scan: &[u16]) -> Vec<i32> {
        let mut coefs = vec![0i32; scan.len()];
        let end = if rng.next_u32().is_multiple_of(2) {
            1 + rng.next_u32() as usize % 3
        } else {
            scan.len()
        };
        for &pos in scan.iter().take(end) {
            let r = rng.next_u32();
            let m = (r >> 2) as i32;
            coefs[usize::from(pos)] = match r % 4 {
                0 => 0,
                1 => m % 21 - 10,
                2 => m % 61 - 30,
                _ => m % 1201 - 600,
            };
        }
        coefs
    }

    /// At lambda 0 RDOQ keeps the nearest levels and trims nothing, and the rate it predicts
    /// (end of block, level, sign and Golomb symbols from the contexts it has decided) equals
    /// the table cost of its output, for every size, class and plane type.
    #[test]
    fn rdoq_rate_matches_tab() {
        let mut rng = XorShift(0x2d0a);
        let mut lv = [0u8; LEVELS_LEN];
        let mut tab = CostTab::ZERO;
        for (i, mut cdf) in adapted_cdfs(&mut rng).into_iter().enumerate() {
            tab.build(&cdf);
            for tx_sz in 0..TX_SIZES_ALL {
                for (tx_type, plane) in TYPES {
                    let scan = get_scan(tx_sz, tx_type);
                    let coefs = random_coefs(&mut rng, scan);
                    let mut out = vec![0i32; scan.len()];
                    let (eob, rate) = rdoq(
                        &tab, &mut cdf, &CTX, &coefs, &mut out, 40, 40, tx_sz, tx_type, plane, 0,
                        &mut lv,
                    );
                    let mut near = vec![0i32; scan.len()];
                    let shift = dq_shift(tx_sz);
                    for &pos in scan {
                        let p = usize::from(pos);
                        let a = i64::from(coefs[p]).abs() << shift;
                        near[p] = coefs[p].signum() * ((a + 20) / 40) as i32;
                    }
                    assert_eq!(out, near, "state {i} tx_sz {tx_sz} type {tx_type}");
                    let want = coeff_cost(
                        Some(&tab),
                        &mut cdf,
                        &CTX,
                        &out,
                        eob,
                        tx_sz,
                        tx_type,
                        plane,
                        &mut lv,
                    );
                    assert_eq!(rate, want.0, "state {i} tx_sz {tx_sz} type {tx_type}");
                }
            }
        }
    }

    /// The levels [`quantize_rd`] keeps never cost more than the dead zone's by its measure, on
    /// default CDFs at several `base_q_idx` adapted by coded blocks, at several quantizers.
    #[test]
    fn rdoq_never_worse() {
        let mut rng = XorShift(0x0e7e);
        let mut lv = [0u8; LEVELS_LEN];
        let mut tab = CostTab::ZERO;
        let mut won = 0;
        for (i, mut cdf) in adapted_cdfs(&mut rng).into_iter().enumerate() {
            tab.build(&cdf);
            for tx_sz in 0..TX_SIZES_ALL {
                for (tx_type, plane) in TYPES {
                    for q in [8, 40, 200] {
                        // The RD search's multiplier at this quantizer (`crate::enc::rdo`).
                        let lambda = (q * q) as u64 * 33 / 80;
                        let scan = get_scan(tx_sz, tx_type);
                        let coefs = random_coefs(&mut rng, scan);
                        let cost = |cdf: &mut CdfContext, out: &[i32], eob: usize| {
                            let mut lv = [0u8; LEVELS_LEN];
                            let rate = coeff_cost(
                                Some(&tab),
                                cdf,
                                &CTX,
                                out,
                                eob,
                                tx_sz,
                                tx_type,
                                plane,
                                &mut lv,
                            )
                            .0;
                            rd_j(tdist(&coefs, out, q, q, tx_sz, scan), rate, lambda)
                        };
                        let mut dz = vec![0i32; scan.len()];
                        let eob_dz = quantize(
                            crate::simd::Simd::scalar(),
                            &coefs,
                            &mut dz,
                            q,
                            q,
                            tx_sz,
                            scan,
                        );
                        let j_dz = cost(&mut cdf, &dz, eob_dz);
                        let mut out = vec![0i32; scan.len()];
                        let (eob, _) = quantize_rd(
                            &tab, &mut cdf, &CTX, &coefs, &mut out, q, q, tx_sz, tx_type, plane,
                            lambda, &mut lv,
                        );
                        let j = cost(&mut cdf, &out, eob);
                        assert!(
                            j <= j_dz,
                            "state {i} tx_sz {tx_sz} type {tx_type} q {q}: {j} > {j_dz}"
                        );
                        won += usize::from(j < j_dz);
                    }
                }
            }
        }
        println!("RDOQ cheaper than the dead zone in {won} blocks");
        assert!(won > 0, "RDOQ never beat the dead zone");
    }

    /// RDOQ's levels at any lambda are codable: `write_coeffs` accepts them, `eob` is one past
    /// the last nonzero level, every level is at most `MAX_LEVEL`, and the decoder reads the
    /// all-zero flag back as `eob == 0`.
    #[test]
    fn rdoq_output_valid() {
        let mut rng = XorShift(0x0a1d);
        let mut lv = [0u8; LEVELS_LEN];
        let mut tab = CostTab::ZERO;
        for mut cdf in adapted_cdfs(&mut rng) {
            tab.build(&cdf);
            for tx_sz in 0..TX_SIZES_ALL {
                for (tx_type, plane) in TYPES {
                    for lambda in [0, 300, 3000, 1 << 20] {
                        let scan = get_scan(tx_sz, tx_type);
                        let coefs = random_coefs(&mut rng, scan);
                        let mut out = vec![0i32; scan.len()];
                        let (eob, _) = rdoq(
                            &tab, &mut cdf, &CTX, &coefs, &mut out, 40, 40, tx_sz, tx_type, plane,
                            lambda, &mut lv,
                        );
                        let end = scan
                            .iter()
                            .rposition(|&p| out[usize::from(p)] != 0)
                            .map_or(0, |c| c + 1);
                        assert_eq!(eob, end, "tx_sz {tx_sz} type {tx_type} lambda {lambda}");
                        assert!(out.iter().all(|v| v.unsigned_abs() <= MAX_LEVEL));
                        let mut enc = SymbolEncoder::new(false);
                        let mut wcdf = cdf.clone();
                        write_coeffs(
                            &mut enc, &mut wcdf, &CTX, &out, eob, tx_sz, tx_type, plane, &mut lv,
                        )
                        .unwrap();
                        let bytes = enc.finish().unwrap();
                        let mut sd = SymbolDecoder::new(&bytes, false).unwrap();
                        let mut rcdf = cdf.clone();
                        let tsc = tx_sz_ctx(tx_sz);
                        let all_zero = sd.read_symbol(&mut rcdf.txb_skip_cdf[tsc][1]) == 1;
                        assert_eq!(all_zero, eob == 0, "tx_sz {tx_sz} type {tx_type}");
                    }
                }
            }
        }
    }
}
