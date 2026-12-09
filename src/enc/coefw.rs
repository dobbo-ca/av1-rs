//! The coefficient syntax of spec 5.11.39 `coeffs( )` written for the levels of one transform
//! block: the inverse of `crate::coef`, with the CDF selection and the padded levels of
//! `crate::ctx`, so every symbol has the context the decoder derives. [`write_coeffs`] codes
//! it; [`coeff_cost`] walks the same syntax and sums the symbol costs instead.

use super::cost::{MAX_COST, symbol_cost};
use super::symbol::SymbolEncoder;
use crate::cdf::CdfContext;
use crate::consts::*;
use crate::ctx::{
    LEVELS_LEN, LevelCtx, TX_PAD, TX_TYPE_INTRA_INV_SET1, TX_TYPE_INTRA_INV_SET2,
    coeff_base_eob_ctx, get_tx_class, is_tx_type_in_set, pack_level, tx_sz_ctx,
};
use crate::error::Error;
use crate::scan::get_scan;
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
}

/// Where the syntax goes: the range encoder, or a cost sum.
trait Sink {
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
    if plane == 0 && !is_tx_type_in_set(ctx.tx_set, tx_type) {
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
    // squares, set 2 for at most 16x16 (get_tx_set).
    if plane == 0 && ctx.tx_set != TX_SET_DCTONLY && ctx.qindex > 0 {
        let sqr = TX_SIZE_SQR[tx_sz];
        let sym = |set: &[usize]| set.iter().position(|&t| t == tx_type).unwrap_or(0);
        if ctx.tx_set == TX_SET_INTRA_1 {
            let row = &mut cdf.intra_tx_type_set1_cdf[sqr][ctx.intra_dir];
            s.symbol(sym(&TX_TYPE_INTRA_INV_SET1), row);
        } else {
            let row = &mut cdf.intra_tx_type_set2_cdf[sqr][ctx.intra_dir];
            s.symbol(sym(&TX_TYPE_INTRA_INV_SET2), row);
        }
    }

    // eob_pt, eob_extra and the eob_extra_bit bools.
    let tx_class = get_tx_class(tx_type);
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
            &mut cdf.eob_extra_cdf[tx_sz_ctx][ptype][eob_pt - 3],
        );
        for i in 1..eob_pt - 2 {
            s.bool((extra >> (eob_pt - 3 - i)) & 1 == 1);
        }
    }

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
    match tx_class {
        TX_CLASS_2D => {
            code_levels::<TX_CLASS_2D, S>(s, args, levels, eob_cdf, base_cdfs, br_cdfs, tabs)
        }
        TX_CLASS_HORIZ => {
            code_levels::<TX_CLASS_HORIZ, S>(s, args, levels, eob_cdf, base_cdfs, br_cdfs, tabs)
        }
        _ => code_levels::<TX_CLASS_VERT, S>(s, args, levels, eob_cdf, base_cdfs, br_cdfs, tabs),
    }
    let mut cul_level = 0u32;
    let mut dc_category = 0u8;
    for &pos in scan {
        let pos = usize::from(pos);
        let level = level_at(coefs, pos);
        if level == 0 {
            continue;
        }
        let sign = coefs.get(pos).is_some_and(|&v| v < 0);
        if pos == 0 {
            s.symbol(usize::from(sign), &mut cdf.dc_sign_cdf[ptype][ctx.dc_sign]);
            dc_category = if sign { 1 } else { 2 };
        } else {
            s.bool(sign);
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
        cul_level = cul_level.saturating_add(level);
    }
    cul_level.min(63) as u8 | (dc_category << 6)
}

/// The `coeff_base_eob`, `coeff_base` and `coeff_br` symbols of `scan` (`eob` positions of
/// `coefs`) from the last to the first, for the transform class `CLASS`: the mirror of
/// `crate::coef::read_levels`, with the same padded levels for the contexts.
fn code_levels<const CLASS: usize, S: Sink>(
    s: &mut S,
    (lc, scan, coefs): (&LevelCtx, &[u16], &[i32]),
    levels: &mut [u8; LEVELS_LEN],
    eob_cdf: &mut [u16; 4],
    base_cdfs: &mut [[u16; 5]; 42],
    br_cdfs: &mut [[u16; 5]; 21],
    (eob_cost, base_costs, br_costs): (&[u16; 3], &[[u16; 4]; 42], &[[u16; 4]; 21]),
) {
    let last = scan.len() - 1;
    for (c, &pos) in scan.iter().enumerate().rev() {
        let pos = usize::from(pos);
        let level = level_at(coefs, pos).min(15) as usize;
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
    }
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
}
