//! Range encoder, the inverse of the symbol decoder of spec 8.2 (`crate::symbol`).
//!
//! The structure is ported from libaom's `aom_dsp/entenc.c` (`od_ec_enc`; Copyright (c) 2016,
//! Alliance for Open Media; BSD-2-Clause, see NOTICE and docs/dependencies.md): `low` holds the
//! bottom of the coded interval, renormalisation emits whole bytes into a 16-bit pre-carry
//! buffer, `finish` flushes the fewest bits that decode the same symbols when zero padding
//! follows (spec 8.2.4), then
//! propagates the carries. The partition points are the decoder's own `crate::symbol::cur`, so
//! both sides split every interval the same way.

use crate::error::Error;
use crate::ledger::Ledger;
use crate::symbol::{adapt_cdf, cur};

/// Arithmetic encoder for the bytes of one tile.
pub(crate) struct SymbolEncoder {
    /// The bottom of the interval, as libaom's `low`.
    low: u64,
    /// `SymbolRange`, in 32768..=65535 between calls.
    rng: u32,
    /// libaom's `cnt`: in -9..=-1 between calls.
    cnt: i32,
    /// Output bytes before carry propagation; each entry may carry into the byte before it.
    /// It grows on its own; the tile encoder makes room ahead with [`SymbolEncoder::reserve`],
    /// which charges the ledger.
    pre: Vec<u16>,
    disable_cdf_update: bool,
    /// Codes nothing and only adapts the CDFs (the adapt-only encoder).
    adapt_only: bool,
}

impl SymbolEncoder {
    pub(crate) fn new(disable_cdf_update: bool) -> Self {
        SymbolEncoder {
            low: 0,
            rng: 0x8000,
            cnt: -9,
            pre: Vec::new(),
            disable_cdf_update,
            adapt_only: false,
        }
    }

    /// An encoder that adapts the CDFs it is given as [`SymbolEncoder::new`] does but codes
    /// nothing, so its output stays empty: the decision CDFs of `Prune::CDFS_SPLIT`
    /// (`crate::enc::tile::twin`).
    pub(crate) fn adapt_only(disable_cdf_update: bool) -> Self {
        SymbolEncoder {
            adapt_only: true,
            ..SymbolEncoder::new(disable_cdf_update)
        }
    }

    /// Codes symbol `s` of `cdf` (N values in the spec's representation, the last 32768, then
    /// the counter), then adapts `cdf` unless `disable_cdf_update` was set: the inverse of
    /// `SymbolDecoder::read_symbol`. Interior values must be in 1..=32767, as every CDF of the
    /// spec and of its adaptation is; any other gives some bytes and no panic. Codes nothing
    /// for `s >= N` or a slice shorter than 3 entries.
    pub(crate) fn symbol(&mut self, s: usize, cdf: &mut [u16]) {
        let n = cdf.len().saturating_sub(1);
        if n < 2 || s >= n {
            return;
        }
        if !self.adapt_only {
            self.code(s, &cdf[..n]);
        }
        if !self.disable_cdf_update {
            adapt_cdf(cdf, s);
        }
    }

    /// Makes room for `n` more output entries without a later allocation, growing the buffer to
    /// at least twice its capacity when it grows, and charges the growth to `ledger` first.
    /// Returns the bytes charged, which the caller releases when the encoder is gone. Each
    /// symbol, bool or literal bit adds at most 2 entries, [`SymbolEncoder::finish`] at most 2.
    ///
    /// # Errors
    /// `AllocLimit` from the ledger, `OutOfMemory` when the allocation fails.
    pub(crate) fn reserve(&mut self, n: usize, ledger: &Ledger) -> Result<usize, Error> {
        let (len, cap) = (self.pre.len(), self.pre.capacity());
        let need = len.checked_add(n).ok_or(Error::AllocLimit)?;
        if need <= cap {
            return Ok(0);
        }
        let new_cap = need.max(cap.saturating_mul(2));
        let bytes = (new_cap - cap)
            .checked_mul(size_of::<u16>())
            .ok_or(Error::AllocLimit)?;
        ledger.reserve(bytes)?;
        if self.pre.try_reserve_exact(new_cap - len).is_err() {
            ledger.release(bytes);
            return Err(Error::OutOfMemory);
        }
        Ok(bytes)
    }

    /// The output bytes so far, before the flush of [`SymbolEncoder::finish`].
    pub(crate) fn pending(&self) -> usize {
        self.pre.len()
    }

    /// The inverse of `SymbolDecoder::read_bool`: symbol `b` of the fixed CDF {16384, 32768}.
    pub(crate) fn bool(&mut self, b: bool) {
        if !self.adapt_only {
            self.code(usize::from(b), &[1 << 14, 1 << 15]);
        }
    }

    /// The inverse of `SymbolDecoder::read_literal`: the low `n` bits of `v`, most significant
    /// first. `n` must be at most 32.
    pub(crate) fn literal(&mut self, n: u32, v: u32) {
        for i in (0..n.min(32)).rev() {
            self.bool((v >> i) & 1 == 1);
        }
    }

    /// Narrows the interval to symbol `s` of the N values `cdf` (libaom's `od_ec_encode_q15`):
    /// the decoder reads `s` when `cur(s) <= SymbolValue < cur(s - 1)`, with `cur(-1)` the
    /// range.
    fn code(&mut self, s: usize, cdf: &[u16]) {
        let n = cdf.len();
        let r = self.rng >> 8;
        let u = match s.checked_sub(1) {
            Some(p) => cur(r, cdf[p], n, p),
            None => self.rng,
        };
        let v = cur(r, cdf[s], n, s);
        let low = self.low.wrapping_add(u64::from(self.rng.wrapping_sub(u)));
        self.normalize(low, u.wrapping_sub(v) & 0xffff);
    }

    /// libaom's `od_ec_enc_normalize`: shifts `rng` up to 15 bits and moves whole bytes of
    /// `low` that can no longer change (but for a carry) into the pre-carry buffer.
    fn normalize(&mut self, mut low: u64, rng: u32) {
        // 16 for a zero range, which only a CDF outside the spec's form gives.
        let d = rng.leading_zeros().saturating_sub(16) as i32;
        let mut c = self.cnt;
        let mut s = c + d;
        if s >= 0 {
            // c is in -9..=-1, so c + 16 is in 7..=15.
            c += 16;
            let mut m = (1u64 << c) - 1;
            if s >= 8 {
                self.pre.push((low >> c) as u16);
                low &= m;
                c -= 8;
                m >>= 8;
            }
            self.pre.push((low >> c) as u16);
            s = c + d - 24;
            low &= m;
        }
        self.low = low << d;
        self.rng = rng << d;
        self.cnt = s;
    }

    /// libaom's `od_ec_enc_done`: flushes the fewest bits that decode the same symbols when zero
    /// padding follows, ending in the trailing one bit and zero padding of spec 8.2.4, then
    /// propagates the carries. At least one byte. Fails with `OutOfMemory` when the output buffer
    /// cannot be allocated.
    pub(crate) fn finish(self) -> Result<Vec<u8>, Error> {
        let mut pre = self.pre;
        let mut c = self.cnt;
        let m = 0x3fffu64;
        let mut e = (self.low.wrapping_add(m) & !m) | (m + 1);
        let mut s = 10 + c;
        if s > 0 {
            // c + 16 is in 7..=15 for the first byte; a second byte needs c = -1 (s = 9), so
            // c + 16 is then 7.
            let mut n = (1u64 << (c + 16)) - 1;
            while s > 0 {
                pre.push((e >> (c + 16)) as u16);
                e &= n;
                s -= 8;
                c -= 8;
                n >>= 8;
            }
        }
        let mut out = Vec::new();
        out.try_reserve_exact(pre.len())
            .map_err(|_| Error::OutOfMemory)?;
        out.resize(pre.len(), 0u8);
        let mut carry = 0u32;
        for (o, &p) in out.iter_mut().zip(&pre).rev() {
            carry += u32::from(p);
            *o = carry as u8;
            carry >>= 8;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cdf_tables::{
        DEFAULT_ANGLE_DELTA_CDF, DEFAULT_FILTER_INTRA_MODE_CDF, DEFAULT_INTRA_FRAME_Y_MODE_CDF,
        DEFAULT_INTRABC_CDF, DEFAULT_MV_CLASS_CDF, DEFAULT_MV_JOINT_CDF, DEFAULT_PARTITION_W16_CDF,
        DEFAULT_SEGMENT_ID_CDF, DEFAULT_TX_16X16_CDF, DEFAULT_UV_MODE_CFL_ALLOWED_CDF,
    };
    use crate::symbol::{SymbolDecoder, XorShift};

    /// A CDF of 2 to 16 symbols as the spec and its adaptation make them: interior values in
    /// 1..=32767 (sorted, some equal), the last 32768, a counter in 0..=32.
    fn spec_cdf(rng: &mut XorShift) -> Vec<u16> {
        let n = 2 + rng.next_u32() as usize % 15;
        let mut cdf: Vec<u16> = (0..n - 1)
            .map(|_| match rng.next_u32() % 8 {
                0 => 1,
                1 => 32767,
                _ => 1 + (rng.next_u32() % 32767) as u16,
            })
            .collect();
        cdf.sort_unstable();
        cdf.push(32768);
        cdf.push((rng.next_u32() % 33) as u16);
        cdf
    }

    fn default_rows() -> Vec<Vec<u16>> {
        vec![
            DEFAULT_INTRABC_CDF.to_vec(),
            DEFAULT_TX_16X16_CDF[0].to_vec(),
            DEFAULT_MV_JOINT_CDF.to_vec(),
            DEFAULT_FILTER_INTRA_MODE_CDF.to_vec(),
            DEFAULT_ANGLE_DELTA_CDF[0].to_vec(),
            DEFAULT_SEGMENT_ID_CDF[0].to_vec(),
            DEFAULT_PARTITION_W16_CDF[0].to_vec(),
            DEFAULT_MV_CLASS_CDF[0].to_vec(),
            DEFAULT_INTRA_FRAME_Y_MODE_CDF[0][0].to_vec(),
            DEFAULT_UV_MODE_CFL_ALLOWED_CDF[0].to_vec(),
        ]
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Op {
        Symbol(usize, usize),
        Bool(bool),
        Literal(u32, u32),
    }

    fn round_trip(disable_cdf_update: bool) {
        let mut rng = XorShift(0x5eed_0001 + u64::from(disable_cdf_update));
        for stream in 0..200 {
            let mut cdfs = default_rows();
            for _ in 0..8 {
                cdfs.push(spec_cdf(&mut rng));
            }
            let start = cdfs.clone();
            // Stream 0 is empty; the rest up to 5000 operations.
            let len = if stream == 0 {
                0
            } else {
                rng.next_u32() % 5001
            };
            let ops: Vec<Op> = (0..len)
                .map(|_| match rng.next_u32() % 4 {
                    0 => Op::Bool(rng.next_u32() & 1 == 1),
                    1 => {
                        let n = rng.next_u32() % 33;
                        Op::Literal(n, rng.next_u32() & ((1u64 << n) - 1) as u32)
                    }
                    _ => {
                        let i = rng.next_u32() as usize % cdfs.len();
                        // Mostly the first symbols, as real data codes them most.
                        let k = cdfs[i].len() - 1;
                        let s = match rng.next_u32() % 3 {
                            0 => rng.next_u32() as usize % k,
                            _ => rng.next_u32() as usize % k.min(2),
                        };
                        Op::Symbol(i, s)
                    }
                })
                .collect();

            let mut enc = SymbolEncoder::new(disable_cdf_update);
            let mut enc_cdfs = start.clone();
            for &op in &ops {
                match op {
                    Op::Symbol(i, s) => enc.symbol(s, &mut enc_cdfs[i]),
                    Op::Bool(b) => enc.bool(b),
                    Op::Literal(n, v) => enc.literal(n, v),
                }
            }
            let bytes = enc.finish().unwrap();

            let mut dec = SymbolDecoder::new(&bytes, disable_cdf_update).unwrap();
            let mut dec_cdfs = start.clone();
            for (k, &op) in ops.iter().enumerate() {
                let got = match op {
                    Op::Symbol(i, _) => Op::Symbol(i, dec.read_symbol(&mut dec_cdfs[i])),
                    Op::Bool(_) => Op::Bool(dec.read_bool()),
                    Op::Literal(n, _) => Op::Literal(n, dec.read_literal(n)),
                };
                assert_eq!(got, op, "stream {stream} op {k}");
            }
            assert_eq!(dec_cdfs, enc_cdfs, "stream {stream}");
            if disable_cdf_update {
                assert_eq!(enc_cdfs, start, "stream {stream}");
            }
            assert!(dec.exit(), "stream {stream}: {} bytes", bytes.len());
        }
    }

    #[test]
    fn range_round_trip() {
        round_trip(false);
    }

    #[test]
    fn range_round_trip_no_update() {
        round_trip(true);
    }

    /// The adaptation runs: one coded symbol adapts the CDF as the decoder does.
    #[test]
    fn symbol_adapts_cdf() {
        let mut cdf = DEFAULT_MV_JOINT_CDF;
        let mut enc = SymbolEncoder::new(false);
        enc.symbol(3, &mut cdf);
        assert_ne!(cdf, DEFAULT_MV_JOINT_CDF);
        let mut d = DEFAULT_MV_JOINT_CDF;
        adapt_cdf(&mut d, 3);
        assert_eq!(cdf, d);
    }

    /// An adapt-only encoder adapts as the real one and codes nothing.
    #[test]
    fn adapt_only_adapts_and_codes_nothing() {
        let (mut a, mut b) = (DEFAULT_MV_JOINT_CDF, DEFAULT_MV_JOINT_CDF);
        let mut enc = SymbolEncoder::new(false);
        let mut shadow = SymbolEncoder::adapt_only(false);
        for s in [3, 0, 1, 3, 2] {
            enc.symbol(s, &mut a);
            shadow.symbol(s, &mut b);
            shadow.bool(true);
            shadow.literal(7, 100);
        }
        assert_eq!(a, b);
        assert_eq!(shadow.pending(), 0);
        assert_eq!(
            shadow.finish().unwrap(),
            SymbolEncoder::new(false).finish().unwrap()
        );
    }

    /// Out-of-range calls code nothing: the output equals that of an empty stream.
    #[test]
    fn out_of_range_symbol_codes_nothing() {
        let mut cdf = DEFAULT_MV_JOINT_CDF;
        let mut enc = SymbolEncoder::new(false);
        enc.symbol(4, &mut cdf);
        enc.symbol(0, &mut [32768, 0]);
        assert_eq!(cdf, DEFAULT_MV_JOINT_CDF);
        assert_eq!(
            enc.finish().unwrap(),
            SymbolEncoder::new(false).finish().unwrap()
        );
    }
}
