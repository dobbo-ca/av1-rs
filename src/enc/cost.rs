//! Symbol costs for the rate-distortion search, in 1/512 bit, integer only.

#![allow(dead_code)] // used from Task 7 (RD modes)

/// The cost of a symbol of probability 1/32768 (15 bits), the most a valid CDF gives.
pub(crate) const MAX_COST: u32 = 15 * 512;

/// `LOG2_FRAC[i]` = log2(1 + i / 256) in 1/512 units, rounded down, computed at compile time.
const LOG2_FRAC: [u16; 256] = {
    let mut t = [0u16; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = log2_q9_mantissa((256 + i as u64) << 8);
        i += 1;
    }
    t
};

/// log2(x / 65536) in 1/512 units for `x` in 65536..131072 (Q16 in [1, 2)), by repeated
/// squaring: each squaring doubles the logarithm, and a result of 2 or more gives the next bit.
/// Monotone in `x`, as truncation only lowers each square.
const fn log2_q9_mantissa(mut x: u64) -> u16 {
    let mut r = 0u16;
    let mut bit = 256u16;
    while bit > 0 {
        x = (x * x) >> 16;
        if x >= 2 << 16 {
            x >>= 1;
            r |= bit;
        }
        bit >>= 1;
    }
    r
}

/// log2(`p`) in 1/512 units for `p` >= 1, from the top 8 bits below the leading one.
fn log2_q9(p: u32) -> u32 {
    let e = 31 - p.leading_zeros();
    let frac = (if e >= 8 { p >> (e - 8) } else { p << (8 - e) }) & 255;
    e * 512 + u32::from(LOG2_FRAC[frac as usize])
}

/// The cost in 1/512 bit of symbol `s` of `cdf` (N values in the spec's representation, then
/// the counter): -log2 of the probability the CDF gives it, `cdf[s] - cdf[s - 1]` over 32768.
/// It leaves out the `EC_MIN_PROB` share the coder adds. [`MAX_COST`] for a zero probability,
/// for `s >= N`, and for a slice shorter than 3 entries.
pub(crate) fn symbol_cost(cdf: &[u16], s: usize) -> u32 {
    let n = cdf.len().saturating_sub(1);
    if n < 2 || s >= n {
        return MAX_COST;
    }
    let lo = if s == 0 { 0 } else { cdf[s - 1] };
    let p = u32::from(cdf[s].saturating_sub(lo)).clamp(1, 32768);
    MAX_COST - log2_q9(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cost_monotone() {
        let cost = |p: u16| symbol_cost(&[p, 32768, 0], 0);
        assert_eq!(cost(16384), 512);
        assert_eq!(cost(32768), 0);
        assert_eq!(cost(8192), 1024);
        assert_eq!(cost(1), MAX_COST);
        assert_eq!(cost(0), MAX_COST);
        let mut prev = cost(1);
        for p in 2..=32768u16 {
            let c = cost(p);
            assert!(c <= prev, "p {p}: {c} > {prev}");
            prev = c;
        }
        // Symbol 1 of the same row costs what its own share gives.
        assert_eq!(symbol_cost(&[24576, 32768, 0], 1), 1024);
    }

    #[test]
    fn log2_table_points() {
        assert_eq!(LOG2_FRAC[0], 0);
        // log2(1.5) = 0.58496..., log2(1.25) = 0.32193..., times 512, rounded down; a
        // truncated square can only lower a bit, so allow 1 below.
        assert!((298..=299).contains(&LOG2_FRAC[128]), "{}", LOG2_FRAC[128]);
        assert!((163..=164).contains(&LOG2_FRAC[64]), "{}", LOG2_FRAC[64]);
        assert!(LOG2_FRAC[255] < 512);
        assert!(LOG2_FRAC.windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn out_of_range_is_max() {
        assert_eq!(symbol_cost(&[16384, 32768, 0], 2), MAX_COST);
        assert_eq!(symbol_cost(&[32768, 0], 0), MAX_COST);
        assert_eq!(symbol_cost(&[], 0), MAX_COST);
    }
}
