//! The bit writer of the syntax tables (the inverse of `crate::bits::BitReader`) and OBU framing
//! (spec 5.3).

use crate::error::Error;

/// Writes bits from the most significant bit of each byte first.
#[derive(Debug, Clone, Default)]
pub(crate) struct BitWriter {
    bytes: Vec<u8>,
    /// Bits written so far.
    len: usize,
}

impl BitWriter {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// One bit.
    fn bit(&mut self, b: bool) {
        if self.len.is_multiple_of(8) {
            self.bytes.push(0);
        }
        if b && let Some(last) = self.bytes.last_mut() {
            *last |= 0x80 >> (self.len % 8);
        }
        self.len += 1;
    }

    /// f(n): the low `n` bits of `v` (at most 64), high bit first.
    pub(crate) fn f(&mut self, n: u32, v: u64) {
        for i in (0..n.min(64)).rev() {
            self.bit((v >> i) & 1 != 0);
        }
    }

    /// su(n): `v` as an `n`-bit two's complement number (`n` in 1..=32).
    pub(crate) fn su(&mut self, n: u32, v: i32) {
        self.f(n, u64::from(v as u32));
    }

    /// leb128(): `v` in little-endian base 128, eight bits at a time (spec 4.10.5).
    pub(crate) fn leb128(&mut self, mut v: u64) {
        loop {
            let low = v & 0x7f;
            v >>= 7;
            if v == 0 {
                self.f(8, low);
                return;
            }
            self.f(8, low | 0x80);
        }
    }

    /// `trailing_bits()` (spec 5.3.4): a one bit, then zero bits to the byte boundary.
    pub(crate) fn trailing_bits(&mut self) {
        self.bit(true);
        while !self.len.is_multiple_of(8) {
            self.bit(false);
        }
    }

    /// The bits written so far.
    pub(crate) fn bit_len(&self) -> usize {
        self.len
    }

    /// The bytes; a last partial byte is padded with zero bits.
    pub(crate) fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

/// Appends one OBU with `obu_has_size_field = 1` and no extension header (spec 5.3.1, 5.3.2).
///
/// # Errors
/// `InvalidInput` if `obu_type` does not fit 4 bits or the payload is above `u32::MAX` bytes
/// (the conformance limit of `leb128`), `OutOfMemory` if `out` cannot grow.
pub(crate) fn write_obu(out: &mut Vec<u8>, obu_type: u8, payload: &[u8]) -> Result<(), Error> {
    let head = obu_head(obu_type, payload.len())?;
    let total = head
        .len()
        .checked_add(payload.len())
        .ok_or(Error::InvalidInput("OBU too large"))?;
    out.try_reserve(total).map_err(|_| Error::OutOfMemory)?;
    out.extend_from_slice(&head);
    out.extend_from_slice(payload);
    Ok(())
}

/// The OBU header and `obu_size` that [`write_obu`] puts before a payload of `size` bytes.
///
/// # Errors
/// As [`write_obu`].
pub(crate) fn obu_head(obu_type: u8, size: usize) -> Result<Vec<u8>, Error> {
    if obu_type > 15 {
        return Err(Error::InvalidInput("obu_type above 15"));
    }
    let size = u32::try_from(size).map_err(|_| Error::InvalidInput("OBU too large"))?;
    let mut w = BitWriter::new();
    w.f(1, 0); // obu_forbidden_bit
    w.f(4, u64::from(obu_type));
    w.f(1, 0); // obu_extension_flag
    w.f(1, 1); // obu_has_size_field
    w.f(1, 0); // obu_reserved_1bit
    w.leb128(u64::from(size));
    Ok(w.into_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::BitReader;

    fn xorshift(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    #[test]
    fn bitwriter_round_trip() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        // (kind, n, expected value)
        let mut recs: Vec<(u8, u32, i64)> = Vec::new();
        let mut w = BitWriter::new();
        for _ in 0..1000 {
            let kind = (xorshift(&mut s) % 3) as u8;
            match kind {
                0 => {
                    let n = (xorshift(&mut s) % 33) as u32;
                    let v = xorshift(&mut s) & ((1u64 << n) - 1);
                    w.f(n, v);
                    recs.push((0, n, v as i64));
                }
                1 => {
                    let n = (xorshift(&mut s) % 32) as u32 + 1;
                    let v = (xorshift(&mut s) % (1u64 << n)) as i64 - (1i64 << (n - 1));
                    w.su(n, v as i32);
                    recs.push((1, n, v));
                }
                _ => {
                    let sh = xorshift(&mut s) % 33;
                    let v = xorshift(&mut s) & ((1u64 << sh) - 1);
                    w.leb128(v);
                    recs.push((2, 0, v as i64));
                }
            }
        }
        let bits = w.bit_len();
        let bytes = w.into_bytes();
        assert_eq!(bytes.len(), bits.div_ceil(8));
        let mut r = BitReader::new(&bytes);
        for (kind, n, v) in recs {
            match kind {
                0 => assert_eq!(i64::from(r.f(n).unwrap()), v),
                1 => assert_eq!(i64::from(r.su(n).unwrap()), v),
                _ => assert_eq!(i64::from(r.leb128().unwrap().0), v),
            }
        }
        assert_eq!(r.get_position(), bits);
    }

    #[test]
    fn trailing_bits_and_obu_framing() {
        let mut w = BitWriter::new();
        w.f(3, 0b101);
        w.trailing_bits();
        assert_eq!(w.bit_len(), 8);
        assert_eq!(w.into_bytes(), [0b1011_0000]);
        let mut w = BitWriter::new();
        w.f(8, 1);
        w.trailing_bits();
        assert_eq!(w.into_bytes(), [1, 0x80]);

        let mut out = Vec::new();
        write_obu(&mut out, 2, &[]).unwrap();
        assert_eq!(out, [0x12, 0x00]);
        write_obu(&mut out, 1, &[7, 8]).unwrap();
        assert_eq!(out, [0x12, 0x00, 0x0a, 2, 7, 8]);
        assert!(write_obu(&mut out, 16, &[]).is_err());
    }
}
