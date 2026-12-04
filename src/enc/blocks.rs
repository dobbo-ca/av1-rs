//! The block records of one tile: the decisions of pass 1 (`crate::enc::partition::Step`, the
//! partition of each block and the modes, angle deltas, CFL alphas, transform depth and types of
//! each coded block) in coding order, which pass 2 codes again with `cdef_idx` once the filter
//! search has set it.

use super::partition::Step;
use crate::error::Error;
use crate::ledger::Ledger;
use std::sync::Arc;

/// The decision list of a tile. The list grows with `try_reserve_exact` after its growth is
/// charged to the ledger, so its capacity is what is booked; the booking is released on drop.
pub(crate) struct Records {
    pub list: Vec<Step>,
    ledger: Arc<Ledger>,
    charged: usize,
}

impl Records {
    pub(crate) fn new(ledger: &Arc<Ledger>) -> Records {
        Records {
            list: Vec::new(),
            ledger: Arc::clone(ledger),
            charged: 0,
        }
    }

    /// Appends `s`, growing the list to at least twice its capacity when it grows.
    ///
    /// # Errors
    /// `AllocLimit` from the ledger, `OutOfMemory` when the allocation fails.
    pub(crate) fn extend(&mut self, s: &[Step]) -> Result<(), Error> {
        let (len, cap) = (self.list.len(), self.list.capacity());
        let need = len.checked_add(s.len()).ok_or(Error::AllocLimit)?;
        if need > cap {
            let new_cap = need.max(cap.saturating_mul(2));
            let bytes = (new_cap - cap)
                .checked_mul(size_of::<Step>())
                .ok_or(Error::AllocLimit)?;
            self.ledger.reserve(bytes)?;
            if self.list.try_reserve_exact(new_cap - len).is_err() {
                self.ledger.release(bytes);
                return Err(Error::OutOfMemory);
            }
            self.charged += bytes;
        }
        self.list.extend_from_slice(s);
        Ok(())
    }
}

impl Drop for Records {
    fn drop(&mut self) {
        self.ledger.release(self.charged);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The list keeps every entry in order and the ledger books its capacity, which doubles,
    /// until the records drop; a growth over the limit is refused with the list unchanged.
    #[test]
    fn records_grow_charged() {
        let ledger = Arc::new(Ledger::default());
        ledger.reset(1 << 20, 0).unwrap();
        let base = ledger.left();
        let sz = size_of::<Step>();
        let mut r = Records::new(&ledger);
        r.extend(&[Step::Partition(1); 3]).unwrap();
        assert_eq!((r.list.len(), r.list.capacity()), (3, 3));
        assert_eq!(base - ledger.left(), 3 * sz);
        r.extend(&[Step::Partition(2)]).unwrap();
        assert_eq!(r.list.capacity(), 6);
        assert_eq!(base - ledger.left(), 6 * sz);
        let got: Vec<_> = r
            .list
            .iter()
            .map(|s| match s {
                Step::Partition(p) => *p,
                _ => 9,
            })
            .collect();
        assert_eq!(got, [1, 1, 1, 2]);
        let huge = vec![Step::Empty; (1 << 20) / sz + 1];
        assert_eq!(r.extend(&huge), Err(Error::AllocLimit));
        assert_eq!(r.list.len(), 4);
        drop(r);
        assert_eq!(ledger.left(), base);
    }
}
