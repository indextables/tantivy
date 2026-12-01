use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// The caller's side of a [`PositionBudget`].
///
/// A phrase scorer that was given a budget asks it for memory before it grows a buffer of
/// decoded positions past the buffer's initial capacity, and gives that memory back when the
/// scorer is dropped.
pub trait PositionCharger: Send + Sync + 'static {
    /// Asks for `num_bytes` more bytes, before a scorer grows one of its position buffers by
    /// that much. Returns `true` to grant them.
    ///
    /// The scorer is suspended at its current document while this runs. An implementation may
    /// free memory of its own and ask its own budget again before it answers; when it returns
    /// `true`, the scorer grows the buffer and goes on at the same document. When it returns
    /// `false`, the refusal stands: the [`PositionBudget`] latches it and the scorer yields no
    /// further document.
    fn charge(&self, num_bytes: u64) -> bool;

    /// Gives back `num_bytes` that [`PositionCharger::charge`] granted. A scorer calls it once,
    /// when it is dropped, with everything it was granted.
    fn release(&self, num_bytes: u64);
}

struct PositionBudgetInner {
    charger: Arc<dyn PositionCharger>,
    refused: AtomicBool,
}

/// A handle on a caller's memory budget for the decoded positions of phrase scorers.
///
/// Given to a [`PhraseQuery`](crate::query::PhraseQuery) or a
/// [`PhrasePrefixQuery`](crate::query::PhrasePrefixQuery) with `set_position_budget`, it makes
/// every scorer of that query charge the [`PositionCharger`] before each growth, past its fixed
/// initial capacity, of a buffer that holds a document's decoded positions or grows with them;
/// the initial capacities are charged to no one. Without a budget a scorer behaves as it always
/// has.
///
/// A refusal that stands is latched on the handle, where the caller reads it with
/// [`PositionBudget::is_refused`] whether or not it holds the refused scorer (for instance a
/// clause nested in a boolean query). A refused scorer answers
/// [`TERMINATED`](crate::TERMINATED) to `advance` and to every seek, so it yields no further
/// document: the caller tells it from an exhausted scorer by the latch alone. A refusal inside
/// [`Weight::scorer`](crate::query::Weight::scorer) does not make it return an error: it returns
/// the refused scorer. Once latched, the handle refuses every later charge without asking the
/// charger.
///
/// Clones share the charger and the latch.
#[derive(Clone)]
pub struct PositionBudget {
    inner: Arc<PositionBudgetInner>,
}

impl PositionBudget {
    /// Creates a budget handle over `charger`, with no refusal latched.
    pub fn new(charger: Arc<dyn PositionCharger>) -> PositionBudget {
        PositionBudget {
            inner: Arc::new(PositionBudgetInner {
                charger,
                refused: AtomicBool::new(false),
            }),
        }
    }

    /// Whether a scorer was refused a charge on this handle.
    pub fn is_refused(&self) -> bool {
        self.inner.refused.load(Ordering::Acquire)
    }

    fn charge(&self, num_bytes: u64) -> bool {
        if self.is_refused() {
            return false;
        }
        if self.inner.charger.charge(num_bytes) {
            return true;
        }
        self.inner.refused.store(true, Ordering::Release);
        false
    }

    fn release(&self, num_bytes: u64) {
        self.inner.charger.release(num_bytes);
    }
}

impl fmt::Debug for PositionBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PositionBudget")
            .field("refused", &self.is_refused())
            .finish()
    }
}

/// The charges one scorer holds on its [`PositionBudget`], released when it is dropped.
pub(crate) struct PositionCharges {
    budget: Option<PositionBudget>,
    held: u64,
    refused: bool,
}

impl PositionCharges {
    pub(crate) fn new(budget: Option<PositionBudget>) -> PositionCharges {
        PositionCharges {
            budget,
            held: 0,
            refused: false,
        }
    }

    /// Whether this scorer was refused a charge.
    #[inline]
    pub(crate) fn is_refused(&self) -> bool {
        self.refused
    }

    /// Makes room in `buffer` for `len` elements. Without a budget it does nothing (the buffer
    /// grows as it always has). With one, a growth is charged before it happens, at the capacity
    /// it grows to (at least double the current one). Returns `false` when the charge is refused;
    /// the buffer is then left as it is.
    #[inline]
    pub(crate) fn reserve<T>(&mut self, buffer: &mut Vec<T>, len: usize) -> bool {
        if len <= buffer.capacity() {
            return true;
        }
        let Some(budget) = self.budget.as_ref() else {
            return true;
        };
        if self.refused {
            return false;
        }
        let new_capacity = len.max(buffer.capacity().saturating_mul(2));
        let num_bytes = ((new_capacity - buffer.capacity()) * std::mem::size_of::<T>()) as u64;
        if !budget.charge(num_bytes) {
            self.refused = true;
            return false;
        }
        self.held += num_bytes;
        buffer.reserve_exact(new_capacity - buffer.len());
        true
    }
}

impl Drop for PositionCharges {
    fn drop(&mut self) {
        if self.held > 0 {
            if let Some(budget) = self.budget.as_ref() {
                budget.release(self.held);
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::atomic::AtomicU64;
    use std::sync::Mutex;

    use super::*;

    /// A charger that grants up to `limit` bytes held at once and records each call.
    pub(crate) struct TestCharger {
        pub limit: u64,
        pub held: AtomicU64,
        pub charges: Mutex<Vec<u64>>,
        pub releases: Mutex<Vec<u64>>,
    }

    impl TestCharger {
        pub(crate) fn with_limit(limit: u64) -> Arc<TestCharger> {
            Arc::new(TestCharger {
                limit,
                held: AtomicU64::new(0),
                charges: Mutex::new(Vec::new()),
                releases: Mutex::new(Vec::new()),
            })
        }

        pub(crate) fn charged(&self) -> u64 {
            self.charges.lock().unwrap().iter().sum()
        }

        pub(crate) fn released(&self) -> u64 {
            self.releases.lock().unwrap().iter().sum()
        }
    }

    impl PositionCharger for TestCharger {
        fn charge(&self, num_bytes: u64) -> bool {
            let held = self.held.load(Ordering::SeqCst);
            if held + num_bytes > self.limit {
                return false;
            }
            self.held.fetch_add(num_bytes, Ordering::SeqCst);
            self.charges.lock().unwrap().push(num_bytes);
            true
        }

        fn release(&self, num_bytes: u64) {
            self.held.fetch_sub(num_bytes, Ordering::SeqCst);
            self.releases.lock().unwrap().push(num_bytes);
        }
    }

    #[test]
    fn test_position_charges_charge_growth_past_initial_capacity_only() {
        let charger = TestCharger::with_limit(u64::MAX);
        let budget = PositionBudget::new(charger.clone());
        let mut buffer: Vec<u32> = Vec::with_capacity(100);
        {
            let mut charges = PositionCharges::new(Some(budget.clone()));
            assert!(charges.reserve(&mut buffer, 100));
            assert!(charger.charges.lock().unwrap().is_empty());
            assert!(charges.reserve(&mut buffer, 101));
            assert_eq!(buffer.capacity(), 200);
            assert_eq!(*charger.charges.lock().unwrap(), vec![400]);
            assert!(charges.reserve(&mut buffer, 450));
            assert_eq!(buffer.capacity(), 450);
            assert_eq!(*charger.charges.lock().unwrap(), vec![400, 1000]);
        }
        assert_eq!(*charger.releases.lock().unwrap(), vec![1400]);
        assert!(!budget.is_refused());
    }

    #[test]
    fn test_position_charges_refusal_latches_on_the_handle() {
        let charger = TestCharger::with_limit(100);
        let budget = PositionBudget::new(charger.clone());
        let mut buffer: Vec<u32> = Vec::with_capacity(10);
        let mut charges = PositionCharges::new(Some(budget.clone()));
        assert!(!charges.reserve(&mut buffer, 1000));
        assert_eq!(buffer.capacity(), 10);
        assert!(charges.is_refused());
        assert!(budget.is_refused());
        // Another scorer's charge on the latched handle is refused without asking.
        let mut other = PositionCharges::new(Some(budget.clone()));
        let mut small: Vec<u32> = Vec::new();
        assert!(!other.reserve(&mut small, 1));
        assert!(charger.charges.lock().unwrap().is_empty());
    }

    #[test]
    fn test_position_charges_without_budget_do_nothing() {
        let mut buffer: Vec<u32> = Vec::with_capacity(10);
        let mut charges = PositionCharges::new(None);
        assert!(charges.reserve(&mut buffer, 1000));
        assert_eq!(buffer.capacity(), 10);
        assert!(!charges.is_refused());
    }
}
