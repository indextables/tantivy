//! An independent allocator oracle: no peak reported by the reservation interface is used.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::RefCell;
use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use tantivy_columnar::column_index::SerializableColumnIndex;
use tantivy_columnar::iterable::Iterable;
use tantivy_columnar::{
    ColumnarSerializer, ColumnarWriter, DateTime, DictionaryValues, ScratchBudget, ScratchOwner,
};

#[derive(Clone, Copy)]
struct Allocation {
    pointer: usize,
    bytes: usize,
    id: u64,
}
const EMPTY: Allocation = Allocation {
    pointer: 0,
    bytes: 0,
    id: 0,
};
#[derive(Clone, Copy)]
struct Owner {
    id: u64,
    reserved: usize,
    live: usize,
}
const EMPTY_OWNER: Owner = Owner {
    id: 0,
    reserved: 0,
    live: 0,
};
struct Tracker {
    active: bool,
    coverage: bool,
    live: usize,
    peak: usize,
    failed: bool,
    allocations: [Allocation; 8192],
    owners: [Owner; 256],
    stack: [u64; 32],
    depth: usize,
}
impl Tracker {
    const fn new() -> Self {
        Self {
            active: false,
            coverage: true,
            live: 0,
            peak: 0,
            failed: false,
            allocations: [EMPTY; 8192],
            owners: [EMPTY_OWNER; 256],
            stack: [0; 32],
            depth: 0,
        }
    }
    fn allocate(&mut self, pointer: usize, bytes: usize) {
        if !self.active || pointer == 0 {
            return;
        }
        let id = if self.depth == 0 {
            0
        } else {
            self.stack[self.depth - 1]
        };
        if let Some(slot) = self.allocations.iter_mut().find(|a| a.pointer == 0) {
            *slot = Allocation { pointer, bytes, id };
        } else {
            self.failed = true;
        }
        self.live += bytes;
        self.peak = self.peak.max(self.live);
        if self.coverage {
            if let Some(owner) = self.owners.iter_mut().find(|o| o.id == id && id != 0) {
                owner.live += bytes;
                if owner.live > owner.reserved {
                    self.failed = true;
                }
            } else {
                self.failed = true;
            }
        }
    }
    fn deallocate(&mut self, pointer: usize) {
        if !self.active {
            return;
        }
        if let Some(slot) = self.allocations.iter_mut().find(|a| a.pointer == pointer) {
            let allocation = *slot;
            *slot = EMPTY;
            self.live -= allocation.bytes;
            if self.coverage {
                if let Some(owner) = self
                    .owners
                    .iter_mut()
                    .find(|o| o.id == allocation.id && allocation.id != 0)
                {
                    owner.live -= allocation.bytes;
                } else {
                    self.failed = true;
                }
            }
        }
    }
}
thread_local! { static TRACKER: RefCell<Tracker> = const { RefCell::new(Tracker::new()) }; }
struct Allocator;
#[global_allocator]
static ALLOCATOR: Allocator = Allocator;
unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        let _ = TRACKER.try_with(|t| t.borrow_mut().allocate(p as usize, layout.size()));
        p
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(layout) };
        let _ = TRACKER.try_with(|t| t.borrow_mut().allocate(p as usize, layout.size()));
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        let _ = TRACKER.try_with(|t| t.borrow_mut().deallocate(p as usize));
        unsafe { System.dealloc(p, layout) };
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // Charge overlap of old and new storage, conservatively, even for an in-place realloc.
        let new = unsafe { System.realloc(p, layout, new_size) };
        if !new.is_null() {
            let _ = TRACKER.try_with(|t| {
                let mut t = t.borrow_mut();
                // Remove the old identity first, but include both capacities in the peak.
                let overlap_peak = t.live + new_size;
                if t.active && t.coverage {
                    if let Some(allocation) = t.allocations.iter().find(|a| a.pointer == p as usize)
                    {
                        let id = allocation.id;
                        if t.owners
                            .iter()
                            .any(|o| o.id == id && o.live + new_size > o.reserved)
                        {
                            t.failed = true;
                        }
                    }
                }
                t.deallocate(p as usize);
                t.allocate(new as usize, new_size);
                if t.active {
                    t.peak = t.peak.max(overlap_peak);
                }
            });
        }
        new
    }
}

struct Budget {
    calls: AtomicUsize,
    refuse: usize,
    live: AtomicUsize,
    max: usize,
}
impl Budget {
    fn new(refuse: usize, max: usize) -> Self {
        Self {
            calls: AtomicUsize::new(0),
            refuse,
            live: AtomicUsize::new(0),
            max,
        }
    }
}
impl ScratchBudget for Budget {
    fn reserve(&self, id: u64, _: ScratchOwner, bytes: usize) -> io::Result<()> {
        let call = self.calls.fetch_add(1, Ordering::Relaxed) + 1;
        if call == self.refuse || self.live.load(Ordering::Relaxed).saturating_add(bytes) > self.max
        {
            return Err(io::ErrorKind::OutOfMemory.into());
        }
        self.live.fetch_add(bytes, Ordering::Relaxed);
        TRACKER.with(|t| {
            let mut t = t.borrow_mut();
            if !t.active {
                return;
            }
            let pos = t
                .owners
                .iter()
                .position(|o| o.id == id)
                .or_else(|| t.owners.iter().position(|o| o.id == 0));
            if let Some(pos) = pos {
                t.owners[pos].id = id;
                t.owners[pos].reserved += bytes;
            } else {
                t.failed = true;
            }
        });
        Ok(())
    }
    fn release(&self, id: u64, _: ScratchOwner, bytes: usize) {
        self.live.fetch_sub(bytes, Ordering::Relaxed);
        TRACKER.with(|t| {
            let mut t = t.borrow_mut();
            if !t.active {
                return;
            }
            if let Some(pos) = t.owners.iter().position(|o| o.id == id) {
                if t.owners[pos].live != 0 || t.owners[pos].reserved != bytes {
                    t.failed = true;
                }
                t.owners[pos] = EMPTY_OWNER;
            } else if bytes != 0 {
                t.failed = true;
            }
        });
    }
    fn enter(&self, id: u64, owner: ScratchOwner) {
        TRACKER.with(|t| {
            let mut t = t.borrow_mut();
            if !t.active {
                return;
            }
            // Sink output has no allocations; it must not masquerade as codec scratch.
            let id = if owner == ScratchOwner::Output { 0 } else { id };
            let depth = t.depth;
            if depth < t.stack.len() {
                t.stack[depth] = id;
                t.depth += 1;
            } else {
                t.failed = true;
            }
        });
    }
    fn exit(&self, _: u64, _: ScratchOwner) {
        TRACKER.with(|t| {
            let mut t = t.borrow_mut();
            if t.active {
                if t.depth == 0 {
                    t.failed = true;
                } else {
                    t.depth -= 1;
                }
            }
        });
    }
}

fn measure(coverage: bool, f: impl FnOnce()) -> usize {
    TRACKER.with(|t| {
        let mut t = t.borrow_mut();
        t.active = true;
        t.coverage = coverage;
        t.live = 0;
        t.peak = 0;
        t.failed = false;
        t.depth = 0;
        t.allocations.fill(EMPTY);
        t.owners.fill(EMPTY_OWNER);
    });
    f();
    let (peak, live, failed, depth, reserved) = TRACKER.with(|t| {
        let mut t = t.borrow_mut();
        t.active = false;
        (
            t.peak,
            t.live,
            t.failed,
            t.depth,
            t.owners.iter().map(|o| o.reserved).sum::<usize>(),
        )
    });
    assert_eq!(live, 0, "storage escaped measurement");
    assert_eq!(depth, 0);
    assert_eq!(reserved, 0);
    assert!(
        !failed,
        "allocation without prior reservation, reservation ceiling exceeded, or release before \
         storage died"
    );
    peak
}
const KEYS: u64 = u64::MAX - 1;
fn dictionary(
    budget: &Arc<Budget>,
    n: usize,
    values: DictionaryValues<'_>,
    extra_document_buffer: bool,
) {
    budget.reserve(KEYS, ScratchOwner::Column, 4 * n).unwrap();
    budget.enter(KEYS, ScratchOwner::Column);
    let keys: Vec<u32> = (0..n)
        .map(|i| if i % 7 == 0 { u32::MAX } else { i as u32 % 2 })
        .collect();
    budget.exit(KEYS, ScratchOwner::Column);
    let control = if extra_document_buffer {
        Some(vec![0u32; n])
    } else {
        None
    };
    let mut serializer = ColumnarSerializer::try_new(io::sink(), budget.clone()).unwrap();
    serializer
        .write_dictionary_column("a", values, &&keys[..], n as u32)
        .unwrap();
    serializer.finalize(n as u32).unwrap();
    drop(control);
    drop(keys);
    budget.release(KEYS, ScratchOwner::Column, 4 * n);
}

#[test]
fn bounded_scratch_and_reservation_lifetimes() {
    let budget = Arc::new(Budget::new(usize::MAX, usize::MAX));
    assert_eq!(
        measure(true, || {
            drop(ColumnarSerializer::try_new(io::sink(), budget.clone()).unwrap());
        }),
        0,
        "construction must not preallocate scratch"
    );
    let types = [
        DictionaryValues::Bool(&[false, true]),
        DictionaryValues::I64(&[-1, 7]),
        DictionaryValues::U64(&[1, u64::MAX]),
        DictionaryValues::F64(&[f64::NAN, -0.0]),
        DictionaryValues::DateTime(&[
            DateTime::from_timestamp_nanos(1),
            DateTime::from_timestamp_nanos(2),
        ]),
        DictionaryValues::IpAddr(&[
            std::net::Ipv6Addr::LOCALHOST,
            std::net::Ipv6Addr::UNSPECIFIED,
        ]),
        DictionaryValues::Str(&["a", "b"]),
        DictionaryValues::Bytes(&[b"a", b"b"]),
    ];
    for n in [0usize, 1, 17, 4096, 65_536] {
        // Bounded codec blocks + directory/index metadata; no per-row allowance beyond keys.
        let metadata = 2048 + n.min(512) * 16 + n.div_ceil(512) * 64;
        for values in types {
            let peak = measure(true, || dictionary(&budget, n, values, false));
            assert!(
                peak <= 4 * n + metadata,
                "{values:?}: N={n}, peak={peak}, limit={}",
                4 * n + metadata
            );
            eprintln!(
                "dictionary {values:?}: N={n}, measured peak={peak}, limit={}",
                4 * n + metadata
            );
        }
        let peak = measure(true, || {
            let mut serializer = ColumnarSerializer::try_new(io::sink(), budget.clone()).unwrap();
            serializer
                .write_u64_column("a", SerializableColumnIndex::Full, &(0..n as u64))
                .unwrap();
            serializer.finalize(n as u32).unwrap();
        });
        assert!(
            peak <= metadata,
            "numeric replay: N={n}, peak={peak}, limit={metadata}"
        );
        eprintln!("numeric replay: N={n}, measured peak={peak}, limit={metadata}");
    }
    struct Ips;
    impl Iterable<std::net::Ipv6Addr> for Ips {
        fn boxed_iter(&self) -> Box<dyn Iterator<Item = std::net::Ipv6Addr> + '_> {
            Box::new((0..65_536).map(|i| std::net::Ipv6Addr::from((i % 2) as u128)))
        }
    }
    let ip_peak = measure(true, || {
        let mut serializer = ColumnarSerializer::try_new(io::sink(), budget.clone()).unwrap();
        serializer
            .write_u128_column("a", SerializableColumnIndex::Full, &Ips)
            .unwrap();
        serializer.finalize(65_536).unwrap();
    });
    assert!(
        ip_peak < 4096,
        "IP replay must retain only its two distinct values"
    );
    eprintln!("IP replay: N=65536, measured peak={ip_peak}, limit=4096");
    let n: usize = 65_536;
    let limit = 4 * n + 2048 + 512 * 16 + n.div_ceil(512) * 64;
    let negative = measure(false, || {
        dictionary(&budget, n, DictionaryValues::U64(&[0, 1]), true)
    });
    assert!(
        negative > limit,
        "extra document buffer must fail the same bound"
    );
    eprintln!("extra-document-buffer control: peak={negative}, limit={limit}");
    let mut writer = ColumnarWriter::default();
    for row in 0..n {
        writer.record_numerical(row as u32, "a", row as u64 % 2);
    }
    let legacy = measure(false, || {
        writer.serialize(n as u32, None, &mut io::sink()).unwrap();
        drop(writer);
    });
    assert!(
        legacy > 8 * n,
        "ordinary writer must expose expanded-value staging"
    );
    eprintln!("ordinary-writer control: peak={legacy}, 8N={}", 8 * n);

    // Unequal segments and multiple fields: finished fields release their construction data.
    let peak = measure(true, || {
        for n in [65_536, 17, 4096] {
            let mut serializer = ColumnarSerializer::try_new(io::sink(), budget.clone()).unwrap();
            for name in ["a", "b", "c"] {
                budget.reserve(KEYS, ScratchOwner::Column, 4 * n).unwrap();
                budget.enter(KEYS, ScratchOwner::Column);
                let keys = vec![0u32; n];
                budget.exit(KEYS, ScratchOwner::Column);
                serializer
                    .write_dictionary_column(
                        name,
                        DictionaryValues::I64(&[1]),
                        &&keys[..],
                        n as u32,
                    )
                    .unwrap();
                drop(keys);
                budget.release(KEYS, ScratchOwner::Column, 4 * n);
            }
            serializer.finalize(n as u32).unwrap();
        }
    });
    assert!(peak < limit);

    // Exercise the opaque SSTable/FST and native-decoder allocations, with long keys and
    // multiple blocks. Their real allocation addresses must all have a prior owner/ceiling.
    let strings: Vec<String> = (0..1200)
        .map(|i| format!("{i:08}-{}", "x".repeat(64)))
        .collect();
    let borrowed: Vec<&str> = strings.iter().map(String::as_str).collect();
    let keys: Vec<u32> = (0..1200).collect();
    measure(true, || {
        let mut serializer = ColumnarSerializer::try_new(io::sink(), budget.clone()).unwrap();
        serializer
            .write_dictionary_column("a", DictionaryValues::Str(&borrowed), &&keys[..], 1200)
            .unwrap();
        serializer.finalize(1200).unwrap();
    });
    let mut writer = ColumnarWriter::default();
    for (row, value) in strings.iter().enumerate() {
        writer.record_str(row as u32, "a", value);
    }
    let mut bytes = Vec::new();
    writer.serialize(1200, None, &mut bytes).unwrap();
    let reader = tantivy_columnar::ColumnarReader::open(bytes).unwrap();
    let native = reader.read_columns("a").unwrap()[0].open().unwrap();
    measure(true, || {
        let mut serializer = ColumnarSerializer::try_new(io::sink(), budget.clone()).unwrap();
        serializer.write_existing_column("a", &native).unwrap();
        serializer.finalize(1200).unwrap();
    });
    let names: Vec<String> = (0..700)
        .map(|i| format!("field_{i:08}_{}", "z".repeat(32)))
        .collect();
    measure(true, || {
        let mut serializer = ColumnarSerializer::try_new(io::sink(), budget.clone()).unwrap();
        for name in &names {
            serializer
                .write_u64_column(name, SerializableColumnIndex::Full, &&[true][..])
                .unwrap();
        }
        serializer.finalize(1).unwrap();
    });
    let ips: Vec<std::net::Ipv6Addr> = (0..1024)
        .map(|i| std::net::Ipv6Addr::from((i as u128) << 100))
        .collect();
    measure(true, || {
        let mut serializer = ColumnarSerializer::try_new(io::sink(), budget.clone()).unwrap();
        serializer
            .write_u128_column("a", SerializableColumnIndex::Full, &&ips[..])
            .unwrap();
        serializer.finalize(1024).unwrap();
    });
    // Sink failures after part of a column has been emitted release every owner.
    struct FailAfter(usize);
    impl io::Write for FailAfter {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if self.0 == 0 {
                return Err(io::ErrorKind::BrokenPipe.into());
            }
            let len = bytes.len().min(self.0);
            self.0 -= len;
            Ok(len)
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    for after in [0, 10, 100] {
        measure(true, || {
            let mut serializer =
                ColumnarSerializer::try_new(FailAfter(after), budget.clone()).unwrap();
            let _ = serializer.write_dictionary_column(
                "a",
                DictionaryValues::Str(&borrowed),
                &&keys[..],
                1200,
            );
        });
    }

    // Every reservation can be refused, including late directory and IP-table growth.
    for refuse in 1..16 {
        let budget = Arc::new(Budget::new(refuse, usize::MAX));
        measure(true, || {
            let mut serializer = ColumnarSerializer::try_new(io::sink(), budget.clone()).unwrap();
            let result = serializer.write_dictionary_column("a", types[5], &&[0, 1, 0][..], 3);
            if result.is_ok() {
                let _ = serializer.finalize(3);
            }
        });
        assert_eq!(budget.live.load(Ordering::Relaxed), 0);
    }
    let budget = Arc::new(Budget::new(usize::MAX, 0));
    measure(true, || {
        let mut serializer = ColumnarSerializer::try_new(io::sink(), budget.clone()).unwrap();
        assert!(
            serializer
                .write_u64_column("a", SerializableColumnIndex::Full, &(0u64..1))
                .is_err()
        );
    });

    // Invalid input also releases storage before returning an allocation-free error.
    let valid_budget = Arc::new(Budget::new(usize::MAX, usize::MAX));
    measure(true, || {
        let mut serializer = ColumnarSerializer::try_new(io::sink(), valid_budget.clone()).unwrap();
        assert!(
            serializer
                .write_dictionary_column("a", DictionaryValues::U64(&[0]), &&[7][..], 1)
                .is_err()
        );
        assert!(
            serializer
                .write_dictionary_column("a", DictionaryValues::Str(&["b", "a"]), &&[0][..], 1)
                .is_err()
        );
        serializer
            .write_u64_column("a", SerializableColumnIndex::Full, &&[true][..])
            .unwrap();
        assert!(
            serializer
                .write_u64_column("a", SerializableColumnIndex::Full, &&[true][..])
                .is_err()
        );
        assert!(serializer.finalize(2).is_err());
    });

    // Cancellation during source replay unwinds all scopes and construction reservations.
    struct Cancel(std::cell::Cell<usize>);
    impl Iterable<u64> for Cancel {
        fn boxed_iter(&self) -> Box<dyn Iterator<Item = u64> + '_> {
            let pass = self.0.get() + 1;
            self.0.set(pass);
            Box::new((0..1024).inspect(move |row| {
                if pass == 3 && *row == 200 {
                    panic!("cancel encoding replay");
                }
            }))
        }
    }
    // The panic runtime itself allocates; don't attribute those allocations to serializer scratch.
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut serializer = ColumnarSerializer::try_new(io::sink(), budget.clone()).unwrap();
        let _ = serializer.write_u64_column(
            "a",
            SerializableColumnIndex::Full,
            &Cancel(std::cell::Cell::new(0)),
        );
    }));
    // A zero budget refuses before asking the source to allocate even its iterator.
    assert!(result.is_ok());
    assert_eq!(budget.live.load(Ordering::Relaxed), 0);
    let budget = Arc::new(Budget::new(usize::MAX, usize::MAX));
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut serializer = ColumnarSerializer::try_new(io::sink(), budget.clone()).unwrap();
            let _ = serializer.write_u64_column(
                "a",
                SerializableColumnIndex::Full,
                &Cancel(std::cell::Cell::new(0)),
            );
        }))
        .is_err()
    );
    assert_eq!(budget.live.load(Ordering::Relaxed), 0);
}
