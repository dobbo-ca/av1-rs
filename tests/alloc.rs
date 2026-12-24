//! Heap use of a decode with buffer reuse, measured by a counting global allocator: with
//! `max_threads = 1`, a second temporal unit of the same shape (one tile) allocates nothing once the frames
//! of the first were handed back with `Decoder::recycle`, and no decode holds more heap than
//! `max_alloc` plus the few fixed-size buffers that are not charged.

mod common;

use av1::{Decoder, Error, Format, Frame, Options};
use common::{decodable_unit, limits};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::AtomicBool;

/// Counts the allocations and the live bytes of the thread that turned counting on.
struct Counting;

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
    static LIVE: Cell<isize> = const { Cell::new(0) };
    static PEAK: Cell<isize> = const { Cell::new(0) };
}

/// Records an allocation (`new`) or a size change of `delta` bytes on this thread.
fn note(new: bool, delta: isize) {
    let _ = ON.try_with(|on| {
        if on.get() {
            let _ = COUNT.try_with(|c| c.set(c.get() + usize::from(new)));
            let _ = LIVE.try_with(|l| {
                l.set(l.get() + delta);
                let _ = PEAK.try_with(|p| p.set(p.get().max(l.get())));
            });
        }
    });
}

// SAFETY: every call goes to `System` unchanged; the counters are const-initialised thread
// locals without destructors, which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note(true, layout.size() as isize);
        // SAFETY: the caller upholds `GlobalAlloc::alloc`'s contract, passed on as is.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note(true, layout.size() as isize);
        // SAFETY: as for `alloc`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note(true, new_size as isize - layout.size() as isize);
        // SAFETY: the caller upholds `GlobalAlloc::realloc`'s contract, passed on as is.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        note(false, -(layout.size() as isize));
        // SAFETY: the caller upholds `GlobalAlloc::dealloc`'s contract, passed on as is.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Runs `f`; returns its result, the allocations it made on this thread and the most heap bytes
/// it held at once above what was live when it started.
fn measured<T>(f: impl FnOnce() -> T) -> (T, usize, isize) {
    COUNT.with(|c| c.set(0));
    LIVE.with(|l| l.set(0));
    PEAK.with(|p| p.set(0));
    ON.with(|on| on.set(true));
    let r = f();
    ON.with(|on| on.set(false));
    (r, COUNT.with(|c| c.get()), PEAK.with(|p| p.get()))
}

/// Heap the decoder uses without charging it. At the peak two CDF sets are alive, the frame's
/// and the tile decoder's, about 16 KB each with the inter CDFs (13 KB of intra and coefficient
/// CDFs and 1149 inter values); then the two palette colour maps (4 KB each), the tile and plane
/// lists and the output `Vec`s. The CDFs a frame saves for later inter frames are charged, and a
/// still picture saves none.
const UNCHARGED: isize = 72 << 10;

#[test]
fn second_unit_after_recycle_allocates_nothing() {
    // With segmentation the frame also stores segment ids, in a buffer the next frame reuses.
    for segmented in [false, true] {
        let (data, want) = decodable_unit(0, (64, 32), segmented);
        let cancel = AtomicBool::new(false);
        let mut d = Decoder::new(Options::default(), limits(64 << 20));
        for round in 0..3 {
            let (frames, allocations, _) =
                measured(|| d.decode_temporal_unit(&data, Format::Section5, &cancel));
            let frames = frames.unwrap();
            assert_eq!(frames, want, "round {round}, segmented {segmented}");
            if round > 0 {
                assert_eq!(allocations, 0, "round {round}, segmented {segmented}");
            }
            d.recycle(frames);
        }
    }
}

#[test]
fn reuse_keeps_the_heap_within_max_alloc() {
    // 256x256: the output frame (96 KiB) is above the uncharged slack, so an output that is not
    // charged fails the bound.
    let (data, want) = decodable_unit(0, (256, 256), false);
    assert_eq!((want[0].width, want[0].height), (256, 256));
    let cancel = AtomicBool::new(false);
    let (mut fitted, mut runs) = (0, 0);
    for max_alloc in (1..=256).map(|k| k * (16 << 10)) {
        let mut d = Decoder::new(Options::default(), limits(max_alloc));
        let mut ok = None;
        for round in 0..2 {
            let (r, _, peak) =
                measured(|| d.decode_temporal_unit(&data, Format::Section5, &cancel));
            runs += 1;
            assert!(
                peak <= max_alloc as isize + UNCHARGED,
                "max_alloc {max_alloc} round {round}: {peak} bytes held"
            );
            // Reuse never makes a unit fail that fitted before, nor the reverse.
            assert_eq!(
                *ok.get_or_insert(r.is_ok()),
                r.is_ok(),
                "max_alloc {max_alloc}"
            );
            match r {
                Ok(frames) => {
                    assert_eq!(frames, want);
                    fitted += 1;
                    d.recycle(frames);
                }
                Err(e) => {
                    assert_eq!(e, Error::AllocLimit, "max_alloc {max_alloc}");
                    d.take_frames();
                }
            }
        }
    }
    // Some limits fit and some do not, so both paths were checked.
    assert!(fitted > 0 && fitted < runs, "{fitted} of {runs} fitted");
}

/// `decode` of `frames` copies of `data` under `max_alloc`.
fn decode_repeated(data: &[u8], frames: usize, max_alloc: usize) -> Result<Vec<Frame>, Error> {
    av1::decode(
        &data.repeat(frames),
        Format::Section5,
        &Options::default(),
        &limits(max_alloc),
        &AtomicBool::new(false),
    )
}

#[test]
fn decode_of_many_high_bitdepth_frames_keeps_the_heap_within_max_alloc() {
    // 10-bit output planes come from the pool of (larger) work planes: the frames `decode`
    // collects must be charged for what they hold, not for their samples.
    let (data, _) = decodable_unit(1, (64, 32), false);
    let stream = data.repeat(400);
    let max_alloc = 2 << 20;
    let cancel = AtomicBool::new(false);
    let (r, _, peak) = measured(|| {
        av1::decode(
            &stream,
            Format::Section5,
            &Options::default(),
            &limits(max_alloc),
            &cancel,
        )
    });
    assert!(
        peak <= max_alloc as isize + UNCHARGED,
        "{peak} bytes held, result {:?}",
        r.as_ref().map(|f| f.len())
    );
    // The stream is refused only once many frames are held: 40 of them fit, so the peak above
    // was measured with frames collected, not at a refusal of the first.
    assert_eq!(r.err(), Some(Error::AllocLimit));
    assert_eq!(
        decode_repeated(&data, 40, max_alloc).map(|f| f.len()),
        Ok(40)
    );
}

#[test]
fn decode_of_many_tiny_frames_keeps_the_heap_within_max_alloc() {
    // A 1x1 frame has 3 bytes of samples: the `Frame`, its plane list and its slot in the
    // collected `Vec` must be charged too, or a long stream of them outgrows `max_alloc`.
    let (data, frames) = decodable_unit(0, (1, 1), false);
    assert_eq!((frames[0].width, frames[0].height), (1, 1));
    let stream = data.repeat(8000);
    let max_alloc = 1 << 20;
    let cancel = AtomicBool::new(false);
    let (r, _, peak) = measured(|| {
        av1::decode(
            &stream,
            Format::Section5,
            &Options::default(),
            &limits(max_alloc),
            &cancel,
        )
    });
    assert!(
        peak <= max_alloc as isize + UNCHARGED,
        "{peak} bytes held, result {:?}",
        r.map(|f| f.len())
    );
    assert_eq!(r.err(), Some(Error::AllocLimit));
    // A tenth of them fit: the refusal comes from the frames held, not the first frame.
    assert_eq!(
        decode_repeated(&data, 400, max_alloc).map(|f| f.len()),
        Ok(400)
    );
}
