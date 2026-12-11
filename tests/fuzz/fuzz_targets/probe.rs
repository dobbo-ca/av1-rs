#![no_main]
//! `probe`: OBU framing, sequence and frame headers, tile group headers; `HeaderReader` on
//! every temporal unit.

use libfuzzer_sys::fuzz_target;
use std::sync::atomic::AtomicBool;

#[path = "../common.rs"]
mod common;

/// One `HeaderReader` over the units of a stream, until the first error.
fn read_units(units: &[&[u8]], format: av1::Format, limits: &av1::Limits) {
    let cancel = AtomicBool::new(false);
    let mut reader = av1::HeaderReader::new(*limits);
    for u in units {
        if reader.read_unit(u, format, &cancel).is_err() {
            return;
        }
    }
}

fuzz_target!(|data: &[u8]| {
    let Some((stream, opt)) = common::split(data) else {
        return;
    };
    let limits = av1::Limits {
        max_alloc: 256 << 20,
        max_threads: 1,
        ..av1::Limits::default()
    };
    match common::ivf_units(stream) {
        Some(units) => {
            for u in &units {
                let _ = av1::probe(u, av1::Format::Section5, &limits);
            }
            read_units(&units, av1::Format::Section5, &limits);
        }
        None => {
            let format = common::format(opt);
            let _ = av1::probe(stream, format, &limits);
            if let Ok(units) = av1::split_temporal_units(stream, format, &limits) {
                read_units(&units, format, &limits);
            }
        }
    }
});
