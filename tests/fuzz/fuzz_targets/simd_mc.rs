#![no_main]
//! `simd_mc`: the `mc` kernel (encoder motion compensation) on every SIMD tier against scalar.

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    av1::fuzzing::mc(data);
});
