#![no_main]
//! `simd_ftx`: the `ftx` kernels (forward transform) on every SIMD tier against scalar.

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    av1::fuzzing::ftx(data);
});
