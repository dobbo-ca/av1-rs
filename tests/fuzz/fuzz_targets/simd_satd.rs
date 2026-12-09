#![no_main]
//! `simd_satd`: the `satd` kernels (encoder SATD) on every SIMD tier against scalar.

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    av1::fuzzing::satd(data);
});
