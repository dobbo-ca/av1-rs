#![no_main]
//! `simd_pix`: the `pix` kernels (encoder SAD, SSE and residual subtraction) on every SIMD tier
//! against scalar.

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    av1::fuzzing::pix(data);
});
