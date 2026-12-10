#![no_main]
//! `simd_quant`: the `quant` kernels (quantize and dequantization) on every SIMD tier against scalar.

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    av1::fuzzing::quant(data);
});
