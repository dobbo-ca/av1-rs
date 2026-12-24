#![no_main]
//! `encode`: the still encoder on a small image of any content with any options; the output
//! must decode to one frame, the encoder's reconstruction.

use av1::fuzzing::{DebugHooks, encode_debug};
use av1::{EncodeOptions, Error, Format, Layout, Limits, VideoTiming};
use libfuzzer_sys::fuzz_target;
use std::sync::atomic::AtomicBool;

#[path = "../enc_common.rs"]
mod enc_common;
use enc_common::{Input, Planes, assert_recon};

fuzz_target!(|data: &[u8]| {
    let mut input = Input(data);
    let size = (
        1 + u32::from(input.byte() % 96),
        1 + u32::from(input.byte() % 96),
    );
    let bit_depth = if input.byte() & 1 == 0 { 8 } else { 10 };
    let layout = match input.byte() % 3 {
        0 => Layout::Yuv420,
        1 => Layout::Yuv444,
        _ => Layout::Mono,
    };
    let color = enc_common::color(&mut input, layout);
    let quality = input.byte() % 101;
    let speed = enc_common::speed(input.byte());
    let flags = input.byte();
    let still_picture = flags & 1 != 0;
    let timescale = 1 + u32::from(input.word());
    let fps = 1 + u32::from(input.byte());
    let gap = u64::from(timescale.div_ceil(1 + u32::from(input.byte() % 128)));
    let timing = VideoTiming {
        timescale,
        min_gap: (flags & 4 == 0).then_some(gap),
        max_frames_per_second: fps,
    };
    let video = (!still_picture && flags & 2 != 0).then_some(timing);
    let opts = EncodeOptions {
        quality,
        speed,
        still_picture,
        video,
    };
    let limits = Limits {
        max_threads: if flags & 8 != 0 { 2 } else { 1 },
        ..Limits::default()
    };
    let look = input.byte();
    let planes = Planes::new(input.0, 0, look, size, bit_depth, layout);
    let img = planes.image(size, bit_depth, layout, color);
    let cancel = AtomicBool::new(false);
    let hooks = DebugHooks::default();
    let (out, recon, _) = match encode_debug(&img, &opts, &limits, &cancel, &hooks) {
        Ok(out) => out,
        // A size or timing that no level holds.
        Err(Error::LevelLimit) if video.is_some() => return,
        Err(e) => panic!("encode: {e:?}"),
    };
    let options = av1::Options::default();
    let frames = av1::decode(&out.obus, Format::Section5, &options, &limits, &cancel)
        .expect("the output decodes");
    assert_eq!(frames.len(), 1);
    let f = &frames[0];
    assert_eq!((f.width, f.height, f.bit_depth), (size.0, size.1, bit_depth));
    assert_eq!(f.mono_chrome, layout == Layout::Mono);
    assert_recon(f, &recon);
});
