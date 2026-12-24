#![no_main]
//! `encode_video`: `VideoEncoder` on a short small stream with any options, forced key frames
//! and flushes; the units must decode to the encoder's reconstructions of the frames it took.

use av1::fuzzing::{DebugHooks, ShownUnit, encode_video_units_debug};
use av1::{
    Error, Format, Hierarchy, Layout, Limits, RateCap, Speed, VideoEncoder, VideoFormat,
    VideoFrame, VideoOptions, VideoTiming,
};
use libfuzzer_sys::fuzz_target;
use std::sync::atomic::AtomicBool;

#[path = "../enc_common.rs"]
mod enc_common;
use enc_common::{Input, Planes, assert_recon};

fuzz_target!(|data: &[u8]| {
    let mut input = Input(data);
    // No level holds a video frame below 16 x 16.
    let size = (
        16 + u32::from(input.byte() % 80),
        16 + u32::from(input.byte() % 80),
    );
    let bit_depth = if input.byte() & 1 == 0 { 8 } else { 10 };
    let layout = if input.byte() & 1 == 0 {
        Layout::Yuv420
    } else {
        Layout::Mono
    };
    let color = enc_common::color(&mut input, layout);
    let quality = input.byte() % 101;
    let speed = enc_common::speed(input.byte());
    let flags = input.byte();
    // `Slow` and a rate cap (up to 3 codings of each call) cost several times more per frame:
    // fewer and smaller frames keep a run within `-timeout`.
    let (max_frames, max_side) = if matches!(speed, Speed::Slow) || flags & 1 != 0 {
        (4, 64)
    } else {
        (8, 95)
    };
    let size = (size.0.min(max_side), size.1.min(max_side));
    let format = VideoFormat {
        width: size.0,
        height: size.1,
        bit_depth,
        layout,
        color,
    };
    let timescale = 1 + u32::from(input.word());
    let fps = 1 + u32::from(input.byte());
    let gap = u64::from(timescale.div_ceil(1 + u32::from(input.byte() % 128)));
    let timing = VideoTiming {
        timescale,
        min_gap: Some(gap),
        max_frames_per_second: fps,
    };
    let key_interval = u32::from(input.byte() % 8);
    let rate_cap = (flags & 1 != 0).then(|| RateCap {
        max_bytes: 1 + u64::from(input.word()),
        window: 1 + u64::from(input.word()) % (4 * u64::from(timescale)),
    });
    let opts = VideoOptions {
        quality,
        speed,
        timing,
        key_interval,
        rate_cap,
    };
    let hierarchy = Hierarchy {
        max_depth: flags >> 1 & 1,
        level_ceiling: input.byte() % 32,
    };
    let limits = Limits {
        max_threads: if flags & 4 != 0 { 2 } else { 1 },
        ..Limits::default()
    };
    let mut enc = match VideoEncoder::new_hierarchy(&format, &opts, &hierarchy, &limits) {
        Ok(enc) => enc,
        Err(Error::LevelLimit) => return,
        Err(e) => panic!("new: {e:?}"),
    };
    let cancel = AtomicBool::new(false);

    let count = 1 + usize::from(input.byte() % max_frames);
    let steps: Vec<[u8; 4]> = (0..count)
        .map(|_| [input.byte(), input.byte(), input.byte(), input.byte()])
        .collect();
    // Each unit with the encoder's reconstruction of the frame it shows.
    let hooks = DebugHooks::default();
    let mut units: Vec<ShownUnit> = Vec::new();
    // `(pts, force_key)` of the frames the encoder took.
    let mut taken = Vec::new();
    let mut pts = 0;
    let mut capped = false;
    for [what, look, start, extra] in steps {
        let planes = Planes::new(input.0, start.into(), look, size, bit_depth, layout);
        let force_key = what & 1 != 0;
        let frame = VideoFrame {
            image: planes.image(size, bit_depth, layout, color),
            pts,
            force_key,
            metadata: &[],
        };
        match encode_video_units_debug(&mut enc, Some(&frame), &limits, &cancel, &hooks) {
            Ok(u) => {
                units.extend(u);
                taken.push((pts, force_key));
            }
            // The frame is not taken and the encoder goes on.
            Err(Error::InvalidInput("more than max_frames_per_second frames in 1 s")) => {}
            Err(Error::RateCap) if rate_cap.is_some() => {}
            Err(e) => panic!("encode: {e:?}"),
        }
        pts += gap + u64::from(extra);
        if what & 2 != 0 {
            match encode_video_units_debug(&mut enc, None, &limits, &cancel, &hooks) {
                Ok(u) => units.extend(u),
                // The frame that waits stays held.
                Err(Error::RateCap) if rate_cap.is_some() => {}
                Err(e) => panic!("flush: {e:?}"),
            }
        }
    }
    match encode_video_units_debug(&mut enc, None, &limits, &cancel, &hooks) {
        Ok(u) => units.extend(u),
        Err(Error::RateCap) if rate_cap.is_some() => capped = true,
        Err(e) => panic!("last flush: {e:?}"),
    }

    // A frame still held over the rate cap has no unit: only one frame waits, the last taken.
    if capped {
        assert_eq!(units.len() + 1, taken.len());
        taken.pop();
    }
    assert_eq!(units.len(), taken.len());
    for ((u, _), &(pts, force_key)) in units.iter().zip(&taken) {
        assert_eq!(u.pts, pts);
        assert!(u.key || !force_key, "forced key frame not coded as one");
    }
    if units.is_empty() {
        return;
    }
    let stream: Vec<u8> = units
        .iter()
        .flat_map(|(u, _)| u.obus.iter().copied())
        .collect();
    let options = av1::Options::default();
    let frames = av1::decode(&stream, Format::Section5, &options, &limits, &cancel)
        .expect("the output decodes");
    assert_eq!(frames.len(), units.len());
    for (f, (_, recon)) in frames.iter().zip(&units) {
        assert_eq!((f.width, f.height, f.bit_depth), (size.0, size.1, bit_depth));
        assert_eq!(f.mono_chrome, layout == Layout::Mono);
        assert_recon(f, recon);
    }
});
