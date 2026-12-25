//! AV1 streams built by hand, for the heap tests (tests/alloc.rs, tests/avif_alloc.rs).

use av1::{Decoder, Format, Frame, Limits, Options};
use std::sync::atomic::AtomicBool;

/// Writes bits high first.
#[derive(Default)]
struct Bits {
    bytes: Vec<u8>,
    n: usize,
}

impl Bits {
    fn put(&mut self, bits: u32, value: u64) {
        for i in (0..bits).rev() {
            if self.n.is_multiple_of(8) {
                self.bytes.push(0);
            }
            let last = self.bytes.len() - 1;
            self.bytes[last] |= (((value >> i) & 1) as u8) << (7 - self.n % 8);
            self.n += 1;
        }
    }

    fn align(&mut self) {
        while !self.n.is_multiple_of(8) {
            self.put(1, 0);
        }
    }
}

/// A low-overhead OBU with a one byte size field.
fn obu(obu_type: u8, payload: &[u8]) -> Vec<u8> {
    let mut v = vec![(obu_type << 3) | 2, payload.len() as u8];
    v.extend_from_slice(payload);
    v
}

/// A reduced still picture sequence header: `width` x `height` (at most 4096x4096), 8-bit
/// (10-bit when `high_bitdepth` is 1) 4:2:0, 64x64 superblocks, CDEF and loop restoration on.
fn sequence_header(high_bitdepth: u64, width: u64, height: u64) -> Vec<u8> {
    let mut w = Bits::default();
    for (bits, value) in [
        (3, 0),             // seq_profile
        (1, 1),             // still_picture
        (1, 1),             // reduced_still_picture_header
        (5, 4),             // seq_level_idx[0]
        (4, 11),            // frame_width_bits_minus_1
        (4, 11),            // frame_height_bits_minus_1
        (12, width - 1),    // max_frame_width_minus_1
        (12, height - 1),   // max_frame_height_minus_1
        (1, 0),             // use_128x128_superblock
        (1, 1),             // enable_filter_intra
        (1, 1),             // enable_intra_edge_filter
        (1, 0),             // enable_superres
        (1, 1),             // enable_cdef
        (1, 1),             // enable_restoration
        (1, high_bitdepth), // high_bitdepth
        (1, 0),             // mono_chrome
        (1, 0),             // color_description_present_flag
        (1, 0),             // color_range
        (2, 0),             // chroma_sample_position
        (1, 0),             // separate_uv_delta_q
        (1, 0),             // film_grain_params_present
        (1, 1),             // trailing one bit
    ] {
        w.put(bits, value);
    }
    w.align();
    w.bytes
}

/// The key frame header of that sequence (loop filter, CDEF, switchable loop restoration on U),
/// byte aligned, then `tile` as the data of its one tile (of a `width` x `height` frame). With
/// `segmented`, segmentation is on, with one feature on segment 7 (so a segment map is kept).
fn frame(tile: &[u8], (width, height): (u64, u64), segmented: bool) -> Vec<u8> {
    let mut w = Bits::default();
    w.put(1, 0); // disable_cdf_update
    w.put(1, 0); // allow_screen_content_tools
    w.put(1, 0); // render_and_frame_size_different
    w.put(1, 1); // uniform_tile_spacing_flag
    if width > 64 {
        w.put(1, 0); // increment_tile_cols_log2: one tile column
    }
    if height > 64 {
        w.put(1, 0); // increment_tile_rows_log2: one tile row
    }
    w.put(8, 100); // base_q_idx
    w.put(4, 0); // DeltaQYDc, DeltaQUDc, DeltaQUAc not coded; using_qmatrix 0
    w.put(1, u64::from(segmented)); // segmentation_enabled
    if segmented {
        // update_map and update_data are implied (no primary reference frame).
        for segment in 0..8 {
            for feature in 0..8 {
                let on = segment == 7 && feature == 0;
                w.put(1, u64::from(on)); // feature_enabled
                if on {
                    w.put(9, 20); // feature_value of SEG_LVL_ALT_Q: a sign and 8 bits
                }
            }
        }
    }
    w.put(1, 0); // delta_q_present
    for level in [10, 11, 12, 13] {
        w.put(6, level); // loop_filter_level[ i ]
    }
    w.put(3, 2); // loop_filter_sharpness
    w.put(1, 0); // loop_filter_delta_enabled
    w.put(2, 1); // cdef_damping_minus_3
    w.put(2, 1); // cdef_bits
    for i in 0..2 {
        w.put(4, i + 1); // cdef_y_pri_strength
        w.put(2, 3); // cdef_y_sec_strength
        w.put(4, 5); // cdef_uv_pri_strength
        w.put(2, 0); // cdef_uv_sec_strength
    }
    w.put(2, 0); // lr_type[0] = NONE
    w.put(2, 1); // lr_type[1] = SWITCHABLE
    w.put(2, 0); // lr_type[2] = NONE
    w.put(1, 1); // lr_unit_shift
    w.put(1, 0); // lr_unit_extra_shift
    w.put(1, 1); // lr_uv_shift
    w.put(1, 1); // tx_mode_select
    w.put(1, 0); // reduced_tx_set
    w.align();
    let mut payload = w.bytes;
    payload.extend_from_slice(tile);
    payload
}

/// Temporal delimiter, sequence header (`high_bitdepth` as given) and one key frame with tile
/// data `tile`, segmented or not ([`frame`]).
pub fn unit(tile: &[u8], high_bitdepth: u64, size: (u64, u64), segmented: bool) -> Vec<u8> {
    [
        obu(2, &[]),
        obu(1, &sequence_header(high_bitdepth, size.0, size.1)),
        obu(6, &frame(tile, size, segmented)),
    ]
    .concat()
}

pub fn limits(max_alloc: usize) -> Limits {
    Limits {
        max_alloc,
        max_threads: 1,
        ..Limits::default()
    }
}

/// A unit that decodes to one frame (tile data is read as some syntax; the first candidate whose
/// syntax is valid), with the frame.
pub fn decodable_unit(
    high_bitdepth: u64,
    size: (u64, u64),
    segmented: bool,
) -> (Vec<u8>, Vec<Frame>) {
    let cancel = AtomicBool::new(false);
    let tiles: [&[u8]; 7] = [
        &[1, 2, 3, 4],
        &[0],
        &[0x80, 0x00],
        &[0x55; 16],
        &[0x12, 0x34, 0x56, 0x78, 0x9a],
        &[0; 64],
        &[0xff; 8],
    ];
    for t in tiles {
        let data = unit(t, high_bitdepth, size, segmented);
        let mut d = Decoder::new(Options::default(), limits(64 << 20));
        if let Ok(frames) = d.decode_temporal_unit(&data, Format::Section5, &cancel)
            && frames.len() == 1
        {
            return (data, frames);
        }
    }
    panic!("no candidate tile decodes");
}
