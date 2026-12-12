//! Header facts of one temporal unit at a time ([`HeaderReader`]): the sequence header, the
//! frame headers and the metadata OBUs, parsed by the decoder's probe mode without decoding any
//! tile.

use crate::decoder::Decoder;
use crate::error::Error;
use crate::limits::Limits;
use crate::seq::{MAX_OPERATING_POINTS, SequenceHeader};
use crate::{ColorInfo, Format, FrameInfo, Metadata};
use std::ops::Range;
use std::sync::atomic::AtomicBool;

/// Reads the headers of a stream one temporal unit at a time and returns the facts of each
/// unit. It parses OBU headers, sequence headers, frame headers, tile group headers and
/// metadata OBUs (operating point 0); it decodes no tile and keeps no pixels. Between calls it
/// keeps only the active sequence header and the reference slot state (spec 7.20) that the
/// frame headers read, so the units of one stream go through one reader in order.
///
/// It reports what the stream holds: a hidden key frame, a `show_existing_frame` of a key frame
/// or several frames in one unit are reported. Beyond the parse it refuses, with
/// [`Error::Invalid`], units that [`crate::Decoder`] and [`crate::probe`] accept:
/// - a unit that ends while a frame still waits for tile groups, or where a temporal delimiter
///   or a new sequence drops such a frame;
/// - an `OBU_FRAME_HEADER` while a frame is in progress (spec 6.8.1: `SeenFrameHeader` must be
///   0; only `OBU_REDUNDANT_FRAME_HEADER` repeats the header);
/// - an `OBU_REDUNDANT_FRAME_HEADER` with no frame in progress, including after a
///   `show_existing_frame` (spec 6.8.1: `SeenFrameHeader` must be 1);
/// - a temporal delimiter anywhere but first in the unit (spec 7.5).
///
/// It does not stop at an inter or switch frame, which [`crate::Decoder`] refuses: a caller that
/// needs intra frames only must check `info.frame_type` of every [`FrameFacts`] (0 and 2 are
/// intra, 1 and 3 are not) and not rely on an error. The header of such a frame is parsed with its
/// references, so a unit whose references were not read before it (a stream joined in the middle,
/// or a unit left out) is [`Error::Invalid`].
#[derive(Debug)]
pub struct HeaderReader {
    dec: Decoder,
}

impl HeaderReader {
    /// A reader with its own working memory budget (`limits.max_alloc`).
    pub fn new(limits: &Limits) -> HeaderReader {
        HeaderReader {
            dec: Decoder::header_reader(*limits),
        }
    }

    /// Parses one temporal unit: for [`Format::Section5`] a run of OBUs (an ISOBMFF sample, or
    /// the OBUs between temporal delimiters; a delimiter may come first and nowhere else), for
    /// [`Format::AnnexB`] one `temporal_unit( sz )` payload without its leading size, as
    /// [`crate::Decoder::decode_temporal_unit`] takes it.
    ///
    /// The size limits of `limits` apply to every frame header, `max_metadata` to the metadata
    /// OBUs of the unit, and `max_alloc` to what the call builds (the frame facts and their tile
    /// start lists, the sequence header ranges and the metadata), which is charged as it is
    /// built and given back when the call returns; the returned facts are not counted.
    ///
    /// # Errors
    /// `Truncated` or `Invalid` for a broken unit, including the units [`HeaderReader`] refuses
    /// beyond the parse and an inter frame whose references are missing (`Invalid`);
    /// `Unsupported` for a tile list OBU; `WidthLimit`, `HeightLimit`, `PixelLimit`,
    /// `MetadataLimit`, `AllocLimit`, `OutOfMemory` from the limits; `Cancelled` when `cancel`
    /// is set (checked before every OBU). After an error the reader's state is unspecified:
    /// stop reading the stream.
    pub fn read_unit(
        &mut self,
        data: &[u8],
        format: Format,
        cancel: &AtomicBool,
    ) -> Result<UnitFacts, Error> {
        self.dec.read_facts(data, format, cancel)
    }
}

/// The header facts of one temporal unit, from [`HeaderReader::read_unit`]. Byte ranges are
/// offsets into the unit's `data` and cover a whole OBU: its header, `obu_size` and payload
/// (in Annex B, without the `obu_length` before it).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnitFacts {
    /// The active sequence header after this unit (`None` until one has been read).
    pub sequence: Option<SequenceFacts>,
    /// Every `OBU_SEQUENCE_HEADER` of the unit, in order.
    pub sequence_headers: Vec<Range<usize>>,
    /// Each new frame header (`OBU_FRAME` or `OBU_FRAME_HEADER`, `show_existing_frame`
    /// included), in order. An `OBU_REDUNDANT_FRAME_HEADER` (a `frame_header_copy()`, spec
    /// 5.9.1) is not a new frame.
    pub frames: Vec<FrameFacts>,
    /// Every metadata OBU of the unit (spec 5.8), in order, as [`crate::Frame::metadata`] keeps
    /// them.
    pub metadata: Vec<Metadata>,
}

/// The fields of a sequence header (spec 5.5.1 to 5.5.4, semantics 6.4) that describe the
/// stream, for comparing the sequence headers of a stream with each other and with a
/// configuration record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SequenceFacts {
    pub seq_profile: u8,
    pub still_picture: bool,
    pub reduced_still_picture_header: bool,
    pub operating_points_cnt_minus_1: u8,
    /// One entry per operating point; the entries past `operating_points_cnt_minus_1` are 0.
    pub operating_point_idc: [u16; MAX_OPERATING_POINTS],
    pub seq_level_idx: [u8; MAX_OPERATING_POINTS],
    pub seq_tier: [u8; MAX_OPERATING_POINTS],
    /// `timing_info_present_flag`; always false with `reduced_still_picture_header`.
    pub timing_info_present_flag: bool,
    /// `decoder_model_info_present_flag`; false when `timing_info_present_flag` is.
    pub decoder_model_info_present_flag: bool,
    /// `max_frame_width_minus_1 + 1`: the largest `frame_width` of the sequence.
    pub max_frame_width: u32,
    /// `max_frame_height_minus_1 + 1`: the largest `frame_height` of the sequence.
    pub max_frame_height: u32,
    /// `frame_id_numbers_present_flag`; always false with `reduced_still_picture_header`.
    pub frame_id_numbers_present_flag: bool,
    /// `enable_superres`: frame headers may carry `use_superres` (spec 5.9.8).
    pub enable_superres: bool,
    /// `BitDepth`: 8, 10 or 12 (`high_bitdepth` is `bit_depth > 8`, `twelve_bit` is
    /// `bit_depth == 12`).
    pub bit_depth: u8,
    pub mono_chrome: bool,
    pub subsampling_x: bool,
    pub subsampling_y: bool,
    pub color: ColorInfo,
    /// `film_grain_params_present`: frame headers may carry `film_grain_params()` (spec 5.9.30).
    pub film_grain_params_present: bool,
}

impl SequenceFacts {
    pub(crate) fn of(s: &SequenceHeader) -> SequenceFacts {
        SequenceFacts {
            seq_profile: s.seq_profile,
            still_picture: s.still_picture,
            reduced_still_picture_header: s.reduced_still_picture_header,
            operating_points_cnt_minus_1: s.operating_points_cnt_minus_1,
            operating_point_idc: s.operating_point_idc,
            seq_level_idx: s.seq_level_idx,
            seq_tier: s.seq_tier,
            timing_info_present_flag: s.timing_info_present_flag,
            decoder_model_info_present_flag: s.decoder_model_info_present_flag,
            max_frame_width: s.max_frame_width_minus_1 + 1,
            max_frame_height: s.max_frame_height_minus_1 + 1,
            frame_id_numbers_present_flag: s.frame_id_numbers_present_flag,
            enable_superres: s.enable_superres,
            bit_depth: s.bit_depth,
            mono_chrome: s.mono_chrome,
            subsampling_x: s.subsampling_x != 0,
            subsampling_y: s.subsampling_y != 0,
            color: ColorInfo {
                color_primaries: s.color_primaries,
                transfer_characteristics: s.transfer_characteristics,
                matrix_coefficients: s.matrix_coefficients,
                color_range: s.color_range,
                chroma_sample_position: s.chroma_sample_position,
            },
            film_grain_params_present: s.film_grain_params_present,
        }
    }
}

/// The facts of one frame header (spec 5.9.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameFacts {
    /// What [`crate::probe`] reports; for a `show_existing_frame` the type and sizes are those
    /// of the frame shown. `info.frame_type` tells an intra frame (0 key, 2 intra only) from one
    /// the decoder refuses (1 inter, 3 switch).
    pub info: FrameInfo,
    /// The frame's `OBU_FRAME` or `OBU_FRAME_HEADER` in the unit's `data`.
    pub obu: Range<usize>,
    /// `refresh_frame_flags`: all slots (0xFF) for a shown key frame, a switch frame and a
    /// `show_existing_frame` of a key frame, 0 for that of any other frame.
    pub refresh_frame_flags: u8,
    /// `base_q_idx` (spec 5.9.12); 0 for a `show_existing_frame`.
    pub base_q_idx: u8,
    /// `SuperresDenom` (spec 5.9.8): `SUPERRES_NUM` (8) without superres, and for a
    /// `show_existing_frame`.
    pub superres_denom: u8,
    /// `MiColStarts[ 0..=TileCols ]` (spec 5.9.15); the last entry is `MiCols`. Empty for a
    /// `show_existing_frame`.
    pub mi_col_starts: Vec<u32>,
    /// `MiRowStarts[ 0..=TileRows ]`; the last entry is `MiRows`. Empty for a
    /// `show_existing_frame`.
    pub mi_row_starts: Vec<u32>,
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::consts::*;
    use crate::enc::headers::tile_layout;
    use crate::frame::UNSTABLE_INTER;
    use crate::seq::tests::BitWriter;
    use crate::{
        EncodeOptions, Encoded, Image, Layout, Options, VideoTiming, choose_level, decode,
        encode_with_metadata, probe,
    };

    /// An OBU with a one byte size field.
    fn obu(obu_type: u8, payload: &[u8]) -> Vec<u8> {
        let mut v = vec![(obu_type << 3) | 2, payload.len() as u8];
        v.extend_from_slice(payload);
        v
    }

    /// A full sequence header (not a still picture): 128x32, 8-bit 4:2:0, 64x64 superblocks;
    /// no order hints, screen content tools, superres, CDEF or loop restoration.
    fn video_seq() -> Vec<u8> {
        let mut w = BitWriter::default();
        w.put(3, 0); // seq_profile
        w.put(1, 0); // still_picture
        w.put(1, 0); // reduced_still_picture_header
        w.put(1, 0); // timing_info_present_flag
        w.put(1, 0); // initial_display_delay_present_flag
        w.put(5, 0); // operating_points_cnt_minus_1
        w.put(12, 0); // operating_point_idc[0]
        w.put(5, 4); // seq_level_idx[0]
        w.put(4, 7); // frame_width_bits_minus_1
        w.put(4, 6); // frame_height_bits_minus_1
        w.put(8, 127); // max_frame_width_minus_1
        w.put(7, 31); // max_frame_height_minus_1
        w.put(1, 0); // frame_id_numbers_present_flag
        w.put(1, 0); // use_128x128_superblock
        w.put(1, 0); // enable_filter_intra
        w.put(1, 0); // enable_intra_edge_filter
        w.put(4, 0); // interintra, masked, warped, dual_filter
        w.put(1, 0); // enable_order_hint
        w.put(1, 0); // seq_choose_screen_content_tools
        w.put(1, 0); // seq_force_screen_content_tools
        w.put(3, 0); // superres, cdef, restoration
        w.put(1, 0); // high_bitdepth
        w.put(1, 0); // mono_chrome
        w.put(1, 0); // color_description_present_flag
        w.put(1, 0); // color_range
        w.put(2, 0); // chroma_sample_position
        w.put(1, 0); // separate_uv_delta_q
        w.put(1, 0); // film_grain_params_present
        w.trailing();
        w.bytes
    }

    /// The header bits of an intra frame of `video_seq()`: `frame_type` 0 (key) or 2 (intra
    /// only); a hidden frame is showable; one tile, or two tile columns.
    fn intra_header(frame_type: u64, show: bool, refresh: u8, two_tiles: bool) -> BitWriter {
        let mut w = BitWriter::default();
        w.put(1, 0); // show_existing_frame
        w.put(2, frame_type);
        w.put(1, u64::from(show));
        if !show {
            w.put(1, 1); // showable_frame
        }
        let shown_key = frame_type == 0 && show;
        if !shown_key {
            w.put(1, 0); // error_resilient_mode
        }
        w.put(1, 0); // disable_cdf_update
        w.put(1, 0); // frame_size_override_flag
        if !shown_key {
            w.put(8, u64::from(refresh)); // refresh_frame_flags
        }
        w.put(1, 0); // render_and_frame_size_different
        w.put(1, 0); // disable_frame_end_update_cdf
        w.put(1, 1); // uniform_tile_spacing_flag
        w.put(1, u64::from(two_tiles)); // increment_tile_cols_log2
        if two_tiles {
            w.put(1, 0); // context_update_tile_id
            w.put(2, 0); // tile_size_bytes_minus_1
        }
        w.put(8, 100); // base_q_idx
        w.put(3, 0); // DeltaQYDc, DeltaQUDc, DeltaQUAc coded
        w.put(1, 0); // using_qmatrix
        w.put(1, 0); // segmentation_enabled
        w.put(1, 0); // delta_q_present
        w.put(12, 0); // loop_filter_level[0], loop_filter_level[1]
        w.put(3, 0); // loop_filter_sharpness
        w.put(1, 0); // loop_filter_delta_enabled
        w.put(1, 1); // tx_mode_select
        w.put(1, 0); // reduced_tx_set
        w
    }

    /// An `OBU_FRAME` of one tile.
    fn frame(frame_type: u64, show: bool, refresh: u8) -> Vec<u8> {
        let mut w = intra_header(frame_type, show, refresh, false);
        w.align();
        let mut payload = w.bytes;
        payload.extend_from_slice(&[1, 2, 3, 4]); // the tile data
        obu(OBU_FRAME, &payload)
    }

    /// An `OBU_FRAME_HEADER` with `show_existing_frame` of slot `idx`.
    fn show_existing(idx: u64) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.put(1, 1); // show_existing_frame
        w.put(3, idx); // frame_to_show_map_idx
        w.trailing();
        obu(OBU_FRAME_HEADER, &w.bytes)
    }

    fn seq_obu() -> Vec<u8> {
        obu(OBU_SEQUENCE_HEADER, &video_seq())
    }

    fn read_with(data: &[u8], limits: Limits) -> Result<UnitFacts, Error> {
        let cancel = AtomicBool::new(false);
        HeaderReader::new(&limits).read_unit(data, Format::Section5, &cancel)
    }

    fn read(data: &[u8]) -> Result<UnitFacts, Error> {
        read_with(data, Limits::default())
    }

    const TIMING: VideoTiming = VideoTiming {
        timescale: 600,
        min_gap: Some(20),
        max_frames_per_second: 30,
    };

    const COLOR: ColorInfo = ColorInfo {
        color_primaries: 1,
        transfer_characteristics: 1,
        matrix_coefficients: 1,
        color_range: false,
        chroma_sample_position: 1,
    };

    /// A flat 4:2:0 frame encoded as video at the default quality, with `metadata`.
    pub(crate) fn encode_flat(
        width: u32,
        height: u32,
        bit_depth: u8,
        metadata: &[Metadata],
    ) -> Encoded {
        let (w, h) = (width as usize, height as usize);
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let mid = 1u16 << (bit_depth - 1);
        let y = vec![mid; w * h];
        let uv = vec![mid; cw * ch];
        let img = Image {
            width,
            height,
            bit_depth,
            layout: Layout::Yuv420,
            planes: [&y, &uv, &uv],
            strides: [w, cw, cw],
            color: COLOR,
        };
        let opts = EncodeOptions {
            still_picture: false,
            video: Some(TIMING),
            ..EncodeOptions::default()
        };
        let cancel = AtomicBool::new(false);
        encode_with_metadata(&img, &opts, metadata, &Limits::default(), &cancel).unwrap()
    }

    #[test]
    fn encoder_video_frame_and_its_config_obus() {
        let e = encode_flat(640, 360, 8, &[]);
        let data = e.sample();
        let u = read(data).unwrap();
        assert_eq!(u.sequence_headers.len(), 1);
        assert_eq!(&data[u.sequence_headers[0].clone()], e.sequence_header);
        let s = u.sequence.unwrap();
        assert_eq!((s.seq_profile, s.seq_tier[0], s.bit_depth), (0, 0, 8));
        assert!(!s.still_picture && !s.reduced_still_picture_header);
        assert_eq!(s.operating_points_cnt_minus_1, 0);
        let level = choose_level(640, 360, &TIMING, None, &Limits::default()).unwrap();
        assert_eq!(s.seq_level_idx[0], level);
        assert!(!s.mono_chrome && s.subsampling_x && s.subsampling_y);
        assert_eq!(s.color, COLOR);
        // The encoder codes the picture size as the largest and sets none of these flags.
        assert_eq!((s.max_frame_width, s.max_frame_height), (640, 360));
        assert!(!s.timing_info_present_flag && !s.decoder_model_info_present_flag);
        assert!(!s.frame_id_numbers_present_flag && !s.enable_superres);
        assert!(!s.film_grain_params_present);
        assert_eq!(u.frames.len(), 1);
        let f = &u.frames[0];
        assert_eq!(f.info.frame_type, KEY_FRAME);
        assert!(f.info.show_frame && !f.info.show_existing_frame);
        assert_eq!(f.refresh_frame_flags, 0xff);
        assert_eq!((f.base_q_idx, f.superres_denom), (45, 8));
        assert_eq!(
            (f.info.width, f.info.height, f.info.frame_width),
            (640, 360, 640)
        );
        assert_eq!(f.mi_col_starts, [0, 160]);
        assert_eq!(f.mi_row_starts, [0, 90]);
        assert_eq!(f.obu.end, data.len());
        assert!(u.sequence_headers[0].start < f.obu.start);
        assert!(u.metadata.is_empty());

        // The configOBUs of an av1C box alone: the same sequence facts and no frame.
        let config = read(&e.sequence_header).unwrap();
        assert_eq!(config.sequence, Some(s));
        assert_eq!(config.sequence_headers.len(), 1);
        assert_eq!(config.sequence_headers[0], 0..e.sequence_header.len());
        assert!(config.frames.is_empty());
    }

    #[test]
    fn encoder_ten_bit_frame() {
        let e = encode_flat(640, 360, 10, &[]);
        let u = read(e.sample()).unwrap();
        assert_eq!(u.sequence.unwrap().bit_depth, 10);
        assert_eq!(u.frames[0].base_q_idx, 51);
    }

    #[test]
    fn encoder_metadata_in_order() {
        let mdcv: Vec<u8> = (0..24).collect();
        let items = [
            Metadata {
                metadata_type: METADATA_TYPE_HDR_MDCV,
                payload: mdcv,
            },
            Metadata {
                metadata_type: METADATA_TYPE_HDR_CLL,
                payload: vec![0x03, 0xe8, 0x01, 0x90],
            },
            Metadata {
                metadata_type: 6,
                payload: b"private".to_vec(),
            },
        ];
        let e = encode_flat(64, 64, 8, &items);
        let u = read(e.sample()).unwrap();
        assert_eq!(u.metadata, items);
        assert_eq!(u.frames.len(), 1);
    }

    #[test]
    fn encoder_tile_starts() {
        let (width, height) = (2112, 512);
        let e = encode_flat(width, height, 8, &[]);
        let u = read(e.sample()).unwrap();
        let s = u.sequence.unwrap();
        assert_eq!((s.max_frame_width, s.max_frame_height), (width, height));
        let f = &u.frames[0];
        // Uniform spacing (spec 5.9.15) of the encoder's layout, 64x64 superblocks.
        let t = tile_layout(width, height);
        assert!(t.cols_log2 + t.rows_log2 > 0);
        let starts = |sb: u32, log2: u8, mi: u32| -> Vec<u32> {
            let step = (sb + (1 << log2) - 1) >> log2;
            (0..sb)
                .step_by(step as usize)
                .map(|s| s << 4)
                .chain([mi])
                .collect()
        };
        assert_eq!(f.mi_col_starts, starts(width / 64, t.cols_log2, width / 4));
        assert_eq!(
            f.mi_row_starts,
            starts(height / 64, t.rows_log2, height / 4)
        );
    }

    #[test]
    fn hidden_intra_only_then_show_existing() {
        let data = [seq_obu(), frame(2, false, 0x01), show_existing(0)].concat();
        let u = read(&data).unwrap();
        assert_eq!(u.frames.len(), 2);
        let hidden = &u.frames[0];
        assert_eq!(hidden.info.frame_type, INTRA_ONLY_FRAME);
        assert!(!hidden.info.show_frame);
        assert_eq!((hidden.refresh_frame_flags, hidden.base_q_idx), (0x01, 100));
        assert_eq!(hidden.mi_col_starts, [0, 32]);
        assert_eq!(hidden.mi_row_starts, [0, 8]);
        let shown = &u.frames[1];
        assert_eq!(shown.info.frame_type, INTRA_ONLY_FRAME);
        assert!(shown.info.show_existing_frame);
        assert_eq!((shown.refresh_frame_flags, shown.base_q_idx), (0, 0));
        assert_eq!((shown.info.width, shown.info.height), (128, 32));
        assert!(shown.mi_col_starts.is_empty() && shown.mi_row_starts.is_empty());
        assert_eq!(shown.obu.end, data.len());
        assert_eq!(hidden.obu.end, shown.obu.start);
    }

    #[test]
    fn hidden_key_frame_then_show_existing() {
        let data = [seq_obu(), frame(0, false, 0x01), show_existing(0)].concat();
        let u = read(&data).unwrap();
        assert_eq!(u.frames.len(), 2);
        assert_eq!(u.frames[0].refresh_frame_flags, 0x01);
        let shown = &u.frames[1];
        assert_eq!(shown.info.frame_type, KEY_FRAME);
        assert!(shown.info.show_existing_frame);
        assert_eq!(shown.refresh_frame_flags, 0xff);
    }

    #[test]
    fn frame_header_copy_is_not_a_frame() {
        // Two tiles in two tile groups, with a copy of the frame header between them.
        let mut w = intra_header(0, true, 0, true);
        w.trailing();
        let header = obu(OBU_FRAME_HEADER, &w.bytes);
        let tile_group = |tile: u64| {
            let mut w = BitWriter::default();
            w.put(1, 1); // tile_start_and_end_present_flag
            w.put(1, tile); // tg_start
            w.put(1, tile); // tg_end
            w.align();
            let mut payload = w.bytes;
            payload.extend_from_slice(&[1, 2, 3, 4]);
            obu(OBU_TILE_GROUP, &payload)
        };
        let copy = obu(OBU_REDUNDANT_FRAME_HEADER, &w.bytes);
        let data = [
            seq_obu(),
            header.clone(),
            tile_group(0),
            copy.clone(),
            tile_group(1),
        ]
        .concat();
        let u = read(&data).unwrap();
        assert_eq!(u.frames.len(), 1);
        let f = &u.frames[0];
        assert_eq!(f.obu, seq_obu().len()..seq_obu().len() + header.len());
        assert_eq!(f.mi_col_starts, [0, 16, 32]);
        assert_eq!(f.mi_row_starts, [0, 8]);

        // Spec 6.8.1: only a redundant frame header repeats the header of a frame in progress.
        let twice = [
            seq_obu(),
            header.clone(),
            tile_group(0),
            header,
            tile_group(1),
        ]
        .concat();
        assert_eq!(
            read(&twice),
            Err(Error::Invalid(
                "frame header OBU while a frame is unfinished"
            ))
        );
        // And a redundant frame header needs a frame in progress.
        let alone = [seq_obu(), copy, tile_group(0), tile_group(1)].concat();
        assert_eq!(
            read(&alone),
            Err(Error::Invalid(
                "redundant frame header without a frame in progress"
            ))
        );
    }

    #[test]
    fn redundant_frame_header_after_a_finished_frame() {
        let mut redundant = show_existing(0);
        redundant[0] = (OBU_REDUNDANT_FRAME_HEADER << 3) | 2;
        let after_frame = [seq_obu(), frame(2, false, 0x01), redundant.clone()].concat();
        let after_shown = [
            seq_obu(),
            frame(2, false, 0x01),
            show_existing(0),
            redundant,
        ]
        .concat();
        for data in [after_frame, after_shown] {
            assert_eq!(
                read(&data),
                Err(Error::Invalid(
                    "redundant frame header without a frame in progress"
                ))
            );
        }
    }

    #[test]
    fn temporal_delimiter_only_first() {
        let td = obu(OBU_TEMPORAL_DELIMITER, &[]);
        let meta = obu(OBU_METADATA, &[6, 1, 2, 3, 0x80]);
        let leading = [td.clone(), seq_obu(), frame(0, true, 0)].concat();
        assert_eq!(read(&leading).unwrap().frames.len(), 1);
        let after_frame = [seq_obu(), frame(0, true, 0), meta.clone(), td.clone()].concat();
        let before_frame = [seq_obu(), meta, td, frame(0, true, 0)].concat();
        for data in [after_frame, before_frame] {
            assert_eq!(
                read(&data),
                Err(Error::Invalid("temporal delimiter inside a temporal unit"))
            );
        }
    }

    #[test]
    fn sequence_carries_over_to_the_next_unit() {
        let mut r = HeaderReader::new(&Limits::default());
        let cancel = AtomicBool::new(false);
        let first = [seq_obu(), frame(0, true, 0)].concat();
        let a = r.read_unit(&first, Format::Section5, &cancel).unwrap();
        let second = frame(0, true, 0);
        let b = r.read_unit(&second, Format::Section5, &cancel).unwrap();
        // `video_seq()`: max_frame_width_minus_1 127, max_frame_height_minus_1 31, and the
        // timing info, frame id, superres and film grain flags all 0.
        let s = a.sequence.unwrap();
        assert_eq!((s.max_frame_width, s.max_frame_height), (128, 32));
        assert!(!s.timing_info_present_flag && !s.decoder_model_info_present_flag);
        assert!(!s.frame_id_numbers_present_flag && !s.enable_superres);
        assert!(!s.film_grain_params_present);
        assert_eq!(b.sequence, a.sequence);
        assert!(b.sequence_headers.is_empty());
        assert_eq!(b.frames.len(), 1);
    }

    #[test]
    fn shown_intra_only_frame_refreshing_nothing() {
        let u = read(&[seq_obu(), frame(2, true, 0)].concat()).unwrap();
        let f = &u.frames[0];
        assert_eq!(f.info.frame_type, INTRA_ONLY_FRAME);
        assert!(f.info.show_frame);
        assert_eq!(f.refresh_frame_flags, 0);
    }

    #[test]
    fn annex_b_unit() {
        let obus = [seq_obu(), frame(0, true, 0)];
        let mut frame_unit = Vec::new();
        for o in &obus {
            frame_unit.push(o.len() as u8); // obu_length
            frame_unit.extend_from_slice(o);
        }
        let mut unit = vec![frame_unit.len() as u8]; // frame_unit_size
        unit.extend_from_slice(&frame_unit);
        let cancel = AtomicBool::new(false);
        let mut r = HeaderReader::new(&Limits::default());
        let u = r.read_unit(&unit, Format::AnnexB, &cancel).unwrap();
        let seq_start = 2;
        let frame_start = seq_start + obus[0].len() + 1;
        assert_eq!(u.sequence_headers.len(), 1);
        assert_eq!(u.sequence_headers[0], seq_start..seq_start + obus[0].len());
        assert_eq!(u.frames[0].obu, frame_start..unit.len());
    }

    /// An `OBU_FRAME` that follows `encode_flat(128, 64, ..)` in its sequence (CDEF on, no order
    /// hints): a shown inter frame that refreshes slot 1, or a shown switch frame. Every
    /// reference is slot 0.
    pub(crate) fn inter_frame(switch: bool) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.put(1, 0); // show_existing_frame
        if switch {
            w.put(2, u64::from(SWITCH_FRAME));
            w.put(1, 1); // show_frame
            w.put(1, 0); // disable_cdf_update
            w.put(21, 0); // ref_frame_idx
            w.put(7, 127); // frame_width_minus_1
            w.put(6, 63); // frame_height_minus_1
        } else {
            w.put(2, u64::from(INTER_FRAME));
            w.put(1, 1); // show_frame
            w.put(1, 0); // error_resilient_mode
            w.put(1, 0); // disable_cdf_update
            w.put(1, 0); // frame_size_override_flag
            w.put(3, 7); // primary_ref_frame
            w.put(8, 0x02); // refresh_frame_flags
            w.put(21, 0); // ref_frame_idx
        }
        w.put(1, 0); // render_and_frame_size_different
        w.put(1, 0); // allow_high_precision_mv
        w.put(1, 1); // is_filter_switchable
        w.put(1, 0); // is_motion_mode_switchable
        w.put(1, 0); // disable_frame_end_update_cdf
        w.put(1, 1); // uniform_tile_spacing_flag
        w.put(1, 0); // increment_tile_cols_log2
        w.put(8, 100); // base_q_idx
        w.put(3, 0); // DeltaQYDc, DeltaQUDc, DeltaQUAc coded
        w.put(1, 0); // using_qmatrix
        w.put(1, 0); // segmentation_enabled
        w.put(1, 0); // delta_q_present
        w.put(12, 0); // loop_filter_level[0], loop_filter_level[1]
        w.put(3, 0); // loop_filter_sharpness
        w.put(1, 0); // loop_filter_delta_enabled
        w.put(4, 0); // cdef_damping_minus_3, cdef_bits
        w.put(12, 0); // the CDEF strengths
        w.put(1, 1); // tx_mode_select
        w.put(1, 0); // reference_select
        w.put(1, 0); // reduced_tx_set
        w.put(7, 0); // is_global
        w.align();
        let mut payload = w.bytes;
        payload.extend_from_slice(&[1, 2, 3, 4]); // the tile data
        obu(OBU_FRAME, &payload)
    }

    #[test]
    fn inter_and_switch_frames_are_read_but_not_decoded() {
        let td = obu(OBU_TEMPORAL_DELIMITER, &[]);
        let e = encode_flat(128, 64, 8, &[]);
        let units = [
            e.obus.clone(),
            [td.clone(), inter_frame(false)].concat(),
            [td, inter_frame(true)].concat(),
        ];
        let cancel = AtomicBool::new(false);
        let limits = Limits::default();
        let mut r = HeaderReader::new(&limits);
        let mut got = Vec::new();
        for unit in &units {
            let u = r.read_unit(unit, Format::Section5, &cancel).unwrap();
            for f in &u.frames {
                assert_eq!((f.info.width, f.info.height), (128, 64));
                got.push((f.info.frame_type, f.refresh_frame_flags));
            }
        }
        assert_eq!(got, [(0, 0xff), (1, 0x02), (3, 0xff)]);
        // Without the key frame the references are missing.
        let alone = [e.sequence_header.clone(), inter_frame(false)].concat();
        assert_eq!(
            read(&alone),
            Err(Error::Invalid("reference to an empty or invalid slot"))
        );

        let stream = units.concat();
        let p = probe(&stream, Format::Section5, &limits).unwrap();
        assert_eq!((p.frames.len(), p.stopped), (3, None));
        let options = Options::default();
        // Without unstable-inter the inter frame is refused; with it, profile 0, it decodes.
        let inter = |err: Option<Error>| {
            if UNSTABLE_INTER {
                assert_ne!(err, Some(Error::InterFrame));
            } else {
                assert_eq!(err, Some(Error::InterFrame));
            }
        };
        let all = decode(&stream, Format::Section5, &options, &limits, &cancel);
        inter(all.err());
        let all = decode(&alone, Format::Section5, &options, &limits, &cancel);
        assert_eq!(
            all.err(),
            Some(Error::Invalid("reference to an empty or invalid slot"))
        );
        let mut d = Decoder::new(options.clone(), limits);
        let mut unit = |i: usize| d.decode_temporal_unit(&units[i], Format::Section5, &cancel);
        assert_eq!(unit(0).unwrap().len(), 1);
        inter(unit(1).err());
        for max_threads in [1, 3] {
            let limits = Limits {
                max_threads,
                ..Limits::default()
            };
            let mut d = Decoder::new(options.clone(), limits);
            let batch: Vec<&[u8]> = units.iter().map(Vec::as_slice).collect();
            let all = d.decode_temporal_units(&batch, Format::Section5, &cancel);
            inter(all.err());
            if !UNSTABLE_INTER {
                assert_eq!(d.take_frames().len(), 1);
            }
        }
    }

    #[test]
    fn broken_units() {
        let seq = seq_obu();
        let truncated = obu(OBU_SEQUENCE_HEADER, &video_seq()[..3]);
        assert_eq!(read(&truncated), Err(Error::Truncated));
        assert!(matches!(read(&frame(0, true, 0)), Err(Error::Invalid(_))));
        let mut w = BitWriter::default();
        w.put(1, 0); // show_existing_frame
        w.put(2, u64::from(INTER_FRAME));
        w.trailing();
        let inter = [seq.clone(), obu(OBU_FRAME_HEADER, &w.bytes)].concat();
        assert_eq!(read(&inter), Err(Error::Truncated));
        let empty_slot = [seq.clone(), show_existing(0)].concat();
        assert!(matches!(read(&empty_slot), Err(Error::Invalid(_))));
        let mut past_end = seq.clone();
        past_end[1] += 5;
        assert_eq!(read(&past_end), Err(Error::Truncated));
        let tile_list = obu(OBU_TILE_LIST, &[0]);
        assert!(matches!(read(&tile_list), Err(Error::Unsupported(_))));
        let mut w = intra_header(0, true, 0, false);
        w.trailing();
        let no_tiles = [seq.clone(), obu(OBU_FRAME_HEADER, &w.bytes)].concat();
        assert_eq!(
            read(&no_tiles),
            Err(Error::Invalid("temporal unit ends inside a frame"))
        );
        // Another sequence does not hide the frame without its tiles; a delimiter there is
        // refused for being past the start of the unit.
        let mut other_seq = seq.clone();
        other_seq[5] ^= 0x08; // seq_level_idx[0] 4 -> 5
        assert_eq!(
            read(&[no_tiles.clone(), other_seq].concat()),
            Err(Error::Invalid("frame abandoned before its tile groups"))
        );
        assert_eq!(
            read(&[no_tiles.clone(), obu(OBU_TEMPORAL_DELIMITER, &[])].concat()),
            Err(Error::Invalid("temporal delimiter inside a temporal unit"))
        );
        assert_eq!(read(&obu(OBU_METADATA, &[])), Err(Error::Truncated));
    }

    #[test]
    fn limits_and_cancel() {
        let data = [seq_obu(), frame(0, true, 0)].concat();
        let narrow = Limits {
            max_width: 64,
            ..Limits::default()
        };
        assert_eq!(read_with(&data, narrow), Err(Error::WidthLimit));
        let none = Limits {
            max_alloc: 0,
            ..Limits::default()
        };
        assert_eq!(read_with(&data, none), Err(Error::AllocLimit));
        let meta = obu(OBU_METADATA, &[6, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0x80]);
        let small = Limits {
            max_metadata: 8,
            ..Limits::default()
        };
        assert_eq!(read_with(&meta, small), Err(Error::MetadataLimit));
        let cancel = AtomicBool::new(true);
        let mut r = HeaderReader::new(&Limits::default());
        let e = r.read_unit(&data, Format::Section5, &cancel);
        assert_eq!(e, Err(Error::Cancelled));
    }

    #[test]
    fn each_call_gives_its_charges_back() {
        // Room for one unit's facts and metadata, far from room for a hundred.
        let limits = Limits {
            max_alloc: crate::ledger::SMALL + 1024,
            ..Limits::default()
        };
        let meta = obu(OBU_METADATA, &[6, 1, 2, 3, 0x80]);
        let unit = [seq_obu(), meta, frame(0, true, 0)].concat();
        let broken = [
            seq_obu(),
            obu(OBU_METADATA, &[6, 1, 0x80]),
            show_existing(0),
        ]
        .concat();
        let cancel = AtomicBool::new(false);
        let mut r = HeaderReader::new(&limits);
        for _ in 0..100 {
            let u = r.read_unit(&unit, Format::Section5, &cancel).unwrap();
            assert_eq!((u.frames.len(), u.metadata.len()), (1, 1));
            assert!(r.read_unit(&broken, Format::Section5, &cancel).is_err());
        }
    }
}
