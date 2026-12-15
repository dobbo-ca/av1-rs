//! Spec constants: every constant of section 3 ("Symbols and abbreviated terms") with its name
//! and value, then the enumerations of sections 6 and 7 with the spec's numbering.
//!
//! Section 3 constants and everything used as a table index are `usize`. Values that are stored
//! in header structs as small integers (OBU types, frame types, color codes, restoration and tx
//! modes) are `u8`. `NONE` (the "no reference frame" value, -1 in the spec) is `i8`.

#![allow(dead_code)]

// ---------------------------------------------------------------------------------------------
// Section 3: symbols and abbreviated terms.
// ---------------------------------------------------------------------------------------------

/// Number of reference frames that can be used for inter prediction
pub const REFS_PER_FRAME: usize = 7;
/// Number of reference frame types (including intra type)
pub const TOTAL_REFS_PER_FRAME: usize = 8;
/// Number of contexts when decoding `y_mode`
pub const BLOCK_SIZE_GROUPS: usize = 4;
/// Number of different block sizes used
pub const BLOCK_SIZES: usize = 22;
/// Sentinel value to mark partition choices that are not allowed
pub const BLOCK_INVALID: usize = 22;
/// Maximum size of a superblock in luma samples
pub const MAX_SB_SIZE: usize = 128;
/// Smallest size of a mode info block in luma samples
pub const MI_SIZE: usize = 4;
/// Base 2 logarithm of smallest size of a mode info block
pub const MI_SIZE_LOG2: usize = 2;
/// Maximum width of a tile in units of luma samples
pub const MAX_TILE_WIDTH: usize = 4096;
/// Maximum area of a tile in units of luma samples
pub const MAX_TILE_AREA: usize = 4096 * 2304;
/// Maximum number of tile rows
pub const MAX_TILE_ROWS: usize = 64;
/// Maximum number of tile columns
pub const MAX_TILE_COLS: usize = 64;
/// Number of horizontal luma samples before intra block copy can be used
pub const INTRABC_DELAY_PIXELS: usize = 256;
/// Number of 64 by 64 blocks before intra block copy can be used
pub const INTRABC_DELAY_SB64: usize = 4;
/// Number of frames that can be stored for future reference
pub const NUM_REF_FRAMES: usize = 8;
/// Number of contexts for `is_inter`
pub const IS_INTER_CONTEXTS: usize = 4;
/// Number of contexts for `single_ref`, `comp_ref`, `comp_bwdref`, `uni_comp_ref`, `uni_comp_ref_p1` and `uni_comp_ref_p2`
pub const REF_CONTEXTS: usize = 3;
/// Number of segments allowed in segmentation map
pub const MAX_SEGMENTS: usize = 8;
/// Number of contexts for `segment_id`
pub const SEGMENT_ID_CONTEXTS: usize = 3;
/// Index for quantizer segment feature
pub const SEG_LVL_ALT_Q: usize = 0;
/// Index for vertical luma loop filter segment feature
pub const SEG_LVL_ALT_LF_Y_V: usize = 1;
/// Index for reference frame segment feature
pub const SEG_LVL_REF_FRAME: usize = 5;
/// Index for skip segment feature
pub const SEG_LVL_SKIP: usize = 6;
/// Index for global mv feature
pub const SEG_LVL_GLOBALMV: usize = 7;
/// Number of segment features
pub const SEG_LVL_MAX: usize = 8;
/// Number of different plane types (luma or chroma)
pub const PLANE_TYPES: usize = 2;
/// Number of contexts for transform size
pub const TX_SIZE_CONTEXTS: usize = 3;
/// Number of values for `interp_filter`
pub const INTERP_FILTERS: usize = 3;
/// Number of contexts for `interp_filter`
pub const INTERP_FILTER_CONTEXTS: usize = 16;
/// Number of contexts for decoding skip_mode
pub const SKIP_MODE_CONTEXTS: usize = 3;
/// Number of contexts for decoding skip
pub const SKIP_CONTEXTS: usize = 3;
/// Number of contexts when decoding `partition`
pub const PARTITION_CONTEXTS: usize = 4;
/// Number of square transform sizes
pub const TX_SIZES: usize = 5;
/// Number of transform sizes (including non-square sizes)
pub const TX_SIZES_ALL: usize = 19;
/// Number of values for `tx_mode`
pub const TX_MODES: usize = 3;
/// Inverse transform rows with `DCT` and columns with `DCT`
pub const DCT_DCT: usize = 0;
/// Inverse transform rows with `DCT` and columns with `ADST`
pub const ADST_DCT: usize = 1;
/// Inverse transform rows with `ADST` and columns with `DCT`
pub const DCT_ADST: usize = 2;
/// Inverse transform rows with `ADST` and columns with `ADST`
pub const ADST_ADST: usize = 3;
/// Inverse transform rows with `DCT` and columns with `FLIPADST`
pub const FLIPADST_DCT: usize = 4;
/// Inverse transform rows with `FLIPADST` and columns with `DCT`
pub const DCT_FLIPADST: usize = 5;
/// Inverse transform rows with `FLIPADST` and columns with `FLIPADST`
pub const FLIPADST_FLIPADST: usize = 6;
/// Inverse transform rows with `FLIPADST` and columns with `ADST`
pub const ADST_FLIPADST: usize = 7;
/// Inverse transform rows with `ADST` and columns with `FLIPADST`
pub const FLIPADST_ADST: usize = 8;
/// Inverse transform rows with identity and columns with identity
pub const IDTX: usize = 9;
/// Inverse transform rows with identity and columns with `DCT`
pub const V_DCT: usize = 10;
/// Inverse transform rows with `DCT` and columns with identity
pub const H_DCT: usize = 11;
/// Inverse transform rows with identity and columns with `ADST`
pub const V_ADST: usize = 12;
/// Inverse transform rows with `ADST` and columns with identity
pub const H_ADST: usize = 13;
/// Inverse transform rows with identity and columns with `FLIPADST`
pub const V_FLIPADST: usize = 14;
/// Inverse transform rows with `FLIPADST` and columns with identity
pub const H_FLIPADST: usize = 15;
/// Number of inverse transform types
pub const TX_TYPES: usize = 16;
/// Number of values for `YMode`
pub const MB_MODE_COUNT: usize = 17;
/// Number of values for `y_mode`
pub const INTRA_MODES: usize = 13;
/// Number of values for `uv_mode` when chroma from luma is not allowed
pub const UV_INTRA_MODES_CFL_NOT_ALLOWED: usize = 13;
/// Number of values for `uv_mode` when chroma from luma is allowed
pub const UV_INTRA_MODES_CFL_ALLOWED: usize = 14;
/// Number of values for `compound_mode`
pub const COMPOUND_MODES: usize = 8;
/// Number of contexts for `compound_mode`
pub const COMPOUND_MODE_CONTEXTS: usize = 8;
/// Number of new mv values used when constructing context for `compound_mode`
pub const COMP_NEWMV_CTXS: usize = 5;
/// Number of contexts for `new_mv`
pub const NEW_MV_CONTEXTS: usize = 6;
/// Number of contexts for `zero_mv`
pub const ZERO_MV_CONTEXTS: usize = 2;
/// Number of contexts for `ref_mv`
pub const REF_MV_CONTEXTS: usize = 6;
/// Number of contexts for `drl_mode`
pub const DRL_MODE_CONTEXTS: usize = 3;
/// Number of contexts for decoding motion vectors including one for intra block copy
pub const MV_CONTEXTS: usize = 2;
/// Motion vector context used for intra block copy
pub const MV_INTRABC_CONTEXT: usize = 1;
/// Number of values for `mv_joint`
pub const MV_JOINTS: usize = 4;
/// Number of values for `mv_class`
pub const MV_CLASSES: usize = 11;
/// `mv_joint` values (spec semantics of `mv_joint`): which components of the motion vector difference change
pub const MV_JOINT_ZERO: usize = 0;
pub const MV_JOINT_HNZVZ: usize = 1;
pub const MV_JOINT_HZVNZ: usize = 2;
pub const MV_JOINT_HNZVNZ: usize = 3;
/// `mv_class` value of the smallest motion vector differences
pub const MV_CLASS_0: usize = 0;
/// Number of values for `mv_class0_bit`
pub const CLASS0_SIZE: usize = 2;
/// Maximum number of bits for decoding motion vectors
pub const MV_OFFSET_BITS: usize = 10;
/// Maximum value used for loop filtering
pub const MAX_LOOP_FILTER: usize = 63;
/// Number of bits of precision when scaling reference frames
pub const REF_SCALE_SHIFT: usize = 14;
/// Number of bits of precision when choosing an inter prediction filter kernel
pub const SUBPEL_BITS: usize = 4;
/// `( 1 << SUBPEL_BITS ) - 1`
pub const SUBPEL_MASK: usize = 15;
/// Number of bits of precision when computing inter prediction locations
pub const SCALE_SUBPEL_BITS: usize = 10;
/// Value used when clipping motion vectors
pub const MV_BORDER: usize = 128;
/// Number of values for color contexts
pub const PALETTE_COLOR_CONTEXTS: usize = 5;
/// Number of mappings between color context hash and color context
pub const PALETTE_MAX_COLOR_CONTEXT_HASH: usize = 8;
/// Number of values for palette block size
pub const PALETTE_BLOCK_SIZE_CONTEXTS: usize = 7;
/// Number of values for palette Y plane mode contexts
pub const PALETTE_Y_MODE_CONTEXTS: usize = 3;
/// Number of values for palette U and V plane mode contexts
pub const PALETTE_UV_MODE_CONTEXTS: usize = 2;
/// Number of values for palette_size
pub const PALETTE_SIZES: usize = 7;
/// Number of values for palette_color
pub const PALETTE_COLORS: usize = 8;
/// Number of neighbors considered within palette computation
pub const PALETTE_NUM_NEIGHBORS: usize = 3;
/// Value indicating alternative encoding of quantizer index delta values
pub const DELTA_Q_SMALL: usize = 3;
/// Value indicating alternative encoding of loop filter delta values
pub const DELTA_LF_SMALL: usize = 3;
/// Number of values in the quantizer matrix
pub const QM_TOTAL_SIZE: usize = 3344;
/// Maximum magnitude of AngleDeltaY and AngleDeltaUV
pub const MAX_ANGLE_DELTA: usize = 3;
/// Number of directional intra modes
pub const DIRECTIONAL_MODES: usize = 8;
/// Number of degrees of step per unit increase in AngleDeltaY or AngleDeltaUV.
pub const ANGLE_STEP: usize = 3;
/// Number of intra transform set types
pub const TX_SET_TYPES_INTRA: usize = 3;
/// Number of inter transform set types
pub const TX_SET_TYPES_INTER: usize = 4;
/// Internal precision of warped motion models
pub const WARPEDMODEL_PREC_BITS: usize = 16;
/// Warp model is just an identity transform
pub const IDENTITY: usize = 0;
/// Warp model is a pure translation
pub const TRANSLATION: usize = 1;
/// Warp model is a rotation + symmetric zoom + translation
pub const ROTZOOM: usize = 2;
/// Warp model is a general affine transform
pub const AFFINE: usize = 3;
/// Number of bits encoded for translational components of global motion models, if part of a ROTZOOM or AFFINE model
pub const GM_ABS_TRANS_BITS: usize = 12;
/// Number of bits encoded for translational components of global motion models, if part of a TRANSLATION model
pub const GM_ABS_TRANS_ONLY_BITS: usize = 9;
/// Number of bits encoded for non-translational components of global motion models
pub const GM_ABS_ALPHA_BITS: usize = 12;
/// Number of fractional bits of entries in divisor lookup table
pub const DIV_LUT_PREC_BITS: usize = 14;
/// Number of fractional bits for lookup in divisor lookup table
pub const DIV_LUT_BITS: usize = 8;
/// Number of entries in divisor lookup table
pub const DIV_LUT_NUM: usize = 257;
/// Number of values for motion modes
pub const MOTION_MODES: usize = 3;
/// Use translation or global motion compensation
pub const SIMPLE: usize = 0;
/// Use overlapped block motion compensation
pub const OBMC: usize = 1;
/// Use local warp motion compensation
pub const LOCALWARP: usize = 2;
/// Largest number of samples used when computing a local warp
pub const LEAST_SQUARES_SAMPLES_MAX: usize = 8;
/// Largest motion vector difference to include in local warp computation
pub const LS_MV_MAX: usize = 256;
/// Clamping value used for translation components of warp
pub const WARPEDMODEL_TRANS_CLAMP: usize = 1 << 23;
/// Clamping value used for matrix components of warp
pub const WARPEDMODEL_NONDIAGAFFINE_CLAMP: usize = 1 << 13;
/// Number of phases used in warped filtering
pub const WARPEDPIXEL_PREC_SHIFTS: usize = 1 << 6;
/// Number of extra bits of precision in warped filtering
pub const WARPEDDIFF_PREC_BITS: usize = 10;
/// Number of fractional bits for sending non-translational warp model coefficients
pub const GM_ALPHA_PREC_BITS: usize = 15;
/// Number of fractional bits for sending translational warp model coefficients
pub const GM_TRANS_PREC_BITS: usize = 6;
/// Number of fractional bits used for pure translational warps
pub const GM_TRANS_ONLY_PREC_BITS: usize = 3;
/// Number of inter intra modes
pub const INTERINTRA_MODES: usize = 4;
/// Size of MasterMask array
pub const MASK_MASTER_SIZE: usize = 64;
/// Number of contexts for `segment_id_predicted`
pub const SEGMENT_ID_PREDICTED_CONTEXTS: usize = 3;
/// Number of syntax elements for forward reference frames
pub const FWD_REFS: usize = 4;
/// Number of syntax elements for backward reference frames
pub const BWD_REFS: usize = 3;
/// Number of syntax elements for single reference frames
pub const SINGLE_REFS: usize = 7;
/// Number of syntax elements for unidirectional compound reference frames
pub const UNIDIR_COMP_REFS: usize = 4;
/// Number of values for `compound_type`
pub const COMPOUND_TYPES: usize = 2;
/// Number of values for `cfl_alpha_signs`
pub const CFL_JOINT_SIGNS: usize = 8;
/// Number of values for `cfl_alpha_u` and `cfl_alpha_v`
pub const CFL_ALPHABET_SIZE: usize = 16;
/// Number of contexts for `comp_mode`
pub const COMP_INTER_CONTEXTS: usize = 5;
/// Number of contexts for `comp_ref_type`
pub const COMP_REF_TYPE_CONTEXTS: usize = 5;
/// Number of contexts for `cfl_alpha_u` and `cfl_alpha_v`
pub const CFL_ALPHA_CONTEXTS: usize = 6;
/// Number of each of left and above contexts for `intra_frame_y_mode`
pub const INTRA_MODE_CONTEXTS: usize = 5;
/// Number of contexts for `comp_group_idx`
pub const COMP_GROUP_IDX_CONTEXTS: usize = 6;
/// Number of contexts for `compound_idx`
pub const COMPOUND_IDX_CONTEXTS: usize = 6;
/// Number of filter kernels for the intra edge filter
pub const INTRA_EDGE_KERNELS: usize = 3;
/// Number of kernel taps for the intra edge filter
pub const INTRA_EDGE_TAPS: usize = 5;
/// Number of loop filter strength values
pub const FRAME_LF_COUNT: usize = 4;
/// Maximum depth for variable transform trees
pub const MAX_VARTX_DEPTH: usize = 2;
/// Number of contexts for txfm_split
pub const TXFM_PARTITION_CONTEXTS: usize = 21;
/// Bonus weight for close motion vectors
pub const REF_CAT_LEVEL: usize = 640;
/// Maximum number of motion vectors in the stack
pub const MAX_REF_MV_STACK_SIZE: usize = 8;
/// Stack size for motion field motion vectors
pub const MFMV_STACK_SIZE: usize = 3;
/// Maximum times the transform can be split
pub const MAX_TX_DEPTH: usize = 2;
/// Number of directions for the wedge mask process
pub const WEDGE_TYPES: usize = 16;
/// Number of bits used in Wiener filter coefficients
pub const FILTER_BITS: usize = 7;
/// Number of Wiener filter coefficients to read
pub const WIENER_COEFFS: usize = 3;
/// Number of bits needed to specify self guided filter set
pub const SGRPROJ_PARAMS_BITS: usize = 4;
/// Controls how self guided deltas are read
pub const SGRPROJ_PRJ_SUBEXP_K: usize = 4;
/// Precision bits during self guided restoration
pub const SGRPROJ_PRJ_BITS: usize = 7;
/// Restoration precision bits generated higher than source before projection
pub const SGRPROJ_RST_BITS: usize = 4;
/// Precision of mtable division table
pub const SGRPROJ_MTABLE_BITS: usize = 20;
/// Precision of division by n table
pub const SGRPROJ_RECIP_BITS: usize = 12;
/// Internal precision bits for core selfguided_restoration
pub const SGRPROJ_SGR_BITS: usize = 8;
/// Number of bits to reduce CDF precision during arithmetic coding
pub const EC_PROB_SHIFT: usize = 6;
/// Minimum probability assigned to each symbol during arithmetic coding
pub const EC_MIN_PROB: usize = 4;
/// Value that indicates the allow_screen_content_tools syntax element is coded
pub const SELECT_SCREEN_CONTENT_TOOLS: usize = 2;
/// Value that indicates the force_integer_mv syntax element is coded
pub const SELECT_INTEGER_MV: usize = 2;
/// Maximum size of a loop restoration tile
pub const RESTORATION_TILESIZE_MAX: usize = 256;
/// Maximum distance when computing weighted prediction
pub const MAX_FRAME_DISTANCE: usize = 31;
/// Maximum horizontal offset of a projected motion vector
pub const MAX_OFFSET_WIDTH: usize = 8;
/// Maximum vertical offset of a projected motion vector
pub const MAX_OFFSET_HEIGHT: usize = 0;
/// Rounding bitwidth for the parameters to the shear process
pub const WARP_PARAM_REDUCE_BITS: usize = 6;
/// Number of quantizer base levels
pub const NUM_BASE_LEVELS: usize = 2;
/// The quantizer range above NUM_BASE_LEVELS above which the Exp-Golomb coding process is activated
pub const COEFF_BASE_RANGE: usize = 12;
/// Number of values for `coeff_br`
pub const BR_CDF_SIZE: usize = 4;
/// Number of contexts for `coeff_base_eob`
pub const SIG_COEF_CONTEXTS_EOB: usize = 4;
/// Context offset for `coeff_base` for horizontal-only or vertical-only transforms.
pub const SIG_COEF_CONTEXTS_2D: usize = 26;
/// Number of contexts for `coeff_base`
pub const SIG_COEF_CONTEXTS: usize = 42;
/// Maximum number of context samples to be used in determining the context index for `coeff_base` and `coeff_base_eob`.
pub const SIG_REF_DIFF_OFFSET_NUM: usize = 5;
/// Numerator for upscaling ratio
pub const SUPERRES_NUM: usize = 8;
/// Smallest denominator for upscaling ratio
pub const SUPERRES_DENOM_MIN: usize = 9;
/// Number of bits sent to specify denominator of upscaling ratio
pub const SUPERRES_DENOM_BITS: usize = 3;
/// Number of bits of fractional precision for upscaling filter selection
pub const SUPERRES_FILTER_BITS: usize = 6;
/// Number of phases of upscaling filters
pub const SUPERRES_FILTER_SHIFTS: usize = 1 << SUPERRES_FILTER_BITS;
/// Number of taps of upscaling filters
pub const SUPERRES_FILTER_TAPS: usize = 8;
/// Sample offset for upscaling filters
pub const SUPERRES_FILTER_OFFSET: usize = 3;
/// Number of fractional bits for computing position in upscaling
pub const SUPERRES_SCALE_BITS: usize = 14;
/// Mask for computing position in upscaling
pub const SUPERRES_SCALE_MASK: usize = (1 << 14) - 1;
/// Difference in precision between SUPERRES_SCALE_BITS and SUPERRES_FILTER_BITS
pub const SUPERRES_EXTRA_BITS: usize = 8;
/// Number of contexts for `all_zero`
pub const TXB_SKIP_CONTEXTS: usize = 13;
/// Number of contexts for `eob_extra`
pub const EOB_COEF_CONTEXTS: usize = 9;
/// Number of contexts for `dc_sign`
pub const DC_SIGN_CONTEXTS: usize = 3;
/// Number of contexts for `coeff_br`
pub const LEVEL_CONTEXTS: usize = 21;
/// Transform class for transform types performing non-identity transforms in both directions
pub const TX_CLASS_2D: usize = 0;
/// Transform class for transforms performing only a horizontal non-identity transform
pub const TX_CLASS_HORIZ: usize = 1;
/// Transform class for transforms performing only a vertical non-identity transform
pub const TX_CLASS_VERT: usize = 2;
/// Largest reference MV component that can be saved
pub const REFMVS_LIMIT: usize = (1 << 12) - 1;
/// Scaling shift for intra filtering process
pub const INTRA_FILTER_SCALE_BITS: usize = 4;
/// Number of types of intra filtering
pub const INTRA_FILTER_MODES: usize = 5;
/// Number of selectable context types for the coeff( ) syntax structure
pub const COEFF_CDF_Q_CTXS: usize = 4;
/// Value of `primary_ref_frame` indicating that there is no primary reference frame
pub const PRIMARY_REF_NONE: usize = 7;
/// Number of frames in buffer pool
pub const BUFFER_POOL_MAX_SIZE: usize = 10;

// ---------------------------------------------------------------------------------------------
// Enumerations (spec numbering).
// ---------------------------------------------------------------------------------------------

// OBU types (6.2.2).
pub const OBU_SEQUENCE_HEADER: u8 = 1;
pub const OBU_TEMPORAL_DELIMITER: u8 = 2;
pub const OBU_FRAME_HEADER: u8 = 3;
pub const OBU_TILE_GROUP: u8 = 4;
pub const OBU_METADATA: u8 = 5;
pub const OBU_FRAME: u8 = 6;
pub const OBU_REDUNDANT_FRAME_HEADER: u8 = 7;
pub const OBU_TILE_LIST: u8 = 8;
pub const OBU_PADDING: u8 = 15;

// Metadata types (6.7.1).
pub const METADATA_TYPE_HDR_CLL: u64 = 1;
pub const METADATA_TYPE_HDR_MDCV: u64 = 2;
pub const METADATA_TYPE_SCALABILITY: u64 = 3;
pub const METADATA_TYPE_ITUT_T35: u64 = 4;
pub const METADATA_TYPE_TIMECODE: u64 = 5;
/// `scalability_mode_idc` value that carries a scalability structure.
pub const SCALABILITY_SS: u8 = 14;

// Frame types (6.8.2).
pub const KEY_FRAME: u8 = 0;
pub const INTER_FRAME: u8 = 1;
pub const INTRA_ONLY_FRAME: u8 = 2;
pub const SWITCH_FRAME: u8 = 3;

// Interpolation filters (6.8.9).
pub const EIGHTTAP: u8 = 0;
pub const EIGHTTAP_SMOOTH: u8 = 1;
pub const EIGHTTAP_SHARP: u8 = 2;
pub const BILINEAR: u8 = 3;
pub const SWITCHABLE: u8 = 4;

// Color primaries (6.4.2).
pub const CP_BT_709: u8 = 1;
pub const CP_UNSPECIFIED: u8 = 2;
pub const CP_BT_470_M: u8 = 4;
pub const CP_BT_470_B_G: u8 = 5;
pub const CP_BT_601: u8 = 6;
pub const CP_SMPTE_240: u8 = 7;
pub const CP_GENERIC_FILM: u8 = 8;
pub const CP_BT_2020: u8 = 9;
pub const CP_XYZ: u8 = 10;
pub const CP_SMPTE_431: u8 = 11;
pub const CP_SMPTE_432: u8 = 12;
pub const CP_EBU_3213: u8 = 22;

// Transfer characteristics (6.4.2).
pub const TC_RESERVED_0: u8 = 0;
pub const TC_BT_709: u8 = 1;
pub const TC_UNSPECIFIED: u8 = 2;
pub const TC_RESERVED_3: u8 = 3;
pub const TC_BT_470_M: u8 = 4;
pub const TC_BT_470_B_G: u8 = 5;
pub const TC_BT_601: u8 = 6;
pub const TC_SMPTE_240: u8 = 7;
pub const TC_LINEAR: u8 = 8;
pub const TC_LOG_100: u8 = 9;
pub const TC_LOG_100_SQRT10: u8 = 10;
pub const TC_IEC_61966: u8 = 11;
pub const TC_BT_1361: u8 = 12;
pub const TC_SRGB: u8 = 13;
pub const TC_BT_2020_10_BIT: u8 = 14;
pub const TC_BT_2020_12_BIT: u8 = 15;
pub const TC_SMPTE_2084: u8 = 16;
pub const TC_SMPTE_428: u8 = 17;
pub const TC_HLG: u8 = 18;

// Matrix coefficients (6.4.2).
pub const MC_IDENTITY: u8 = 0;
pub const MC_BT_709: u8 = 1;
pub const MC_UNSPECIFIED: u8 = 2;
pub const MC_RESERVED_3: u8 = 3;
pub const MC_FCC: u8 = 4;
pub const MC_BT_470_B_G: u8 = 5;
pub const MC_BT_601: u8 = 6;
pub const MC_SMPTE_240: u8 = 7;
pub const MC_SMPTE_YCGCO: u8 = 8;
pub const MC_BT_2020_NCL: u8 = 9;
pub const MC_BT_2020_CL: u8 = 10;
pub const MC_SMPTE_2085: u8 = 11;
pub const MC_CHROMAT_NCL: u8 = 12;
pub const MC_CHROMAT_CL: u8 = 13;
pub const MC_ICTCP: u8 = 14;

// Chroma sample positions (6.4.2).
pub const CSP_UNKNOWN: u8 = 0;
pub const CSP_VERTICAL: u8 = 1;
pub const CSP_COLOCATED: u8 = 2;
pub const CSP_RESERVED: u8 = 3;

// Reference frames (6.10.24). `NONE` is -1 in the spec.
pub const NONE: i8 = -1;
pub const INTRA_FRAME: usize = 0;
pub const LAST_FRAME: usize = 1;
pub const LAST2_FRAME: usize = 2;
pub const LAST3_FRAME: usize = 3;
pub const GOLDEN_FRAME: usize = 4;
pub const BWDREF_FRAME: usize = 5;
pub const ALTREF2_FRAME: usize = 6;
pub const ALTREF_FRAME: usize = 7;

// Segmentation features (the rest, SEG_LVL_ALT_Q, SEG_LVL_ALT_LF_Y_V, SEG_LVL_REF_FRAME,
// SEG_LVL_SKIP, SEG_LVL_GLOBALMV and SEG_LVL_MAX, are in section 3).
pub const SEG_LVL_ALT_LF_Y_H: usize = 2;
pub const SEG_LVL_ALT_LF_U: usize = 3;
pub const SEG_LVL_ALT_LF_V: usize = 4;

// Block sizes (6.10.4). `BLOCK_INVALID` (22) is in section 3.
pub const BLOCK_4X4: usize = 0;
pub const BLOCK_4X8: usize = 1;
pub const BLOCK_8X4: usize = 2;
pub const BLOCK_8X8: usize = 3;
pub const BLOCK_8X16: usize = 4;
pub const BLOCK_16X8: usize = 5;
pub const BLOCK_16X16: usize = 6;
pub const BLOCK_16X32: usize = 7;
pub const BLOCK_32X16: usize = 8;
pub const BLOCK_32X32: usize = 9;
pub const BLOCK_32X64: usize = 10;
pub const BLOCK_64X32: usize = 11;
pub const BLOCK_64X64: usize = 12;
pub const BLOCK_64X128: usize = 13;
pub const BLOCK_128X64: usize = 14;
pub const BLOCK_128X128: usize = 15;
pub const BLOCK_4X16: usize = 16;
pub const BLOCK_16X4: usize = 17;
pub const BLOCK_8X32: usize = 18;
pub const BLOCK_32X8: usize = 19;
pub const BLOCK_16X64: usize = 20;
pub const BLOCK_64X16: usize = 21;

// Partition types (6.10.4).
pub const PARTITION_NONE: usize = 0;
pub const PARTITION_HORZ: usize = 1;
pub const PARTITION_VERT: usize = 2;
pub const PARTITION_SPLIT: usize = 3;
pub const PARTITION_HORZ_A: usize = 4;
pub const PARTITION_HORZ_B: usize = 5;
pub const PARTITION_VERT_A: usize = 6;
pub const PARTITION_VERT_B: usize = 7;
pub const PARTITION_HORZ_4: usize = 8;
pub const PARTITION_VERT_4: usize = 9;

// Intra prediction modes (6.10.22); `UV_CFL_PRED` only occurs as `uv_mode`.
pub const DC_PRED: usize = 0;
pub const V_PRED: usize = 1;
pub const H_PRED: usize = 2;
pub const D45_PRED: usize = 3;
pub const D135_PRED: usize = 4;
pub const D113_PRED: usize = 5;
pub const D157_PRED: usize = 6;
pub const D203_PRED: usize = 7;
pub const D67_PRED: usize = 8;
pub const SMOOTH_PRED: usize = 9;
pub const SMOOTH_V_PRED: usize = 10;
pub const SMOOTH_H_PRED: usize = 11;
pub const PAETH_PRED: usize = 12;
pub const UV_CFL_PRED: usize = 13;

// Inter prediction modes: the `YMode` values of an inter block (inter block mode info
// semantics).
pub const NEARESTMV: usize = 14;
pub const NEARMV: usize = 15;
pub const GLOBALMV: usize = 16;
pub const NEWMV: usize = 17;
pub const NEAREST_NEARESTMV: usize = 18;
pub const NEAR_NEARMV: usize = 19;
pub const NEAREST_NEWMV: usize = 20;
pub const NEW_NEARESTMV: usize = 21;
pub const NEAR_NEWMV: usize = 22;
pub const NEW_NEARMV: usize = 23;
pub const GLOBAL_GLOBALMV: usize = 24;
pub const NEW_NEWMV: usize = 25;

// `comp_mode` and `comp_ref_type` (ref frames semantics).
pub const SINGLE_REFERENCE: usize = 0;
pub const COMPOUND_REFERENCE: usize = 1;
pub const UNIDIR_COMP_REFERENCE: usize = 0;
pub const BIDIR_COMP_REFERENCE: usize = 1;

// `compound_type` (compound type semantics).
pub const COMPOUND_WEDGE: usize = 0;
pub const COMPOUND_DIFFWTD: usize = 1;
pub const COMPOUND_AVERAGE: usize = 2;
pub const COMPOUND_INTRA: usize = 3;
pub const COMPOUND_DISTANCE: usize = 4;

// Filter intra modes (6.10.23).
pub const FILTER_DC_PRED: usize = 0;
pub const FILTER_V_PRED: usize = 1;
pub const FILTER_H_PRED: usize = 2;
pub const FILTER_D157_PRED: usize = 3;
pub const FILTER_PAETH_PRED: usize = 4;

// Transform sizes (6.10.17), in spec order. The transform types `DCT_DCT` .. `H_FLIPADST` are in
// section 3.
pub const TX_4X4: usize = 0;
pub const TX_8X8: usize = 1;
pub const TX_16X16: usize = 2;
pub const TX_32X32: usize = 3;
pub const TX_64X64: usize = 4;
pub const TX_4X8: usize = 5;
pub const TX_8X4: usize = 6;
pub const TX_8X16: usize = 7;
pub const TX_16X8: usize = 8;
pub const TX_16X32: usize = 9;
pub const TX_32X16: usize = 10;
pub const TX_32X64: usize = 11;
pub const TX_64X32: usize = 12;
pub const TX_4X16: usize = 13;
pub const TX_16X4: usize = 14;
pub const TX_8X32: usize = 15;
pub const TX_32X8: usize = 16;
pub const TX_16X64: usize = 17;
pub const TX_64X16: usize = 18;

// Transform modes (6.8.21).
pub const ONLY_4X4: u8 = 0;
pub const TX_MODE_LARGEST: u8 = 1;
pub const TX_MODE_SELECT: u8 = 2;

// Transform sets (6.10.15, `get_tx_set`).
pub const TX_SET_DCTONLY: usize = 0;
pub const TX_SET_INTRA_1: usize = 1;
pub const TX_SET_INTRA_2: usize = 2;
pub const TX_SET_INTER_1: usize = 1;
pub const TX_SET_INTER_2: usize = 2;
pub const TX_SET_INTER_3: usize = 3;

// Loop restoration types (the FrameRestorationType semantics). The syntax element `lr_type` maps to
// these through the spec's `Remap_Lr_Type` (see `crate::header::REMAP_LR_TYPE`).
pub const RESTORE_NONE: u8 = 0;
pub const RESTORE_WIENER: u8 = 1;
pub const RESTORE_SGRPROJ: u8 = 2;
pub const RESTORE_SWITCHABLE: u8 = 3;

// ---------------------------------------------------------------------------------------------
// Inter prediction tables (7.11.3).
// ---------------------------------------------------------------------------------------------

/// `Subpel_Filters[ interpFilter ][ position ][ tap ]` (spec 7.11.3.4): `EIGHTTAP`,
/// `EIGHTTAP_SMOOTH`, `EIGHTTAP_SHARP` and `BILINEAR` by their values, then at 4 and 5 the
/// four tap versions of `EIGHTTAP` and `EIGHTTAP_SMOOTH` used when the block is 4 samples or less
/// in the filter's direction.
pub const SUBPEL_FILTERS: [[[i32; 8]; 16]; 6] = [
    [
        [0, 0, 0, 128, 0, 0, 0, 0],
        [0, 2, -6, 126, 8, -2, 0, 0],
        [0, 2, -10, 122, 18, -4, 0, 0],
        [0, 2, -12, 116, 28, -8, 2, 0],
        [0, 2, -14, 110, 38, -10, 2, 0],
        [0, 2, -14, 102, 48, -12, 2, 0],
        [0, 2, -16, 94, 58, -12, 2, 0],
        [0, 2, -14, 84, 66, -12, 2, 0],
        [0, 2, -14, 76, 76, -14, 2, 0],
        [0, 2, -12, 66, 84, -14, 2, 0],
        [0, 2, -12, 58, 94, -16, 2, 0],
        [0, 2, -12, 48, 102, -14, 2, 0],
        [0, 2, -10, 38, 110, -14, 2, 0],
        [0, 2, -8, 28, 116, -12, 2, 0],
        [0, 0, -4, 18, 122, -10, 2, 0],
        [0, 0, -2, 8, 126, -6, 2, 0],
    ],
    [
        [0, 0, 0, 128, 0, 0, 0, 0],
        [0, 2, 28, 62, 34, 2, 0, 0],
        [0, 0, 26, 62, 36, 4, 0, 0],
        [0, 0, 22, 62, 40, 4, 0, 0],
        [0, 0, 20, 60, 42, 6, 0, 0],
        [0, 0, 18, 58, 44, 8, 0, 0],
        [0, 0, 16, 56, 46, 10, 0, 0],
        [0, -2, 16, 54, 48, 12, 0, 0],
        [0, -2, 14, 52, 52, 14, -2, 0],
        [0, 0, 12, 48, 54, 16, -2, 0],
        [0, 0, 10, 46, 56, 16, 0, 0],
        [0, 0, 8, 44, 58, 18, 0, 0],
        [0, 0, 6, 42, 60, 20, 0, 0],
        [0, 0, 4, 40, 62, 22, 0, 0],
        [0, 0, 4, 36, 62, 26, 0, 0],
        [0, 0, 2, 34, 62, 28, 2, 0],
    ],
    [
        [0, 0, 0, 128, 0, 0, 0, 0],
        [-2, 2, -6, 126, 8, -2, 2, 0],
        [-2, 6, -12, 124, 16, -6, 4, -2],
        [-2, 8, -18, 120, 26, -10, 6, -2],
        [-4, 10, -22, 116, 38, -14, 6, -2],
        [-4, 10, -22, 108, 48, -18, 8, -2],
        [-4, 10, -24, 100, 60, -20, 8, -2],
        [-4, 10, -24, 90, 70, -22, 10, -2],
        [-4, 12, -24, 80, 80, -24, 12, -4],
        [-2, 10, -22, 70, 90, -24, 10, -4],
        [-2, 8, -20, 60, 100, -24, 10, -4],
        [-2, 8, -18, 48, 108, -22, 10, -4],
        [-2, 6, -14, 38, 116, -22, 10, -4],
        [-2, 6, -10, 26, 120, -18, 8, -2],
        [-2, 4, -6, 16, 124, -12, 6, -2],
        [0, 2, -2, 8, 126, -6, 2, -2],
    ],
    [
        [0, 0, 0, 128, 0, 0, 0, 0],
        [0, 0, 0, 120, 8, 0, 0, 0],
        [0, 0, 0, 112, 16, 0, 0, 0],
        [0, 0, 0, 104, 24, 0, 0, 0],
        [0, 0, 0, 96, 32, 0, 0, 0],
        [0, 0, 0, 88, 40, 0, 0, 0],
        [0, 0, 0, 80, 48, 0, 0, 0],
        [0, 0, 0, 72, 56, 0, 0, 0],
        [0, 0, 0, 64, 64, 0, 0, 0],
        [0, 0, 0, 56, 72, 0, 0, 0],
        [0, 0, 0, 48, 80, 0, 0, 0],
        [0, 0, 0, 40, 88, 0, 0, 0],
        [0, 0, 0, 32, 96, 0, 0, 0],
        [0, 0, 0, 24, 104, 0, 0, 0],
        [0, 0, 0, 16, 112, 0, 0, 0],
        [0, 0, 0, 8, 120, 0, 0, 0],
    ],
    [
        [0, 0, 0, 128, 0, 0, 0, 0],
        [0, 0, -4, 126, 8, -2, 0, 0],
        [0, 0, -8, 122, 18, -4, 0, 0],
        [0, 0, -10, 116, 28, -6, 0, 0],
        [0, 0, -12, 110, 38, -8, 0, 0],
        [0, 0, -12, 102, 48, -10, 0, 0],
        [0, 0, -14, 94, 58, -10, 0, 0],
        [0, 0, -12, 84, 66, -10, 0, 0],
        [0, 0, -12, 76, 76, -12, 0, 0],
        [0, 0, -10, 66, 84, -12, 0, 0],
        [0, 0, -10, 58, 94, -14, 0, 0],
        [0, 0, -10, 48, 102, -12, 0, 0],
        [0, 0, -8, 38, 110, -12, 0, 0],
        [0, 0, -6, 28, 116, -10, 0, 0],
        [0, 0, -4, 18, 122, -8, 0, 0],
        [0, 0, -2, 8, 126, -4, 0, 0],
    ],
    [
        [0, 0, 0, 128, 0, 0, 0, 0],
        [0, 0, 30, 62, 34, 2, 0, 0],
        [0, 0, 26, 62, 36, 4, 0, 0],
        [0, 0, 22, 62, 40, 4, 0, 0],
        [0, 0, 20, 60, 42, 6, 0, 0],
        [0, 0, 18, 58, 44, 8, 0, 0],
        [0, 0, 16, 56, 46, 10, 0, 0],
        [0, 0, 14, 54, 48, 12, 0, 0],
        [0, 0, 12, 52, 52, 12, 0, 0],
        [0, 0, 12, 48, 54, 14, 0, 0],
        [0, 0, 10, 46, 56, 16, 0, 0],
        [0, 0, 8, 44, 58, 18, 0, 0],
        [0, 0, 6, 42, 60, 20, 0, 0],
        [0, 0, 4, 40, 62, 22, 0, 0],
        [0, 0, 4, 36, 62, 26, 0, 0],
        [0, 0, 2, 34, 62, 30, 0, 0],
    ],
];

/// `Div_Lut[ DIV_LUT_NUM ]` (spec 7.11.3.7).
pub static DIV_LUT: [i32; DIV_LUT_NUM] = [
    16384, 16320, 16257, 16194, 16132, 16070, 16009, 15948, 15888, 15828, 15768, 15709, 15650,
    15592, 15534, 15477, 15420, 15364, 15308, 15252, 15197, 15142, 15087, 15033, 14980, 14926,
    14873, 14821, 14769, 14717, 14665, 14614, 14564, 14513, 14463, 14413, 14364, 14315, 14266,
    14218, 14170, 14122, 14075, 14028, 13981, 13935, 13888, 13843, 13797, 13752, 13707, 13662,
    13618, 13574, 13530, 13487, 13443, 13400, 13358, 13315, 13273, 13231, 13190, 13148, 13107,
    13066, 13026, 12985, 12945, 12906, 12866, 12827, 12788, 12749, 12710, 12672, 12633, 12596,
    12558, 12520, 12483, 12446, 12409, 12373, 12336, 12300, 12264, 12228, 12193, 12157, 12122,
    12087, 12053, 12018, 11984, 11950, 11916, 11882, 11848, 11815, 11782, 11749, 11716, 11683,
    11651, 11619, 11586, 11555, 11523, 11491, 11460, 11429, 11398, 11367, 11336, 11305, 11275,
    11245, 11215, 11185, 11155, 11125, 11096, 11067, 11038, 11009, 10980, 10951, 10923, 10894,
    10866, 10838, 10810, 10782, 10755, 10727, 10700, 10673, 10645, 10618, 10592, 10565, 10538,
    10512, 10486, 10460, 10434, 10408, 10382, 10356, 10331, 10305, 10280, 10255, 10230, 10205,
    10180, 10156, 10131, 10107, 10082, 10058, 10034, 10010, 9986, 9963, 9939, 9916, 9892, 9869,
    9846, 9823, 9800, 9777, 9754, 9732, 9709, 9687, 9664, 9642, 9620, 9598, 9576, 9554, 9533, 9511,
    9489, 9468, 9447, 9425, 9404, 9383, 9362, 9341, 9321, 9300, 9279, 9259, 9239, 9218, 9198, 9178,
    9158, 9138, 9118, 9098, 9079, 9059, 9039, 9020, 9001, 8981, 8962, 8943, 8924, 8905, 8886, 8867,
    8849, 8830, 8812, 8793, 8775, 8756, 8738, 8720, 8702, 8684, 8666, 8648, 8630, 8613, 8595, 8577,
    8560, 8542, 8525, 8508, 8490, 8473, 8456, 8439, 8422, 8405, 8389, 8372, 8355, 8339, 8322, 8306,
    8289, 8273, 8257, 8240, 8224, 8208, 8192,
];

/// `Warped_Filters[ WARPEDPIXEL_PREC_SHIFTS * 3 + 1 ][ 8 ]` (spec 7.11.3.5).
pub static WARPED_FILTERS: [[i32; 8]; WARPEDPIXEL_PREC_SHIFTS * 3 + 1] = [
    [0, 0, 127, 1, 0, 0, 0, 0],
    [0, -1, 127, 2, 0, 0, 0, 0],
    [1, -3, 127, 4, -1, 0, 0, 0],
    [1, -4, 126, 6, -2, 1, 0, 0],
    [1, -5, 126, 8, -3, 1, 0, 0],
    [1, -6, 125, 11, -4, 1, 0, 0],
    [1, -7, 124, 13, -4, 1, 0, 0],
    [2, -8, 123, 15, -5, 1, 0, 0],
    [2, -9, 122, 18, -6, 1, 0, 0],
    [2, -10, 121, 20, -6, 1, 0, 0],
    [2, -11, 120, 22, -7, 2, 0, 0],
    [2, -12, 119, 25, -8, 2, 0, 0],
    [3, -13, 117, 27, -8, 2, 0, 0],
    [3, -13, 116, 29, -9, 2, 0, 0],
    [3, -14, 114, 32, -10, 3, 0, 0],
    [3, -15, 113, 35, -10, 2, 0, 0],
    [3, -15, 111, 37, -11, 3, 0, 0],
    [3, -16, 109, 40, -11, 3, 0, 0],
    [3, -16, 108, 42, -12, 3, 0, 0],
    [4, -17, 106, 45, -13, 3, 0, 0],
    [4, -17, 104, 47, -13, 3, 0, 0],
    [4, -17, 102, 50, -14, 3, 0, 0],
    [4, -17, 100, 52, -14, 3, 0, 0],
    [4, -18, 98, 55, -15, 4, 0, 0],
    [4, -18, 96, 58, -15, 3, 0, 0],
    [4, -18, 94, 60, -16, 4, 0, 0],
    [4, -18, 91, 63, -16, 4, 0, 0],
    [4, -18, 89, 65, -16, 4, 0, 0],
    [4, -18, 87, 68, -17, 4, 0, 0],
    [4, -18, 85, 70, -17, 4, 0, 0],
    [4, -18, 82, 73, -17, 4, 0, 0],
    [4, -18, 80, 75, -17, 4, 0, 0],
    [4, -18, 78, 78, -18, 4, 0, 0],
    [4, -17, 75, 80, -18, 4, 0, 0],
    [4, -17, 73, 82, -18, 4, 0, 0],
    [4, -17, 70, 85, -18, 4, 0, 0],
    [4, -17, 68, 87, -18, 4, 0, 0],
    [4, -16, 65, 89, -18, 4, 0, 0],
    [4, -16, 63, 91, -18, 4, 0, 0],
    [4, -16, 60, 94, -18, 4, 0, 0],
    [3, -15, 58, 96, -18, 4, 0, 0],
    [4, -15, 55, 98, -18, 4, 0, 0],
    [3, -14, 52, 100, -17, 4, 0, 0],
    [3, -14, 50, 102, -17, 4, 0, 0],
    [3, -13, 47, 104, -17, 4, 0, 0],
    [3, -13, 45, 106, -17, 4, 0, 0],
    [3, -12, 42, 108, -16, 3, 0, 0],
    [3, -11, 40, 109, -16, 3, 0, 0],
    [3, -11, 37, 111, -15, 3, 0, 0],
    [2, -10, 35, 113, -15, 3, 0, 0],
    [3, -10, 32, 114, -14, 3, 0, 0],
    [2, -9, 29, 116, -13, 3, 0, 0],
    [2, -8, 27, 117, -13, 3, 0, 0],
    [2, -8, 25, 119, -12, 2, 0, 0],
    [2, -7, 22, 120, -11, 2, 0, 0],
    [1, -6, 20, 121, -10, 2, 0, 0],
    [1, -6, 18, 122, -9, 2, 0, 0],
    [1, -5, 15, 123, -8, 2, 0, 0],
    [1, -4, 13, 124, -7, 1, 0, 0],
    [1, -4, 11, 125, -6, 1, 0, 0],
    [1, -3, 8, 126, -5, 1, 0, 0],
    [1, -2, 6, 126, -4, 1, 0, 0],
    [0, -1, 4, 127, -3, 1, 0, 0],
    [0, 0, 2, 127, -1, 0, 0, 0],
    [0, 0, 0, 127, 1, 0, 0, 0],
    [0, 0, -1, 127, 2, 0, 0, 0],
    [0, 1, -3, 127, 4, -2, 1, 0],
    [0, 1, -5, 127, 6, -2, 1, 0],
    [0, 2, -6, 126, 8, -3, 1, 0],
    [-1, 2, -7, 126, 11, -4, 2, -1],
    [-1, 3, -8, 125, 13, -5, 2, -1],
    [-1, 3, -10, 124, 16, -6, 3, -1],
    [-1, 4, -11, 123, 18, -7, 3, -1],
    [-1, 4, -12, 122, 20, -7, 3, -1],
    [-1, 4, -13, 121, 23, -8, 3, -1],
    [-2, 5, -14, 120, 25, -9, 4, -1],
    [-1, 5, -15, 119, 27, -10, 4, -1],
    [-1, 5, -16, 118, 30, -11, 4, -1],
    [-2, 6, -17, 116, 33, -12, 5, -1],
    [-2, 6, -17, 114, 35, -12, 5, -1],
    [-2, 6, -18, 113, 38, -13, 5, -1],
    [-2, 7, -19, 111, 41, -14, 6, -2],
    [-2, 7, -19, 110, 43, -15, 6, -2],
    [-2, 7, -20, 108, 46, -15, 6, -2],
    [-2, 7, -20, 106, 49, -16, 6, -2],
    [-2, 7, -21, 104, 51, -16, 7, -2],
    [-2, 7, -21, 102, 54, -17, 7, -2],
    [-2, 8, -21, 100, 56, -18, 7, -2],
    [-2, 8, -22, 98, 59, -18, 7, -2],
    [-2, 8, -22, 96, 62, -19, 7, -2],
    [-2, 8, -22, 94, 64, -19, 7, -2],
    [-2, 8, -22, 91, 67, -20, 8, -2],
    [-2, 8, -22, 89, 69, -20, 8, -2],
    [-2, 8, -22, 87, 72, -21, 8, -2],
    [-2, 8, -21, 84, 74, -21, 8, -2],
    [-2, 8, -22, 82, 77, -21, 8, -2],
    [-2, 8, -21, 79, 79, -21, 8, -2],
    [-2, 8, -21, 77, 82, -22, 8, -2],
    [-2, 8, -21, 74, 84, -21, 8, -2],
    [-2, 8, -21, 72, 87, -22, 8, -2],
    [-2, 8, -20, 69, 89, -22, 8, -2],
    [-2, 8, -20, 67, 91, -22, 8, -2],
    [-2, 7, -19, 64, 94, -22, 8, -2],
    [-2, 7, -19, 62, 96, -22, 8, -2],
    [-2, 7, -18, 59, 98, -22, 8, -2],
    [-2, 7, -18, 56, 100, -21, 8, -2],
    [-2, 7, -17, 54, 102, -21, 7, -2],
    [-2, 7, -16, 51, 104, -21, 7, -2],
    [-2, 6, -16, 49, 106, -20, 7, -2],
    [-2, 6, -15, 46, 108, -20, 7, -2],
    [-2, 6, -15, 43, 110, -19, 7, -2],
    [-2, 6, -14, 41, 111, -19, 7, -2],
    [-1, 5, -13, 38, 113, -18, 6, -2],
    [-1, 5, -12, 35, 114, -17, 6, -2],
    [-1, 5, -12, 33, 116, -17, 6, -2],
    [-1, 4, -11, 30, 118, -16, 5, -1],
    [-1, 4, -10, 27, 119, -15, 5, -1],
    [-1, 4, -9, 25, 120, -14, 5, -2],
    [-1, 3, -8, 23, 121, -13, 4, -1],
    [-1, 3, -7, 20, 122, -12, 4, -1],
    [-1, 3, -7, 18, 123, -11, 4, -1],
    [-1, 3, -6, 16, 124, -10, 3, -1],
    [-1, 2, -5, 13, 125, -8, 3, -1],
    [-1, 2, -4, 11, 126, -7, 2, -1],
    [0, 1, -3, 8, 126, -6, 2, 0],
    [0, 1, -2, 6, 127, -5, 1, 0],
    [0, 1, -2, 4, 127, -3, 1, 0],
    [0, 0, 0, 2, 127, -1, 0, 0],
    [0, 0, 0, 1, 127, 0, 0, 0],
    [0, 0, 0, -1, 127, 2, 0, 0],
    [0, 0, 1, -3, 127, 4, -1, 0],
    [0, 0, 1, -4, 126, 6, -2, 1],
    [0, 0, 1, -5, 126, 8, -3, 1],
    [0, 0, 1, -6, 125, 11, -4, 1],
    [0, 0, 1, -7, 124, 13, -4, 1],
    [0, 0, 2, -8, 123, 15, -5, 1],
    [0, 0, 2, -9, 122, 18, -6, 1],
    [0, 0, 2, -10, 121, 20, -6, 1],
    [0, 0, 2, -11, 120, 22, -7, 2],
    [0, 0, 2, -12, 119, 25, -8, 2],
    [0, 0, 3, -13, 117, 27, -8, 2],
    [0, 0, 3, -13, 116, 29, -9, 2],
    [0, 0, 3, -14, 114, 32, -10, 3],
    [0, 0, 3, -15, 113, 35, -10, 2],
    [0, 0, 3, -15, 111, 37, -11, 3],
    [0, 0, 3, -16, 109, 40, -11, 3],
    [0, 0, 3, -16, 108, 42, -12, 3],
    [0, 0, 4, -17, 106, 45, -13, 3],
    [0, 0, 4, -17, 104, 47, -13, 3],
    [0, 0, 4, -17, 102, 50, -14, 3],
    [0, 0, 4, -17, 100, 52, -14, 3],
    [0, 0, 4, -18, 98, 55, -15, 4],
    [0, 0, 4, -18, 96, 58, -15, 3],
    [0, 0, 4, -18, 94, 60, -16, 4],
    [0, 0, 4, -18, 91, 63, -16, 4],
    [0, 0, 4, -18, 89, 65, -16, 4],
    [0, 0, 4, -18, 87, 68, -17, 4],
    [0, 0, 4, -18, 85, 70, -17, 4],
    [0, 0, 4, -18, 82, 73, -17, 4],
    [0, 0, 4, -18, 80, 75, -17, 4],
    [0, 0, 4, -18, 78, 78, -18, 4],
    [0, 0, 4, -17, 75, 80, -18, 4],
    [0, 0, 4, -17, 73, 82, -18, 4],
    [0, 0, 4, -17, 70, 85, -18, 4],
    [0, 0, 4, -17, 68, 87, -18, 4],
    [0, 0, 4, -16, 65, 89, -18, 4],
    [0, 0, 4, -16, 63, 91, -18, 4],
    [0, 0, 4, -16, 60, 94, -18, 4],
    [0, 0, 3, -15, 58, 96, -18, 4],
    [0, 0, 4, -15, 55, 98, -18, 4],
    [0, 0, 3, -14, 52, 100, -17, 4],
    [0, 0, 3, -14, 50, 102, -17, 4],
    [0, 0, 3, -13, 47, 104, -17, 4],
    [0, 0, 3, -13, 45, 106, -17, 4],
    [0, 0, 3, -12, 42, 108, -16, 3],
    [0, 0, 3, -11, 40, 109, -16, 3],
    [0, 0, 3, -11, 37, 111, -15, 3],
    [0, 0, 2, -10, 35, 113, -15, 3],
    [0, 0, 3, -10, 32, 114, -14, 3],
    [0, 0, 2, -9, 29, 116, -13, 3],
    [0, 0, 2, -8, 27, 117, -13, 3],
    [0, 0, 2, -8, 25, 119, -12, 2],
    [0, 0, 2, -7, 22, 120, -11, 2],
    [0, 0, 1, -6, 20, 121, -10, 2],
    [0, 0, 1, -6, 18, 122, -9, 2],
    [0, 0, 1, -5, 15, 123, -8, 2],
    [0, 0, 1, -4, 13, 124, -7, 1],
    [0, 0, 1, -4, 11, 125, -6, 1],
    [0, 0, 1, -3, 8, 126, -5, 1],
    [0, 0, 1, -2, 6, 126, -4, 1],
    [0, 0, 0, -1, 4, 127, -3, 1],
    [0, 0, 0, 0, 2, 127, -1, 0],
    [0, 0, 0, 0, 2, 127, -1, 0],
];

/// `Quant_Dist_Weight` (spec 7.11.3.15).
pub const QUANT_DIST_WEIGHT: [[i32; 2]; 4] =
    [[2, 3], [2, 5], [2, 7], [1, MAX_FRAME_DISTANCE as i32]];

/// `Quant_Dist_Lookup` (spec 7.11.3.15): `[ FwdWeight, BckWeight ]` pairs, by `order`.
pub const QUANT_DIST_LOOKUP: [[i32; 2]; 4] = [[9, 7], [11, 5], [12, 4], [13, 3]];

// `interintra_mode` (inter intra semantics).
pub const II_DC_PRED: usize = 0;
pub const II_V_PRED: usize = 1;
pub const II_H_PRED: usize = 2;
pub const II_SMOOTH_PRED: usize = 3;

// Wedge directions (spec 7.11.3.11).
pub const WEDGE_HORIZONTAL: usize = 0;
pub const WEDGE_VERTICAL: usize = 1;
pub const WEDGE_OBLIQUE27: usize = 2;
pub const WEDGE_OBLIQUE63: usize = 3;
pub const WEDGE_OBLIQUE117: usize = 4;
pub const WEDGE_OBLIQUE153: usize = 5;

/// `Wedge_Master_Oblique_Odd` (spec 7.11.3.11).
pub const WEDGE_MASTER_OBLIQUE_ODD: [u8; MASK_MASTER_SIZE] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 6,
    18, 37, 53, 60, 63, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64,
    64, 64, 64, 64, 64, 64, 64, 64, 64,
];

/// `Wedge_Master_Oblique_Even` (spec 7.11.3.11).
pub const WEDGE_MASTER_OBLIQUE_EVEN: [u8; MASK_MASTER_SIZE] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 4, 11,
    27, 46, 58, 62, 63, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64,
    64, 64, 64, 64, 64, 64, 64, 64, 64,
];

/// `Wedge_Master_Vertical` (spec 7.11.3.11).
pub const WEDGE_MASTER_VERTICAL: [u8; MASK_MASTER_SIZE] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 7,
    21, 43, 57, 62, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64,
    64, 64, 64, 64, 64, 64, 64, 64, 64,
];

/// `Wedge_Codebook[ block_shape ][ wedge_index ]` (spec 7.11.3.11): `[ direction, xoff, yoff ]`,
/// by `block_shape`: 0 for a block taller than wide, 1 for one wider than tall, 2 for a square.
pub const WEDGE_CODEBOOK: [[[usize; 3]; WEDGE_TYPES]; 3] = [
    [
        [WEDGE_OBLIQUE27, 4, 4],
        [WEDGE_OBLIQUE63, 4, 4],
        [WEDGE_OBLIQUE117, 4, 4],
        [WEDGE_OBLIQUE153, 4, 4],
        [WEDGE_HORIZONTAL, 4, 2],
        [WEDGE_HORIZONTAL, 4, 4],
        [WEDGE_HORIZONTAL, 4, 6],
        [WEDGE_VERTICAL, 4, 4],
        [WEDGE_OBLIQUE27, 4, 2],
        [WEDGE_OBLIQUE27, 4, 6],
        [WEDGE_OBLIQUE153, 4, 2],
        [WEDGE_OBLIQUE153, 4, 6],
        [WEDGE_OBLIQUE63, 2, 4],
        [WEDGE_OBLIQUE63, 6, 4],
        [WEDGE_OBLIQUE117, 2, 4],
        [WEDGE_OBLIQUE117, 6, 4],
    ],
    [
        [WEDGE_OBLIQUE27, 4, 4],
        [WEDGE_OBLIQUE63, 4, 4],
        [WEDGE_OBLIQUE117, 4, 4],
        [WEDGE_OBLIQUE153, 4, 4],
        [WEDGE_VERTICAL, 2, 4],
        [WEDGE_VERTICAL, 4, 4],
        [WEDGE_VERTICAL, 6, 4],
        [WEDGE_HORIZONTAL, 4, 4],
        [WEDGE_OBLIQUE27, 4, 2],
        [WEDGE_OBLIQUE27, 4, 6],
        [WEDGE_OBLIQUE153, 4, 2],
        [WEDGE_OBLIQUE153, 4, 6],
        [WEDGE_OBLIQUE63, 2, 4],
        [WEDGE_OBLIQUE63, 6, 4],
        [WEDGE_OBLIQUE117, 2, 4],
        [WEDGE_OBLIQUE117, 6, 4],
    ],
    [
        [WEDGE_OBLIQUE27, 4, 4],
        [WEDGE_OBLIQUE63, 4, 4],
        [WEDGE_OBLIQUE117, 4, 4],
        [WEDGE_OBLIQUE153, 4, 4],
        [WEDGE_HORIZONTAL, 4, 2],
        [WEDGE_HORIZONTAL, 4, 6],
        [WEDGE_VERTICAL, 2, 4],
        [WEDGE_VERTICAL, 6, 4],
        [WEDGE_OBLIQUE27, 4, 2],
        [WEDGE_OBLIQUE27, 4, 6],
        [WEDGE_OBLIQUE153, 4, 2],
        [WEDGE_OBLIQUE153, 4, 6],
        [WEDGE_OBLIQUE63, 2, 4],
        [WEDGE_OBLIQUE63, 6, 4],
        [WEDGE_OBLIQUE117, 2, 4],
        [WEDGE_OBLIQUE117, 6, 4],
    ],
];

/// `Ii_Weights_1d` (spec 7.11.3.13).
pub const II_WEIGHTS_1D: [u8; MAX_SB_SIZE] = [
    60, 58, 56, 54, 52, 50, 48, 47, 45, 44, 42, 41, 39, 38, 37, 35, 34, 33, 32, 31, 30, 29, 28, 27,
    26, 25, 24, 23, 22, 22, 21, 20, 19, 19, 18, 18, 17, 16, 16, 15, 15, 14, 14, 13, 13, 12, 12, 12,
    11, 11, 10, 10, 10, 9, 9, 9, 8, 8, 8, 8, 7, 7, 7, 7, 6, 6, 6, 6, 6, 5, 5, 5, 5, 5, 4, 4, 4, 4,
    4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
];

/// `Obmc_Mask_2` (spec 7.11.3.9).
pub const OBMC_MASK_2: [u8; 2] = [45, 64];
/// `Obmc_Mask_4` (spec 7.11.3.9).
pub const OBMC_MASK_4: [u8; 4] = [39, 50, 59, 64];
/// `Obmc_Mask_8` (spec 7.11.3.9).
pub const OBMC_MASK_8: [u8; 8] = [36, 42, 48, 53, 57, 61, 64, 64];
/// `Obmc_Mask_16` (spec 7.11.3.9).
pub const OBMC_MASK_16: [u8; 16] = [
    34, 37, 40, 43, 46, 49, 52, 54, 56, 58, 60, 61, 64, 64, 64, 64,
];
/// `Obmc_Mask_32` (spec 7.11.3.9).
pub const OBMC_MASK_32: [u8; 32] = [
    33, 35, 36, 38, 40, 41, 43, 44, 45, 47, 48, 50, 51, 52, 53, 55, 56, 57, 58, 59, 60, 60, 61, 62,
    64, 64, 64, 64, 64, 64, 64, 64,
];
