//! The macroblock-layer entropy decoder a slice uses: CABAC (H.264 §9.3) or
//! CAVLC (§9.2), chosen by the PPS `entropy_coding_mode_flag`. The picture
//! decoders read every syntax element through this, so reconstruction is
//! shared by both entropy modes. Neighbour arguments feed CABAC context
//! selection; CAVLC keeps its own coefficient counts for `nC`.

use super::h264::AvcError;
use super::h264_cabac::{
    CabacDecoder, ChromaAcContexts, ChromaDcContexts, CodedBlockContexts, CodedBlockPattern,
    InterMbContexts, IntraMbTypeContexts, IntraPredCode, IntraPredContexts, Luma4x4Contexts,
    Luma8x8Contexts, Luma16x16AcContexts, Luma16x16DcContexts, MbQpContexts,
    MotionVectorContexts, ReferenceIndexContexts, Transform8x8Contexts,
};
use super::h264_cavlc::CavlcReader;

pub(super) struct CabacEntropy<'a> {
    decoder: CabacDecoder<'a>,
    inter: InterMbContexts,
    intra_type: IntraMbTypeContexts,
    vectors: MotionVectorContexts,
    reference_indices: ReferenceIndexContexts,
    patterns: CodedBlockContexts,
    chroma_dc: ChromaDcContexts,
    chroma_ac: ChromaAcContexts,
    luma_dc: Luma16x16DcContexts,
    luma_ac: Luma16x16AcContexts,
    luma4: Luma4x4Contexts,
    luma8: Luma8x8Contexts,
    transform: Transform8x8Contexts,
    intra_pred: IntraPredContexts,
    qp: MbQpContexts,
}

pub(super) enum Entropy<'a> {
    Cabac(CabacEntropy<'a>),
    Cavlc(CavlcReader<'a>),
}

/// Where a slice's macroblock data starts and how it is coded.
pub(super) struct SliceData<'a> {
    pub rbsp: &'a [u8],
    pub cabac: bool,
    pub data_bit_offset: usize,
    pub slice_qp: i32,
    pub cabac_init_idc: u32,
    pub width_mbs: usize,
    pub mb_count: usize,
}

impl<'a> Entropy<'a> {
    /// An I slice's decoder; CABAC uses the intra context initialization.
    pub fn intra(data: SliceData<'a>) -> Result<Self, AvcError> {
        if !data.cabac {
            return Ok(Self::Cavlc(CavlcReader::new(data.rbsp, data.data_bit_offset, data.width_mbs, data.mb_count)?));
        }
        let qp = data.slice_qp;
        Ok(Self::Cabac(CabacEntropy {
            decoder: CabacDecoder::new(&data.rbsp[data.data_bit_offset / 8..])?,
            inter: InterMbContexts::new(qp, 0, false)?,
            intra_type: IntraMbTypeContexts::new(qp)?,
            vectors: MotionVectorContexts::new(qp, 0)?,
            reference_indices: ReferenceIndexContexts::new(qp, 0)?,
            patterns: CodedBlockContexts::new(qp)?,
            chroma_dc: ChromaDcContexts::new(qp)?,
            chroma_ac: ChromaAcContexts::new(qp)?,
            luma_dc: Luma16x16DcContexts::new(qp)?,
            luma_ac: Luma16x16AcContexts::new(qp)?,
            luma4: Luma4x4Contexts::new(qp)?,
            luma8: Luma8x8Contexts::new(qp)?,
            transform: Transform8x8Contexts::new(qp)?,
            intra_pred: IntraPredContexts::new(qp)?,
            qp: MbQpContexts::new(qp)?,
        }))
    }

    /// A P or B slice's decoder; CABAC uses `cabac_init_idc`'s tables.
    pub fn inter(data: SliceData<'a>, is_b: bool) -> Result<Self, AvcError> {
        if !data.cabac {
            return Ok(Self::Cavlc(CavlcReader::new(data.rbsp, data.data_bit_offset, data.width_mbs, data.mb_count)?));
        }
        let (qp, init) = (data.slice_qp, data.cabac_init_idc);
        Ok(Self::Cabac(CabacEntropy {
            decoder: CabacDecoder::new(&data.rbsp[data.data_bit_offset / 8..])?,
            inter: InterMbContexts::new(qp, init, is_b)?,
            intra_type: IntraMbTypeContexts::new(qp)?,
            vectors: MotionVectorContexts::new(qp, init)?,
            reference_indices: ReferenceIndexContexts::new(qp, init)?,
            patterns: CodedBlockContexts::new_inter(qp, init)?,
            chroma_dc: ChromaDcContexts::new_inter(qp, init)?,
            chroma_ac: ChromaAcContexts::new_inter(qp, init)?,
            luma_dc: Luma16x16DcContexts::new_inter(qp, init)?,
            luma_ac: Luma16x16AcContexts::new_inter(qp, init)?,
            luma4: Luma4x4Contexts::new_inter(qp, init)?,
            luma8: Luma8x8Contexts::new_inter(qp, init)?,
            transform: Transform8x8Contexts::new_inter(qp, init)?,
            intra_pred: IntraPredContexts::new(qp)?,
            qp: MbQpContexts::new(qp)?,
        }))
    }

    /// Start macroblock `index` (raster order); CAVLC resets its counts.
    #[inline]
    pub fn begin_mb(&mut self, index: usize) {
        if let Self::Cavlc(reader) = self { reader.begin_mb(index); }
    }

    pub fn consumed_bits(&self) -> usize {
        match self {
            Self::Cabac(cabac) => cabac.decoder.consumed_bits(),
            Self::Cavlc(reader) => reader.position(),
        }
    }

    /// `end_of_slice_flag` (CABAC) or the absence of further RBSP data (CAVLC).
    pub fn end_of_slice(&mut self) -> Result<bool, AvcError> {
        match self {
            Self::Cabac(cabac) => cabac.decoder.terminate(),
            Self::Cavlc(reader) => reader.end_of_slice(),
        }
    }

    pub fn inter_mb_skip_flag(&mut self, left: Option<bool>, above: Option<bool>) -> Result<bool, AvcError> {
        match self {
            Self::Cabac(c) => c.decoder.inter_mb_skip_flag(&mut c.inter, left, above),
            Self::Cavlc(reader) => reader.mb_skip(),
        }
    }

    /// P `mb_type`: 0–4 inter partitions, 5–30 the intra types.
    pub fn p_inter_mb_type(&mut self) -> Result<u8, AvcError> {
        match self {
            Self::Cabac(c) => c.decoder.p_inter_mb_type(&mut c.inter),
            Self::Cavlc(reader) => reader.mb_type(31),
        }
    }

    /// B `mb_type`: 0–22 inter, 23–48 the intra types.
    pub fn b_inter_mb_type(&mut self, left_direct: Option<bool>, above_direct: Option<bool>) -> Result<u8, AvcError> {
        match self {
            Self::Cabac(c) => c.decoder.b_inter_mb_type(&mut c.inter, left_direct, above_direct),
            Self::Cavlc(reader) => reader.mb_type(49),
        }
    }

    /// I `mb_type`: 0 I_NxN, 1–24 Intra16x16, 25 I_PCM.
    pub fn intra_mb_type(&mut self, left: Option<u8>, above: Option<u8>) -> Result<u8, AvcError> {
        match self {
            Self::Cabac(c) => c.decoder.intra_mb_type(&mut c.intra_type, left, above),
            Self::Cavlc(reader) => reader.mb_type(26),
        }
    }

    pub fn p_sub_mb_type(&mut self) -> Result<u8, AvcError> {
        match self {
            Self::Cabac(c) => c.decoder.p_sub_mb_type(&mut c.inter),
            Self::Cavlc(reader) => reader.mb_type(4),
        }
    }

    pub fn b_sub_mb_type(&mut self) -> Result<u8, AvcError> {
        match self {
            Self::Cabac(c) => c.decoder.b_sub_mb_type(&mut c.inter),
            Self::Cavlc(reader) => reader.mb_type(13),
        }
    }

    pub fn transform_size_8x8_flag(&mut self, left: Option<bool>, above: Option<bool>) -> Result<bool, AvcError> {
        match self {
            Self::Cabac(c) => c.decoder.transform_size_8x8_flag(&mut c.transform, left, above),
            Self::Cavlc(reader) => reader.flag(),
        }
    }

    pub fn intra_luma_pred_code(&mut self) -> Result<IntraPredCode, AvcError> {
        match self {
            Self::Cabac(c) => c.decoder.intra_luma_pred_code(&mut c.intra_pred),
            Self::Cavlc(reader) => reader.intra_pred_code(),
        }
    }

    pub fn pcm_samples(&mut self) -> Result<[u8; 384], AvcError> {
        match self {
            Self::Cabac(_) => Err(AvcError::Unsupported("CABAC PCM macroblock")),
            Self::Cavlc(reader) => reader.pcm_samples(),
        }
    }

    pub fn intra_chroma_pred_mode(&mut self, left: Option<u8>, above: Option<u8>) -> Result<u8, AvcError> {
        match self {
            Self::Cabac(c) => c.decoder.intra_chroma_pred_mode(&mut c.intra_pred, left, above),
            Self::Cavlc(reader) => reader.mb_type(4),
        }
    }

    /// `intra` selects CAVLC's Intra_4x4/8x8 mapping of Table 9-4.
    pub fn coded_block_pattern(
        &mut self, left: Option<CodedBlockPattern>, above: Option<CodedBlockPattern>, intra: bool,
    ) -> Result<CodedBlockPattern, AvcError> {
        match self {
            Self::Cabac(c) => c.decoder.coded_block_pattern(&mut c.patterns, left, above),
            Self::Cavlc(reader) => reader.coded_block_pattern(intra),
        }
    }

    pub fn mb_qp_delta(&mut self, previous_nonzero: bool) -> Result<i32, AvcError> {
        match self {
            Self::Cabac(c) => c.decoder.mb_qp_delta(&mut c.qp, previous_nonzero),
            Self::Cavlc(reader) => reader.mb_qp_delta(),
        }
    }

    pub fn reference_index(&mut self, left: Option<u8>, above: Option<u8>, active_count: u32) -> Result<u8, AvcError> {
        match self {
            Self::Cabac(c) => c.decoder.reference_index(&mut c.reference_indices, left, above, active_count),
            Self::Cavlc(reader) => reader.reference_index(active_count),
        }
    }

    pub fn motion_vector_difference(&mut self, component: usize, left: Option<i32>, above: Option<i32>) -> Result<i32, AvcError> {
        match self {
            Self::Cabac(c) => c.decoder.motion_vector_difference(&mut c.vectors, component, left, above),
            Self::Cavlc(reader) => reader.signed(),
        }
    }

    pub fn luma16x16_dc_coefficients(&mut self, left: Option<bool>, above: Option<bool>) -> Result<[i32; 16], AvcError> {
        match self {
            Self::Cabac(c) => c.decoder.luma16x16_dc_coefficients(&mut c.luma_dc, left, above),
            Self::Cavlc(reader) => reader.luma16x16_dc(),
        }
    }

    pub fn luma16x16_ac_macroblock(
        &mut self, left_edge: Option<[bool; 4]>, above_edge: Option<[bool; 4]>,
    ) -> Result<[[i32; 15]; 16], AvcError> {
        match self {
            Self::Cabac(c) => c.decoder.luma16x16_ac_macroblock(&mut c.luma_ac, left_edge, above_edge),
            Self::Cavlc(reader) => reader.luma16x16_ac(),
        }
    }

    pub fn luma4x4_macroblock(
        &mut self, coded_pattern_luma: u8, left_edge: Option<[bool; 4]>, above_edge: Option<[bool; 4]>,
    ) -> Result<[[i32; 16]; 16], AvcError> {
        match self {
            Self::Cabac(c) => c.decoder.luma4x4_macroblock(&mut c.luma4, coded_pattern_luma, left_edge, above_edge),
            Self::Cavlc(reader) => reader.luma4x4(coded_pattern_luma),
        }
    }

    pub fn luma8x8_coefficients(&mut self) -> Result<[i32; 64], AvcError> {
        match self {
            Self::Cabac(c) => c.decoder.luma8x8_coefficients(&mut c.luma8),
            Self::Cavlc(_) => Err(AvcError::Unsupported("CAVLC 8x8 transform")),
        }
    }

    pub fn chroma_dc_coefficients(&mut self, left: Option<bool>, above: Option<bool>) -> Result<[i32; 4], AvcError> {
        match self {
            Self::Cabac(c) => c.decoder.chroma_dc_coefficients(&mut c.chroma_dc, left, above),
            Self::Cavlc(reader) => reader.chroma_dc(),
        }
    }

    /// `channel` is 0 for Cb and 1 for Cr.
    pub fn chroma_ac_macroblock(
        &mut self, channel: usize, left_edge: Option<[bool; 2]>, above_edge: Option<[bool; 2]>,
    ) -> Result<[[i32; 15]; 4], AvcError> {
        match self {
            Self::Cabac(c) => c.decoder.chroma_ac_macroblock(&mut c.chroma_ac, left_edge, above_edge),
            Self::Cavlc(reader) => reader.chroma_ac(channel),
        }
    }
}
