//! CAVLC (H.264 §9.2) macroblock-layer decoding for the 2003 profiles:
//! Exp-Golomb syntax elements, `mb_skip_run`, and context-adaptive residual
//! blocks whose `nC` comes from the neighbouring blocks' coefficient counts.
//!
//! Pictures are single slices starting at macroblock 0, so a neighbour is
//! available whenever it lies inside the picture.

use super::h264::AvcError;
use super::h264_cabac::{CodedBlockPattern, IntraPredCode};
use std::sync::OnceLock;

/// Table 9-5 coeff_token lengths and codes, indexed `[nC table][TotalCoeff * 4 + TrailingOnes]`.
const COEFF_TOKEN_LEN: [[u8; 68]; 4] = [
    [
        1, 0, 0, 0, 6, 2, 0, 0, 8, 6, 3, 0, 9, 8, 7, 5, 10, 9, 8, 6, 11, 10, 9, 7, 13, 11, 10, 8,
        13, 13, 11, 9, 13, 13, 13, 10, 14, 14, 13, 11, 14, 14, 14, 13, 15, 15, 14, 14, 15, 15, 15,
        14, 16, 15, 15, 15, 16, 16, 16, 15, 16, 16, 16, 16, 16, 16, 16, 16,
    ],
    [
        2, 0, 0, 0, 6, 2, 0, 0, 6, 5, 3, 0, 7, 6, 6, 4, 8, 6, 6, 4, 8, 7, 7, 5, 9, 8, 8, 6, 11, 9,
        9, 6, 11, 11, 11, 7, 12, 11, 11, 9, 12, 12, 12, 11, 12, 12, 12, 11, 13, 13, 13, 12, 13, 13,
        13, 13, 13, 14, 13, 13, 14, 14, 14, 13, 14, 14, 14, 14,
    ],
    [
        4, 0, 0, 0, 6, 4, 0, 0, 6, 5, 4, 0, 6, 5, 5, 4, 7, 5, 5, 4, 7, 5, 5, 4, 7, 6, 6, 4, 7, 6, 6,
        4, 8, 7, 7, 5, 8, 8, 7, 6, 9, 8, 8, 7, 9, 9, 8, 8, 9, 9, 9, 8, 10, 9, 9, 9, 10, 10, 10, 10,
        10, 10, 10, 10, 10, 10, 10, 10,
    ],
    [
        6, 0, 0, 0, 6, 6, 0, 0, 6, 6, 6, 0, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
        6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
        6, 6, 6, 6, 6, 6,
    ],
];

const COEFF_TOKEN_BITS: [[u8; 68]; 4] = [
    [
        1, 0, 0, 0, 5, 1, 0, 0, 7, 4, 1, 0, 7, 6, 5, 3, 7, 6, 5, 3, 7, 6, 5, 4, 15, 6, 5, 4, 11,
        14, 5, 4, 8, 10, 13, 4, 15, 14, 9, 4, 11, 10, 13, 12, 15, 14, 9, 12, 11, 10, 13, 8, 15, 1,
        9, 12, 11, 14, 13, 8, 7, 10, 9, 12, 4, 6, 5, 8,
    ],
    [
        3, 0, 0, 0, 11, 2, 0, 0, 7, 7, 3, 0, 7, 10, 9, 5, 7, 6, 5, 4, 4, 6, 5, 6, 7, 6, 5, 8, 15,
        6, 5, 4, 11, 14, 13, 4, 15, 10, 9, 4, 11, 14, 13, 12, 8, 10, 9, 8, 15, 14, 13, 12, 11, 10,
        9, 12, 7, 11, 6, 8, 9, 8, 10, 1, 7, 6, 5, 4,
    ],
    [
        15, 0, 0, 0, 15, 14, 0, 0, 11, 15, 13, 0, 8, 12, 14, 12, 15, 10, 11, 11, 11, 8, 9, 10, 9,
        14, 13, 9, 8, 10, 9, 8, 15, 14, 13, 13, 11, 14, 10, 12, 15, 10, 13, 12, 11, 14, 9, 12, 8,
        10, 13, 8, 13, 7, 9, 12, 9, 12, 11, 10, 5, 8, 7, 6, 1, 4, 3, 2,
    ],
    [
        3, 0, 0, 0, 0, 1, 0, 0, 4, 5, 6, 0, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
        22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
        45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
    ],
];

/// Table 9-5's `nC == -1` column (4:2:0 chroma DC).
const CHROMA_DC_COEFF_TOKEN_LEN: [u8; 20] = [2, 0, 0, 0, 6, 1, 0, 0, 6, 6, 3, 0, 6, 7, 7, 6, 6, 8, 8, 7];
const CHROMA_DC_COEFF_TOKEN_BITS: [u8; 20] = [1, 0, 0, 0, 7, 1, 0, 0, 4, 6, 1, 0, 3, 3, 2, 5, 2, 3, 2, 0];

/// Tables 9-7 and 9-8: total_zeros for TotalCoeff 1–15, indexed `[TotalCoeff - 1][total_zeros]`.
const TOTAL_ZEROS_LEN: [&[u8]; 15] = [
    &[1, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 9],
    &[3, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 6, 6, 6, 6],
    &[4, 3, 3, 3, 4, 4, 3, 3, 4, 5, 5, 6, 5, 6],
    &[5, 3, 4, 4, 3, 3, 3, 4, 3, 4, 5, 5, 5],
    &[4, 4, 4, 3, 3, 3, 3, 3, 4, 5, 4, 5],
    &[6, 5, 3, 3, 3, 3, 3, 3, 4, 3, 6],
    &[6, 5, 3, 3, 3, 2, 3, 4, 3, 6],
    &[6, 4, 5, 3, 2, 2, 3, 3, 6],
    &[6, 6, 4, 2, 2, 3, 2, 5],
    &[5, 5, 3, 2, 2, 2, 4],
    &[4, 4, 3, 3, 1, 3],
    &[4, 4, 2, 1, 3],
    &[3, 3, 1, 2],
    &[2, 2, 1],
    &[1, 1],
];

const TOTAL_ZEROS_BITS: [&[u8]; 15] = [
    &[1, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 1],
    &[7, 6, 5, 4, 3, 5, 4, 3, 2, 3, 2, 3, 2, 1, 0],
    &[5, 7, 6, 5, 4, 3, 4, 3, 2, 3, 2, 1, 1, 0],
    &[3, 7, 5, 4, 6, 5, 4, 3, 3, 2, 2, 1, 0],
    &[5, 4, 3, 7, 6, 5, 4, 3, 2, 1, 1, 0],
    &[1, 1, 7, 6, 5, 4, 3, 2, 1, 1, 0],
    &[1, 1, 5, 4, 3, 3, 2, 1, 1, 0],
    &[1, 1, 1, 3, 3, 2, 2, 1, 0],
    &[1, 0, 1, 3, 2, 1, 1, 1],
    &[1, 0, 1, 3, 2, 1, 1],
    &[0, 1, 1, 2, 1, 3],
    &[0, 1, 1, 1, 1],
    &[0, 1, 1, 1],
    &[0, 1, 1],
    &[0, 1],
];

/// Table 9-9a: 4:2:0 chroma DC total_zeros for TotalCoeff 1–3.
const CHROMA_DC_TOTAL_ZEROS_LEN: [&[u8]; 3] = [&[1, 2, 3, 3], &[1, 2, 2], &[1, 1]];
const CHROMA_DC_TOTAL_ZEROS_BITS: [&[u8]; 3] = [&[1, 1, 1, 0], &[1, 1, 0], &[1, 0]];

/// Table 9-10: run_before for zerosLeft 1–6 and >6, indexed `[min(zerosLeft, 7) - 1][run_before]`.
const RUN_LEN: [&[u8]; 7] = [
    &[1, 1],
    &[1, 2, 2],
    &[2, 2, 2, 2],
    &[2, 2, 2, 3, 3],
    &[2, 2, 3, 3, 3, 3],
    &[2, 3, 3, 3, 3, 3, 3],
    &[3, 3, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11],
];

const RUN_BITS: [&[u8]; 7] = [
    &[1, 0],
    &[1, 1, 0],
    &[3, 2, 1, 0],
    &[3, 2, 1, 1, 0],
    &[3, 2, 3, 2, 1, 0],
    &[3, 0, 1, 3, 2, 5, 4],
    &[7, 6, 5, 4, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1],
];

/// Table 9-4 for 4:2:0: codeNum to coded_block_pattern, Intra_4x4/8x8 then inter.
const INTRA_CBP: [u8; 48] = [
    47, 31, 15, 0, 23, 27, 29, 30, 7, 11, 13, 14, 39, 43, 45, 46, 16, 3, 5, 10, 12, 19, 21, 26,
    28, 35, 37, 42, 44, 1, 2, 4, 8, 17, 18, 20, 24, 6, 9, 22, 25, 32, 33, 34, 36, 40, 38, 41,
];
const INTER_CBP: [u8; 48] = [
    0, 16, 1, 2, 4, 8, 32, 3, 5, 10, 12, 15, 47, 7, 11, 13, 14, 6, 9, 31, 35, 37, 42, 44, 33, 34,
    36, 40, 39, 43, 45, 46, 17, 18, 20, 24, 19, 21, 26, 28, 23, 27, 29, 30, 22, 25, 38, 41,
];

/// A prefix-code lookup over `max_len` peeked bits: `value << 8 | length`, 0 for no code.
struct Vlc {
    max_len: usize,
    entries: Vec<u16>,
}

impl Vlc {
    fn new(lengths: &[u8], codes: &[u8]) -> Self {
        let max_len = lengths.iter().copied().max().unwrap_or(0) as usize;
        let mut entries = vec![0u16; 1 << max_len];
        for (value, (&len, &code)) in lengths.iter().zip(codes).enumerate() {
            if len == 0 {
                continue;
            }
            let shift = max_len - len as usize;
            let start = (code as usize) << shift;
            entries[start..start + (1 << shift)].fill((value as u16) << 8 | u16::from(len));
        }
        Self { max_len, entries }
    }
}

struct Tables {
    coeff_token: [Vlc; 4],
    chroma_dc_coeff_token: Vlc,
    total_zeros: Vec<Vlc>,
    chroma_dc_total_zeros: Vec<Vlc>,
    run_before: Vec<Vlc>,
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| Tables {
        coeff_token: std::array::from_fn(|table| Vlc::new(&COEFF_TOKEN_LEN[table], &COEFF_TOKEN_BITS[table])),
        chroma_dc_coeff_token: Vlc::new(&CHROMA_DC_COEFF_TOKEN_LEN, &CHROMA_DC_COEFF_TOKEN_BITS),
        total_zeros: TOTAL_ZEROS_LEN.iter().zip(TOTAL_ZEROS_BITS).map(|(len, bits)| Vlc::new(len, bits)).collect(),
        chroma_dc_total_zeros: CHROMA_DC_TOTAL_ZEROS_LEN.iter().zip(CHROMA_DC_TOTAL_ZEROS_BITS)
            .map(|(len, bits)| Vlc::new(len, bits)).collect(),
        run_before: RUN_LEN.iter().zip(RUN_BITS).map(|(len, bits)| Vlc::new(len, bits)).collect(),
    })
}

/// The luma4x4BlkIdx block's position (x, y) in 4x4-block units.
fn luma_block_position(block: usize) -> (usize, usize) {
    let (region, sub) = (block / 4, block % 4);
    ((region % 2) * 2 + sub % 2, (region / 2) * 2 + sub / 2)
}

/// §9.2.1: nC from the left (A) and above (B) blocks' coefficient counts.
fn combine_nc(a: Option<u8>, b: Option<u8>) -> i32 {
    match (a, b) {
        (Some(a), Some(b)) => (i32::from(a) + i32::from(b) + 1) >> 1,
        (Some(n), None) | (None, Some(n)) => i32::from(n),
        (None, None) => 0,
    }
}

pub(super) struct CavlcReader<'a> {
    data: &'a [u8],
    bit: usize,
    /// The position of the RBSP stop bit; `more_rbsp_data()` is `bit < end`.
    end: usize,
    /// Macroblocks still to skip from the current `mb_skip_run`.
    skip_run: Option<u32>,
    width_mbs: usize,
    mb_count: usize,
    mb: usize,
    /// Per macroblock, TotalCoeff of each luma 4x4 block in raster order.
    luma: Vec<[u8; 16]>,
    /// Per macroblock, TotalCoeff of each Cb and Cr AC block in raster order.
    chroma: Vec<[[u8; 4]; 2]>,
}

impl<'a> CavlcReader<'a> {
    pub fn new(rbsp: &'a [u8], bit: usize, width_mbs: usize, mb_count: usize) -> Result<Self, AvcError> {
        let last = rbsp.iter().rposition(|&byte| byte != 0)
            .ok_or(AvcError::InvalidData("missing RBSP stop bit"))?;
        let end = last * 8 + 7 - rbsp[last].trailing_zeros() as usize;
        if bit > end || width_mbs == 0 {
            return Err(AvcError::Incomplete);
        }
        Ok(Self {
            data: rbsp,
            bit,
            end,
            skip_run: None,
            width_mbs,
            mb_count,
            mb: 0,
            luma: vec![[0; 16]; mb_count],
            chroma: vec![[[0; 4]; 2]; mb_count],
        })
    }

    pub fn position(&self) -> usize {
        self.bit
    }

    pub fn begin_mb(&mut self, index: usize) {
        self.mb = index.min(self.mb_count.saturating_sub(1));
        self.luma[self.mb] = [0; 16];
        self.chroma[self.mb] = [[0; 4]; 2];
    }

    /// Up to 25 bits from the current position, zero-padded past the end.
    #[inline]
    fn peek(&self, count: usize) -> u32 {
        let byte = self.bit / 8;
        let mut word = 0u32;
        for offset in 0..4 {
            word = word << 8 | u32::from(self.data.get(byte + offset).copied().unwrap_or(0));
        }
        (word << (self.bit % 8)) >> (32 - count)
    }

    #[inline]
    fn skip(&mut self, count: usize) -> Result<(), AvcError> {
        if self.bit + count > self.data.len() * 8 {
            return Err(AvcError::Incomplete);
        }
        self.bit += count;
        Ok(())
    }

    fn read(&mut self, count: usize) -> Result<u32, AvcError> {
        if count == 0 {
            return Ok(0);
        }
        if count > 24 {
            let high = self.read(count - 16)?;
            return Ok(high << 16 | self.read(16)?);
        }
        let value = self.peek(count);
        self.skip(count)?;
        Ok(value)
    }

    fn bit_flag(&mut self) -> Result<bool, AvcError> {
        Ok(self.read(1)? != 0)
    }

    fn ue(&mut self) -> Result<u32, AvcError> {
        let mut zeros = 0;
        while !self.bit_flag()? {
            zeros += 1;
            if zeros > 31 {
                return Err(AvcError::InvalidData("Exp-Golomb value too large"));
            }
        }
        Ok(((1u64 << zeros) - 1 + u64::from(self.read(zeros)?)).min(u64::from(u32::MAX)) as u32)
    }

    fn se(&mut self) -> Result<i32, AvcError> {
        let code = i64::from(self.ue()?);
        Ok(if code & 1 == 0 { -(code / 2) } else { (code + 1) / 2 } as i32)
    }

    fn vlc(&mut self, table: &Vlc) -> Result<usize, AvcError> {
        let entry = table.entries[self.peek(table.max_len) as usize];
        if entry == 0 {
            return Err(AvcError::InvalidData("invalid CAVLC code"));
        }
        self.skip(usize::from(entry & 0xff))?;
        Ok(usize::from(entry >> 8))
    }

    // ── Syntax elements ─────────────────────────────────────────────────

    /// `mb_skip_run` (§7.3.4): whether the current macroblock is skipped.
    pub fn mb_skip(&mut self) -> Result<bool, AvcError> {
        let run = match self.skip_run {
            Some(run) => run,
            None => {
                let run = self.ue()?;
                if run as usize > self.mb_count {
                    return Err(AvcError::InvalidData("mb_skip_run exceeds the picture"));
                }
                run
            }
        };
        if run > 0 {
            self.skip_run = Some(run - 1);
            Ok(true)
        } else {
            self.skip_run = None;
            Ok(false)
        }
    }

    /// No `end_of_slice_flag` in CAVLC: the slice ends with its RBSP data.
    pub fn end_of_slice(&mut self) -> Result<bool, AvcError> {
        if self.skip_run.is_some_and(|run| run > 0) {
            return Ok(false);
        }
        Ok(self.bit >= self.end)
    }

    /// I_PCM samples (§7.3.5): byte-aligned 256 luma then 64 Cb and 64 Cr
    /// bytes. Every block counts as 16 coefficients for later nC (§9.2.1).
    pub fn pcm_samples(&mut self) -> Result<[u8; 384], AvcError> {
        let aligned = self.bit.div_ceil(8) * 8;
        self.skip(aligned - self.bit)?;
        let start = self.bit / 8;
        let bytes = self.data.get(start..start + 384).ok_or(AvcError::Incomplete)?;
        let mut samples = [0; 384];
        samples.copy_from_slice(bytes);
        self.bit += 384 * 8;
        self.luma[self.mb] = [16; 16];
        self.chroma[self.mb] = [[16; 4]; 2];
        Ok(samples)
    }

    /// A ue(v) type value below `limit`.
    pub fn mb_type(&mut self, limit: u32) -> Result<u8, AvcError> {
        let value = self.ue()?;
        if value >= limit {
            return Err(AvcError::InvalidData("CAVLC type out of range"));
        }
        Ok(value as u8)
    }

    pub fn flag(&mut self) -> Result<bool, AvcError> {
        self.bit_flag()
    }

    pub fn signed(&mut self) -> Result<i32, AvcError> {
        self.se()
    }

    pub fn intra_pred_code(&mut self) -> Result<IntraPredCode, AvcError> {
        let use_predicted_mode = self.bit_flag()?;
        let remaining_mode = if use_predicted_mode { None } else { Some(self.read(3)? as u8) };
        Ok(IntraPredCode { use_predicted_mode, remaining_mode })
    }

    /// me(v), Table 9-4.
    pub fn coded_block_pattern(&mut self, intra: bool) -> Result<CodedBlockPattern, AvcError> {
        let code = self.ue()? as usize;
        let pattern = *if intra { INTRA_CBP.get(code) } else { INTER_CBP.get(code) }
            .ok_or(AvcError::InvalidData("coded_block_pattern out of range"))?;
        Ok(CodedBlockPattern { luma: pattern & 15, chroma: pattern >> 4, pcm: false })
    }

    pub fn mb_qp_delta(&mut self) -> Result<i32, AvcError> {
        let delta = self.se()?;
        if !(-26..=25).contains(&delta) {
            return Err(AvcError::InvalidData("macroblock QP delta out of range"));
        }
        Ok(delta)
    }

    /// te(v) with range `active_count - 1`; callers skip a single-entry list.
    pub fn reference_index(&mut self, active_count: u32) -> Result<u8, AvcError> {
        if active_count == 0 || active_count > 32 {
            return Err(AvcError::InvalidData("reference index count out of range"));
        }
        let index = match active_count {
            1 => 0,
            2 => u32::from(!self.bit_flag()?),
            _ => self.ue()?,
        };
        if index >= active_count {
            return Err(AvcError::InvalidData("reference index exceeds active list"));
        }
        Ok(index as u8)
    }

    // ── Residual blocks (§7.3.5.3.2, §9.2) ──────────────────────────────

    fn coeff_token(&mut self, nc: i32) -> Result<(usize, usize), AvcError> {
        let tables = tables();
        let table = match nc {
            -1 => &tables.chroma_dc_coeff_token,
            0..=1 => &tables.coeff_token[0],
            2..=3 => &tables.coeff_token[1],
            4..=7 => &tables.coeff_token[2],
            _ => &tables.coeff_token[3],
        };
        let value = self.vlc(table)?;
        Ok((value / 4, value % 4))
    }

    fn level_prefix(&mut self) -> Result<u32, AvcError> {
        let mut zeros = 0;
        while !self.bit_flag()? {
            zeros += 1;
            if zeros > 24 {
                return Err(AvcError::InvalidData("CAVLC level_prefix too long"));
            }
        }
        Ok(zeros)
    }

    /// residual_block_cavlc into scan-ordered `levels`; returns TotalCoeff.
    fn residual_block(&mut self, nc: i32, levels: &mut [i32]) -> Result<u8, AvcError> {
        let max = levels.len();
        let (total, trailing_ones) = self.coeff_token(nc)?;
        if total == 0 {
            return Ok(0);
        }
        if total > max || trailing_ones > total {
            return Err(AvcError::InvalidData("CAVLC TotalCoeff exceeds the block"));
        }
        let mut values = [0i32; 16];
        let mut suffix_length = u32::from(total > 10 && trailing_ones < 3);
        for (i, value) in values.iter_mut().enumerate().take(total) {
            if i < trailing_ones {
                *value = if self.bit_flag()? { -1 } else { 1 };
                continue;
            }
            let prefix = self.level_prefix()?;
            let mut code = (prefix.min(15) << suffix_length) as i32;
            if suffix_length > 0 || prefix >= 14 {
                let size = if prefix == 14 && suffix_length == 0 {
                    4
                } else if prefix >= 15 {
                    prefix - 3
                } else {
                    suffix_length
                };
                code += self.read(size as usize)? as i32;
            }
            if prefix >= 15 && suffix_length == 0 {
                code += 15;
            }
            if prefix >= 16 {
                code += (1 << (prefix - 3)) - 4096;
            }
            if i == trailing_ones && trailing_ones < 3 {
                code += 2;
            }
            *value = if code % 2 == 0 { (code + 2) >> 1 } else { (-code - 1) >> 1 };
            if suffix_length == 0 {
                suffix_length = 1;
            }
            if value.unsigned_abs() > (3 << (suffix_length - 1)) && suffix_length < 6 {
                suffix_length += 1;
            }
        }
        let tables = tables();
        let mut zeros_left = if total < max {
            let table = if max == 4 {
                &tables.chroma_dc_total_zeros[total - 1]
            } else {
                &tables.total_zeros[total - 1]
            };
            self.vlc(table)?
        } else {
            0
        };
        if zeros_left + total > max {
            return Err(AvcError::InvalidData("CAVLC total_zeros exceeds the block"));
        }
        let mut runs = [0usize; 16];
        for run in runs.iter_mut().take(total - 1) {
            if zeros_left == 0 {
                break;
            }
            *run = self.vlc(&tables.run_before[zeros_left.min(7) - 1])?;
            if *run > zeros_left {
                return Err(AvcError::InvalidData("CAVLC run_before exceeds zerosLeft"));
            }
            zeros_left -= *run;
        }
        runs[total - 1] = zeros_left;
        let mut position = 0usize;
        for i in (0..total).rev() {
            position += runs[i];
            levels[position] = values[i];
            position += 1;
        }
        Ok(total as u8)
    }

    fn luma_nc(&self, x: usize, y: usize) -> i32 {
        let current = &self.luma[self.mb];
        let left = if x > 0 {
            Some(current[y * 4 + x - 1])
        } else {
            (self.mb % self.width_mbs > 0).then(|| self.luma[self.mb - 1][y * 4 + 3])
        };
        let above = if y > 0 {
            Some(current[(y - 1) * 4 + x])
        } else {
            (self.mb >= self.width_mbs).then(|| self.luma[self.mb - self.width_mbs][12 + x])
        };
        combine_nc(left, above)
    }

    fn chroma_nc(&self, channel: usize, x: usize, y: usize) -> i32 {
        let current = &self.chroma[self.mb][channel];
        let left = if x > 0 {
            Some(current[y * 2])
        } else {
            (self.mb % self.width_mbs > 0).then(|| self.chroma[self.mb - 1][channel][y * 2 + 1])
        };
        let above = if y > 0 {
            Some(current[x])
        } else {
            (self.mb >= self.width_mbs).then(|| self.chroma[self.mb - self.width_mbs][channel][2 + x])
        };
        combine_nc(left, above)
    }

    /// Intra16x16DCLevel; its count is not a block's TotalCoeff for nC.
    pub fn luma16x16_dc(&mut self) -> Result<[i32; 16], AvcError> {
        let mut levels = [0; 16];
        let nc = self.luma_nc(0, 0);
        self.residual_block(nc, &mut levels)?;
        Ok(levels)
    }

    pub fn luma16x16_ac(&mut self) -> Result<[[i32; 15]; 16], AvcError> {
        let mut blocks = [[0; 15]; 16];
        for (block, levels) in blocks.iter_mut().enumerate() {
            let (x, y) = luma_block_position(block);
            let nc = self.luma_nc(x, y);
            self.luma[self.mb][y * 4 + x] = self.residual_block(nc, levels)?;
        }
        Ok(blocks)
    }

    pub fn luma4x4(&mut self, coded_pattern_luma: u8) -> Result<[[i32; 16]; 16], AvcError> {
        if coded_pattern_luma > 15 {
            return Err(AvcError::InvalidData("luma coded pattern out of range"));
        }
        let mut blocks = [[0; 16]; 16];
        for (block, levels) in blocks.iter_mut().enumerate() {
            if coded_pattern_luma & (1 << (block / 4)) == 0 {
                continue;
            }
            let (x, y) = luma_block_position(block);
            let nc = self.luma_nc(x, y);
            self.luma[self.mb][y * 4 + x] = self.residual_block(nc, levels)?;
        }
        Ok(blocks)
    }

    pub fn chroma_dc(&mut self) -> Result<[i32; 4], AvcError> {
        let mut levels = [0; 4];
        self.residual_block(-1, &mut levels)?;
        Ok(levels)
    }

    pub fn chroma_ac(&mut self, channel: usize) -> Result<[[i32; 15]; 4], AvcError> {
        if channel > 1 {
            return Err(AvcError::InvalidData("chroma channel out of range"));
        }
        let mut blocks = [[0; 15]; 4];
        for (block, levels) in blocks.iter_mut().enumerate() {
            let (x, y) = (block % 2, block / 2);
            let nc = self.chroma_nc(channel, x, y);
            self.chroma[self.mb][channel][block] = self.residual_block(nc, levels)?;
        }
        Ok(blocks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes bits most significant first, for hand-built CAVLC payloads.
    struct Writer(Vec<bool>);

    impl Writer {
        fn bits(&mut self, value: u32, count: usize) {
            for bit in (0..count).rev() {
                self.0.push(value >> bit & 1 != 0);
            }
        }
        fn ue(&mut self, value: u32) {
            let code = value + 1;
            let len = 32 - code.leading_zeros() as usize;
            self.bits(0, len - 1);
            self.bits(code, len);
        }
        fn finish(mut self) -> Vec<u8> {
            self.0.push(true);
            while self.0.len() % 8 != 0 {
                self.0.push(false);
            }
            self.0.chunks(8).map(|byte| byte.iter().fold(0u8, |acc, &bit| acc << 1 | u8::from(bit))).collect()
        }
    }

    #[test]
    fn decodes_levels_trailing_ones_and_runs() {
        // Scan-order levels 5, -1, 0, 1: TotalCoeff 3, TrailingOnes 2.
        let mut w = Writer(Vec::new());
        w.bits(0b0000101, 7); // coeff_token at nC 0
        w.bits(0b01, 2); // trailing-one signs in reverse scan: +1, -1
        w.bits(0b0000001, 7); // level_prefix 6: levelCode 6 + 2 → +5
        w.bits(0b111, 3); // total_zeros 1
        w.bits(0b0, 1); // run_before 1 with zerosLeft 1
        let data = w.finish();
        let mut reader = CavlcReader::new(&data, 0, 1, 1).unwrap();
        let mut levels = [0; 16];
        assert_eq!(reader.residual_block(0, &mut levels).unwrap(), 3);
        assert_eq!(&levels[..5], &[5, -1, 0, 1, 0]);
        assert_eq!(reader.position(), 20);
    }

    #[test]
    fn skip_runs_and_end_of_slice_follow_more_rbsp_data() {
        let mut w = Writer(Vec::new());
        w.ue(2);
        let data = w.finish();
        let mut reader = CavlcReader::new(&data, 0, 2, 2).unwrap();
        assert!(reader.mb_skip().unwrap());
        assert!(!reader.end_of_slice().unwrap());
        assert!(reader.mb_skip().unwrap());
        assert!(reader.end_of_slice().unwrap());
    }

    #[test]
    fn reference_index_uses_te_coding() {
        let mut w = Writer(Vec::new());
        w.bits(0, 1); // two refs: inverted bit → 1
        w.ue(2); // three refs: ue
        let data = w.finish();
        let mut reader = CavlcReader::new(&data, 0, 1, 1).unwrap();
        assert_eq!(reader.reference_index(1).unwrap(), 0);
        assert_eq!(reader.reference_index(2).unwrap(), 1);
        assert_eq!(reader.reference_index(3).unwrap(), 2);
    }
}
