//! Network file integrity of the P4-B network, T7's footer: 16 bytes appended to the payload
//! (`NNUE_FILE_SIZE` bytes), without which a file is refused.
//!
//! Layout, little-endian, at the very end of the file:
//! `[arch_hash: u32][content_hash: u64][magic: u32 = "GN2\0"]`
//!
//! `arch_hash` is computed from P4-B's own constants, so a T7 network (or any other) is
//! refused for its architecture before its size is even looked at.

use super::features::KING_BUCKETS;
use super::network::NNUE_FILE_SIZE;
use super::{
    A1_SIZE, FT_QUANT, FT_SHIFT, GATE_SHIFT, KING_BUCKET_COUNT, L1_OUT, L1_SHIFT, L1_SIZE,
    L1_SQR_SHIFT, L2_OUT, L2_SHIFT, L3_IN, PSQ_PER_BLOCK, PSQ_SIZE, SKIP_NEG, SKIP_POS, STACK_BAND,
    STACKS,
};

/// Footer length in bytes.
pub const FOOTER_SIZE: usize = 16;

/// Footer magic, last 4 bytes of a footered file.
pub const MAGIC: u32 = u32::from_le_bytes(*b"GN2\0");

const FNV32_OFFSET: u32 = 0x811c_9dc5;
const FNV32_PRIME: u32 = 0x0100_0193;
const FNV64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV64_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Fold one little-endian u32 into an FNV-1a 32 state.
const fn h32(mut h: u32, v: u32) -> u32 {
    let bytes = v.to_le_bytes();
    let mut i = 0;
    while i < 4 {
        h ^= bytes[i] as u32;
        h = h.wrapping_mul(FNV32_PRIME);
        i += 1;
    }
    h
}

/// FNV-1a 64 over a byte slice (payload digest).
pub fn fnv1a64(data: &[u8]) -> u64 {
    let mut digest = Fnv1a64::new();
    digest.update(data);
    digest.value()
}

/// FNV-1a 64 over bytes given in parts: the digest of a payload read in a stream, the same as
/// [`fnv1a64`] over the parts put end to end.
pub struct Fnv1a64(u64);

impl Fnv1a64 {
    pub fn new() -> Fnv1a64 {
        Fnv1a64(FNV64_OFFSET)
    }

    /// Folds the next bytes in.
    pub fn update(&mut self, data: &[u8]) {
        for &b in data {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(FNV64_PRIME);
        }
    }

    /// The digest of the bytes so far.
    pub fn value(&self) -> u64 {
        self.0
    }
}

impl Default for Fnv1a64 {
    fn default() -> Fnv1a64 {
        Fnv1a64::new()
    }
}

/// FNV-1a digest of P4-B's architecture tuple: the string "P4-B", then PSQ_SIZE, L1_SIZE,
/// L1_OUT, A1_SIZE, L2_OUT, L3_IN, STACKS, KING_BUCKET_COUNT, PSQ_PER_BLOCK, FT_QUANT,
/// FT_SHIFT, L1_SHIFT, L1_SQR_SHIFT, L2_SHIFT, GATE_SHIFT, SKIP_POS, SKIP_NEG, STACK_BAND and
/// the 64 KING_BUCKETS entries, each as a little-endian u32. The trainer computes the same
/// tuple from its own constants.
pub const ARCH_HASH: u32 = {
    let mut h = FNV32_OFFSET;
    h = h32(h, u32::from_le_bytes(*b"P4-B"));
    let dims = [
        PSQ_SIZE as u32,
        L1_SIZE as u32,
        L1_OUT as u32,
        A1_SIZE as u32,
        L2_OUT as u32,
        L3_IN as u32,
        STACKS as u32,
        KING_BUCKET_COUNT as u32,
        PSQ_PER_BLOCK as u32,
        FT_QUANT as u32,
        FT_SHIFT as u32,
        L1_SHIFT as u32,
        L1_SQR_SHIFT as u32,
        L2_SHIFT as u32,
        GATE_SHIFT as u32,
        SKIP_POS as u32,
        SKIP_NEG as u32,
        STACK_BAND as u32,
    ];
    let mut i = 0;
    while i < dims.len() {
        h = h32(h, dims[i]);
        i += 1;
    }
    let mut i = 0;
    while i < KING_BUCKETS.len() {
        h = h32(h, KING_BUCKETS[i] as u32);
        i += 1;
    }
    h
};

/// Validate a network file image: the payload, then a footer whose two digests check out.
pub fn verify(data: &[u8]) -> Result<(), String> {
    // A file too short to hold a footer is checked with zeroes, which are not one.
    let footer = data
        .last_chunk::<FOOTER_SIZE>()
        .unwrap_or(&[0; FOOTER_SIZE]);
    let declared = check_footer(data.len() as u64, footer)?;
    check_digest(declared, fnv1a64(&data[..NNUE_FILE_SIZE]))
}

/// The checks of a network file that need only its length and its last [`FOOTER_SIZE`]
/// bytes, in [`verify`]'s order: a footer at all (its magic), P4-B's architecture, the size.
/// Returns the payload digest the footer declares, for [`check_digest`]: a file read in a
/// stream is checked this far before any weight is read.
pub fn check_footer(file_len: u64, footer: &[u8; FOOTER_SIZE]) -> Result<u64, String> {
    let expected = NNUE_FILE_SIZE + FOOTER_SIZE;
    let arch = u32::from_le_bytes(footer[0..4].try_into().unwrap());
    let content = u64::from_le_bytes(footer[4..12].try_into().unwrap());
    let magic = u32::from_le_bytes(footer[12..16].try_into().unwrap());
    if file_len < FOOTER_SIZE as u64 || magic != MAGIC {
        return Err(String::from("no integrity footer: not a network"));
    }
    if arch != ARCH_HASH {
        return Err(format!(
            "wrong architecture: the P4-B engine expects {ARCH_HASH:#010x}, network declares {arch:#010x}"
        ));
    }
    if file_len != expected as u64 {
        return Err(format!("File size {file_len} != expected {expected} bytes"));
    }
    Ok(content)
}

/// The payload's digest against the one its footer declares ([`check_footer`]).
pub fn check_digest(declared: u64, actual: u64) -> Result<(), String> {
    if declared != actual {
        return Err(format!(
            "corrupted payload: footer declares {declared:#018x}, file hashes to {actual:#018x}"
        ));
    }
    Ok(())
}

/// The 16-byte footer of a payload.
pub fn footer(payload: &[u8]) -> [u8; FOOTER_SIZE] {
    debug_assert!(payload.len() == NNUE_FILE_SIZE);
    let mut f = [0u8; FOOTER_SIZE];
    f[0..4].copy_from_slice(&ARCH_HASH.to_le_bytes());
    f[4..12].copy_from_slice(&fnv1a64(payload).to_le_bytes());
    f[12..16].copy_from_slice(&MAGIC.to_le_bytes());
    f
}
