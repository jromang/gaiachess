//! The P4-B network's weights: their layout, their file, the network in service.
//!
//! The file is every field below in order, little-endian, then T7's 16-byte integrity footer
//! ([`super::integrity`]). There is no network built into the binary: the host loads one
//! (FemtoChess from the SD card, a computer through `EvalFile`). Without one,
//! [`has_network`] is false and the search uses PeSTO, as Gaia does.

use std::sync::Mutex;
use std::sync::atomic::{AtomicPtr, Ordering};

use super::integrity;
use super::{A1_SIZE, GATED, L1_OUT, L1_SIZE, L2_OUT, NETWORK_SCALE, PSQ_SIZE, STACKS};

/// The weights, in the order of the file. Under `embedded`, laid out in that order and 16-byte
/// aligned: every row and every head's block then is (a host's kernels, `super::hook`).
#[cfg_attr(feature = "embedded", repr(C, align(16)))]
pub struct NNUEParams {
    /// One row per piece-square feature, i8.
    pub ft_weights: [[i8; L1_SIZE]; PSQ_SIZE],
    pub ft_biases: [i16; L1_SIZE],
    /// `[stack][input / 4][output × 4 + input % 4]`: four inputs of each output together, the
    /// layout of a dot product of bytes (T7's).
    pub l1_weights: [[[i8; L1_OUT * 4]; L1_SIZE / 4]; STACKS],
    pub l1_biases: [[i32; L1_OUT]; STACKS],
    pub l2_weights: [[[i8; L2_OUT * 4]; A1_SIZE / 4]; STACKS],
    pub l2_biases: [[i32; L2_OUT]; STACKS],
    pub l3_weights_a: [[i8; A1_SIZE]; STACKS],
    pub l3_weights_h: [[i32; GATED]; STACKS],
    pub l3_biases: [i32; STACKS],
    /// `meta[0]`: the output scale (centipawns per 2^14), the rest reserved.
    pub meta: [i32; 16],
}

/// Bytes of a network's payload, without the footer.
pub const NNUE_FILE_SIZE: usize = PSQ_SIZE * L1_SIZE
    + 2 * L1_SIZE
    + STACKS * L1_SIZE * L1_OUT
    + 4 * STACKS * L1_OUT
    + STACKS * A1_SIZE * L2_OUT
    + 4 * STACKS * L2_OUT
    + STACKS * A1_SIZE
    + 4 * STACKS * GATED
    + 4 * STACKS
    + 4 * 16;

/// The output scales a network may declare.
const SCALE_RANGE: std::ops::RangeInclusive<i32> = 1..=10_000;

impl NNUEParams {
    /// All zeroes, allocated where they will stay: 3 MB never pass through the stack.
    pub fn zeroed_box() -> Box<NNUEParams> {
        let layout = std::alloc::Layout::new::<NNUEParams>();
        // SAFETY: every field is an array of integers, for which all-zero bytes are a valid
        // value, and the memory is allocated with the type's own layout.
        unsafe {
            let ptr = std::alloc::alloc_zeroed(layout).cast::<NNUEParams>();
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr)
        }
    }

    /// The output scale: centipawns per 2^14 of output.
    pub fn output_scale(&self) -> i32 {
        if SCALE_RANGE.contains(&self.meta[0]) {
            self.meta[0]
        } else {
            NETWORK_SCALE
        }
    }

    /// Every field, in the order of the file, each as the flat run of values the file holds.
    fn fields(&mut self) -> [Field<'_>; 10] {
        [
            Field::I8(self.ft_weights.as_flattened_mut()),
            Field::I16(&mut self.ft_biases),
            Field::I8(self.l1_weights.as_flattened_mut().as_flattened_mut()),
            Field::I32(self.l1_biases.as_flattened_mut()),
            Field::I8(self.l2_weights.as_flattened_mut().as_flattened_mut()),
            Field::I32(self.l2_biases.as_flattened_mut()),
            Field::I8(self.l3_weights_a.as_flattened_mut()),
            Field::I32(self.l3_weights_h.as_flattened_mut()),
            Field::I32(&mut self.l3_biases),
            Field::I32(&mut self.meta),
        ]
    }

    /// The weights of a payload (`NNUE_FILE_SIZE` bytes).
    ///
    /// Each field is cut from the payload at its place, then decoded from groups of one, two or
    /// four bytes: no offset runs from one value to the next, and no value is checked against
    /// the payload's length. Reading every value through one offset checked against that
    /// length is what kept LLVM's full unrolling at opt-level 3 on RISC-V from ever
    /// finishing: once the small loops were unrolled, each later loop had dozens of checks of
    /// that offset, carried through all the loops before it, against the same unknown length,
    /// and the trip count of each of its exits was worked out by reasoning over all of them,
    /// back from loop to loop.
    fn from_payload(data: &[u8]) -> Box<NNUEParams> {
        debug_assert_eq!(data.len(), NNUE_FILE_SIZE);
        let mut p = NNUEParams::zeroed_box();
        let mut rest = data;
        for field in p.fields() {
            let (bytes, tail) = rest.split_at(field.file_len());
            field.decode(bytes);
            rest = tail;
        }
        debug_assert!(rest.is_empty());
        p
    }

    /// Reads a payload (`NNUE_FILE_SIZE` bytes) from `reader` straight into new weights, a few
    /// kilobytes at a time, and returns them with the payload's digest
    /// ([`integrity::fnv1a64`]): no copy of the whole payload is ever held.
    fn read_payload(reader: &mut impl std::io::Read) -> std::io::Result<(Box<NNUEParams>, u64)> {
        let mut p = NNUEParams::zeroed_box();
        let mut digest = integrity::Fnv1a64::new();
        let mut buf = [0u8; READ_CHUNK];
        let mut read = 0;
        for field in p.fields() {
            let mut rest = Some(field);
            while let Some(field) = rest {
                let (part, tail) = field.split_front(READ_CHUNK);
                let bytes = &mut buf[..part.file_len()];
                debug_assert!(!bytes.is_empty());
                reader.read_exact(bytes)?;
                digest.update(bytes);
                part.decode(bytes);
                read += bytes.len();
                rest = tail;
            }
        }
        debug_assert_eq!(read, NNUE_FILE_SIZE);
        Ok((p, digest.value()))
    }

    /// The file of these weights: the payload, then the integrity footer.
    pub fn to_file(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(NNUE_FILE_SIZE + integrity::FOOTER_SIZE);
        let i8s = |out: &mut Vec<u8>, v: &[i8]| out.extend(v.iter().map(|&x| x as u8));
        let i16s =
            |out: &mut Vec<u8>, v: &[i16]| v.iter().for_each(|x| out.extend(x.to_le_bytes()));
        let i32s =
            |out: &mut Vec<u8>, v: &[i32]| v.iter().for_each(|x| out.extend(x.to_le_bytes()));
        self.ft_weights.iter().for_each(|row| i8s(&mut out, row));
        i16s(&mut out, &self.ft_biases);
        for stack in &self.l1_weights {
            stack.iter().for_each(|g| i8s(&mut out, g));
        }
        self.l1_biases.iter().for_each(|b| i32s(&mut out, b));
        for stack in &self.l2_weights {
            stack.iter().for_each(|g| i8s(&mut out, g));
        }
        self.l2_biases.iter().for_each(|b| i32s(&mut out, b));
        self.l3_weights_a.iter().for_each(|w| i8s(&mut out, w));
        self.l3_weights_h.iter().for_each(|w| i32s(&mut out, w));
        i32s(&mut out, &self.l3_biases);
        i32s(&mut out, &self.meta);
        debug_assert_eq!(out.len(), NNUE_FILE_SIZE);
        let footer = integrity::footer(&out);
        out.extend_from_slice(&footer);
        out
    }

    /// Weights drawn at random, small enough that no sum overflows: a network that plays
    /// nothing, but evaluates as fast as a trained one, to measure speed before any training.
    /// The only cost that depends on the values is L1, which skips the groups of four zero
    /// inputs: the biases of the feature transformer are set so that about 60% of the
    /// groups are not zero, as with T7 in search (146 to 160 of 256, `stats` build).
    pub fn random(seed: u64) -> Box<NNUEParams> {
        let mut state = seed | 1;
        let mut next = move |range: i32| -> i32 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % (2 * range as u64 + 1)) as i32 - range
        };
        let mut p = NNUEParams::zeroed_box();
        for row in p.ft_weights.iter_mut() {
            row.iter_mut().for_each(|w| *w = next(4) as i8);
        }
        // Spread evenly over -48..=80 rather than drawn: the density then varies by ±0.02
        // from one seed to the next instead of ±0.1.
        for (i, b) in p.ft_biases.iter_mut().enumerate() {
            *b = 16 + ((i * 53) % 129) as i16 - 64;
        }
        for stack in p.l1_weights.iter_mut() {
            stack.iter_mut().flatten().for_each(|w| *w = next(16) as i8);
        }
        p.l1_biases
            .iter_mut()
            .flatten()
            .for_each(|b| *b = next(1000));
        for stack in p.l2_weights.iter_mut() {
            stack.iter_mut().flatten().for_each(|w| *w = next(16) as i8);
        }
        p.l2_biases
            .iter_mut()
            .flatten()
            .for_each(|b| *b = next(1000));
        p.l3_weights_a
            .iter_mut()
            .flatten()
            .for_each(|w| *w = next(8) as i8);
        p.l3_weights_h
            .iter_mut()
            .flatten()
            .for_each(|w| *w = next(8));
        p.l3_biases.iter_mut().for_each(|b| *b = next(1000));
        p.meta[0] = NETWORK_SCALE;
        p
    }
}

/// Bytes read at a time when a network is read from a file: a few sectors of an SD card.
const READ_CHUNK: usize = 4096;

/// A field of the weights (or a run of one), as the flat values the file holds for it,
/// little-endian.
enum Field<'a> {
    I8(&'a mut [i8]),
    I16(&'a mut [i16]),
    I32(&'a mut [i32]),
}

impl<'a> Field<'a> {
    /// Its bytes in the file.
    fn file_len(&self) -> usize {
        match self {
            Field::I8(v) => v.len(),
            Field::I16(v) => 2 * v.len(),
            Field::I32(v) => 4 * v.len(),
        }
    }

    /// Its values from their `file_len()` bytes.
    fn decode(self, bytes: &[u8]) {
        debug_assert_eq!(bytes.len(), self.file_len());
        match self {
            Field::I8(v) => {
                for (o, &b) in v.iter_mut().zip(bytes) {
                    *o = b as i8;
                }
            }
            Field::I16(v) => {
                for (o, b) in v.iter_mut().zip(bytes.as_chunks::<2>().0) {
                    *o = i16::from_le_bytes(*b);
                }
            }
            Field::I32(v) => {
                for (o, b) in v.iter_mut().zip(bytes.as_chunks::<4>().0) {
                    *o = i32::from_le_bytes(*b);
                }
            }
        }
    }

    /// Its first values, `max_bytes` of the file at most, and the rest if any.
    fn split_front(self, max_bytes: usize) -> (Field<'a>, Option<Field<'a>>) {
        fn cut<T>(v: &mut [T], n: usize) -> (&mut [T], Option<&mut [T]>) {
            debug_assert!(n > 0);
            if v.len() <= n {
                (v, None)
            } else {
                let (front, rest) = v.split_at_mut(n);
                (front, Some(rest))
            }
        }
        match self {
            Field::I8(v) => {
                let (front, rest) = cut(v, max_bytes);
                (Field::I8(front), rest.map(Field::I8))
            }
            Field::I16(v) => {
                let (front, rest) = cut(v, max_bytes / 2);
                (Field::I16(front), rest.map(Field::I16))
            }
            Field::I32(v) => {
                let (front, rest) = cut(v, max_bytes / 4);
                (Field::I32(front), rest.map(Field::I32))
            }
        }
    }
}

// ============================================================
// The network in service
// ============================================================

/// The network every search evaluates with; null until one is loaded. A network replaced
/// is never freed: a search on another thread may still be reading it.
static PARAMS: AtomicPtr<NNUEParams> = AtomicPtr::new(std::ptr::null_mut());

/// The file the network in service came from.
static LOADED_FROM: Mutex<Option<String>> = Mutex::new(None);

/// Whether a network is loaded.
pub fn has_network() -> bool {
    !PARAMS.load(Ordering::Acquire).is_null()
}

/// The network in service. Only once [`has_network`]: there is no stand-in.
pub fn params() -> &'static NNUEParams {
    let ptr = PARAMS.load(Ordering::Acquire);
    assert!(
        !ptr.is_null(),
        "the P4-B network is used before one is loaded"
    );
    // SAFETY: a non-null pointer here comes from `Box::into_raw` in `install`, and is
    // never freed.
    unsafe { &*ptr }
}

/// Puts `params` in service.
pub fn install(params: Box<NNUEParams>) {
    // The previous one is leaked on purpose (see `PARAMS`).
    PARAMS.swap(Box::into_raw(params), Ordering::AcqRel);
}

/// Loads a network from its file's bytes, footer included, and puts it in service.
pub fn load_from_bytes(data: &[u8]) -> Result<(), String> {
    integrity::verify(data)?;
    let params = NNUEParams::from_payload(&data[..NNUE_FILE_SIZE]);
    if !SCALE_RANGE.contains(&params.meta[0]) {
        return Err(format!("output scale {} out of range", params.meta[0]));
    }
    install(params);
    *LOADED_FROM.lock().unwrap_or_else(|e| e.into_inner()) = None;
    Ok(())
}

/// Loads a network from a file and puts it in service. The file is read in parts straight
/// into the weights ([`read_file`]): loading takes the network's size and a few kilobytes,
/// never a second copy of the file.
pub fn load_from_file(path: &str) -> Result<(), String> {
    install(read_file(path)?);
    *LOADED_FROM.lock().unwrap_or_else(|e| e.into_inner()) = Some(path.to_string());
    Ok(())
}

/// The weights of the network file at `path`, checked as [`load_from_bytes`] checks a file in
/// memory, with the same messages: the footer first (a footer, P4-B's architecture, the size),
/// before any weight is read; then the payload's digest, computed as its parts go by; then the
/// output scale. A file refused at any step leaves nothing behind, the weights read so far
/// being dropped: only weights that passed every check are ever put in service.
fn read_file(path: &str) -> Result<Box<NNUEParams>, String> {
    use std::io::{Read, Seek, SeekFrom};
    let failed = |e: std::io::Error| format!("Failed to read {path}: {e}");
    let mut file = std::fs::File::open(path).map_err(failed)?;
    let len = file.metadata().map_err(failed)?.len();
    // A file too short to hold a footer keeps these zeroes, which are not one.
    let mut footer = [0u8; integrity::FOOTER_SIZE];
    if len >= integrity::FOOTER_SIZE as u64 {
        file.seek(SeekFrom::End(-(integrity::FOOTER_SIZE as i64)))
            .map_err(failed)?;
        file.read_exact(&mut footer).map_err(failed)?;
        file.seek(SeekFrom::Start(0)).map_err(failed)?;
    }
    let declared = integrity::check_footer(len, &footer)?;
    let (params, digest) = NNUEParams::read_payload(&mut file).map_err(failed)?;
    integrity::check_digest(declared, digest)?;
    if !SCALE_RANGE.contains(&params.meta[0]) {
        return Err(format!("output scale {} out of range", params.meta[0]));
    }
    Ok(params)
}

/// Whether the network in service came from the file `path`.
pub fn is_loaded_from(path: &str) -> bool {
    LOADED_FROM
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_deref()
        == Some(path)
}

/// Back to the network built into the binary: P4-B has none, so nothing changes.
pub fn load_internal() -> bool {
    false
}

/// Sharing one copy of the weights between engine processes: not with P4-B.
pub fn set_shared(enabled: bool) -> Result<(), String> {
    if enabled {
        Err(String::from("not available with the P4-B network"))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_network_survives_its_file() {
        let p = NNUEParams::random(7);
        let file = p.to_file();
        assert_eq!(file.len(), NNUE_FILE_SIZE + integrity::FOOTER_SIZE);
        integrity::verify(&file).expect("its own footer");
        let back = NNUEParams::from_payload(&file[..NNUE_FILE_SIZE]);
        assert_eq!(back.to_file(), file);
        assert_eq!(back.output_scale(), NETWORK_SCALE);
        // One byte changed: refused.
        let mut bad = file.clone();
        bad[1234] ^= 1;
        assert!(integrity::verify(&bad).is_err());
    }

    /// A file of `bytes` in the temporary folder, removed when dropped.
    struct TempFile(std::path::PathBuf);

    impl TempFile {
        fn new(name: &str, bytes: &[u8]) -> TempFile {
            let name = format!("gaia-p4b-{name}-{}.bin", std::process::id());
            let path = std::env::temp_dir().join(name);
            std::fs::write(&path, bytes).expect("a temporary file");
            TempFile(path)
        }

        fn path(&self) -> &str {
            self.0.to_str().expect("a UTF-8 path")
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// A file read in a stream gives the weights of its bytes, and the digest of its payload.
    #[test]
    fn a_file_streams_into_the_weights_of_its_bytes() {
        let file = NNUEParams::random(11).to_file();
        let temp = TempFile::new("stream", &file);
        let streamed = read_file(temp.path()).expect("a good file");
        assert_eq!(streamed.to_file(), file);
        let (in_parts, digest) = NNUEParams::read_payload(&mut &file[..]).expect("a payload");
        assert_eq!(in_parts.to_file(), file);
        assert_eq!(digest, integrity::fnv1a64(&file[..NNUE_FILE_SIZE]));
    }

    /// Every file refused in memory is refused in a stream, for the same reason.
    #[test]
    fn a_stream_refuses_what_memory_refuses() {
        let file = NNUEParams::random(13).to_file();
        let changed = |at: usize, bits: u8| {
            let mut bytes = file.clone();
            bytes[at] ^= bits;
            bytes
        };
        let mut longer = file.clone();
        longer.insert(100, 0);
        let mut shorter = file.clone();
        shorter.remove(100);
        let mut scale = NNUEParams::random(13);
        scale.meta[0] = 0;
        let cases = [
            ("empty", Vec::new()),
            ("shorter than a footer", file[file.len() - 10..].to_vec()),
            ("a footer alone", file[NNUE_FILE_SIZE..].to_vec()),
            ("no magic", changed(file.len() - 1, 1)),
            ("another architecture", changed(NNUE_FILE_SIZE, 1)),
            ("one byte more", longer),
            ("one byte less", shorter),
            ("first byte", changed(0, 0x40)),
            ("a byte inside", changed(1234, 0x40)),
            (
                "last byte of the payload",
                changed(NNUE_FILE_SIZE - 1, 0x40),
            ),
            ("declared digest", changed(NNUE_FILE_SIZE + 4, 1)),
            // Its own footer, but an output scale out of range.
            ("output scale", scale.to_file()),
        ];
        for (n, (name, bytes)) in cases.iter().enumerate() {
            let temp = TempFile::new(&format!("refused-{n}"), bytes);
            // Refused in memory: nothing is put in service.
            let in_memory = load_from_bytes(bytes).expect_err(name);
            assert_eq!(read_file(temp.path()).err(), Some(in_memory), "{name}");
        }
    }
}
