//! [Transposition table](https://www.chessprogramming.org/Transposition_Table) —
//! hash-indexed cache of search results.
//!
//! Each cluster is 32 bytes (cache-line friendly) containing 3 entries of 10 bytes
//! each plus 2 bytes padding. Indexed via Lemire fast-modulo reduction.
//! Replacement policy: same-key or empty first, then lowest quality (depth less the
//! weight of the entry's age).
//!
//! Thread-safe for Lazy SMP: every thread reads and writes the shared table at once,
//! without a lock. Each field of an entry is an atomic, read and written `Relaxed`,
//! one field at a time: the semantics of the usual lockless table (a field written
//! separately, nothing spilling onto a neighbour), with defined behaviour where
//! ordinary racing accesses would not have any in Rust. An entry read while another
//! thread writes it can mix two writes; the 16-bit verification key and the checks of
//! its readers catch that. On x86 and ARM a `Relaxed` access of this size is the
//! plain load or store it replaces.

use std::sync::atomic::{AtomicI8, AtomicI16, AtomicU8, AtomicU16, Ordering};

use crate::largemem::LargeMem;

#[cfg(test)]
use crate::types::is_mate_score;
use crate::types::{
    Move, SCORE_MATE, SCORE_MATE_IN_MAX, SCORE_NONE, SCORE_TB_WIN, SCORE_TB_WIN_IN_MAX, is_decisive,
};

/// Depth of an entry that holds an evaluation alone, below any searched depth (the
/// quiescence writes depth 0): such an entry is the first replaced in its cluster.
pub const DEPTH_EVAL_ONLY: i32 = -2;

/// TT entry bound type.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Bound {
    None = 0,
    Exact = 1,
    Lower = 2, // beta cutoff (fail-high)
    Upper = 3, // fail-low
}

/// A copy of a TT entry (10 bytes), read out of the table or about to be written.
#[derive(Clone, Copy)]
#[repr(C)]
struct TTEntry {
    key: u16,   // verification key (lower 16 bits of hash)
    mv: u16,    // best move (raw u16)
    score: i16, // search score (mate-adjusted for storage)
    eval: i16,  // static evaluation
    depth: i8,  // search depth
    flags: u8,  // bits 0-1: Bound, bits 3-7: age
}

impl TTEntry {
    #[inline]
    fn bound(&self) -> Bound {
        match self.flags & 3 {
            1 => Bound::Exact,
            2 => Bound::Lower,
            3 => Bound::Upper,
            _ => Bound::None,
        }
    }

    #[inline]
    fn pv(&self) -> bool {
        self.flags & 4 != 0
    }

    #[inline]
    fn age(&self) -> u8 {
        self.flags >> 3
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.depth == 0 && self.key == 0
    }
}

/// An entry as it lives in the shared table: the layout of [`TTEntry`], each field an
/// atomic of the same size. All zeros is the empty entry.
#[repr(C)]
struct AtomicEntry {
    key: AtomicU16,
    mv: AtomicU16,
    score: AtomicI16,
    eval: AtomicI16,
    depth: AtomicI8,
    flags: AtomicU8,
}

impl AtomicEntry {
    #[cfg(test)]
    const EMPTY: AtomicEntry = AtomicEntry {
        key: AtomicU16::new(0),
        mv: AtomicU16::new(0),
        score: AtomicI16::new(0),
        eval: AtomicI16::new(0),
        depth: AtomicI8::new(0),
        flags: AtomicU8::new(0),
    };

    /// A copy of the entry, field by field. Fields written by another thread in the
    /// meantime may come from different writes.
    #[inline]
    fn load(&self) -> TTEntry {
        TTEntry {
            key: self.key.load(Ordering::Relaxed),
            mv: self.mv.load(Ordering::Relaxed),
            score: self.score.load(Ordering::Relaxed),
            eval: self.eval.load(Ordering::Relaxed),
            depth: self.depth.load(Ordering::Relaxed),
            flags: self.flags.load(Ordering::Relaxed),
        }
    }
}

/// A 32-byte aligned cluster of 3 TT entries (30 bytes + 2 padding).
#[repr(C, align(32))]
struct Cluster {
    entries: [AtomicEntry; 3],
    _padding: [u8; 2],
}

impl Cluster {
    /// The empty cluster: all zero bytes, which is what fresh table memory holds.
    #[cfg(test)]
    const EMPTY: Cluster = Cluster {
        entries: [AtomicEntry::EMPTY; 3],
        _padding: [0; 2],
    };
}

// Compile-time size/alignment checks
const _: () = assert!(
    std::mem::size_of::<TTEntry>() == 10,
    "TTEntry must be 10 bytes"
);
const _: () = assert!(
    std::mem::size_of::<AtomicEntry>() == 10 && std::mem::align_of::<AtomicEntry>() == 2,
    "AtomicEntry must have the layout of TTEntry"
);
const _: () = assert!(
    std::mem::size_of::<Cluster>() == 32,
    "Cluster must be 32 bytes"
);
const _: () = assert!(
    std::mem::align_of::<Cluster>() == 32,
    "Cluster must be 32-byte aligned"
);

const AGE_CYCLE: u8 = 32;
const AGE_MASK: u8 = 31;

/// Default TT size in megabytes.
const DEFAULT_SIZE_MB: usize = 16;

/// Data returned from a successful TT probe.
pub struct TTHit {
    pub mv: Move,
    pub score: i32,
    pub eval: i32,
    pub depth: i32,
    pub bound: Bound,
    pub pv: bool,
    /// The slot it was read from, cluster * 3 + entry (statistics only).
    #[cfg(feature = "stats")]
    pub slot: usize,
}

/// The transposition table.
///
/// Thread-safe for Lazy SMP: every field is an atomic, so threads read and write it
/// concurrently with defined behaviour; the 16-bit key rejects most entries mixed by
/// two writes.
///
/// The clusters live on large pages, straight from the operating system: a fresh
/// table is all zeros, which is the empty cluster, and each page is placed on the
/// memory node of the thread that first writes it. The thread pool clears a new table
/// in parallel so that every node holds its share. Windows large pages are the
/// exception: committed at allocation, the whole table lands on the node of the
/// thread that sized it, and the clear moves nothing.
pub struct TT {
    mem: LargeMem,
    /// Clusters in `mem`.
    len: usize,
    age: AtomicU8,
    /// The full key and the writer of every slot (statistics only, see `ttstat`).
    #[cfg(feature = "stats")]
    shadow: crate::ttstat::Shadow,
}

// SAFETY: during a search the clusters are only reached through shared references to
// their atomic fields. The only non-atomic writes are the clears (`clear_part`, the
// fresh allocation), made while no search runs.
unsafe impl Sync for TT {}

/// Clusters in a table of `mb` megabytes.
fn clusters_for(mb: usize) -> usize {
    (mb * 1024 * 1024 / std::mem::size_of::<Cluster>()).max(1)
}

impl TT {
    /// Create a new TT with the given size in megabytes.
    pub fn new(mb: usize) -> TT {
        let len = clusters_for(mb);
        TT {
            mem: LargeMem::zeroed(len * std::mem::size_of::<Cluster>(), false),
            len,
            age: AtomicU8::new(0),
            #[cfg(feature = "stats")]
            shadow: crate::ttstat::Shadow::new(len * 3),
        }
    }

    /// Resize the TT to the given size in megabytes. Clears all entries.
    /// Must only be called when no search is running.
    pub fn resize(&mut self, mb: usize) {
        self.reallocate(mb, false);
    }

    /// Replace the table with a fresh one of `mb` megabytes, all empty and not yet
    /// touched. `giga_pages` asks for 1 GiB pages. The old table is released first, so
    /// the two never coexist. Must only be called when no search is running.
    pub fn reallocate(&mut self, mb: usize, giga_pages: bool) {
        let len = clusters_for(mb);
        self.mem = LargeMem::zeroed(1, false);
        self.mem = LargeMem::zeroed(len * std::mem::size_of::<Cluster>(), giga_pages);
        self.len = len;
        *self.age.get_mut() = 0;
        #[cfg(feature = "stats")]
        {
            self.shadow = crate::ttstat::Shadow::new(len * 3);
        }
    }

    /// Size in megabytes.
    pub fn size_mb(&self) -> usize {
        self.len * std::mem::size_of::<Cluster>() / (1024 * 1024)
    }

    pub fn backing(&self) -> crate::largemem::Backing {
        self.mem.backing()
    }

    /// Clear all entries and reset age.
    /// Must only be called when no search is running.
    pub fn clear(&mut self) {
        self.clear_part(0, 1);
        *self.age.get_mut() = 0;
    }

    /// Empty the `part`-th of `parts` contiguous slices of the table, so that several
    /// threads clear it together, each its own slice. Must only be called when no
    /// search is running; the age is reset by [`TT::reset_age`].
    pub fn clear_part(&self, part: usize, parts: usize) {
        debug_assert!(part < parts, "TT::clear_part: part {part} of {parts}");
        let stride = self.len / parts;
        let start = stride * part;
        let end = if part + 1 == parts {
            self.len
        } else {
            start + stride
        };
        // SAFETY: the range lies within the table, and callers clear disjoint slices
        // while no search reads them. An all-zero cluster is the empty cluster.
        unsafe { std::ptr::write_bytes(self.cluster_ptr(start), 0, end - start) };
        #[cfg(feature = "stats")]
        self.shadow.clear(start * 3, end * 3);
    }

    /// Reset the age counter (with a full clear).
    pub fn reset_age(&mut self) {
        *self.age.get_mut() = 0;
    }

    #[inline]
    fn cluster_ptr(&self, idx: usize) -> *mut Cluster {
        debug_assert!(idx <= self.len, "TT: cluster {idx} out of {}", self.len);
        // SAFETY: within (or one past) the allocation.
        unsafe { self.mem.as_ptr().cast::<Cluster>().add(idx) }
    }

    /// Increment the age counter (called at the start of each new search).
    pub fn new_search(&self) {
        let old = self.age.load(Ordering::Relaxed);
        self.age.store((old + 1) & AGE_MASK, Ordering::Relaxed);
    }

    /// Prefetch the TT cluster for the given key into L1 cache.
    #[inline]
    // The argument is only read where there is an instruction to read it for.
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
    pub fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            let idx = self.index(key);
            let ptr = self.cluster_ptr(idx) as *const i8;
            _mm_prefetch::<{ _MM_HINT_T0 }>(ptr);
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let idx = self.index(key);
            let ptr = self.cluster_ptr(idx) as *const u8;
            std::arch::asm!("prfm pldl1keep, [{ptr}]", ptr = in(reg) ptr);
        }
    }

    /// Probe the TT for the given hash key.
    /// Returns `Some(TTHit)` if an entry with a matching key is found.
    /// `ply` is the current search ply (for mate score adjustment).
    /// `halfmove_clock` is used to downgrade unreachable mate scores (GHI fix).
    pub fn probe(&self, key: u64, ply: i32, halfmove_clock: u8) -> Option<TTHit> {
        debug_assert!((0..256).contains(&ply), "TT probe: ply {} OOB", ply);
        // SAFETY: Racy reads are acceptable; key16 verification catches corruption.
        // SAFETY: within the table; the fields are atomics, shared freely.
        let cluster = unsafe { &*self.cluster_ptr(self.index(key)) };
        let verify = verification_key(key);

        for slot in &cluster.entries {
            // The key first: most slots belong to another position, and each field
            // read is an atomic load the compiler cannot merge with its neighbours.
            if slot.key.load(Ordering::Relaxed) != verify {
                continue;
            }
            // Then one copy, read once: another thread may be writing this slot, and
            // the fields of a hit must at least come from a single read of each.
            let entry = slot.load();
            if entry.key == verify && !entry.is_empty() {
                let bound = entry.bound();
                // An eval-only entry has no score: SCORE_NONE must come back as it went
                // in, not through the mate adjustment that would make it a won score.
                let score = if bound == Bound::None {
                    SCORE_NONE
                } else {
                    score_from_tt(entry.score as i32, ply, halfmove_clock)
                };
                return Some(TTHit {
                    mv: Move(entry.mv),
                    score,
                    eval: entry.eval as i32,
                    depth: entry.depth as i32,
                    bound,
                    pv: entry.pv(),
                    #[cfg(feature = "stats")]
                    slot: self.index(key) * 3
                        + cluster.entries.iter().position(|e| std::ptr::eq(e, slot)).unwrap_or(0),
                });
            }
        }
        None
    }

    /// Store a search result in the TT.
    /// Thread-safe: uses interior mutability for lockless concurrent writes.
    ///
    /// `Bound::None` stores an evaluation alone: `score` is then `SCORE_NONE`, read back
    /// as such, and the entry can neither cut nor bound anything.
    #[allow(clippy::too_many_arguments)]
    pub fn store(
        &self,
        key: u64,
        depth: i32,
        eval: i32,
        score: i32,
        bound: Bound,
        mv: Move,
        ply: i32,
        pv: bool,
    ) {
        debug_assert!((0..256).contains(&ply), "TT store: ply {} OOB", ply);
        debug_assert!(
            (bound == Bound::None) == (score == SCORE_NONE),
            "TT store: bound {:?} with score {}",
            bound,
            score
        );
        debug_assert!(
            score == SCORE_NONE || score.abs() <= SCORE_MATE_IN_MAX + 512,
            "TT store: score {} too large",
            score
        );
        debug_assert!(
            (-5..=i8::MAX as i32).contains(&depth),
            "TT store: depth {} OOB",
            depth
        );
        debug_assert!(
            mv == Move::NONE || (mv.from_sq().0 < 64 && mv.to_sq().0 < 64),
            "TT store: move squares OOB from={} to={}",
            mv.from_sq().0,
            mv.to_sq().0
        );
        let idx = self.index(key);
        // SAFETY: within the table; the fields are atomics, shared freely.
        let cluster = unsafe { &*self.cluster_ptr(idx) };
        let verify = verification_key(key);
        let tt_age = self.age.load(Ordering::Relaxed);
        // The cluster as the write finds it, for the statistics.
        #[cfg(feature = "stats")]
        let before: [TTEntry; 3] = std::array::from_fn(|i| cluster.entries[i].load());
        #[cfg(feature = "stats")]
        let stat = |r: usize, outcome: StoreOutcome| {
            self.store_stat(key, idx, r, &before, tt_age, depth, bound, mv, pv, outcome)
        };

        // Find the best replacement slot, reading only what the choice needs.
        let mut replace_idx = 0usize;
        let mut lowest_quality = i32::MAX;

        for (i, slot) in cluster.entries.iter().enumerate() {
            let key = slot.key.load(Ordering::Relaxed);
            let depth = slot.depth.load(Ordering::Relaxed);
            // Exact key match or empty slot: use immediately
            if key == verify || (depth == 0 && key == 0) {
                replace_idx = i;
                break;
            }

            // Otherwise pick the lowest-quality entry
            let age = slot.flags.load(Ordering::Relaxed) >> 3;
            let relative_age = ((AGE_CYCLE + tt_age - age) & AGE_MASK) as i32;
            // One search of age costs an entry `TT_AGE_WEIGHT` plies of depth: at 6, an
            // entry of the previous search loses to one of this search six plies shallower.
            let quality = depth as i32 - crate::tune::TT_AGE_WEIGHT() * relative_age;
            if quality < lowest_quality {
                lowest_quality = quality;
                replace_idx = i;
            }
        }

        let slot = &cluster.entries[replace_idx];
        let entry = slot.load();

        // An evaluation alone adds nothing to an entry of the same position, which
        // already holds one beside its score.
        if bound == Bound::None && entry.key == verify && !entry.is_empty() {
            #[cfg(feature = "stats")]
            stat(replace_idx, StoreOutcome::EvalIgnored);
            return;
        }

        // Preserve existing move if we don't have a new one and key matches
        if mv != Move::NONE || entry.key != verify {
            slot.mv.store(mv.0, Ordering::Relaxed);
        }

        // Only overwrite data if the new entry is valuable enough.
        // This prevents shallow qsearch entries from destroying deep alpha-beta entries.
        if bound == Bound::Exact
            || entry.key != verify
            || depth + crate::tune::TT_REPLACE_PV_BONUS() * (pv as i32)
                > entry.depth as i32 - crate::tune::TT_REPLACE_OFFSET()
            || entry.age() != tt_age
        {
            slot.key.store(verify, Ordering::Relaxed);
            let stored = if score == SCORE_NONE {
                SCORE_NONE as i16
            } else {
                score_to_tt(score, ply) as i16
            };
            slot.score.store(stored, Ordering::Relaxed);
            // Saturated: an evaluation, or SCORE_NONE, always fits; nothing wraps.
            let eval = eval.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            slot.eval.store(eval, Ordering::Relaxed);
            // Saturated, never wrapped: 128 read back as -128 would be the
            // shallowest entry in the table instead of the deepest.
            slot.depth.store(depth.clamp(i8::MIN as i32, i8::MAX as i32) as i8, Ordering::Relaxed);
            let flags = (bound as u8) | ((pv as u8) << 2) | (tt_age << 3);
            slot.flags.store(flags, Ordering::Relaxed);
            #[cfg(feature = "stats")]
            stat(replace_idx, StoreOutcome::Rewritten);
        } else if entry.depth >= 5
            && entry.bound() != Bound::Exact
            && is_decisive(entry.score as i32)
        {
            // Secondary aging: a deep bound on a mate or tablebase score that keeps
            // turning shallower writes away loses a ply each time, so that a proof
            // found nearer the root, or a shorter mate, can take its place instead
            // of being refused for ever by the depth of a stale bound.
            slot.depth.store(entry.depth - 1, Ordering::Relaxed);
            #[cfg(feature = "stats")]
            stat(replace_idx, StoreOutcome::Refused { aged: true });
        } else {
            #[cfg(feature = "stats")]
            stat(replace_idx, StoreOutcome::Refused { aged: false });
        }
    }

    /// The age of the current search (statistics only).
    #[cfg(feature = "stats")]
    pub fn stat_age(&self) -> u8 {
        self.age.load(Ordering::Relaxed)
    }

    /// The shadow of the table (statistics only).
    #[cfg(feature = "stats")]
    pub fn stat_shadow(&self) -> &crate::ttstat::Shadow {
        &self.shadow
    }

    /// Every slot of the table, as the search left it (statistics only).
    #[cfg(feature = "stats")]
    pub fn stat_scan(&self) -> crate::ttstat::Scan {
        let mut scan = crate::ttstat::Scan::default();
        let age = self.age.load(Ordering::Relaxed);
        for c in 0..self.len {
            // SAFETY: within the table; the fields are atomics, shared freely.
            let cluster = unsafe { &*self.cluster_ptr(c) };
            for (i, slot) in cluster.entries.iter().enumerate() {
                let e = slot.load();
                let rel_age = (AGE_CYCLE + age - e.age()) & AGE_MASK;
                let meta = self.shadow.meta(c * 3 + i);
                scan.add(e.is_empty(), e.bound(), e.depth as i32, rel_age, e.pv(), meta);
            }
        }
        scan
    }

    /// Classifies one write for the statistics and keeps the shadow in step with the
    /// table: `r` is the slot of cluster `idx` the write chose, `before` the cluster as
    /// the write found it.
    #[cfg(feature = "stats")]
    #[allow(clippy::too_many_arguments)]
    fn store_stat(
        &self,
        key: u64,
        idx: usize,
        r: usize,
        before: &[TTEntry; 3],
        tt_age: u8,
        depth: i32,
        bound: Bound,
        mv: Move,
        pv: bool,
        outcome: StoreOutcome,
    ) {
        use crate::ttstat::{self as ts, C, inc};
        debug_assert!(r < 3 && idx < self.len);
        let meta = ts::take_origin();
        let origin = ts::meta_origin(meta);
        let verify = verification_key(key);
        let slot = idx * 3 + r;
        let e = &before[r];
        inc(&C.st_origin[origin as usize]);

        // How the slot was chosen: the first one holding the key or empty, else the victim.
        let choice = if e.is_empty() {
            1
        } else if e.key == verify {
            0
        } else {
            2
        };
        inc(&C.st_choice[choice]);
        let alias = choice == 0 && self.shadow.key(slot) != key;
        // `store` writes the move unless it has none for a slot holding its 16-bit key.
        let moved = mv != Move::NONE || e.key != verify;
        let class = match outcome {
            StoreOutcome::Rewritten => 0,
            StoreOutcome::EvalIgnored => 1,
            StoreOutcome::Refused { .. } if moved => 2,
            StoreOutcome::Refused { .. } => 3,
        };
        // (Single-threaded, a refusal is on the slot of its key; racing writers break that.)
        // Whose move the slot holds after the write. A rewrite without a move keeps the
        // move already there: another position's when the slot was an alias. A refused
        // write with a move puts it in the entry of the position the slot keeps.
        // (`foreign_after` is the state a rewrite leaves, read only when the data is written.)
        let foreign_after = if moved {
            false
        } else if alias {
            e.mv != 0
        } else {
            ts::meta_foreign_move(self.shadow.meta(slot))
        };
        if class == 0 && alias && !moved && e.mv != 0 {
            inc(&C.st_foreign[0]);
        }
        if class == 2 {
            if alias {
                inc(&C.st_foreign[1]);
            }
            self.shadow.set_foreign_move(slot, alias);
        }
        if alias {
            inc(&C.st_alias[class]);
        } else if choice == 0 {
            inc(&C.st_same[class]);
            if class == 0 {
                let clause = if bound == Bound::Exact {
                    0
                } else if e.key != verify {
                    1
                } else if depth + crate::tune::TT_REPLACE_PV_BONUS() * (pv as i32)
                    > e.depth as i32 - crate::tune::TT_REPLACE_OFFSET()
                {
                    2
                } else {
                    3
                };
                inc(&C.st_clause[clause]);
            }
            if class >= 2 {
                inc(&C.st_refused_origin[origin as usize]);
            }
        }
        if let StoreOutcome::Refused { aged: true } = outcome {
            inc(&C.st_aging[0]);
        }

        // The victim: what it was, how old, and whether it had been read.
        if choice == 2 {
            let rel_age = (AGE_CYCLE + tt_age - e.age()) & AGE_MASK;
            let k = ts::kind(e.bound(), e.depth as i32);
            let d = ts::depth_bin(e.bound(), e.depth as i32);
            let vmeta = self.shadow.meta(slot);
            let read = ts::meta_read(vmeta);
            let ever = ts::meta_ever(vmeta);
            if rel_age == 0 {
                inc(&C.st_vic_cur[k]);
                inc(&C.st_vic_dcur[d]);
                inc(&C.st_vic_rcur[read]);
                inc(&C.st_vic_ecur[ever]);
            } else {
                inc(&C.st_vic_old[k]);
                inc(&C.st_vic_dold[d]);
                inc(&C.st_vic_rold[read]);
                inc(&C.st_vic_eold[ever]);
            }
        }

        // A quiescence PV node writing its pv flag.
        if (origin == ts::O_STANDPAT || origin == ts::O_QS) && ts::meta_pv_node(meta) {
            inc(&C.pv_qs[0]);
            if class == 0 {
                inc(&C.pv_qs[1]);
                if choice == 0 && !alias {
                    if !e.pv() {
                        inc(&C.pv_qs[2]);
                    }
                } else {
                    inc(&C.pv_qs[3]);
                }
            }
        }

        // What the write found, for the quiescence telemetry.
        let qs_class = if alias {
            5
        } else if choice == 1 {
            0
        } else if choice == 2 {
            4
        } else if class != 0 {
            3
        } else if e.bound() == Bound::None || (e.depth as i32) <= 0 {
            1
        } else {
            2
        };
        crate::qsstat::set_last_store(qs_class);

        // The shadow follows the 16-bit key: written exactly when it is.
        if class == 0 {
            self.shadow.write(slot, key, meta, foreign_after);
        }
    }

    /// Returns hash table usage in permille (0-1000).
    pub fn hashfull(&self) -> usize {
        let sample = self.len.min(1000);
        let age = self.age.load(Ordering::Relaxed);
        let mut used = 0;
        for i in 0..sample {
            // SAFETY: within the table; the fields are atomics, shared freely.
            let cluster = unsafe { &*self.cluster_ptr(i) };
            for slot in &cluster.entries {
                let entry = slot.load();
                if !entry.is_empty() && entry.age() == age {
                    used += 1;
                }
            }
        }
        used * 1000 / (sample * 3)
    }

    /// Lemire fast-modulo index from hash key.
    #[inline]
    fn index(&self, key: u64) -> usize {
        ((key as u128).wrapping_mul(self.len as u128) >> 64) as usize
    }
}

impl Default for TT {
    fn default() -> Self {
        TT::new(DEFAULT_SIZE_MB)
    }
}

/// Extract the 16-bit verification key from a 64-bit hash.
#[inline]
fn verification_key(key: u64) -> u16 {
    key as u16
}

/// What a write did, for the statistics.
#[cfg(feature = "stats")]
#[derive(Clone, Copy)]
enum StoreOutcome {
    /// An evaluation alone, for a slot already holding the key: nothing written.
    EvalIgnored,
    /// The data was written.
    Rewritten,
    /// The data was refused (the move may still have been written); `aged` when the
    /// refusal took a ply off a deep decisive bound.
    Refused { aged: bool },
}

/// Adjust score for TT storage: convert mate/TB-from-root to mate/TB-from-position.
/// `is_win(v) ? v + ply : is_loss(v) ? v - ply : v`
/// where `is_win` catches both mate AND TB scores (>= SCORE_TB_WIN_IN_MAX).
#[inline]
fn score_to_tt(score: i32, ply: i32) -> i32 {
    debug_assert!(score != SCORE_NONE, "score_to_tt: SCORE_NONE");
    debug_assert!(
        score.abs() <= SCORE_MATE_IN_MAX + 512,
        "score_to_tt: score {} too large",
        score
    );
    let stored = if score >= SCORE_TB_WIN_IN_MAX {
        score + ply
    } else if score <= -SCORE_TB_WIN_IN_MAX {
        score - ply
    } else {
        score
    };
    // A mate is never nearer the root than the node that stores it: relative to the
    // node it is at most SCORE_MATE, which keeps it clear of SCORE_NONE (32 002).
    debug_assert!(
        stored.abs() <= SCORE_MATE,
        "score_to_tt: {score} at ply {ply} stores as {stored}"
    );
    stored
}

/// Adjust score from TT retrieval: convert mate/TB-from-position to mate/TB-from-root.
/// Also downgrades unreachable mate/TB scores when the halfmove clock is too high
/// ([Graph History Interaction](https://www.chessprogramming.org/Graph_History_Interaction) fix).
///
/// SCORE_NONE comes back unchanged. The table is written without locks, so a probe can
/// meet the score of an eval-only entry under the bound of the entry it replaced; taken
/// through the mate adjustment, 32 002 would read as a won score beyond any mate.
#[inline]
fn score_from_tt(score: i32, ply: i32, halfmove_clock: u8) -> i32 {
    if score == SCORE_NONE {
        return SCORE_NONE;
    }
    let moves_left = 100 - halfmove_clock as i32;
    if score >= SCORE_TB_WIN_IN_MAX {
        // Downgrade potentially false mate score (GHI fix)
        if score >= SCORE_MATE_IN_MAX && SCORE_MATE - score > moves_left {
            return SCORE_TB_WIN_IN_MAX - 1;
        }
        // Downgrade potentially false TB score (GHI fix)
        if SCORE_TB_WIN - score > moves_left {
            return SCORE_TB_WIN_IN_MAX - 1;
        }
        score - ply
    } else if score <= -SCORE_TB_WIN_IN_MAX {
        if score <= -SCORE_MATE_IN_MAX && SCORE_MATE + score > moves_left {
            return -(SCORE_TB_WIN_IN_MAX - 1);
        }
        if SCORE_TB_WIN + score > moves_left {
            return -(SCORE_TB_WIN_IN_MAX - 1);
        }
        score + ply
    } else {
        score
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn the_empty_cluster_is_all_zero_bytes() {
        let empty = Cluster::EMPTY;
        // SAFETY: a Cluster is plain bytes, read here as such.
        let bytes: [u8; 32] = unsafe { std::mem::transmute(empty) };
        assert!(bytes.iter().all(|&b| b == 0));
    }

    #[test]
    fn a_table_cleared_in_parts_is_empty() {
        let mut tt = TT::new(1);
        let key = 0x1234_5678_9abc_def0;
        tt.store(key, 5, 100, 150, Bound::Exact, Move::NONE, 0, false);
        assert!(tt.probe(key, 0, 0).is_some());
        for part in 0..3 {
            tt.clear_part(part, 3);
        }
        tt.reset_age();
        assert!(tt.probe(key, 0, 0).is_none());
    }
    use super::*;
    use crate::types::Square;

    #[test]
    fn test_tt_size() {
        assert_eq!(std::mem::size_of::<TTEntry>(), 10);
        assert_eq!(std::mem::size_of::<Cluster>(), 32);
        assert_eq!(std::mem::align_of::<Cluster>(), 32);
    }

    #[test]
    fn test_tt_store_probe() {
        let tt = TT::new(1); // 1 MB
        let key: u64 = 0xDEAD_BEEF_1234_5678;
        let mv = Move::new(Square::E2, Square::E4);

        tt.store(key, 5, 100, 150, Bound::Exact, mv, 0, false);

        let hit = tt.probe(key, 0, 0).expect("should find entry");
        assert_eq!(hit.mv, mv);
        assert_eq!(hit.score, 150);
        assert_eq!(hit.eval, 100);
        assert_eq!(hit.depth, 5);
        assert_eq!(hit.bound, Bound::Exact);
    }

    /// The deepest depth a search can reach is the deepest an entry can hold: it must
    /// come back as itself, not wrapped round to the shallowest entry in the table.
    #[test]
    fn the_deepest_search_depth_is_stored_as_itself() {
        let tt = TT::new(1);
        let key: u64 = 0x0123_4567_89AB_CDEF;
        let deepest = crate::types::MAX_PLY as i32 - 1;
        tt.store(key, deepest, 0, 0, Bound::Lower, Move::NONE, 0, false);
        assert_eq!(tt.probe(key, 0, 0).expect("stored").depth, deepest);
    }

    #[test]
    fn test_tt_miss() {
        let tt = TT::new(1);
        assert!(tt.probe(0x1234, 0, 0).is_none());
    }

    #[test]
    fn test_tt_mate_adjustment() {
        let tt = TT::new(1);
        let key: u64 = 0xAAAA_BBBB_CCCC_DDDD;
        let mv = Move::new(Square::E2, Square::E4);

        // Store, at ply 5, a mate delivered 3 plies further: ply 8 from the root.
        // (A mate nearer the root than the node itself cannot happen, and would be
        // stored as SCORE_MATE + 2 = SCORE_NONE.)
        let mate_score = SCORE_MATE - 8;
        tt.store(key, 10, 0, mate_score, Bound::Exact, mv, 5, false);

        // Probe at ply 5 should give back the original score
        let hit = tt.probe(key, 5, 0).unwrap();
        assert_eq!(hit.score, mate_score);

        // Probe at ply 2 should give a different (adjusted) score
        let hit2 = tt.probe(key, 2, 0).unwrap();
        assert_eq!(hit2.score, mate_score + 3); // closer to root = higher mate score
    }

    #[test]
    fn test_tt_clear() {
        let mut tt = TT::new(1);
        let key: u64 = 0x1111_2222_3333_4444;
        tt.store(key, 5, 0, 100, Bound::Lower, Move::NONE, 0, false);
        assert!(tt.probe(key, 0, 0).is_some());
        tt.clear();
        assert!(tt.probe(key, 0, 0).is_none());
    }

    #[test]
    fn test_tt_replacement() {
        let tt = TT::new(1);
        let key: u64 = 0x5555_6666_7777_8888;
        let mv1 = Move::new(Square::E2, Square::E4);
        let mv2 = Move::new(Square::D2, Square::D4);

        // Store then overwrite same key with deeper search
        tt.store(key, 3, 0, 50, Bound::Upper, mv1, 0, false);
        tt.store(key, 8, 0, 80, Bound::Exact, mv2, 0, true);

        let hit = tt.probe(key, 0, 0).unwrap();
        assert_eq!(hit.mv, mv2);
        assert_eq!(hit.depth, 8);
    }

    #[test]
    fn test_tt_mate_downgrade_high_halfmove() {
        // Mate in 8 moves = 16 half-moves. With hmc=88, 12 half-moves remain.
        // SCORE_MATE - 16 stored; distance 16 > 12 remaining → downgrade.
        let tt = TT::new(1);
        let key: u64 = 0xDEAD_0001;
        let mate_in_8 = SCORE_MATE - 16;
        tt.store(key, 20, 0, mate_in_8, Bound::Exact, Move::NONE, 0, false);
        let hit = tt.probe(key, 0, 88).unwrap();
        assert!(
            !is_mate_score(hit.score),
            "M8 with hmc=88 must be downgraded, got {}",
            hit.score
        );
        assert_eq!(hit.score, SCORE_TB_WIN_IN_MAX - 1);
    }

    #[test]
    fn test_tt_mate_no_downgrade_low_halfmove() {
        // Mate in 8 = 16 half-moves. With hmc=0, 100 half-moves remain.
        // 16 > 100 is FALSE → no downgrade.
        let tt = TT::new(1);
        let key: u64 = 0xDEAD_0002;
        let mate_in_8 = SCORE_MATE - 16;
        tt.store(key, 20, 0, mate_in_8, Bound::Exact, Move::NONE, 0, false);
        let hit = tt.probe(key, 0, 0).unwrap();
        assert!(
            is_mate_score(hit.score),
            "M8 with hmc=0 must NOT be downgraded, got {}",
            hit.score
        );
    }

    #[test]
    fn test_tt_mate_in_1_never_downgraded() {
        // Mate in 1 = 2 half-moves. With hmc=98, 2 half-moves remain.
        // 2 > 2 is FALSE → no downgrade.
        let tt = TT::new(1);
        let key: u64 = 0xDEAD_0003;
        let mate_in_1 = SCORE_MATE - 2;
        tt.store(key, 20, 0, mate_in_1, Bound::Exact, Move::NONE, 0, false);
        let hit = tt.probe(key, 0, 98).unwrap();
        assert!(
            is_mate_score(hit.score),
            "M1 with hmc=98 must NOT be downgraded, got {}",
            hit.score
        );
    }

    #[test]
    fn test_tt_mated_downgrade_high_halfmove() {
        // Negative side: mated-in-10 = 20 half-moves. With hmc=85, 15 remain.
        // 20 > 15 → downgrade.
        let tt = TT::new(1);
        let key: u64 = 0xDEAD_0004;
        let mated_in_10 = -(SCORE_MATE - 20);
        tt.store(key, 20, 0, mated_in_10, Bound::Exact, Move::NONE, 0, false);
        let hit = tt.probe(key, 0, 85).unwrap();
        assert!(
            !is_mate_score(hit.score),
            "Mated-in-10 with hmc=85 must be downgraded, got {}",
            hit.score
        );
        assert_eq!(hit.score, -(SCORE_TB_WIN_IN_MAX - 1));
    }

    /// An eval-only entry gives its evaluation back and no score, whatever the
    /// halfmove clock: SCORE_NONE taken through the mate adjustment would read as won.
    #[test]
    fn an_eval_only_entry_has_no_score() {
        let tt = TT::new(1);
        let key: u64 = 0xDEAD_0005;
        tt.store(
            key,
            DEPTH_EVAL_ONLY,
            123,
            SCORE_NONE,
            Bound::None,
            Move::NONE,
            7,
            true,
        );
        for hmc in [0, 60, 98] {
            let hit = tt.probe(key, 3, hmc).expect("stored");
            assert_eq!(hit.score, SCORE_NONE);
            assert_eq!(hit.bound, Bound::None);
            assert_eq!(hit.eval, 123);
            assert_eq!(hit.depth, DEPTH_EVAL_ONLY);
            assert_eq!(hit.mv, Move::NONE);
            assert!(hit.pv);
        }
    }

    /// SCORE_NONE survives the conversion at every ply and halfmove clock.
    #[test]
    fn no_score_stays_no_score() {
        for ply in 0..256 {
            for hmc in 0..=100u8 {
                assert_eq!(score_from_tt(SCORE_NONE, ply, hmc), SCORE_NONE);
            }
        }
    }

    /// A slot caught halfway through a write: the key and SCORE_NONE of an eval-only
    /// entry under the lower bound of the entry it replaces. The probe must not turn
    /// that score into a won one.
    #[test]
    fn a_torn_entry_never_reads_as_a_win() {
        let tt = TT::new(1);
        let key: u64 = 0xDEAD_0007;
        tt.store(key, 9, 40, 75, Bound::Lower, Move::NONE, 0, false);
        // SAFETY: within the table; the slot is written as a racing store would.
        let cluster = unsafe { &*tt.cluster_ptr(tt.index(key)) };
        let slot = cluster
            .entries
            .iter()
            .find(|e| e.load().key == verification_key(key))
            .expect("stored");
        slot.score.store(SCORE_NONE as i16, Ordering::Relaxed);
        for ply in [0, 5, 60] {
            let hit = tt.probe(key, ply, 0).expect("still found");
            assert_eq!(hit.bound, Bound::Lower);
            assert_eq!(hit.score, SCORE_NONE, "ply {ply}");
        }
    }

    /// Four threads storing and probing one small table at once: every hit they read,
    /// whatever writes it mixes, keeps the invariants its readers rely on.
    #[test]
    fn concurrent_stores_and_probes_keep_entries_readable() {
        let tt = TT::new(1);
        std::thread::scope(|s| {
            for t in 0..4u64 {
                let tt = &tt;
                s.spawn(move || {
                    let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ (t << 32);
                    for i in 0..200_000 {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        // Few keys, so that the threads keep meeting in the same slots.
                        let key = x % 4096;
                        if i % 3 == 0 {
                            tt.store(key, (x % 20) as i32, 50, (x % 600) as i32 - 300, Bound::Lower, Move::NONE, 3, false);
                        } else if let Some(hit) = tt.probe(key, 3, 0) {
                            assert!(hit.score == SCORE_NONE || hit.score.abs() <= SCORE_MATE);
                            assert!((-128..128).contains(&hit.depth));
                        }
                    }
                });
            }
        });
        assert!(tt.hashfull() > 0);
    }

    /// An eval-only write never replaces a searched entry of the same key.
    #[test]
    fn an_eval_only_write_keeps_a_searched_entry() {
        let tt = TT::new(1);
        let key: u64 = 0xDEAD_0006;
        let mv = Move::new(Square::E2, Square::E4);
        tt.store(key, 1, 40, 75, Bound::Lower, mv, 0, false);
        tt.store(
            key,
            DEPTH_EVAL_ONLY,
            40,
            SCORE_NONE,
            Bound::None,
            Move::NONE,
            0,
            true,
        );
        let hit = tt.probe(key, 0, 0).expect("stored");
        assert_eq!(
            (hit.score, hit.bound, hit.depth, hit.mv),
            (75, Bound::Lower, 1, mv)
        );
    }

    /// A deep mate bound that refuses a shallower write of its position loses a
    /// ply each time; an evaluation bound, or an exact mate, keeps its depth.
    #[test]
    fn a_refused_write_ages_a_deep_mate_bound() {
        let tt = TT::new(1);
        let (mate, plain, exact) = (0xDEAD_0007u64, 0xDEAD_0008u64, 0xDEAD_0009u64);
        tt.store(
            mate,
            10,
            0,
            SCORE_MATE - 7,
            Bound::Lower,
            Move::NONE,
            0,
            false,
        );
        tt.store(plain, 10, 0, 120, Bound::Lower, Move::NONE, 0, false);
        tt.store(
            exact,
            10,
            0,
            SCORE_MATE - 7,
            Bound::Exact,
            Move::NONE,
            0,
            false,
        );
        for key in [mate, plain, exact] {
            tt.store(key, 3, 0, 50, Bound::Upper, Move::NONE, 0, false);
            tt.store(key, 3, 0, 50, Bound::Upper, Move::NONE, 0, false);
        }
        assert_eq!(tt.probe(mate, 0, 0).expect("kept").depth, 8);
        assert_eq!(tt.probe(plain, 0, 0).expect("kept").depth, 10);
        assert_eq!(tt.probe(exact, 0, 0).expect("kept").depth, 10);
    }
}
