//! Move ordering data: [butterfly history](https://www.chessprogramming.org/History_Heuristic),
//! [capture history](https://www.chessprogramming.org/History_Heuristic#Capture_History),
//! [continuation history](https://www.chessprogramming.org/Continuation_History),
//! [countermove heuristic](https://www.chessprogramming.org/Countermove_Heuristic),
//! [killer moves](https://www.chessprogramming.org/Killer_Heuristic),
//! and [correction history](https://www.chessprogramming.org/Static_Evaluation_Correction_History).

use std::sync::atomic::{AtomicI16, Ordering};

use crate::types::{Color, MAX_PLY, Move, Piece, PieceType, Square};
use crate::largemem::{LargeBox, LargeMem};

/// The value a history table starts from, as the `i16` its entries hold: what a move
/// never tried is taken to be worth. `limit` is the bound of the table.
#[inline]
fn start_value(value: i32, limit: i32) -> i16 {
    debug_assert!(
        value.abs() <= limit && limit <= i16::MAX as i32,
        "history start value {value} beyond the bound {limit} of its table"
    );
    value as i16
}

/// Writes `value` over `len` entries from `first`. Zero is written as bytes, the way
/// a fresh table is.
///
/// # Safety
/// The `len` entries lie within one allocation and nothing reads or writes them
/// meanwhile.
#[inline]
unsafe fn fill_entries(first: *mut AtomicI16, len: usize, value: i16) {
    if value == 0 {
        unsafe { std::ptr::write_bytes(first, 0, len) };
    } else {
        // An `AtomicI16` has the layout of an `i16`.
        unsafe { std::slice::from_raw_parts_mut(first.cast::<i16>(), len) }.fill(value);
    }
}

/// Largest bound any move-ordering table may be given: values are stored as i16.
const MAX_HISTORY: i32 = 32000;

/// Gravity update towards `±max`: `val += bonus - val * |bonus| / max`, the bonus
/// first clamped to the table's bound.
#[inline(always)]
fn gravity(entry: &mut i16, bonus: i32, max: i32) {
    debug_assert!(
        max > 0 && max <= MAX_HISTORY,
        "history bound {max} outside (0, {MAX_HISTORY}]"
    );
    let bonus = bonus.clamp(-max, max);
    let val = *entry as i32;
    let new_val = val + bonus - val * bonus.abs() / max;
    *entry = new_val.clamp(-max, max) as i16;
}

/// Maximum correction history value for gravity formula.
pub const CORRHIST_LIMIT: i32 = 1024;

// Every table stores its clamped value as an i16.
const _: () = assert!(MAX_HISTORY <= i16::MAX as i32);
const _: () = assert!(CORRHIST_LIMIT <= i16::MAX as i32);

/// Entries per thread in the key-indexed correction history tables.
///
/// The scale of the reference engines, which is four times what this was. Sharing the
/// tables between threads (R03) quadrupled the distinct slots as a side effect and won
/// far more than sharing alone was expected to; this raises the base so the two effects
/// can be told apart, and so a single thread gets whatever the size is worth.
#[cfg(not(feature = "embedded"))]
const CORRHIST_SIZE: usize = 65536;
/// A small machine's (`embedded`): a quarter, 448 KiB for the seven tables of one thread.
#[cfg(feature = "embedded")]
const CORRHIST_SIZE: usize = 16384;

/// Threat-indexed butterfly history: `[color][from_threatened][to_threatened][from_sq * 64 + to_sq]`.
///
/// Conditions the butterfly history on whether the move's from/to squares are
/// attacked by the opponent. This captures escape (from threatened) and walking
/// into danger (to threatened) patterns.
///
/// Gravity-based updates keep values in `[-HIST_MAX_BUTTERFLY, HIST_MAX_BUTTERFLY]`.
/// Size: 2 * 2 * 2 * 4096 * 2 bytes = 64 KB.
pub struct ButterflyHistory {
    table: [[[[i16; 64 * 64]; 2]; 2]; 2],
}

impl ButterflyHistory {
    pub fn new() -> Self {
        ButterflyHistory {
            table: [[[[Self::start(); 64 * 64]; 2]; 2]; 2],
        }
    }

    #[inline]
    fn start() -> i16 {
        start_value(crate::tune::HIST_FILL_MAIN(), crate::tune::HIST_MAX_BUTTERFLY())
    }

    /// Every entry back to its start value.
    pub fn clear(&mut self) {
        let start = Self::start();
        for side in &mut self.table {
            for ft in side {
                for tt in ft {
                    tt.fill(start);
                }
            }
        }
    }

    #[inline(always)]
    fn index(m: Move) -> usize {
        m.from_sq().index() * 64 + m.to_sq().index()
    }

    /// Get the history score for a move, conditioned on threat status.
    #[inline]
    pub fn get(&self, color: Color, m: Move, threats: u64) -> i32 {
        debug_assert!(
            m != Move::NONE && m != Move::NULL,
            "ButterflyHistory::get: invalid move {:?}",
            m
        );
        debug_assert!(
            m.from_sq().0 < 64 && m.to_sq().0 < 64,
            "ButterflyHistory::get: squares OOB"
        );
        let from_thr = ((threats >> m.from_sq().index()) & 1) as usize;
        let to_thr = ((threats >> m.to_sq().index()) & 1) as usize;
        self.table[color.index()][from_thr][to_thr][Self::index(m)] as i32
    }

    /// Gravity update towards the butterfly bound (see [`gravity`]).
    #[inline]
    pub fn update(&mut self, color: Color, m: Move, threats: u64, bonus: i32) {
        debug_assert!(
            m != Move::NONE && m != Move::NULL,
            "ButterflyHistory::update: invalid move {:?}",
            m
        );
        debug_assert!(
            m.from_sq().0 < 64 && m.to_sq().0 < 64,
            "ButterflyHistory::update: squares OOB"
        );
        let from_thr = ((threats >> m.from_sq().index()) & 1) as usize;
        let to_thr = ((threats >> m.to_sq().index()) & 1) as usize;
        let entry = &mut self.table[color.index()][from_thr][to_thr][Self::index(m)];
        gravity(entry, bonus, crate::tune::HIST_MAX_BUTTERFLY());
    }
}

/// Pawn-structure rows of the pawn history per thread.
#[cfg(not(feature = "embedded"))]
const PAWN_HIST_SIZE: usize = 8192;
/// A small machine's (`embedded`): 768 KiB for one thread instead of 12 MiB.
#[cfg(feature = "embedded")]
const PAWN_HIST_SIZE: usize = 512;

/// One pawn structure's row of the pawn history: `[piece][to_sq]`, relaxed atomics.
pub type PawnRow = [[AtomicI16; Square::NUM]; Piece::NUM];

/// Pawn history: `[pawn_key & mask][piece][to_sq]`.
///
/// Scores quiet moves based on the current pawn structure. The same piece-to
/// move can receive different scores depending on which pawns are on the board.
///
/// Shared by the search threads of a node, like the correction and continuation
/// histories, and for the same reason: it is indexed by structure, which nothing
/// makes differ from one thread to the next. Relaxed atomics, load-compute-store
/// without a lock (see [`SharedCorrectionHistory`]). It holds [`PAWN_HIST_SIZE`]
/// `* next_power_of_two(threads)` rows, so that the rows per thread, and with them
/// the collision rate, stay what they are at one thread.
/// Size per thread: 8192 * 12 * 64 * 2 bytes = 12 MB (large pages).
pub struct PawnHistory {
    table: LargeMem,
    /// Rows in `table`.
    rows: usize,
    mask: usize,
}

const _: () = assert!(PAWN_HIST_SIZE.is_power_of_two());

impl PawnHistory {
    /// A table for one thread.
    pub fn new() -> Self {
        Self::for_threads(1)
    }

    /// A zeroed table sized for `threads` threads. Its pages are placed on the memory
    /// node of whichever thread first writes them: a start value other than zero comes
    /// with the first [`Self::clear`], not from here.
    pub fn for_threads(threads: usize) -> Self {
        debug_assert!(threads > 0, "PawnHistory: zero threads");
        let rows = PAWN_HIST_SIZE * threads.max(1).next_power_of_two();
        PawnHistory {
            table: LargeMem::zeroed(rows * size_of::<PawnRow>(), false),
            rows,
            mask: rows - 1,
        }
    }

    /// Every entry back to its start value. Must not run during a search.
    pub fn clear(&self) {
        self.clear_part(0, 1);
    }

    /// Whether a table fresh from the system, all zeros, is not yet at its start value.
    pub fn needs_first_clear() -> bool {
        crate::tune::HIST_FILL_PAWN() != 0
    }

    /// Reset the `part`-th of `parts` contiguous slices of rows, so that the threads
    /// sharing the table can clear it together. Must not run during a search.
    pub fn clear_part(&self, part: usize, parts: usize) {
        debug_assert!(part < parts, "PawnHistory::clear_part: part {part} of {parts}");
        let stride = self.rows / parts;
        let start = stride * part;
        let end = if part + 1 == parts { self.rows } else { start + stride };
        debug_assert!(start <= end && end <= self.rows);
        // SAFETY: the range lies within the table; callers clear disjoint slices
        // while no search runs, so nothing reads them concurrently.
        unsafe {
            let first = self.table.as_ptr().cast::<PawnRow>().add(start);
            let cells = (end - start) * (size_of::<PawnRow>() / size_of::<AtomicI16>());
            let value = start_value(crate::tune::HIST_FILL_PAWN(), crate::tune::HIST_MAX_PAWN());
            fill_entries(first.cast::<AtomicI16>(), cells, value);
        }
    }

    /// The piece-to row of one pawn structure: what `get` reads for every move
    /// of a position, resolved once.
    #[inline]
    pub fn row(&self, pawn_key: u64) -> &PawnRow {
        let idx = pawn_key as usize & self.mask;
        debug_assert!(idx < self.rows, "PawnHistory: row {idx} OOB");
        // SAFETY: `idx` is masked into the table, which holds `rows` zero-initialised,
        // and therefore valid, rows of atomics.
        unsafe { &*self.table.as_ptr().cast::<PawnRow>().add(idx) }
    }

    #[inline]
    pub fn get(&self, pawn_key: u64, piece: Piece, to: Square) -> i32 {
        debug_assert!(piece.0 < 12, "PawnHistory::get: piece {} invalid", piece.0);
        debug_assert!(to.0 < 64, "PawnHistory::get: to sq {} OOB", to.0);
        self.row(pawn_key)[piece.index()][to.index()].load(Ordering::Relaxed) as i32
    }

    /// Whether every entry holds the start value.
    #[cfg(test)]
    pub fn is_clear(&self) -> bool {
        let start = start_value(crate::tune::HIST_FILL_PAWN(), crate::tune::HIST_MAX_PAWN());
        (0..self.rows as u64).all(|key| {
            self.row(key).iter().flatten().all(|v| v.load(Ordering::Relaxed) == start)
        })
    }

    /// Gravity update: load, compute, store (see [`gravity`]).
    #[inline]
    pub fn update(&self, pawn_key: u64, piece: Piece, to: Square, bonus: i32) {
        debug_assert!(
            piece.0 < 12,
            "PawnHistory::update: piece {} invalid",
            piece.0
        );
        debug_assert!(to.0 < 64, "PawnHistory::update: to sq {} OOB", to.0);
        let slot = &self.row(pawn_key)[piece.index()][to.index()];
        let mut val = slot.load(Ordering::Relaxed);
        gravity(&mut val, bonus, crate::tune::HIST_MAX_PAWN());
        slot.store(val, Ordering::Relaxed);
    }
}

/// Killer move table: 2 killers per ply.
pub struct Killers {
    table: [[Move; 2]; MAX_PLY + 1],
}

impl Killers {
    pub fn new() -> Self {
        Killers {
            table: [[Move::NONE; 2]; MAX_PLY + 1],
        }
    }

    pub fn clear(&mut self) {
        for slot in &mut self.table {
            *slot = [Move::NONE; 2];
        }
    }

    /// Forget the killers of one ply. A node calls it for its children's ply on
    /// entry, so that a killer is always a refutation found under the same parent.
    #[inline]
    pub fn clear_ply(&mut self, ply: usize) {
        debug_assert!(ply <= MAX_PLY, "Killers::clear_ply: ply {} > MAX_PLY", ply);
        self.table[ply] = [Move::NONE; 2];
    }

    /// Get the two killer moves at a given ply.
    #[inline]
    pub fn get(&self, ply: usize) -> [Move; 2] {
        debug_assert!(ply <= MAX_PLY, "Killers::get: ply {} > MAX_PLY", ply);
        self.table[ply]
    }

    /// Insert a new killer move with shift scheme.
    /// If not already slot 0, shift 0→1 and insert at 0.
    #[inline]
    pub fn update(&mut self, ply: usize, m: Move) {
        debug_assert!(ply <= MAX_PLY, "Killers::update: ply {} > MAX_PLY", ply);
        if self.table[ply][0] != m {
            self.table[ply][1] = self.table[ply][0];
            self.table[ply][0] = m;
        }
    }
}

/// History bonus: linear in depth, clamped.
#[inline]
pub fn stat_bonus(depth: i32) -> i32 {
    (crate::tune::STAT_BONUS_MUL() * depth + crate::tune::STAT_BONUS_ADD())
        .min(crate::tune::STAT_BONUS_MAX())
}

/// History malus: linear in depth, clamped.
#[inline]
pub fn stat_malus(depth: i32) -> i32 {
    (crate::tune::STAT_MALUS_MUL() * depth - crate::tune::STAT_MALUS_SUB())
        .min(crate::tune::STAT_MALUS_MAX())
}

/// Capture history table: `[piece][to_sq][to_threatened][captured_piece_type]`.
///
/// Learns which captures succeed (cause beta cutoffs) beyond static MVV-LVA.
/// The destination square's threat bit (is the victim defended?) splits each
/// entry in two, read and written on the same `threats` bitboard as the
/// butterfly history.
/// Size: 12 * 64 * 2 * 6 * 2 bytes = 18,432 bytes (~18 KB).
pub struct CaptureHistory {
    table: [[[[i16; PieceType::NUM]; 2]; Square::NUM]; Piece::NUM],
}

impl CaptureHistory {
    pub fn new() -> Self {
        CaptureHistory {
            table: [[[[Self::start(); PieceType::NUM]; 2]; Square::NUM]; Piece::NUM],
        }
    }

    #[inline]
    fn start() -> i16 {
        start_value(crate::tune::HIST_FILL_CAPTURE(), crate::tune::HIST_MAX_CAPTURE())
    }

    /// Every entry back to its start value.
    pub fn clear(&mut self) {
        let start = Self::start();
        for piece in &mut self.table {
            for sq in piece.iter_mut() {
                for thr in sq.iter_mut() {
                    thr.fill(start);
                }
            }
        }
    }

    #[inline]
    pub fn get(&self, threats: u64, piece: Piece, to: Square, captured_pt: PieceType) -> i32 {
        debug_assert!(piece.0 < 12, "CaptureHistory::get: piece NONE");
        debug_assert!(to.0 < 64, "CaptureHistory::get: sq OOB {}", to.0);
        debug_assert!(
            (captured_pt as usize) < 6,
            "CaptureHistory::get: captured_pt OOB"
        );
        let to_thr = ((threats >> to.index()) & 1) as usize;
        self.table[piece.index()][to.index()][to_thr][captured_pt.index()] as i32
    }

    /// Gravity update (same formula as ButterflyHistory).
    #[inline]
    pub fn update(
        &mut self,
        threats: u64,
        piece: Piece,
        to: Square,
        captured_pt: PieceType,
        bonus: i32,
    ) {
        debug_assert!(piece.0 < 12, "CaptureHistory::update: piece NONE");
        debug_assert!(to.0 < 64, "CaptureHistory::update: sq OOB {}", to.0);
        debug_assert!(
            (captured_pt as usize) < 6,
            "CaptureHistory::update: captured_pt OOB"
        );
        let to_thr = ((threats >> to.index()) & 1) as usize;
        let entry = &mut self.table[piece.index()][to.index()][to_thr][captured_pt.index()];
        gravity(entry, bonus, crate::tune::HIST_MAX_CAPTURE());
    }
}

/// Piece-to-square history subtable: `[piece][to_sq]`.
///
/// One subtable exists per previous move's (is_capture, piece, to_sq) context.
/// Entries are relaxed atomics, since the continuation history is shared by the
/// search threads (see [`ContinuationHistory`]); a relaxed load or store of an
/// `i16` is a plain move on every target.
/// Size per subtable: 12 * 64 * 2 bytes = 1,536 bytes (~1.5 KB).
pub type PieceToTable = [[AtomicI16; Square::NUM]; Piece::NUM];

/// A zeroed subtable, for the stack entries that have no move context.
pub const EMPTY_PIECE_TO: PieceToTable =
    [const { [const { AtomicI16::new(0) }; Square::NUM] }; Piece::NUM];

/// The whole continuation table: `[is_capture][prev_piece][prev_to]`.
type ContTable = [[[PieceToTable; Square::NUM]; Piece::NUM]; 2];

/// Continuation history: `[is_capture][prev_piece][prev_to]` → `PieceToTable`.
///
/// Captures the relationship "if previous move was piece X to square Y,
/// then piece A to square B is likely good/bad."
///
/// Shared by the search threads of a node, the way the correction histories are:
/// which reply follows which move is knowledge about the game, not about one
/// thread's tree, and every thread can reuse it. The butterfly and capture
/// histories stay per thread: they are what keeps Lazy SMP threads searching
/// different trees. Entries are read and written with relaxed atomics and no
/// lock (see [`SharedCorrectionHistory`]): a concurrent update can lose a step,
/// never the clamp. The size does not depend on the thread count.
/// Total: 2 * 12 * 64 * 1536 bytes ≈ 2.25 MB (large pages).
pub struct ContinuationHistory {
    table: LargeBox<ContTable>,
}

impl ContinuationHistory {
    /// A zeroed table. A start value other than zero comes with the first
    /// [`Self::clear`], written by the thread that will search on those pages.
    pub fn new() -> Self {
        // SAFETY: all-zero bits are a valid array of atomic integers.
        let table = unsafe { LargeBox::new_zeroed() };
        ContinuationHistory { table }
    }

    /// Every entry back to its start value. Must not run during a search.
    pub fn clear(&self) {
        self.clear_part(0, 1);
    }

    /// Whether a table fresh from the system, all zeros, is not yet at its start value.
    pub fn needs_first_clear() -> bool {
        crate::tune::HIST_FILL_CONT() != 0
    }

    /// Reset the `part`-th of `parts` contiguous slices of subtables, so that the
    /// threads sharing the table can clear it together. Must not run during a search.
    pub fn clear_part(&self, part: usize, parts: usize) {
        debug_assert!(part < parts, "ContinuationHistory::clear_part: part {part} of {parts}");
        const SUBTABLES: usize = 2 * Piece::NUM * Square::NUM;
        let stride = SUBTABLES / parts;
        let start = stride * part;
        let end = if part + 1 == parts { SUBTABLES } else { start + stride };
        debug_assert!(start <= end && end <= SUBTABLES);
        let base = (&raw const *self.table).cast::<PieceToTable>();
        // SAFETY: the range lies within the table; callers clear disjoint slices
        // while no search runs, so nothing reads them concurrently.
        unsafe {
            let first = base.add(start).cast_mut();
            let cells = (end - start) * (size_of::<PieceToTable>() / size_of::<AtomicI16>());
            let value = start_value(crate::tune::HIST_FILL_CONT(), crate::tune::HIST_MAX_CONT());
            fill_entries(first.cast::<AtomicI16>(), cells, value);
        }
    }

    /// Get a pointer to the subtable for a given previous move context.
    /// This pointer is stored on the search stack and used later for lookups/updates.
    #[inline]
    pub fn subtable_ptr(&self, is_capture: bool, piece: Piece, to: Square) -> *const PieceToTable {
        debug_assert!(
            piece.0 < 12,
            "ContinuationHistory::subtable_ptr: piece NONE"
        );
        debug_assert!(
            to.0 < 64,
            "ContinuationHistory::subtable_ptr: sq OOB {}",
            to.0
        );
        &raw const self.table[is_capture as usize][piece.index()][to.index()]
    }

    /// The entry of `(piece, to)` in a subtable.
    #[inline(always)]
    fn entry<'a>(subtable_ptr: *const PieceToTable, piece: Piece, to: Square) -> &'a AtomicI16 {
        debug_assert!(
            !subtable_ptr.is_null(),
            "ContinuationHistory: null subtable pointer"
        );
        debug_assert!(piece.0 < 12, "ContinuationHistory: piece NONE");
        debug_assert!(to.0 < 64, "ContinuationHistory: sq OOB {}", to.0);
        // SAFETY: subtable pointers come from `subtable_ptr` or a thread's sentinel,
        // both of which outlive the search that holds them.
        unsafe { &(*subtable_ptr)[piece.index()][to.index()] }
    }

    /// Get the continuation history score from a subtable pointer.
    #[inline]
    pub fn get(subtable_ptr: *const PieceToTable, piece: Piece, to: Square) -> i32 {
        Self::entry(subtable_ptr, piece, to).load(Ordering::Relaxed) as i32
    }

    /// Gravity update via a subtable pointer: load, compute, store (see [`gravity`]).
    #[inline]
    pub fn update(subtable_ptr: *const PieceToTable, piece: Piece, to: Square, bonus: i32) {
        let slot = Self::entry(subtable_ptr, piece, to);
        let mut val = slot.load(Ordering::Relaxed);
        gravity(&mut val, bonus, crate::tune::HIST_MAX_CONT());
        slot.store(val, Ordering::Relaxed);
    }

    /// Gravity update against a shared base: `val += bonus - base * |bonus| / gravity`.
    /// The base is the move's combined score over several tables, so that every one
    /// of them saturates together with the score the move is ordered by.
    #[inline]
    pub fn update_with_base(
        subtable_ptr: *const PieceToTable,
        piece: Piece,
        to: Square,
        bonus: i32,
        base: i32,
        gravity: i32,
    ) {
        debug_assert!(gravity > 0, "gravity divisor {gravity}");
        let max = crate::tune::HIST_MAX_CONT();
        debug_assert!(
            max > 0 && max <= MAX_HISTORY,
            "history bound {max} outside (0, {MAX_HISTORY}]"
        );
        debug_assert!(base.abs() <= 8 * max, "combined base {base} out of range");
        let bonus = bonus.clamp(-max, max);
        let slot = Self::entry(subtable_ptr, piece, to);
        let val = slot.load(Ordering::Relaxed) as i32;
        let new_val = val + bonus - base * bonus.abs() / gravity;
        slot.store(new_val.clamp(-max, max) as i16, Ordering::Relaxed);
    }
}

/// Countermove table: `[piece][to_sq]` → Move.
///
/// For each (piece, to) of the previous move, stores the quiet move
/// that caused a beta cutoff as a natural response.
/// Size: 12 * 64 * 2 bytes = 1,536 bytes (~1.5 KB).
pub struct Countermoves {
    table: [[Move; Square::NUM]; Piece::NUM],
}

impl Countermoves {
    pub fn new() -> Self {
        Countermoves {
            table: [[Move::NONE; Square::NUM]; Piece::NUM],
        }
    }

    pub fn clear(&mut self) {
        for piece in &mut self.table {
            piece.fill(Move::NONE);
        }
    }

    #[inline]
    pub fn get(&self, piece: Piece, to: Square) -> Move {
        if piece == Piece::NONE {
            return Move::NONE;
        }
        debug_assert!(to.0 < 64, "Countermoves::get: to sq {} OOB", to.0);
        self.table[piece.index()][to.index()]
    }

    #[inline]
    pub fn update(&mut self, piece: Piece, to: Square, counter: Move) {
        debug_assert!(piece != Piece::NONE, "Countermoves::update: piece NONE");
        debug_assert!(to.0 < 64, "Countermoves::update: to sq {} OOB", to.0);
        self.table[piece.index()][to.index()] = counter;
    }
}

/// Which of the key-indexed correction tables an entry belongs to.
///
/// They live interleaved in one allocation, so a slot is
/// `[stm][kind]`: one base pointer, one mask, one length. Each kind is looked up
/// with its own key and only ever touches its own field, so they stay
/// independent tables that happen to share a shape.
///
/// The pawn key has four tables, by which sides still have a queen (neither, White
/// alone, Black alone, both): the same pawn structure is not worth the same in each.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
pub enum CorrKind {
    /// Pawn key, no queen on the board.
    Pawn = 0,
    Minor = 1,
    NonPawnWhite = 2,
    NonPawnBlack = 3,
    /// Pawn key, White alone has a queen.
    PawnQueenWhite = 4,
    /// Pawn key, Black alone has a queen.
    PawnQueenBlack = 5,
    /// Pawn key, both sides have a queen.
    PawnQueenBoth = 6,
}

impl CorrKind {
    /// The pawn table for a position, by which sides still have a queen.
    #[inline]
    pub fn pawn(white_queen: bool, black_queen: bool) -> CorrKind {
        match (white_queen, black_queen) {
            (false, false) => CorrKind::Pawn,
            (true, false) => CorrKind::PawnQueenWhite,
            (false, true) => CorrKind::PawnQueenBlack,
            (true, true) => CorrKind::PawnQueenBoth,
        }
    }

    /// The non-pawn table for a given piece colour.
    #[inline]
    pub fn non_pawn(color: Color) -> CorrKind {
        match color {
            Color::White => CorrKind::NonPawnWhite,
            _ => CorrKind::NonPawnBlack,
        }
    }

    #[inline]
    const fn index(self) -> usize {
        self as usize
    }
}

/// Number of correction kinds packed into one slot.
const CORR_KINDS: usize = 7;

/// Correction histories keyed by position structure, shared by every search thread.
///
/// A correction history is an estimator of value indexed by structure — pawn key,
/// non-pawn key per colour, minor-piece key — not a move-ordering signal. Nothing
/// about it wants to differ from one thread to the next, and with a copy per thread
/// N threads spend their search learning the same N corrections N times over.
///
/// Entries are relaxed atomics read-modify-written without a lock, the way the
/// transposition table is: two threads updating the same slot can lose an update,
/// which costs one observation out of millions. What they cannot do is write a value
/// out of range, because the old value is loaded into a register once and the result
/// is clamped before it goes back.
///
/// The table holds [`CORRHIST_SIZE`] `* next_power_of_two(threads)` slots so that the number of
/// entries per thread, and with it the collision rate, stays what it was at one
/// thread. Being a power of two, the key is masked rather than divided.
pub struct SharedCorrectionHistory {
    /// `[(key & mask) * 2 + stm] * CORR_KINDS + kind`, as `AtomicI16`, on large pages.
    table: LargeMem,
    /// Entries in `table`.
    len: usize,
    mask: usize,
}

impl SharedCorrectionHistory {
    /// Slot count for a pool of `threads` threads.
    fn slots_for(threads: usize) -> usize {
        debug_assert!(threads > 0, "SharedCorrectionHistory: zero threads");
        CORRHIST_SIZE * threads.max(1).next_power_of_two()
    }

    /// A zeroed table sized for `threads` threads. Its pages are placed on the memory
    /// node of whichever thread first writes them.
    pub fn new(threads: usize) -> Self {
        let slots = Self::slots_for(threads);
        let len = slots * 2 * CORR_KINDS;
        SharedCorrectionHistory {
            table: LargeMem::zeroed(len * size_of::<AtomicI16>(), false),
            len,
            mask: slots - 1,
        }
    }

    /// Reallocate for a new thread count. Zeroes the table, like resizing the
    /// transposition table does; must not run during a search.
    pub fn resize(&mut self, threads: usize) {
        if Self::slots_for(threads) != self.mask + 1 {
            *self = Self::new(threads);
        } else {
            self.clear();
        }
    }

    /// Zero every entry (`ucinewgame`).
    pub fn clear(&mut self) {
        self.clear_part(0, 1);
    }

    /// Zero the `part`-th of `parts` contiguous slices, so that several threads can
    /// clear the table together. Must not run during a search.
    pub fn clear_part(&self, part: usize, parts: usize) {
        debug_assert!(part < parts, "clear_part: part {part} of {parts}");
        let stride = self.len / parts;
        let start = stride * part;
        let end = if part + 1 == parts { self.len } else { start + stride };
        // SAFETY: the range lies within the table; callers clear disjoint slices
        // while no search runs, so nothing reads them concurrently.
        unsafe {
            std::ptr::write_bytes(
                self.table.as_ptr().cast::<AtomicI16>().add(start),
                0,
                end - start,
            );
        }
    }

    #[inline]
    fn slot(&self, kind: CorrKind, key: u64, stm: Color) -> &AtomicI16 {
        let idx = ((key as usize & self.mask) * 2 + stm.index()) * CORR_KINDS + kind.index();
        debug_assert!(idx < self.len, "SharedCorrectionHistory: index {} OOB", idx);
        // SAFETY: `idx` is masked into the table, which holds `len` AtomicI16 values,
        // zero-initialised and therefore valid.
        unsafe { &*self.table.as_ptr().cast::<AtomicI16>().add(idx) }
    }

    /// Ask for the four slots [`get`](Self::get) will read for a position with these
    /// keys and side to move, `pawn_kind` being its pawn table. Each kind is looked up
    /// with its own key, so these are four cache lines anywhere in a table of megabytes.
    #[inline]
    pub fn prefetch(
        &self,
        pawn_kind: CorrKind,
        pawn: u64,
        minor: u64,
        non_pawn: [u64; 2],
        stm: Color,
    ) {
        debug_assert!(
            matches!(
                pawn_kind,
                CorrKind::Pawn
                    | CorrKind::PawnQueenWhite
                    | CorrKind::PawnQueenBlack
                    | CorrKind::PawnQueenBoth
            ),
            "prefetch: {:?} is not a pawn table",
            pawn_kind
        );
        prefetch_line(self.slot(pawn_kind, pawn, stm));
        prefetch_line(self.slot(CorrKind::Minor, minor, stm));
        prefetch_line(self.slot(CorrKind::NonPawnWhite, non_pawn[0], stm));
        prefetch_line(self.slot(CorrKind::NonPawnBlack, non_pawn[1], stm));
    }

    /// Correction value for a key and side to move.
    #[inline]
    pub fn get(&self, kind: CorrKind, key: u64, stm: Color) -> i32 {
        self.slot(kind, key, stm).load(Ordering::Relaxed) as i32
    }

    /// Gravity update: `val += bonus - val * |bonus| / CORRHIST_LIMIT`.
    ///
    /// Load, compute, store — never a fetch-and-add or a compare-exchange loop, both
    /// of which cost far more than the observation is worth on a line this hot.
    #[inline]
    pub fn update(&self, kind: CorrKind, key: u64, stm: Color, bonus: i32) {
        debug_assert!(
            bonus.abs() <= CORRHIST_LIMIT,
            "SharedCorrectionHistory::update: bonus {} exceeds limit {}",
            bonus,
            CORRHIST_LIMIT
        );
        let slot = self.slot(kind, key, stm);
        let val = slot.load(Ordering::Relaxed) as i32;
        let new_val = val + bonus - val * bonus.abs() / CORRHIST_LIMIT;
        slot.store(
            new_val.clamp(-CORRHIST_LIMIT, CORRHIST_LIMIT) as i16,
            Ordering::Relaxed,
        );
    }
}

/// Piece-to-square correction subtable: `[piece][to_sq]` (i16).
///
/// One subtable exists per previous move's (piece, to_sq) context.
/// Size per subtable: 12 * 64 * 2 bytes = 1,536 bytes (~1.5 KB).
pub type PieceToCorrTable = [[i16; Square::NUM]; Piece::NUM];

/// Continuation correction history: `[prev_piece][prev_to]` → `PieceToCorrTable`.
///
/// Tracks how the static eval error correlates with the sequence of recent moves.
/// Same pointer-on-stack pattern as `ContinuationHistory`.
/// Total: 12 * 64 * 1536 bytes ≈ 1.125 MB (heap-allocated).
pub struct ContCorrectionHistory {
    table: LargeBox<[[PieceToCorrTable; Square::NUM]; Piece::NUM]>,
}

impl ContCorrectionHistory {
    pub fn new() -> Self {
        // SAFETY: an all-zero integer array is a valid empty table.
        let table = unsafe { LargeBox::new_zeroed() };
        ContCorrectionHistory { table }
    }

    pub fn clear(&mut self) {
        unsafe {
            let ptr = &raw mut *self.table as *mut u8;
            let size = std::mem::size_of::<[[PieceToCorrTable; Square::NUM]; Piece::NUM]>();
            std::ptr::write_bytes(ptr, 0, size);
        }
    }

    /// Get a mutable pointer to the subtable for a given move context.
    #[inline]
    pub fn subtable_ptr(&mut self, piece: Piece, to: Square) -> *mut PieceToCorrTable {
        debug_assert!(
            piece.0 < 12,
            "ContCorrectionHistory::subtable_ptr: piece NONE"
        );
        debug_assert!(
            to.0 < 64,
            "ContCorrectionHistory::subtable_ptr: sq OOB {}",
            to.0
        );
        &raw mut self.table[piece.index()][to.index()]
    }

    /// Ask for the cell [`get`](Self::get) will read with the same arguments.
    #[inline]
    pub fn prefetch(subtable_ptr: *const PieceToCorrTable, piece: Piece, to: Square) {
        if subtable_ptr.is_null() {
            return;
        }
        debug_assert!(piece.0 < 12, "ContCorrectionHistory::prefetch: piece NONE");
        debug_assert!(to.0 < 64, "ContCorrectionHistory::prefetch: sq OOB {}", to.0);
        // SAFETY: an address inside the subtable, computed without reading it.
        prefetch_line(unsafe { (&raw const (*subtable_ptr)[piece.index()][to.index()]).cast::<i16>() });
    }

    /// Get the correction value from a subtable pointer.
    #[inline]
    pub fn get(subtable_ptr: *const PieceToCorrTable, piece: Piece, to: Square) -> i32 {
        if subtable_ptr.is_null() {
            return 0;
        }
        debug_assert!(piece.0 < 12, "ContCorrectionHistory::get: piece NONE");
        debug_assert!(to.0 < 64, "ContCorrectionHistory::get: sq OOB {}", to.0);
        unsafe { (*subtable_ptr)[piece.index()][to.index()] as i32 }
    }

    /// Gravity update via a subtable pointer.
    #[inline]
    pub fn update(subtable_ptr: *mut PieceToCorrTable, piece: Piece, to: Square, bonus: i32) {
        if subtable_ptr.is_null() {
            return;
        }
        debug_assert!(piece.0 < 12, "ContCorrectionHistory::update: piece NONE");
        debug_assert!(to.0 < 64, "ContCorrectionHistory::update: sq OOB {}", to.0);
        let entry = unsafe { &mut (*subtable_ptr)[piece.index()][to.index()] };
        debug_assert!(
            bonus.abs() <= CORRHIST_LIMIT,
            "correction bonus {bonus} beyond the gravity bound"
        );
        let val = *entry as i32;
        let new_val = val + bonus - val * bonus.abs() / CORRHIST_LIMIT;
        *entry = new_val.clamp(-CORRHIST_LIMIT, CORRHIST_LIMIT) as i16;
    }
}

/// Ask the CPU to bring the cache line holding `ptr` towards L1, without waiting for
/// it. A hint: it never faults and changes nothing a later read will see.
#[inline(always)]
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    allow(unused_variables)
)]
fn prefetch_line<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: a prefetch of any address is defined behaviour; it does not dereference.
    unsafe {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        _mm_prefetch::<{ _MM_HINT_T0 }>(ptr.cast::<i8>());
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: as above; the options tell the compiler the instruction neither writes
    // memory nor touches the stack or the flags, so code around it is not held back.
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{ptr}]",
            ptr = in(reg) ptr,
            options(nostack, readonly, preserves_flags)
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KINDS: [CorrKind; CORR_KINDS] = [
        CorrKind::Pawn,
        CorrKind::Minor,
        CorrKind::NonPawnWhite,
        CorrKind::NonPawnBlack,
        CorrKind::PawnQueenWhite,
        CorrKind::PawnQueenBlack,
        CorrKind::PawnQueenBoth,
    ];

    #[test]
    fn one_thread_lands_on_the_entry_the_private_tables_used() {
        // The whole no-Elo-at-one-thread claim rests on this: a lone thread must
        // address exactly the slot the per-thread table addressed, so the search
        // reads the same numbers and the bench counts the same nodes.
        let h = SharedCorrectionHistory::new(1);
        assert_eq!(h.mask, CORRHIST_SIZE - 1);
        let mut key = 0x9E3779B97F4A7C15u64;
        for _ in 0..2000 {
            key = key
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            assert_eq!(key as usize & h.mask, key as usize % CORRHIST_SIZE);
        }
    }

    #[test]
    fn the_table_grows_with_the_pool_and_stays_a_power_of_two() {
        for (threads, expected) in [(1, 1), (2, 2), (3, 4), (4, 4), (5, 8), (12, 16), (24, 32)] {
            let h = SharedCorrectionHistory::new(threads);
            let slots = h.mask + 1;
            assert_eq!(slots, CORRHIST_SIZE * expected, "{threads} threads");
            assert!(slots.is_power_of_two(), "{threads} threads: {slots} slots");
            assert_eq!(h.len, slots * 2 * CORR_KINDS);
        }
    }

    #[test]
    fn the_four_kinds_share_a_slot_without_sharing_a_value() {
        // They are one allocation but four tables: a bonus fed to one key must not
        // show up under another kind, or the corrections would cross-contaminate.
        let h = SharedCorrectionHistory::new(4);
        let key = 0xDEADBEEFCAFEu64;
        h.update(CorrKind::Pawn, key, Color::White, 300);
        assert_eq!(h.get(CorrKind::Pawn, key, Color::White), 300);
        for kind in KINDS.iter().copied().filter(|k| *k != CorrKind::Pawn) {
            assert_eq!(h.get(kind, key, Color::White), 0, "{kind:?} moved");
        }
        // Nor across sides to move.
        assert_eq!(h.get(CorrKind::Pawn, key, Color::Black), 0);
    }

    #[test]
    fn gravity_saturates_instead_of_running_away() {
        let h = SharedCorrectionHistory::new(1);
        let key = 12345u64;
        for _ in 0..500 {
            h.update(CorrKind::Minor, key, Color::Black, CORRHIST_LIMIT);
        }
        let v = h.get(CorrKind::Minor, key, Color::Black);
        assert!(
            v > 0 && v <= CORRHIST_LIMIT,
            "value {v} outside [0, {CORRHIST_LIMIT}]"
        );
        for _ in 0..500 {
            h.update(CorrKind::Minor, key, Color::Black, -CORRHIST_LIMIT);
        }
        let v = h.get(CorrKind::Minor, key, Color::Black);
        assert!(
            v < 0 && v >= -CORRHIST_LIMIT,
            "value {v} outside [-{CORRHIST_LIMIT}, 0]"
        );
    }

    #[test]
    fn gravity_matches_the_formula_the_private_tables_used() {
        let h = SharedCorrectionHistory::new(1);
        let key = 777u64;
        let mut expected = 0i32;
        for bonus in [200, -50, 900, -1024, 17, 640] {
            expected = expected + bonus - expected * bonus.abs() / CORRHIST_LIMIT;
            expected = expected.clamp(-CORRHIST_LIMIT, CORRHIST_LIMIT);
            h.update(CorrKind::NonPawnWhite, key, Color::White, bonus);
            assert_eq!(h.get(CorrKind::NonPawnWhite, key, Color::White), expected);
        }
    }

    #[test]
    fn a_cleared_history_reads_its_start_value_everywhere() {
        use crate::tune;
        let mv = Move::new(Square(12), Square(28));
        let (piece, to) = (Piece(1), Square(28));

        let mut main = ButterflyHistory::new();
        assert_eq!(main.get(Color::White, mv, 0), tune::HIST_FILL_MAIN());
        main.update(Color::White, mv, 0, 900);
        assert_ne!(main.get(Color::White, mv, 0), tune::HIST_FILL_MAIN());
        main.clear();
        assert_eq!(main.get(Color::White, mv, 0), tune::HIST_FILL_MAIN());
        assert_eq!(main.get(Color::Black, mv, u64::MAX), tune::HIST_FILL_MAIN());

        let mut capture = CaptureHistory::new();
        capture.update(0, piece, to, PieceType::Knight, 900);
        assert_ne!(capture.get(0, piece, to, PieceType::Knight), tune::HIST_FILL_CAPTURE());
        capture.clear();
        assert_eq!(capture.get(0, piece, to, PieceType::Knight), tune::HIST_FILL_CAPTURE());

        // The shared tables are cleared by slices: every slice, the last entry included.
        let pawn = PawnHistory::for_threads(3);
        let last_key = pawn.rows as u64 - 1;
        pawn.update(last_key, Piece(11), Square(63), 900);
        pawn.update(0, piece, to, 900);
        assert!(!pawn.is_clear());
        for part in 0..3 {
            pawn.clear_part(part, 3);
        }
        assert!(pawn.is_clear());
        assert_eq!(pawn.get(last_key, Piece(11), Square(63)), tune::HIST_FILL_PAWN());

        let cont = ContinuationHistory::new();
        let first = cont.subtable_ptr(false, Piece(0), Square(0));
        let last = cont.subtable_ptr(true, Piece(11), Square(63));
        ContinuationHistory::update(first, piece, to, 900);
        ContinuationHistory::update(last, Piece(11), Square(63), 900);
        assert_ne!(ContinuationHistory::get(first, piece, to), tune::HIST_FILL_CONT());
        for part in 0..5 {
            cont.clear_part(part, 5);
        }
        assert_eq!(ContinuationHistory::get(first, piece, to), tune::HIST_FILL_CONT());
        assert_eq!(ContinuationHistory::get(last, Piece(11), Square(63)), tune::HIST_FILL_CONT());
    }

    #[test]
    fn clearing_and_resizing_leave_nothing_behind() {
        let mut h = SharedCorrectionHistory::new(2);
        h.update(CorrKind::Pawn, 42, Color::White, 500);
        h.clear();
        assert_eq!(h.get(CorrKind::Pawn, 42, Color::White), 0);

        h.update(CorrKind::Pawn, 42, Color::White, 500);
        h.resize(8); // different size: reallocates
        assert_eq!(h.mask + 1, CORRHIST_SIZE * 8);
        assert_eq!(h.get(CorrKind::Pawn, 42, Color::White), 0);

        h.update(CorrKind::Pawn, 42, Color::White, 500);
        h.resize(7); // same size once rounded up: must still come back empty
        assert_eq!(h.mask + 1, CORRHIST_SIZE * 8);
        assert_eq!(h.get(CorrKind::Pawn, 42, Color::White), 0);
    }

    #[test]
    fn the_shared_tables_can_cross_a_thread_boundary() {
        fn assert_sync<T: Sync>() {}
        assert_sync::<SharedCorrectionHistory>();
        assert_sync::<crate::threads::SharedState>();
    }

    #[test]
    fn concurrent_updates_never_write_out_of_range() {
        // Losing an update is the accepted cost; writing a value outside the gravity
        // range is not, and would poison every eval that reads the slot afterwards.
        let h = std::sync::Arc::new(SharedCorrectionHistory::new(4));
        std::thread::scope(|s| {
            for t in 0..4 {
                let h = h.clone();
                s.spawn(move || {
                    let bonus = if t % 2 == 0 {
                        CORRHIST_LIMIT / 4
                    } else {
                        -CORRHIST_LIMIT / 4
                    };
                    for i in 0..20_000u64 {
                        h.update(CorrKind::Pawn, i % 8, Color::White, bonus);
                    }
                });
            }
        });
        for key in 0..8u64 {
            let v = h.get(CorrKind::Pawn, key, Color::White);
            assert!(v.abs() <= CORRHIST_LIMIT, "key {key} holds {v}");
        }
    }
}
