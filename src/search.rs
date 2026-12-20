//! [Alpha-beta search](https://www.chessprogramming.org/Alpha-Beta) with
//! [iterative deepening](https://www.chessprogramming.org/Iterative_Deepening)
//! and [quiescence search](https://www.chessprogramming.org/Quiescence_Search).
//!
//! PVS with aspiration windows, null move pruning, killer moves, history heuristic,
//! capture/continuation history, countermove heuristic, singular extensions, ProbCut,
//! NNUE evaluation with correction history. Lazy SMP parallel search.

use crate::doubt::Doubt;
use crate::eval;
use crate::history::{
    CORRHIST_LIMIT, ContCorrectionHistory, ContinuationHistory, CorrKind, stat_bonus, stat_malus,
};
use crate::movegen;
use crate::movepick::{MovePicker, child_tt_key, get_captured_pt, is_quiet};
use crate::net as nnue;
use crate::position::Position;
use crate::skill;
use crate::stats::st;
use crate::qsstat::qss;
use crate::threads::{PONDER, SS_OFFSET, STOP, SharedState, ThreadData};
use crate::timeman::{
    TM_EFFORT_MUL, TM_EFFORT_THRESHOLD, TM_FALL_BASE, TM_FALL_ITER, TM_FALL_MAX, TM_FALL_MIN,
    TM_FALL_PREV, TM_FORCED_MOVE_MS, TM_INSTABILITY_BASE, TM_INSTABILITY_MUL, TM_REDUCTION_BASE,
    TM_REDUCTION_DIV, TM_STABLE_BASE, TM_STABLE_CENTER, TM_STABLE_OFFSET, TM_STABLE_SLOPE,
    TM_STABLE_SPAN,
};
use crate::tree::{tr, tree_ret};
use crate::tt::Bound;
use crate::tune;
use crate::types::*;

/// Mate hunt (`ThreadData::seek_mate`): from this iteration on, a root value
/// of at least `SEEK_MATE_SCORE` (about five pawns: 2000 in the reference
/// engines' units, whose pawn is ~385, is 2400 in ours at 458) means the
/// search is refining a forced line. Singular extensions are then off,
/// reverse futility pruning is limited to `SEEK_MATE_RFP_DEPTH` plies, a
/// late-move reduction never turns into an extension, and a reduced move
/// that fails high is re-searched at its nominal depth, not deeper.
///
/// The hunt starts at iteration 8, not 16 as in the reference form: it is
/// meant to catch the search *before* it stalls, and in a decided endgame
/// the stall sets in at depth 11-15. From then on every iteration is one
/// forced line the losing side stretches towards the 50-move horizon —
/// saturated histories make the reductions negative, the re-search adds a
/// ply on top, and the tree lives at ply 60-126 (issue #21: three quarters
/// of a depth-15 search beyond ply 60, iteration never completed; with the
/// hunt armed, seldepth 28 and the mate found).
const SEEK_MATE_MIN_DEPTH: i32 = 8;
const SEEK_MATE_SCORE: i32 = 2400;
const SEEK_MATE_RFP_DEPTH: i32 = 5;

/// Compile-time node type dispatch via marker types.
/// Eliminates runtime `ply == 0` checks and allows the compiler to
/// specialize search for root vs interior nodes.
trait NodeType {
    const PV: bool;
    const ROOT: bool;
}

/// Root node: PV=true, ROOT=true. Entry point from iterative deepening.
struct Root;
impl NodeType for Root {
    const PV: bool = true;
    const ROOT: bool = true;
}

/// PV node: PV=true, ROOT=false. Interior nodes on the principal variation.
struct Pv;
impl NodeType for Pv {
    const PV: bool = true;
    const ROOT: bool = false;
}

/// Non-PV node: PV=false, ROOT=false. Null-window searches, NMP, LMR, SE.
struct NonPv;
impl NodeType for NonPv {
    const PV: bool = false;
    const ROOT: bool = false;
}

/// Maximum quiet moves tracked for history malus.
const MAX_QUIETS_SEARCHED: usize = 64;

/// Maximum capture moves tracked for history malus.
const MAX_CAPTURES_SEARCHED: usize = 32;

/// Correction history divisor (weighted sum / 65536).
/// Structural power-of-2 constant, not tuned.
const CORR_DIVISOR: i64 = 65536;

/// Log table for the LMR log-log term: trunc(20.13 * ln(i)).
/// Indexed by both move_count and depth (clamped to 63). A true logarithm is
/// smooth and monotone in move_count, unlike the ilog2 product it replaces,
/// which was a non-monotone sawtooth within each power-of-two bracket.
/// Index 0 is unused (LMR requires move_count >= 2 and depth >= 2).
const LMR_LN: [i32; 64] = [
    0, 0, 13, 22, 27, 32, 36, 39, 41, 44, 46, 48, 50, 51, 53, 54, 55, 57, 58, 59, 60, 61, 62, 63,
    63, 64, 65, 66, 67, 67, 68, 69, 69, 70, 70, 71, 72, 72, 73, 73, 74, 74, 75, 75, 76, 76, 77, 77,
    77, 78, 78, 79, 79, 79, 80, 80, 81, 81, 81, 82, 82, 82, 83, 83,
];


#[inline(always)]
fn is_capture(pos: &Position, m: Move) -> bool {
    m.move_type() != MT_CASTLING && pos.board[m.to_sq().index()] != Piece::NONE
}

/// Whether a move is one of the ones that are hard to miss.
///
/// Only consulted by weakened levels, to decide how likely they are to see a move at all
/// (see [`crate::skill::sees_move`]). Anything that takes a piece — a recapture included,
/// since that is a capture too — anything that gives check, anything right in front of
/// the player at the top of the tree, and carrying on with the piece just moved: those
/// are the moves a beginner does look at. The quiet retreat four plies deep is the one
/// they never find. Getting this list right is what separates an opponent who plays
/// weakly from one that ignores a queen standing en prise.
#[inline]
fn easy_to_notice(td: &ThreadData, m: Move, ply: usize) -> bool {
    // Taking something, promoting, and everything at the very top of the tree.
    if ply < 2 || !is_quiet(&td.pos, m) {
        return true;
    }
    // The two quiet moves that still come to mind: carrying on with the piece moved a
    // move ago, and giving check.
    let own_previous = td.ss(ply - 2).played_move;
    (own_previous != Move::NONE && own_previous.lands_on() == m.from_sq()) || td.pos.gives_check(m)
}

/// The pawn correction table a position reads and writes, one per set of sides that
/// still have a queen: neither, White alone, Black alone, both. A pawn structure is
/// misjudged differently in each case (king shelter, pawn majorities).
#[inline(always)]
fn pawn_corr_kind(pos: &Position) -> CorrKind {
    CorrKind::pawn(
        pos.piece_type_bb(PieceType::Queen, Color::White) != 0,
        pos.piece_type_bb(PieceType::Queen, Color::Black) != 0,
    )
}

/// Give `bonus` to every correction table of the position at `ply`: the pawn table of
/// its queens, the two non-pawn tables, the minor-piece table, and the continuation
/// cells of the last move against the moves 2 and 4 plies before the node.
#[inline(always)]
fn give_corrections(td: &ThreadData, shared: &SharedState, ply: usize, bonus: i32) {
    debug_assert!(
        bonus.abs() <= CORRHIST_LIMIT / 4,
        "give_corrections: bonus {} out of range",
        bonus
    );
    let corr_stm = td.pos.side_to_move;
    let corr = shared.corr_of(td.numa_node);
    corr.update(pawn_corr_kind(&td.pos), td.pos.pawn_key, corr_stm, bonus);
    // Non-pawn correction: update both colors' tables
    corr.update(
        CorrKind::NonPawnWhite,
        td.pos.non_pawn_key[0],
        corr_stm,
        bonus,
    );
    corr.update(
        CorrKind::NonPawnBlack,
        td.pos.non_pawn_key[1],
        corr_stm,
        bonus,
    );
    // Minor piece correction
    corr.update(CorrKind::Minor, td.pos.minor_key, corr_stm, bonus);
    // Continuation correction: update subtables at offsets 2 and 4
    let base = ply + SS_OFFSET;
    for &offset in &[2, 4] {
        if base > offset {
            let prev = &td.stack[base - offset];
            let last = &td.stack[base - 1];
            if prev.played_move != Move::NONE && last.played_move != Move::NONE {
                ContCorrectionHistory::update(
                    prev.cont_corr_ptr,
                    last.moved_piece,
                    last.played_move.to_sq(),
                    bonus,
                );
            }
        }
    }
}

/// Upcoming repetition: teach the draw to the correction tables.
///
/// The side to move has a move that repeats a position, so the node is worth at
/// least a draw, whatever its static evaluation says. Most such nodes leave at once
/// (a null window below the draw is cut by it) and never evaluate: the position is
/// evaluated here for the tables alone, and its correction pulled towards the draw
/// as the end of a node pulls it towards the search score.
///
/// `REP_CORR_MODE`: 1 takes the draw as the lower bound it is (only an evaluation
/// below it moves), 2 as an exact score (an evaluation above it comes down too).
/// The update is weighted by the node's depth, or by `REP_CORR_MIN_DEPTH` when that
/// is larger: the draw is proven, not searched.
///
/// Not in check (no evaluation), not inside a singular verification (its node has
/// done it), not with a handicapped evaluation (the tables learn the network's).
#[inline(never)]
fn learn_repetition_draw(td: &mut ThreadData, shared: &SharedState, ply: usize, depth: i32) {
    let mode = tune::REP_CORR_MODE();
    debug_assert!((0..=2).contains(&mode), "REP_CORR_MODE {} out of range", mode);
    debug_assert!(depth >= 1, "learn_repetition_draw: depth {}", depth);
    if mode == 0
        || td.pos.in_check()
        || td.skill.active
        || td.stack[ply + SS_OFFSET].excluded != Move::NONE
    {
        return;
    }
    td.used_lazy_eval = false;
    let raw_eval = evaluate_pos(td, false);
    debug_assert!(!td.used_lazy_eval, "learn_repetition_draw: lazy evaluation");

    // The node's own static evaluation: correction, optimism blend, 50-move scaling.
    let stm = td.pos.side_to_move;
    let corr = shared.corr_of(td.numa_node);
    let pawn_entry = corr.get(pawn_corr_kind(&td.pos), td.pos.pawn_key, stm) as i64;
    let non_pawn_entry = corr.get(CorrKind::NonPawnWhite, td.pos.non_pawn_key[0], stm) as i64
        + corr.get(CorrKind::NonPawnBlack, td.pos.non_pawn_key[1], stm) as i64;
    let minor_entry = corr.get(CorrKind::Minor, td.pos.minor_key, stm) as i64;
    let cont_corr = {
        let base = ply + SS_OFFSET;
        let mut cc = 0i64;
        for &offset in &[2, 4] {
            if base > offset {
                let prev = &td.stack[base - offset];
                let last = &td.stack[base - 1];
                if prev.played_move != Move::NONE && last.played_move != Move::NONE {
                    cc += ContCorrectionHistory::get(
                        prev.cont_corr_ptr as *const _,
                        last.moved_piece,
                        last.played_move.to_sq(),
                    ) as i64;
                }
            }
        }
        cc
    };
    let correction_value = (pawn_entry * tune::PAWN_CORR_FACTOR() as i64 / CORR_DIVISOR
        + non_pawn_entry * tune::NON_PAWN_CORR_FACTOR() as i64 / CORR_DIVISOR
        + minor_entry * tune::MINOR_CORR_FACTOR() as i64 / CORR_DIVISOR
        + cont_corr * tune::CONT_CORR_FACTOR() as i64 / CORR_DIVISOR) as i32;
    let material = td.pos.material() / 32;
    let mat_mul = (tune::OPT_MAT_SCALE() + material) as i64;
    let opt_mul = (tune::OPT_MAT_BASE() + material) as i64;
    let blended =
        ((raw_eval as i64 * mat_mul + td.optimism[stm.index()] as i64 * opt_mul / 32) / 1024) as i32;
    let scaled_eval = blended as i64
        * (tune::FIFTY_MOVE_SCALE() - td.pos.halfmove_clock as i32) as i64
        / tune::FIFTY_MOVE_SCALE() as i64;
    let static_eval =
        (scaled_eval as i32 + correction_value).clamp(-SCORE_EVAL_MAX, SCORE_EVAL_MAX);

    // The draw the side to move can force: 0, the score the node raises alpha to.
    let draw = 0;
    if mode == 1 && static_eval >= draw {
        return;
    }
    let weight_depth = depth.max(tune::REP_CORR_MIN_DEPTH());
    let bonus = ((draw - static_eval) as i64
        * weight_depth as i64
        * tune::CORR_UPDATE_FACTOR() as i64
        / 1024)
        .clamp(-(CORRHIST_LIMIT / 4) as i64, (CORRHIST_LIMIT / 4) as i64) as i32;
    st!(td, s, s.rep_corr_updates += 1;);
    give_corrections(td, shared, ply, bonus);
}

/// Ask for every correction cell the child will read once it has a static
/// evaluation: the four structure-keyed slots and the two continuation cells.
///
/// Called right after `make_move`, the first moment the child's pawn, minor and
/// non-pawn keys exist; the child then probes the table and runs the network before
/// it reads them, which covers the latency. The child's ply-1 move is the one just
/// made, at `ply`, read against the subtables of the moves 2 and 4 plies before the
/// child — the same cells, in the same order, as the correction it computes.
#[inline(always)]
fn prefetch_corrections(td: &ThreadData, shared: &SharedState, ply: usize) {
    let pos = &td.pos;
    shared.corr_of(td.numa_node).prefetch(
        pawn_corr_kind(pos),
        pos.pawn_key,
        pos.minor_key,
        pos.non_pawn_key,
        pos.side_to_move,
    );
    let base = ply + 1 + SS_OFFSET;
    let last = &td.stack[base - 1];
    if last.played_move == Move::NONE {
        return;
    }
    for offset in [2, 4] {
        let prev = &td.stack[base - offset];
        if prev.played_move != Move::NONE {
            ContCorrectionHistory::prefetch(
                prev.cont_corr_ptr as *const _,
                last.moved_piece,
                last.played_move.to_sq(),
            );
        }
    }
}

/// Evaluate the position using NNUE (if a trained network is loaded) or PeSTO fallback.
/// Returns 0 immediately for trivially drawn pawnless endgames (insufficient material).
///
/// Bring this ply's NNUE accumulators up to date if the node still owes it (#231).
///
/// A node that takes its eval from the TT never runs the network, but its children
/// update their accumulators from it: left behind, they would walk further back, past
/// `THREAT_CHAIN_MAX` into a full threat recompute. The update waits for the first
/// child (null move, ProbCut, move loop): a node that cuts off before pushing one
/// (TT cutoff, RFP, razoring, stand-pat) no longer pays for an update nobody reads.
#[inline(always)]
fn settle_accumulators(td: &mut ThreadData, owed: &mut bool) {
    if *owed {
        *owed = false;
        td.nnue.ensure_all_updated(&td.pos);
    }
}

/// Child evaluation: at a deep node without a TT move, the look-ahead of the move
/// picker sees little, because the children of its quiets have no TT entry yet. The
/// best `CHILD_EVAL_COUNT` quiets (the killers and the countermove among them) whose
/// child has none get it evaluated by the network (make, evaluate, unmake). What the
/// move gains on the node's own raw evaluation is added to its score, scaled by
/// `CHILD_EVAL_MUL`, so the history and the refutation bonuses keep their say and the
/// evaluated quiets do not move as a block against the others (with
/// `CHILD_EVAL_CENTER` at 0, the child's evaluation alone, as the look-ahead adds it;
/// with `CHILD_EVAL_QS`, a null-window quiescence search at beta instead of the
/// static evaluation). The child's evaluation is stored as an eval-only TT entry: when
/// the child is searched it does not ask the network again, and the look-ahead of
/// later iterations sees it.
#[inline(never)]
fn child_eval_rescore(
    td: &mut ThreadData,
    shared: &SharedState,
    picker: &mut MovePicker,
    ply: usize,
    node_raw_eval: i32,
    beta: i32,
) {
    debug_assert!(td.pos.checkers == 0, "child eval: node in check");
    debug_assert!(node_raw_eval != SCORE_NONE && !is_beyond_eval(node_raw_eval));
    debug_assert!(ply + 1 < MAX_PLY, "child eval: ply {ply} at the limit");
    st!(td, s, s.child_eval[0] += 1;);
    let n = picker
        .pending_quiets()
        .min(tune::CHILD_EVAL_COUNT().max(0) as usize);
    let mut changed = false;
    for i in 0..n {
        let m = picker.pending_quiet(i).mv;
        let piece = td.pos.board[m.from_sq().index()];
        debug_assert!(piece != Piece::NONE, "child eval: no piece for {}", m.to_uci());
        // A child with an entry has had its look-ahead term already.
        if tune::CHILD_EVAL_SKIP_TT() != 0
            && shared
                .tt
                .probe(child_tt_key(&td.pos, m, piece), ply as i32 + 1, 0)
                .is_some()
        {
            st!(td, s, s.child_eval[2] += 1;);
            continue;
        }
        if !movegen::is_legal(&td.pos, m) {
            continue;
        }
        if tune::CHILD_EVAL_QS() != 0 {
            // The child's value once captures are resolved: a null-window quiescence
            // search at beta, fail-soft. Its nodes count against the budget.
            let saved = *td.ss(ply);
            {
                let conthist_ptr = td.cont_history.subtable_ptr(false, piece, m.to_sq());
                let cont_corr_ptr = td.cont_correction.subtable_ptr(piece, m.to_sq());
                let se = td.ss_mut(ply);
                se.played_move = m;
                se.moved_piece = piece;
                se.is_capture = false;
                se.conthist_ptr = conthist_ptr;
                se.cont_corr_ptr = cont_corr_ptr;
            }
            td.nnue.push(m, &td.pos);
            td.pos.make_move(m);
            let v = -quiescence::<NonPv>(td, shared, -beta, -beta + 1, ply + 1);
            td.pos.unmake_move(m);
            td.nnue.pop();
            *td.ss_mut(ply) = saved;
            if td.should_stop() {
                return;
            }
            st!(td, s, s.child_eval[1] += 1;);
            let v = v.clamp(-SCORE_EVAL_MAX, SCORE_EVAL_MAX);
            let gain = if tune::CHILD_EVAL_CENTER() != 0 { v - node_raw_eval } else { v };
            let mut delta = gain * tune::CHILD_EVAL_MUL();
            if v >= beta {
                delta += tune::CHILD_EVAL_QS_BONUS();
            }
            picker.adjust_pending_quiet(i, delta);
            changed = true;
            continue;
        }
        td.nnue.push(m, &td.pos);
        td.pos.make_move(m);
        let child = if td.pos.checkers == 0 {
            let ev = evaluate_pos(td, false);
            Some((ev, td.pos.tt_key(), td.used_lazy_eval))
        } else {
            None
        };
        td.pos.unmake_move(m);
        td.nnue.pop();
        let Some((ev, key, lazy)) = child else {
            st!(td, s, s.child_eval[3] += 1;);
            continue;
        };
        st!(td, s, s.child_eval[1] += 1;);
        debug_assert!(!is_beyond_eval(ev), "child eval: {ev} looks like a proof");
        if tune::CHILD_EVAL_STORE() != 0 && !lazy {
            shared.tt.store(
                key,
                crate::tt::DEPTH_EVAL_ONLY,
                ev,
                SCORE_NONE,
                Bound::None,
                Move::NONE,
                ply as i32 + 1,
                false,
            );
        }
        let gain = if tune::CHILD_EVAL_CENTER() != 0 {
            -ev - node_raw_eval
        } else {
            -ev
        };
        picker.adjust_pending_quiet(
            i,
            gain * tune::CHILD_EVAL_MUL(),
        );
        changed = true;
    }
    if changed {
        picker.resort_quiets(false);
    }
}

/// Lazy eval, in quiescence only (`allow_lazy`): when NNUE is loaded and the
/// incremental PeSTO score exceeds `LAZY_EVAL_THRESHOLD`, skip the expensive NNUE
/// forward pass and return PeSTO directly. The main search always asks the
/// network: its pruning decisions (reverse futility, futility, null move) are
/// where a material count blind to an attack does the damage, while quiescence
/// only stands pat and tries captures. Sets `td.used_lazy_eval` so callers can
/// guard correction history (which is trained against NNUE, not PeSTO).
#[inline]
fn evaluate_pos(td: &mut ThreadData, allow_lazy: bool) -> i32 {
    let eval = evaluate_unbounded(td, allow_lazy);
    // Never a value the pruning guards would take for a proof (the network has no
    // bound of its own, and an evaluation returned at the ply limit is used raw).
    eval.clamp(-SCORE_EVAL_MAX, SCORE_EVAL_MAX)
}

#[inline(always)]
fn evaluate_unbounded(td: &mut ThreadData, allow_lazy: bool) -> i32 {
    // Whatever answers below, the node must not take the doubt head's sums of an
    // earlier position for its own.
    if tune::DOUBT_HEAD() != 0 {
        crate::doubt::forget();
    }
    // Insufficient material: immediate draw for trivially drawn pawnless endgames
    if td.pos.pieces[Piece::WHITE_PAWN.index()] == 0
        && td.pos.pieces[Piece::BLACK_PAWN.index()] == 0
        && eval::is_material_draw(&td.pos)
    {
        td.used_lazy_eval = false;
        return 0;
    }
    st!(td, s, s.eval_calls += 1;);
    if td.skill.active {
        return handicapped_eval(td);
    }
    if nnue::network::has_network() {
        if allow_lazy {
            let pesto = td.pos.lazy_eval();
            if pesto.abs() > tune::LAZY_EVAL_THRESHOLD() {
                st!(td, s, s.lazy_evals += 1;);
                td.used_lazy_eval = true;
                return pesto;
            }
        }
        td.used_lazy_eval = false;
        let eval = td.nnue.evaluate(&td.pos);
        #[cfg(feature = "datagen")]
        if let Some(sampler) = td.tree_sampler.as_mut() {
            sampler.offer(&td.pos);
        }
        st!(td, s, {
            let (passes, groups) = crate::nnue::forward::take_nnz_tally();
            s.nnz_evals += passes;
            s.nnz_groups += groups;
            use crate::nnue::threats::tally;
            let t = tally::take();
            for (cause, n) in s.threat_full.iter_mut().zip(&t[tally::FULL_ROOT..]) {
                *cause += n;
            }
            s.threat_applied += t[tally::APPLIED];
            s.threat_full_rows += t[tally::THREAT_ROWS];
            s.pawn_rows += t[tally::PAWN_ROWS];
            s.pawn_rows_scratch += t[tally::PAWN_ROWS_SCRATCH];
            s.pawn_cache_hits += t[tally::PAWN_HITS];
            s.acc_pst_null += t[tally::PST_NULL_COPIES];
            s.acc_pst_updates += t[tally::PST_UPDATES];
            s.acc_pst_refreshes += t[tally::PST_REFRESHES];
            s.acc_threat_null += t[tally::THREAT_NULL_COPIES];
            s.acc_threat_empty += t[tally::THREAT_EMPTY_BATCHES];
            s.acc_threat_batches += t[tally::THREAT_BATCHES];
        });
        eval
    } else {
        td.used_lazy_eval = false;
        td.pos.lazy_eval()
    }
}

/// What a weakened opponent thinks the position is worth.
///
/// Two things happen here that do not happen at full strength. The engine's judgement is
/// cut down to what the level is allowed to have — material only at the bottom, then
/// piece squares, then the network — and the result is then pushed off the truth by an
/// amount the position itself decides. Both are needed: a player who judges accurately
/// and then guesses is erratic, and one who judges crudely but consistently is merely a
/// weaker engine. Together they misunderstand the position and stay wrong about it.
///
/// The lazy-eval gate is deliberately not used here. It exists to save a forward pass
/// when the score is already decisive, and these levels are capped at a handful of plies
/// where nothing needs saving; skipping it keeps the blend reading one consistent
/// judgement rather than two different ones from position to position.
#[cold]
#[inline(never)]
fn handicapped_eval(td: &mut ThreadData) -> i32 {
    let fidelity = td.skill.rung.eval_fidelity;
    debug_assert!((skill::FIDELITY_MATERIAL..=skill::FIDELITY_NNUE).contains(&fidelity));

    // How far apart two neighbouring judgements sit on the fidelity scale.
    const SPAN: i32 = skill::FIDELITY_PESTO - skill::FIDELITY_MATERIAL;
    let blend = |coarse: i32, fine: i32, weight: i32| {
        debug_assert!((0..=SPAN).contains(&weight));
        (coarse * (SPAN - weight) + fine * weight) / SPAN
    };

    let judgement = if fidelity <= skill::FIDELITY_MATERIAL {
        eval::material_eval(&td.pos)
    } else if fidelity < skill::FIDELITY_PESTO {
        blend(
            eval::material_eval(&td.pos),
            td.pos.lazy_eval(),
            fidelity - skill::FIDELITY_MATERIAL,
        )
    } else if fidelity == skill::FIDELITY_PESTO || !nnue::network::has_network() {
        td.pos.lazy_eval()
    } else {
        let pesto = td.pos.lazy_eval();
        blend(
            pesto,
            td.nnue.evaluate(&td.pos),
            fidelity - skill::FIDELITY_PESTO,
        )
    };

    // Correction history is trained against a clean network eval, so a handicapped
    // search must neither consult it nor feed it. This is the flag the callers already
    // use to say exactly that.
    td.used_lazy_eval = true;
    skill::noise(judgement, td.pos.key, &td.skill)
}

/// Update continuation history at offsets [1, 2, 4, 6] from the current ply.
/// Skip distant conthist updates when in check: only offsets 1 and 2 are
/// updated while in check, avoiding noise in the distant continuation
/// history tables (offsets 4 and 6).
///
/// Every table saturates on the move's combined continuation score, weighted
/// towards the most recent moves (2, 1, 1, 1/2), not on its own entry alone.
fn update_continuation_histories(
    td: &mut ThreadData,
    ply: usize,
    piece: Piece,
    to: Square,
    bonus: i32,
    in_check: bool,
) {
    const OFFSETS: [usize; 4] = [1, 2, 4, 6];
    let idx = ply + SS_OFFSET;
    let mut ptrs = [std::ptr::null(); 4];
    let mut base = 0;
    for (k, &offset) in OFFSETS.iter().enumerate() {
        if idx >= offset {
            let entry = &td.stack[idx - offset];
            if entry.played_move != Move::NONE {
                ptrs[k] = entry.conthist_ptr;
                let v = ContinuationHistory::get(entry.conthist_ptr, piece, to);
                // The previous move weighs double, the oldest one half.
                base += match offset {
                    1 => 2 * v,
                    6 => v / 2,
                    _ => v,
                };
            }
        }
    }
    let gravity = tune::CONT_GRAVITY();
    for (k, &offset) in OFFSETS.iter().enumerate() {
        // While in check, skip writes to the distant continuation histories (ss-4, ss-6)
        if in_check && offset > 2 {
            break;
        }
        if !ptrs[k].is_null() {
            let weight = match offset {
                1 => tune::CONTHIST_BONUS_PLY1(),
                2 => tune::CONTHIST_BONUS_PLY2(),
                4 => tune::CONTHIST_BONUS_PLY4(),
                _ => tune::CONTHIST_BONUS_PLY6(),
            };
            debug_assert!(bonus.abs() < 1 << 20, "history bonus {bonus} out of range");
            let ch_bonus = bonus * weight / 1024;
            ContinuationHistory::update_with_base(ptrs[k], piece, to, ch_bonus, base, gravity);
        }
    }
}

/// Mate in N moves (not plies), engine's point of view. Negative if we are getting mated.
fn mate_in_moves(score: i32) -> Option<i32> {
    if !is_mate_score(score) {
        return None;
    }
    Some(if score > 0 {
        (SCORE_MATE - score + 1) / 2
    } else {
        -(SCORE_MATE + score + 1) / 2
    })
}

/// Displayed score of the unproven-win sentinel ([`SCORE_UNPROVEN_WIN`]) on the
/// normalized scale: below the `cp 20000` of a proven tablebase result, above any
/// evaluation.
const UNPROVEN_WIN_CP: i32 = 10000;

/// Format a score as UCI string ("cp N", "mate N", or clamped TB score).
///
/// With `normalize`, an ordinary score is converted to the pawn-anchored display scale,
/// where +100 means the side to move expects to win half its games. Mate and tablebase
/// scores are on no scale at all and pass through either way.
///
/// The unproven-win sentinel, a mate or tablebase result the 50-move rule may void,
/// is no evaluation either: converted, it read as a number that changed with the
/// material on the board (`cp 10162` in an endgame, 13745 in the opening). It shows
/// as a fixed `cp 10000` instead. The raw scale keeps its internal value.
fn format_score(score: i32, pos: &Position, normalize: bool) -> String {
    if let Some(mate_ply) = mate_in_moves(score) {
        format!("mate {mate_ply}")
    } else if is_tb_score(score) {
        // TB win/loss: display as large cp value (UCI convention)
        let tb_cp = if score > 0 { 20000 } else { -20000 };
        format!("cp {tb_cp}")
    } else if normalize && score.abs() >= SCORE_UNPROVEN_WIN {
        debug_assert_eq!(score.abs(), SCORE_UNPROVEN_WIN, "no evaluation above SCORE_EVAL_MAX");
        format!("cp {}", UNPROVEN_WIN_CP * score.signum())
    } else if normalize {
        format!("cp {}", crate::wdl::to_cp(score, pos))
    } else {
        format!("cp {score}")
    }
}

/// The ` wdl W D L` suffix of an `info` line, or nothing when the option is off.
fn wdl_suffix(score: i32, pos: &Position, show: bool) -> String {
    if !show {
        return String::new();
    }
    let (w, d, l) = crate::wdl::wdl(score, pos);
    format!(" wdl {w} {d} {l}")
}

/// Extend the PV of a decisive TB root move by successive DTZ probes.
///
/// After normal search, the PV typically contains only 1-2 moves because 50-move
/// scaling crushes eval deep in the tree. This function builds the full PV to mate
/// by replaying DTZ probes position-by-position, choosing the move with best DTZ rank.
/// Tie-breaks minimize opponent mobility.
///
/// Capped at half a move-overhead per MultiPV line when a clock is running: the
/// walk is display-only and must not eat the move. Without DTZ the extension
/// cannot make progress toward mate, so it stops after validating the search PV.
///
/// The position is left unchanged (all moves are undone at the end).
#[cfg(feature = "syzygy")]
pub(crate) fn syzygy_extend_pv(
    pos: &mut Position,
    rm: &mut crate::threads::RootMove,
    has_clock: bool,
    multi_pv: usize,
) {
    debug_assert!(rm.pv_len > 0, "TB PV extension needs the root move");
    debug_assert!(multi_pv > 0, "multi_pv {multi_pv} must be positive");

    let started = crate::time::Instant::now();
    let abort = || -> bool {
        has_clock
            && 2 * multi_pv as u128 * started.elapsed().as_millis() >= tune::MOVE_OVERHEAD() as u128
    };
    if abort() {
        return;
    }

    // Step 0: play the root move
    pos.make_move(rm.pv[0]);
    let mut ply = 1;

    // Step 1: validate existing PV moves (keep only TB-optimal ones)
    while ply < rm.pv_len {
        let pv_move = rm.pv[ply];
        if let Some((ranked, _)) = crate::tb::rank_root_moves(pos)
            && let Some(&(_, best_rank, _)) = ranked.first()
        {
            let pv_rank = ranked
                .iter()
                .find(|(m, _, _)| *m == pv_move)
                .map(|(_, r, _)| *r);
            if pv_rank != Some(best_rank) {
                break;
            }
        } else {
            break;
        }
        pos.make_move(pv_move);
        ply += 1;
        if pos.draw_by_fifty_move_rule() || pos.draw_by_repetition(ply as i32) {
            pos.unmake_move(pv_move);
            ply -= 1;
            break;
        }
        if abort() {
            break;
        }
    }
    rm.pv_len = ply;

    // Step 2: extend PV via successive DTZ probes
    loop {
        if abort() || pos.draw_by_fifty_move_rule() {
            break;
        }
        // Ranked by DTZ: every certain win otherwise ranks alike, and the line would
        // follow the mobility tie-break instead of the shortest path to mate.
        let Some((ranked, dtz)) = crate::tb::rank_root_moves_by_dtz(pos) else {
            break;
        };
        // WDL ranks a win but does not point at mate. Walking it can loop until
        // MAX_PLY on a seven-piece WDL-only root.
        if !dtz || ranked.is_empty() {
            break;
        }
        let mut legal_buf = ArrayBuf::<Move, MAX_MOVES>::new();
        if movegen::generate_legal_moves(pos, &mut legal_buf) == 0 {
            break;
        }

        // Pick best move with tie-breaking by opponent mobility
        let best_rank = ranked[0].1;
        let best_moves: Vec<_> = ranked
            .iter()
            .take_while(|(_, r, _)| *r == best_rank)
            .collect();

        let best_move = if best_moves.len() == 1 {
            best_moves[0].0
        } else {
            let mut best = best_moves[0].0;
            let mut best_tiebreak = i32::MIN;
            for &&(mv, _, _) in &best_moves {
                pos.make_move(mv);
                let mut opp_buf = ArrayBuf::<Move, MAX_MOVES>::new();
                let opp_count = movegen::generate_legal_moves(pos, &mut opp_buf);
                let mut score = -(opp_count as i32);
                for i in 0..opp_count {
                    if is_capture(pos, opp_buf[i]) {
                        score -= 100;
                    }
                }
                pos.unmake_move(mv);
                if score > best_tiebreak {
                    best_tiebreak = score;
                    best = mv;
                }
            }
            best
        };

        if ply >= MAX_PLY {
            break;
        }
        rm.pv[ply] = best_move;
        ply += 1;
        rm.pv_len = ply;
        pos.make_move(best_move);

        if pos.draw_by_fifty_move_rule() || pos.draw_by_repetition(ply as i32) {
            pos.unmake_move(best_move);
            ply -= 1;
            rm.pv_len = ply;
            break;
        }
    }

    // Undo all moves (position unchanged)
    for i in (0..ply).rev() {
        pos.unmake_move(rm.pv[i]);
    }

    if abort() {
        out!(
            "info string Syzygy based PV extension requires more time, increase Move Overhead as needed."
        );
    }
}

/// Score and depth published for one root line. `tb_score` is `Some` when the
/// root is in the tables: it then replaces any search score short of a mate,
/// a table draw (0) included. `None` means the line has nothing to report.
fn displayed_root_score(
    search: Option<(i32, i32)>,
    tb_score: Option<i32>,
    completed_depth: i32,
) -> Option<(i32, i32)> {
    debug_assert!(
        search.is_none_or(|(_, d)| d > 0),
        "a searched line has a depth"
    );
    match (search, tb_score) {
        (Some((s, d)), Some(tb)) if !is_mate_score(s) => Some((tb, d)),
        (Some(line), _) => Some(line),
        (None, Some(tb)) => Some((tb, completed_depth.max(1))),
        (None, None) => None,
    }
}

/// Score and depth one root line is reported at, `None` when it has nothing to say.
fn reported_line(td: &ThreadData, rm: &crate::threads::RootMove) -> Option<(i32, i32)> {
    // Each line is reported at the depth its score comes from: a line the
    // current iteration did not reach keeps the depth that scored it. When
    // root_in_tb, the DTZ-best move might not be the search-best move, so
    // fall back to tb_score for display.
    let search_score = if rm.depth > 0 {
        Some((rm.score, rm.depth))
    } else {
        None
    };

    // TB score override: prefer TB score over search score. A table draw
    // (tb_score == 0) is overridden too: with every root move drawing, the
    // search score is only the eval of a position the tables have settled.
    #[cfg(feature = "syzygy")]
    let use_tb = td.tb_config.root_in_tb;
    #[cfg(not(feature = "syzygy"))]
    let use_tb = false;

    let (score, d) = displayed_root_score(
        search_score,
        use_tb.then_some(rm.tb_score),
        td.completed_depth,
    )?;
    // A promoted move stands at the last completed depth so that it sorts ahead of
    // the previous best, but its score comes from the iteration after: the one the
    // bound lines just published. Reported there, not one ply back.
    if rm.in_progress {
        debug_assert!(rm.depth > 0, "a promoted score without a depth");
        return Some((score, d + 1));
    }
    Some((score, d))
}

/// Whether a root line is published with its tablebase score rather than its search
/// score: the root is in the tables and the search has not found a mate there.
fn shows_tb_score(td: &ThreadData, rm: &crate::threads::RootMove) -> bool {
    #[cfg(feature = "syzygy")]
    return td.tb_config.root_in_tb && !is_mate_score(rm.score);
    #[cfg(not(feature = "syzygy"))]
    {
        let _ = (td, rm);
        false
    }
}

/// Print UCI info lines for all PV lines at the current depth.
pub(crate) fn print_multi_pv_info(td: &ThreadData, shared: &SharedState, multi_pv: usize) {
    let elapsed = td.tm.elapsed_ms().max(1);
    // With helpers running, the pool's counters (to the nearest 512 per thread) give
    // the search's total; alone, the thread's own count is exact and never smaller.
    let nodes = td.nodes.max(shared.nodes_searched());
    let nps = nodes * 1000 / elapsed;
    let hashfull = shared.tt.hashfull();
    let cpuload = shared.cpu_load();
    let tb_hits = td.reported_tb_hits(shared);

    for (i, rm) in td.root_moves[..multi_pv].iter().enumerate() {
        let Some((score, d)) = reported_line(td, rm) else {
            continue;
        };

        let score_str = format_score(score, &td.pos, crate::uci::normalize_score());
        let wdl = wdl_suffix(score, &td.pos, crate::uci::show_wdl());
        // The bound of a promoted fail-high qualifies the search score. A line that
        // shows the tables' score in its place is exact: flagging it would make an
        // interface treat the tablebase value as a transient window (#28).
        let bound = if rm.lower_bound && !shows_tb_score(td, rm) {
            " lowerbound"
        } else {
            ""
        };
        print_one_pv(
            td,
            &rm.pv[..rm.pv_len],
            rm.sel_depth,
            i + 1,
            d,
            &score_str,
            bound,
            &wdl,
            nodes,
            nps,
            tb_hits,
            cpuload,
            hashfull,
            elapsed,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn print_one_pv(
    td: &ThreadData,
    pv: &[Move],
    sel_depth: i32,
    multipv: usize,
    depth: i32,
    score_str: &str,
    bound: &str,
    wdl: &str,
    nodes: u64,
    nps: u64,
    tb_hits: u64,
    cpuload: Option<u32>,
    hashfull: usize,
    elapsed: u64,
) {
    let mut pv_str = String::new();
    for (j, mv) in pv.iter().enumerate() {
        if j > 0 {
            pv_str.push(' ');
        }
        pv_str.push_str(&mv.to_uci_960(td.pos.chess960));
    }

    // Always emit multipv: ChessBase indexes analysis lines by it, even at 1.
    let cpuload = cpuload.map_or_else(String::new, |load| format!(" cpuload {load}"));
    out!(
        "info depth {depth} seldepth {sel_depth} multipv {multipv} score {score_str}{bound}{wdl} nodes {nodes} nps {nps}{cpuload} hashfull {hashfull} tbhits {tb_hits} time {elapsed} pv {pv_str}",
    );
    crate::threads::note_output(elapsed);
}

fn print_refutations(td: &ThreadData) {
    for rm in td.root_moves.iter().skip(1) {
        let moves = rm.refutation[..rm.refutation_len]
            .iter()
            .map(|mv| mv.to_uci_960(td.pos.chess960))
            .collect::<Vec<_>>()
            .join(" ");
        out!("info refutation {moves}");
    }
}

/// Below this many nodes no aspiration bound is printed. A short search fails high
/// and low a score of times, and a stream of bound lines can hang an interface (Fritz
/// among them) for nothing: the exact line follows within milliseconds. A long
/// search, where a re-search can take seconds, still shows its bounds; the heartbeat
/// keeps a quiet one alive meanwhile.
const BOUND_LINE_MIN_NODES: u64 = 10_000_000;

/// Whether an aspiration bound is worth a line: never in MultiPV, where the line under
/// search would show a window score among the exact ones of the others, and only once
/// the search has run long enough for a re-search to keep the interface waiting.
fn bound_line_wanted(multi_pv: usize, nodes: u64, min_nodes: u64) -> bool {
    debug_assert!(multi_pv > 0, "multi_pv {multi_pv} must be positive");
    multi_pv == 1 && nodes > min_nodes
}

/// Whether the root move under search is worth showing (`currmove`, `currline`, the
/// move of a heartbeat). Same threshold as the bound lines (#46): a fail-high at the
/// root moves its move to the front, and a `currmove … currmovenumber 1` printed while
/// its bound line is held back names a candidate that no line seen so far contains.
pub(crate) fn long_search(nodes: u64) -> bool {
    nodes > BOUND_LINE_MIN_NODES
}

/// Print the partial line of an aspiration fail-high or fail-low.
///
/// A fail-high already has its move: the line that beat beta sits in `td.pv[0]`, and it
/// is the one the interface must see. The move still at the front of `root_moves` is the
/// previous iteration's winner — the very line the search is in the middle of refuting —
/// so pairing it with the new score would show a move and a score that belong to two
/// different variations, for as long as the re-search takes.
///
/// A fail-low has no new line to show: no move raised alpha, so the best move known is
/// still the one at the front, and only its score has become an upper bound.
fn print_bound_line(
    td: &ThreadData,
    shared: &SharedState,
    depth: i32,
    score: i32,
    fail_high: bool,
) {
    if td.root_moves.is_empty() {
        return;
    }
    // Aspiration bounds are centipawn windows. With the root in the tables the
    // GUI (Fritz) treats them as the eval, so the display flickers +2 / +200 on a
    // win, or shows the eval of a table draw. Exact `info` already publishes
    // tb_score; skip the transient bound.
    #[cfg(feature = "syzygy")]
    if td.tb_config.root_in_tb {
        return;
    }
    let nodes = td.nodes.max(shared.nodes_searched());
    // The unit tests read the bound lines of short searches, so they see every one.
    let min_nodes = if cfg!(test) { 0 } else { BOUND_LINE_MIN_NODES };
    if !bound_line_wanted(td.multi_pv, nodes, min_nodes) {
        return;
    }
    let elapsed = td.tm.elapsed_ms().max(1);
    let nps = nodes * 1000 / elapsed;
    let idx = td.pv_index.min(td.root_moves.len() - 1);
    let use_search_pv = fail_high && td.pv_len[0] > 0;
    debug_assert!(
        !use_search_pv || td.root_moves.iter().any(|rm| rm.mv == td.pv[0][0]),
        "bound line: pv[0][0] is not a root move"
    );
    let (pv, sel_depth) = if use_search_pv {
        (&td.pv[0][..td.pv_len[0]], td.seldepth)
    } else {
        let rm = &td.root_moves[idx];
        (&rm.pv[..rm.pv_len], rm.sel_depth)
    };
    print_one_pv(
        td,
        pv,
        sel_depth,
        idx + 1,
        depth,
        &format_score(score, &td.pos, crate::uci::normalize_score()),
        if fail_high {
            " lowerbound"
        } else {
            " upperbound"
        },
        &wdl_suffix(score, &td.pos, crate::uci::show_wdl()),
        nodes,
        nps,
        td.reported_tb_hits(shared),
        shared.cpu_load(),
        shared.tt.hashfull(),
        elapsed,
    );
}

/// Put the root move that has just failed high at the front of its line.
///
/// Its score becomes the lower bound the fail-high proved, flagged as such. It goes
/// first whatever the previous best scored at the last completed depth: the retry
/// searches it first, and a search stopped before the iteration settles plays it, as
/// the finished iteration would have.
fn promote_fail_high(td: &mut ThreadData, pv_idx: usize, end: usize, completed: i32, bound: i32) {
    promote_root_move(td, pv_idx, end, completed, bound, true);
}

/// Put the root move of the PV just found (`td.pv[0][0]`) at the front of its line,
/// with `score` from the iteration in progress: the lower bound of a fail-high, or an
/// exact score that raised alpha inside the window.
///
/// Its depth becomes the last completed iteration, the depth it sorts at; it goes first
/// whatever the previous best scored there, and the moves it passes keep their order.
/// Stopped before the iteration settles, the search then plays the move the iteration
/// has proved best so far. A move already first with an exact score at that depth at
/// least as good as a fail-high bound is left as it is.
fn promote_root_move(
    td: &mut ThreadData,
    pv_idx: usize,
    end: usize,
    completed: i32,
    score: i32,
    lower_bound: bool,
) {
    // A root in the tables is promoted like any other: the line is restricted to the
    // moves of one tablebase rank, whose search scores compare, so the move found best
    // is a move the tables accept.
    let pv_len = td.pv_len[0];
    if pv_len == 0 || completed < 1 {
        return;
    }
    debug_assert!(pv_idx < end && end <= td.root_moves.len(), "promote: line {pv_idx}..{end}");
    let mv = td.pv[0][0];
    let Some(off) = td.root_moves[pv_idx..end].iter().position(|rm| rm.mv == mv) else {
        return;
    };
    let i = pv_idx + off;
    let rm = &mut td.root_moves[i];
    debug_assert!(rm.depth <= completed, "a root move scored beyond the last completed depth");
    if lower_bound && i == pv_idx && rm.depth == completed && !rm.lower_bound && rm.score >= score
    {
        return;
    }
    rm.score = score;
    rm.in_progress = true;
    rm.lower_bound = lower_bound;
    rm.depth = completed;
    rm.pv[..pv_len].copy_from_slice(&td.pv[0][..pv_len]);
    rm.pv_len = pv_len;
    rm.sel_depth = td.seldepth;
    td.root_moves[pv_idx..=i].rotate_right(1);
    debug_assert!(td.root_moves[pv_idx].mv == mv, "promoted move not first");
    if pv_idx == 0 {
        td.best_move = td.root_moves[0].mv;
        td.best_score = td.root_moves[0].score;
    }
}

/// A root move's running average after one more finished search of it: the midpoint
/// with the new score, which may be a fail-low or fail-high bound.
///
/// A decisive score is not averaged with evaluations, nor evaluations with it: the
/// midpoint would centre the next window in no man's land (issue #21).
fn running_average(avg: i32, score: i32) -> i32 {
    debug_assert!(known_score(score), "running average of a sentinel {score}");
    if avg == SCORE_NONE || is_beyond_eval(score) || is_beyond_eval(avg) {
        score
    } else {
        (avg + score) / 2
    }
}

/// The average the next move's time management compares against: the front root
/// move's, or the score handed on beside it when that move never finished a search.
/// An unknown average reads as a large drop and gives the move the time ceiling, which
/// only the first move of a game deserves.
fn previous_avg_score(root_moves: &[crate::threads::RootMove], best_previous_score: i32) -> i32 {
    match root_moves.first() {
        Some(rm) if known_score(rm.avg_score) => rm.avg_score,
        _ => best_previous_score,
    }
}

/// The TT move ProbCut may try first: a noisy move (capture, en passant, queen
/// promotion) that wins at least `see_threshold`, `Move::NONE` otherwise.
///
/// A quiet underpromotion is refused like any quiet move. It used to pass, every
/// promotion being let through and SEE accepting them all, and was then recorded on
/// the stack as a capture that the main search classes as quiet. A stale or colliding
/// TT entry can carry a move that does not fit the position: everywhere else the
/// MovePicker validates the TT move before use, but SEE is probed here first.
fn probcut_tt_move(pos: &Position, tt_move: Move, see_threshold: i32) -> Move {
    if tt_move != Move::NONE
        && movegen::is_pseudo_legal(pos, tt_move)
        && !is_quiet(pos, tt_move)
        && crate::see::see(pos, tt_move, see_threshold)
    {
        tt_move
    } else {
        Move::NONE
    }
}

/// Syzygy root move ranking.
/// Tries DTZ first (precise, 50-move aware), then WDL fallback.
/// Sets tb_rank/tb_score on each root move, sorts by DTZ rank.
/// When DTZ is available, cardinality=0 → no in-tree probing needed.
#[cfg(feature = "syzygy")]
pub(crate) fn rank_tb_root(td: &mut ThreadData) {
    debug_assert!(!td.tb_config.ranked, "the root ranked twice in one search");
    td.tb_config.ranked = true;
    if td.root_moves.is_empty() {
        return;
    }
    if !td.datagen_mode
        && let Some((ranked, dtz_available)) = crate::tb::rank_root_moves(&td.pos)
    {
        // The ranking is counted once for the pool when the lines are printed (see
        // `ThreadData::reported_tb_hits`): every thread holds the same ranking.
        td.tb_config.root_in_tb = true;
        for (mv, rank, score) in &ranked {
            if let Some(rm) = td.root_moves.iter_mut().find(|r| r.mv == *mv) {
                rm.tb_rank = *rank;
                rm.tb_score = *score;
            }
        }
        // Sort by DTZ rank descending (best move first)
        td.root_moves.sort_by(|a, b| b.tb_rank.cmp(&a.tb_rank));
        // A certain win: every winning move ranks alike for the search, which looks
        // for a mate among them. The DTZ order picks the move played when it finds
        // none (see `ThreadPool::play_shortest_conversion`).
        if is_win(td.root_moves[0].tb_score)
            && let Some((by_dtz, true)) = crate::tb::rank_root_moves_by_dtz(&td.pos)
        {
            for (mv, rank, _) in &by_dtz {
                if let Some(rm) = td.root_moves.iter_mut().find(|r| r.mv == *mv) {
                    rm.dtz_rank = *rank;
                }
            }
        }
        // A search stopped before depth one plays the best ranked move, not the first
        // one generated.
        td.best_move = td.root_moves[0].mv;
        // DTZ at the root, or a loss/draw: nothing in-tree will change the result.
        // A WDL-only win used to probe at TB_LARGEST (7 with 7WDL loaded). Every
        // node of a 7-piece tree is then a WDL hit that does not distinguish
        // winning moves, and analysis can stall for tens of seconds with no
        // `info` line. Probe one cardinality below, where DTZ usually lives, so
        // a capture into 6-piece still sees the tables.
        let losing = ranked.first().is_some_and(|(_, _, s)| *s <= 0);
        td.tb_config.cardinality = if dtz_available || losing {
            0
        } else {
            let cap = crate::tb::max_pieces().saturating_sub(1);
            debug_assert!(
                cap < crate::tb::max_pieces() || crate::tb::max_pieces() <= 1,
                "WDL-only in-tree cardinality {cap} must be below TB_LARGEST {}",
                crate::tb::max_pieces()
            );
            cap
        };
    }
}

/// Run iterative deepening and return the best move found.
/// Prints UCI `info` lines after each depth (main thread only).
/// Supports Multi-PV: searches td.multi_pv principal variations per depth.
pub fn search(td: &mut ThreadData, shared: &SharedState) {
    td.nodes = 0;
    td.qs_nodes = 0;
    // Note: killers and stack are already cleared in prepare_search

    let is_main = td.id == 0;
    // Owning the clock and reporting to stdout are two different jobs: an interface
    // driving the engine in-process wants the first without the second.
    let reports = is_main && !td.silent;

    // Nothing to search: the game is already over on the board. A well-behaved interface
    // never asks, having seen the mate itself, but one that does must get an answer
    // rather than a dead engine — and the iterative deepening below assumes throughout
    // that there is a root move to talk about.
    if td.root_moves.is_empty() {
        td.best_move = Move::NONE;
        td.best_score = if td.pos.checkers != 0 { -SCORE_MATE } else { 0 };
        td.completed_depth = 0;
        if reports {
            let score = if td.pos.checkers != 0 {
                "mate 0"
            } else {
                "cp 0"
            };
            out!("info depth 0 score {score}");
        }
        return;
    }

    // One below MAX_PLY: the deepest a node may be searched to (see `alpha_beta`).
    let requested_max_depth = td.tm.max_depth().min(MAX_PLY as i32 - 1);
    // Search past an otherwise binding depth limit while pondering. Once ponderhit
    // arrives, the first completed iteration at or beyond the requested depth returns.
    let max_depth = if td.pondering {
        MAX_PLY as i32 - 1
    } else {
        requested_max_depth
    };

    // Syzygy root move ranking, unless the pool has already ranked the root for every
    // thread (`start_search_armed`). Callers that run a search on their own (dump,
    // relabel, the interface's engine) still get it here.
    #[cfg(feature = "syzygy")]
    if !td.tb_config.ranked {
        rank_tb_root(td);
    }

    // Follow-PV guard: reset the PV recorded from the previous iteration
    td.last_iteration_pv_len = 0;

    // Time management state, alive for the whole search. Fed on every iteration,
    // pondering included — there the stop test only raises `stop_on_ponderhit` —
    // so the first iteration after a ponderhit already has a rescaled bound to
    // answer to.
    let mut time_reduction = 1.0f64;
    let mut tot_best_move_changes = 0.0f64;
    let mut last_best_move_depth = 0i32;
    // Not seeded from `td.best_move`: `prepare_search` preloads that with the
    // first legal move, and depth 1 would then look like a move that never
    // changed even when it did.
    let mut prev_best_move = Move::NONE;
    // Scores of the last four iterations, seeded from the move just played so the
    // first iteration already has something to fall from. Zero where there is
    // nothing to compare to.
    let seed = if known_score(td.best_previous_score) {
        td.best_previous_score
    } else {
        0
    };
    let mut iter_value = [seed; 4];
    let mut iter_idx = 0usize;
    if is_main {
        shared
            .best_move_changes
            .store(0, std::sync::atomic::Ordering::Relaxed);
    }

    'id: for depth in 1..=max_depth {
        td.root_depth = depth;

        // Age out root instability: a change three iterations ago says less about
        // this position than a change in the last one.
        tot_best_move_changes /= 2.0;

        // Multi-PV: full root search for each requested principal variation.
        // Each PV line gets its own aspiration window centered on its running average.
        // After each PV, stable sort brings the winner to root_moves[pv_idx].
        //
        // Reference: CPW — Principal Variation § Multiple PVs
        let multi_pv = td.multi_pv.min(td.root_moves.len());

        // Tablebase rank groups: with the root in the tables, root_moves are sorted by
        // rank, and each line searches only the moves of its own rank — the moves the
        // tables already put below it are never searched, and a better-ranked move is
        // never displaced by the evaluation of a worse one. A new group starts when the
        // lines reach the end of the previous one. Without tables every rank is 0 and
        // the group is the whole list.
        td.pv_last = 0;

        // Follow-PV guard: each line walks the PV its own move had at the end of the
        // previous iteration. Taken before any line runs: a line rewrites the PVs of
        // the moves that come after it.
        for rm in td.root_moves.iter_mut() {
            let len = if rm.depth > 0 { rm.pv_len } else { 0 };
            debug_assert!(len <= MAX_PLY + 1);
            rm.previous_pv[..len].copy_from_slice(&rm.pv[..len]);
            rm.previous_pv_len = len;
        }

        for pv_idx in 0..multi_pv {
            td.pv_index = pv_idx;
            td.seldepth = 0;
            if pv_idx == td.pv_last {
                let rank = td.root_moves[pv_idx].tb_rank;
                td.pv_last = td.root_moves[pv_idx..]
                    .iter()
                    .position(|rm| rm.tb_rank != rank)
                    .map_or(td.root_moves.len(), |off| pv_idx + off);
            }
            let pv_last = td.pv_last;
            debug_assert!(pv_idx < pv_last && pv_last <= td.root_moves.len());

            let len = td.root_moves[pv_idx].previous_pv_len;
            td.last_iteration_pv[..len].copy_from_slice(&td.root_moves[pv_idx].previous_pv[..len]);
            td.last_iteration_pv_len = len;

            // Aspiration window centered on this PV's running average
            let prev_avg = td.root_moves[pv_idx].avg_score;
            let mut alpha = -SCORE_INFINITE;
            let mut beta = SCORE_INFINITE;
            let mut delta = tune::ASP_INITIAL_DELTA();
            debug_assert!(delta > 0, "aspiration: initial delta {} <= 0", delta);

            // No window once the score has left the evaluation range: a mate
            // or tablebase score moves by plies, not by centipawns, and the
            // running average of such a score with the evaluations before it
            // is a number in no man's land — a window centred there fails on
            // every retry and each failure stores its ghost bound in the table
            // (issue #21: `lowerbound -13293` at the root of a lost endgame).
            if depth >= tune::ASP_MIN_DEPTH() && prev_avg != SCORE_NONE && !is_beyond_eval(prev_avg)
            {
                delta += prev_avg.abs() / tune::ASP_SCORE_DIV();
                alpha = (prev_avg - delta).max(-SCORE_INFINITE);
                beta = (prev_avg + delta).min(SCORE_INFINITE);
            }

            // Optimism: bias eval toward root's running average
            if prev_avg != SCORE_NONE {
                let stm = td.pos.side_to_move;
                td.optimism[stm.index()] =
                    tune::OPT_NUMERATOR() * prev_avg / (prev_avg.abs() + tune::OPT_OFFSET());
                td.optimism[stm.flip().index()] = -td.optimism[stm.index()];
            }

            // Aspiration retry loop
            let score;
            let mut failed_high_cnt = 0i32;
            // The root value as the mate hunt sees it: the last completed
            // iteration, then the fail-soft return of each retry — a fail-low
            // spiral toward a forced loss switches the hunt on before the window
            // has caught up with the score.
            let mut root_value = td.root_moves[pv_idx].score;
            loop {
                td.seek_mate = depth >= SEEK_MATE_MIN_DEPTH
                    && root_value != -SCORE_INFINITE
                    && root_value != SCORE_NONE
                    && root_value.abs() >= SEEK_MATE_SCORE;
                // Reduce depth on repeated fail-highs
                let adjusted_depth = (depth - failed_high_cnt).max(1);
                td.root_delta = (beta - alpha).max(1);
                let s =
                    alpha_beta::<Root>(td, shared, alpha, beta, adjusted_depth, 0, false, false);

                if td.should_stop() {
                    score = s;
                    break;
                }

                root_value = s;
                // A root failing low wants more time than its share: a ponder search
                // that had spent it goes on past the hit.
                if s <= alpha {
                    td.stop_on_ponderhit = false;
                }
                // The score has left the evaluation range: a window is
                // pointless, and halving one edge towards a decisive other
                // edge would put a bound in no man's land — every cutoff
                // under it then returns a blend of an evaluation and a proof.
                if is_beyond_eval(s) && (s <= alpha || s >= beta) {
                    if reports {
                        print_bound_line(td, shared, depth, s, s >= beta);
                    }
                    // A fail-high onto a mate or a tablebase win is promoted like any
                    // other (#36): the full-window re-search below is the longest there
                    // is, and stopped in it the engine must play the move it has just
                    // published, not the previous iteration's.
                    if s >= beta {
                        promote_fail_high(td, pv_idx, pv_last, depth - 1, s);
                    }
                    alpha = -SCORE_INFINITE;
                    beta = SCORE_INFINITE;
                    failed_high_cnt = 0;
                    continue;
                }
                if s <= alpha {
                    st!(td, st_, st_.asp_fail_low += 1;);
                    if reports {
                        print_bound_line(td, shared, depth, s, false);
                    }
                    // Where beta lands between the old bounds, in 1024ths of the way up
                // from alpha.
                let w = tune::ASP_FAIL_LOW_BETA();
                beta = (alpha * (1024 - w) + beta * w) / 1024;
                    alpha = (s - delta).max(-SCORE_INFINITE);
                    failed_high_cnt = 0;
                } else if s >= beta {
                    st!(td, st_, st_.asp_fail_high += 1;);
                    if reports {
                        print_bound_line(td, shared, depth, s, true);
                    }
                    // Raise alpha behind the bound just established: a re-search at
                    // the reduced depth that falls back below it is then a fail-low,
                    // which restores the full depth, rather than an exact score that
                    // would close the iteration on what the shallow search saw.
                    alpha = (beta - delta).max(alpha);
                    beta = (s + delta).min(SCORE_INFINITE);
                    failed_high_cnt += 1;
                    promote_fail_high(td, pv_idx, pv_last, depth - 1, s);
                } else {
                    score = s;
                    break;
                }

                delta += delta / tune::ASP_WIDEN_DIV();
                debug_assert!(delta > 0, "aspiration: delta {} <= 0 after widening", delta);

                // Past the fallback width, the window opens on the side that failed
                // only. After a fail-high alpha stays raised behind the bound: a full
                // window at the reduced depth could not fail low, and its exact score
                // would close the iteration on what the shallow search saw, below a
                // move already proven better. A fail-low has restored the full depth
                // and reset the count, which therefore tells the two sides apart.
                if delta >= tune::ASP_FALLBACK_DELTA() {
                    if failed_high_cnt > 0 {
                        beta = SCORE_INFINITE;
                    } else {
                        alpha = -SCORE_INFINITE;
                    }
                }
            }
            debug_assert!(
                td.should_stop() || failed_high_cnt == 0 || alpha > -SCORE_INFINITE,
                "an iteration closed at reduced depth {failed_high_cnt} on a full-window score"
            );

            // Abort if stopped mid-search
            if td.should_stop() && td.best_move != Move::NONE {
                break 'id;
            }

            // Find the root move that alpha_beta selected as best (td.pv[0][0])
            // and update its score, depth and PV. Other root moves keep the score and
            // depth of the iteration that last chose them; the sort by depth then
            // brings the winner to root_moves[pv_idx]. Running averages are kept by
            // the root node itself, for every move it finishes.
            let pv_len = td.pv_len[0];
            if pv_len > 0 {
                let best_mv = td.pv[0][0];
                if let Some(rm) = td.root_moves[pv_idx..pv_last]
                    .iter_mut()
                    .find(|rm| rm.mv == best_mv)
                {
                    debug_assert!(
                        depth > rm.depth || pv_idx > 0,
                        "a line scored twice at one depth"
                    );
                    rm.previous_score = rm.score;
                    rm.score = score;
                    rm.depth = depth;
                    rm.in_progress = false;
                    rm.lower_bound = false;
                    rm.pv[..pv_len].copy_from_slice(&td.pv[0][..pv_len]);
                    rm.pv_len = pv_len;
                    rm.sel_depth = td.seldepth;
                }
            }

            // Sort the line's rank group by depth then score, descending: the move just
            // scored comes first, older winners keep their rank, and the moves never
            // scored stay behind. Stable sort preserves order among ties.
            td.root_moves[pv_idx..pv_last]
                .sort_by(|a, b| b.depth.cmp(&a.depth).then_with(|| b.score.cmp(&a.score)));
            // The first line decides the move. Followed at once rather than at the end
            // of the iteration: stopped while a later line is searched, the engine must
            // play the move whose line it has just published, and ponder on its reply.
            if pv_idx == 0 {
                td.best_move = td.root_moves[0].mv;
                td.best_score = td.root_moves[0].score;
            }
        }

        // Abort if stopped mid-search
        if td.should_stop() && td.best_move != Move::NONE {
            break;
        }

        // Separate root searches can disagree slightly because their histories and TT
        // state evolve between PVs. The wire contract is simpler: multipv 1 is the
        // highest reported score, followed by the remaining lines in score order.
        #[cfg(feature = "syzygy")]
        td.root_moves[..multi_pv].sort_by(|a, b| {
            b.tb_rank
                .cmp(&a.tb_rank)
                .then_with(|| b.depth.cmp(&a.depth))
                .then_with(|| b.score.cmp(&a.score))
        });
        #[cfg(not(feature = "syzygy"))]
        td.root_moves[..multi_pv]
            .sort_by(|a, b| b.depth.cmp(&a.depth).then_with(|| b.score.cmp(&a.score)));

        // Best move from top root move
        if !td.root_moves.is_empty() {
            td.best_move = td.root_moves[0].mv;
            td.best_score = td.root_moves[0].score;

        }

        // Time management: rescale what this move was expected to cost by how much
        // the position is still moving underneath it. A best move that keeps
        // changing, a score that is falling, a tree still spread over several root
        // moves all buy time; a root that has settled gives it back.
        //
        // Reference: CPW — Search Progression § Soft bound (best move stability, eval stability)
        if td.best_move != prev_best_move {
            last_best_move_depth = depth;
        }
        prev_best_move = td.best_move;

        if is_main && td.tm.has_clock() {
            // Every thread's root changes, taken and zeroed for the next
            // iteration. Main thread only: a helper doing it would swallow counts
            // that never reach the one thread holding the clock.
            tot_best_move_changes += shared
                .best_move_changes
                .swap(0, std::sync::atomic::Ordering::Relaxed)
                as f64;
        }
        // A ponder search that has spent its share is done deciding: the budget is
        // no longer rescaled, and the reduction handed to the next move stays the one
        // the decision was taken on. A root fail-low reopens it.
        if is_main && td.tm.has_clock() && !td.stop_on_ponderhit {
            let best = td.best_score;

            // Worse than the move just played, or worse than four iterations ago,
            // and the position deserves more than it was given. An unknown previous
            // score reads as a large drop, so the first move of a game gets the
            // ceiling — the right answer with nothing to compare against.
            let falling_eval = ((TM_FALL_BASE
                + TM_FALL_PREV * (td.best_previous_avg_score - best) as f64
                + TM_FALL_ITER * (iter_value[iter_idx] - best) as f64)
                / 100.0)
                .clamp(TM_FALL_MIN, TM_FALL_MAX);

            // How long the best move has held: a smooth step in depth around the
            // iteration it last changed at, weighed against the step the previous
            // move ended on. A position that settled last move settles cheaper now.
            let center = last_best_move_depth as f64 + TM_STABLE_CENTER;
            time_reduction = TM_STABLE_BASE
                + TM_STABLE_SPAN
                    / (TM_STABLE_OFFSET + (-TM_STABLE_SLOPE * (depth as f64 - center)).exp());
            let reduction = (TM_REDUCTION_BASE + td.previous_time_reduction)
                / (TM_REDUCTION_DIV * time_reduction);

            let instability = TM_INSTABILITY_BASE
                + TM_INSTABILITY_MUL * tot_best_move_changes / td.thread_count as f64;

            // Nearly the whole tree spent under one root move: nothing is competing
            // with it any more, so there is little left to learn by staying.
            let effort = td.root_moves[0].nodes_spent * 100_000 / td.nodes.max(1);
            let high_effort = if effort >= TM_EFFORT_THRESHOLD {
                TM_EFFORT_MUL
            } else {
                1.0
            };

            let mut total =
                td.tm.optimum_ms() as f64 * falling_eval * reduction * instability * high_effort;
            // One legal move: play it. The cap is for whoever is watching — the
            // search has nothing to decide.
            if td.root_moves.len() == 1 {
                total = total.min(TM_FORCED_MOVE_MS);
            }
            debug_assert!(total >= 0.0, "time budget {total} must not be negative");
            td.tm.set_soft_limit(total as u64);
        }
        iter_value[iter_idx] = td.best_score;
        iter_idx = (iter_idx + 1) & 3;

        td.completed_depth = depth;

        // Submit PV positions for online TB probing (main thread only).
        // Positions along the PV are the most likely to be re-searched at deeper
        // depths in the next iteration and to occur in actual play.
        #[cfg(feature = "online-tb")]
        if is_main
            && crate::online_tb::is_enabled()
            && !td.root_moves.is_empty()
            && td.root_moves[0].pv_len > 0
        {
            crate::online_tb::submit_pv_positions(
                &td.pos,
                &td.root_moves[0].pv,
                td.root_moves[0].pv_len,
            );
        }

        if reports {
            // Only as many lines as were asked for: a weakened level searches extra ones
            // for its own use, and an interface that asked for one wants one.
            let multi_pv = td
                .multi_pv
                .min(td.reported_multi_pv)
                .min(td.root_moves.len());

            // Extend PV for decisive TB root moves via successive DTZ probes.
            // Builds the full path to mate by successive DTZ probes.
            #[cfg(feature = "syzygy")]
            if td.tb_config.root_in_tb {
                for i in 0..multi_pv {
                    let rm = &mut td.root_moves[i];
                    // A mate is already a complete PV. A line not searched at this
                    // depth was extended when it last printed. A cursed result never
                    // reaches mate within the 50-move rule: nothing to walk.
                    if is_tb_score(rm.tb_score) && rm.depth == depth && !is_mate_score(rm.score) {
                        syzygy_extend_pv(&mut td.pos, rm, td.tm.has_clock(), multi_pv);
                    }
                }
            }

            print_multi_pv_info(td, shared, multi_pv);
            if td.report_refutations && td.tm.elapsed_ms() >= 1000 {
                print_refutations(td);
            }
        }

        // `go mate N` has its answer as soon as the root score is a mate within N moves,
        // given or suffered: either way there is nothing left for the search to find.
        let mate_found = td.mate_limit.is_some_and(|n| {
            !td.pondering
                && td.root_moves.first().is_some_and(|rm| {
                    mate_in_moves(rm.score).is_some_and(|m| m != 0 && m.abs() <= n)
                })
        });

        // The first thread to prove the mate ends the search for the whole pool, or
        // only itself when it spends a node budget of its own.
        if mate_found {
            if td.per_thread_nodes {
                td.stopped = true;
            } else {
                STOP.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            break;
        }

        // Detect ponderhit transition between iterations
        if td.pondering && !PONDER.load(std::sync::atomic::Ordering::Relaxed) {
            td.pondering = false;
        }
        if !td.pondering && depth >= requested_max_depth {
            break;
        }

        // Soft time and soft node checks after each iteration (main thread only;
        // helpers have infinite limits — except in datagen, where every worker
        // carries its own limits). The iteration that crossed the node budget
        // was allowed to finish; the hard cap in check_limits catches explosions.
        // Both count from `go`, the ponder included. A ponder search past them
        // goes on until ponderhit or stop, and answers as soon as the hit comes.
        if td.stop_on_ponderhit || td.tm.should_stop_soft() || td.nodes >= td.tm.soft_nodes() {
            if !td.pondering {
                break;
            }
            td.stop_on_ponderhit = true;
        }
    }

    // Hand this search's tail to the next move: time management compares the
    // position in front of it to the one just played. Read before
    // `apply_variety`, which rewrites the best score for a weakened level.
    td.previous_time_reduction = time_reduction;
    td.best_previous_score = if known_score(td.best_score) {
        td.best_score
    } else {
        SCORE_NONE
    };
    td.best_previous_avg_score = previous_avg_score(&td.root_moves, td.best_previous_score);

    apply_variety(td);
    // The move handed back and the line its ponder move and last `info` come from.
    debug_assert!(
        td.root_moves.first().is_none_or(|rm| rm.mv == td.best_move),
        "best move {} is not the front root move {}",
        td.best_move.to_uci(),
        td.root_moves[0].mv.to_uci()
    );
}

/// Whether a score is a real evaluation rather than a sentinel.
///
/// `SCORE_NONE` and `±SCORE_INFINITE` all appear where a search never produced a
/// number; feeding one into an arithmetic comparison would read as a swing of
/// thirty thousand centipawns.
#[inline]
fn known_score(score: i32) -> bool {
    score.abs() < SCORE_INFINITE
}

/// Lets a weakened level pick between the root moves it found worth playing.
///
/// Run once, after the search has finished, on the scores of the last completed
/// iteration — the lines it resolved all carry that depth. Nothing about the search
/// itself changes: the moves and their scores are exactly what they were, and only
/// which one is handed back differs. Full strength never reaches the body.
fn apply_variety(td: &mut ThreadData) {
    if !td.skill.active || td.skill.rung.variety_moves <= 1 || td.root_moves.is_empty() {
        return;
    }
    // Only the lines the multi-PV search actually resolved have a score to compare.
    let last = td.root_moves[0].depth;
    let scored = td
        .root_moves
        .iter()
        .take_while(|rm| rm.depth == last && rm.depth > 0 && rm.score != SCORE_NONE)
        .count();
    if scored <= 1 {
        return;
    }
    let scores: Vec<i32> = td.root_moves[..scored].iter().map(|rm| rm.score).collect();
    let chosen = skill::variety_pick(&td.skill, td.pos.key, &scores);
    debug_assert!(chosen < scored);
    if chosen == 0 {
        return;
    }
    // The chosen move moves to the front, which is where the caller and the ponder-move
    // extraction both look. The follow-PV guard is not touched: the next search clears it.
    td.root_moves.swap(0, chosen);
    debug_assert!(td.root_moves[0].depth == last, "the chosen line was resolved");
    td.best_move = td.root_moves[0].mv;
    // Its score at the last completed iteration (`previous_score` is the one before).
    td.best_score = td.root_moves[0].score;
}

/// Alpha-beta search with Principal Variation Search (PVS).
///
/// Uses null-window searches for non-PV moves: if a move might beat alpha,
/// re-search with the full [alpha, beta] window. Compile-time `NodeType`
/// (Root/Pv/NonPv) eliminates branches at zero runtime cost.
///
/// Reference: CPW — [Principal Variation Search](https://www.chessprogramming.org/Principal_Variation_Search)
///
/// The parameter list is long because every one of them is per-node state that the
/// recursion threads through; bundling them into a struct would put a copy on every
/// call in the hottest function of the engine.
#[allow(clippy::too_many_arguments)]
fn alpha_beta<NT: NodeType>(
    td: &mut ThreadData,
    shared: &SharedState,
    mut alpha: i32,
    mut beta: i32,
    mut depth: i32,
    ply: usize,
    skip_null: bool,
    cut_node: bool,
) -> i32 {
    // No depth beyond what the table can store: extensions have no ceiling of their own,
    // and an iteration at 127 plus one would be written as -128 into the entry's i8 —
    // the deepest entry of the search then never cuts and is the first replaced.
    depth = depth.min(MAX_PLY as i32 - 1);
    // Fundamental search invariants
    debug_assert!(alpha < beta, "alpha_beta: alpha {} >= beta {}", alpha, beta);
    debug_assert!(
        alpha >= -SCORE_INFINITE,
        "alpha_beta: alpha {} < -INF",
        alpha
    );
    debug_assert!(beta <= SCORE_INFINITE, "alpha_beta: beta {} > INF", beta);
    debug_assert!(ply < MAX_PLY, "alpha_beta: ply {} >= MAX_PLY", ply);
    debug_assert!(
        depth < MAX_PLY as i32,
        "alpha_beta: depth {} too large",
        depth
    );
    // Non-PV = null-window
    debug_assert!(
        NT::PV || alpha == beta - 1,
        "alpha_beta: non-PV with non-null window: [{}, {}]",
        alpha,
        beta
    );
    // PV and cut_node mutually exclusive
    debug_assert!(
        !(NT::PV && cut_node),
        "alpha_beta: PV + cut_node at ply {}",
        ply
    );
    // ROOT must correspond to ply == 0
    debug_assert!(!NT::ROOT || ply == 0, "alpha_beta: ROOT at ply {}", ply);

    td.pv_len[ply] = 0;

    // This ply's double-extension count starts as the path's: the move loop raises it
    // for each move it extends twice, but the null move and ProbCut search children
    // without passing through it, and those children read it — a sibling's or a
    // cousin's value until now.
    td.ss_mut(ply).double_extensions = if ply > 0 {
        td.ss(ply - 1).double_extensions
    } else {
        0
    };

    // This ply's static eval is not cleared on entry. Every node writes it before it
    // has a child, so a descendant only ever reads what an ancestor computed; and a
    // singular or null-move verification, which searches this same ply again, must
    // leave the calling node's evaluation in place when it returns before evaluating.

    // Leaf node: drop into quiescence. It checks the limits itself on entry, at the
    // same node count, so checking them here first would do the work twice. At the
    // last ply the overflow guard below answers instead.
    if depth <= 0 && ply < MAX_PLY - 1 {
        qss! { crate::qsstat::call(crate::qsstat::K_LEAF); }
        return quiescence::<NT>(td, shared, alpha, beta, ply);
    }

    // Check time limits
    td.check_limits(shared);
    if td.should_stop() {
        return 0;
    }

    // Ply overflow guard
    if ply >= MAX_PLY - 1 {
        return if td.pos.in_check() {
            0
        } else {
            evaluate_pos(td, false)
        };
    }
    debug_assert!(depth > 0);

    td.nodes += 1;
    td.seldepth = td.seldepth.max(ply as i32 + 1);
    st!(td, s, {
        let nt = if NT::ROOT {
            0
        } else if NT::PV {
            1
        } else {
            2
        };
        s.ab_nodes[nt] += 1;
        s.nodes_by_depth[depth.clamp(0, 31) as usize] += 1;
    });
    tr!(td, t, {
        let flags = if t.recording() {
            let mut f = 0u8;
            if td.pos.in_check() {
                f |= crate::tree::F_IN_CHECK;
            }
            if NT::PV {
                f |= crate::tree::F_PV;
            }
            if NT::ROOT {
                f |= crate::tree::F_ROOT;
            }
            if cut_node {
                f |= crate::tree::F_CUT_NODE;
            }
            if skip_null {
                f |= crate::tree::F_SKIP_NULL;
            }
            if td.stack[ply + SS_OFFSET].excluded != Move::NONE {
                f |= crate::tree::F_EXCLUDED;
            }
            f
        } else {
            0
        };
        t.enter(ply as u8, depth, flags, alpha, beta);
    });

    // Upcoming repetition: raise alpha to draw score, and let the correction tables
    // learn that the position is worth one
    if !NT::ROOT && alpha < 0 && td.pos.upcoming_repetition(ply) {
        learn_repetition_draw(td, shared, ply, depth);
        alpha = 0;
        if alpha >= beta {
            tree_ret!(td, ply, crate::tree::X_REPETITION, depth, alpha);
        }
    }

    // Draw detection: 3-fold repetition and 50-move rule (CPW: Repetition Detection).
    // Returns draw score (0) immediately. See position.rs::is_draw() for logic.
    if ply > 0 && td.pos.is_draw(ply as i32) {
        tree_ret!(td, ply, crate::tree::X_DRAW, depth, 0);
    }

    // Mate distance pruning: tighten alpha/beta bounds based on the shortest
    // possible mate from this ply. If a mate-in-N is already found, longer
    // lines cannot improve the score, so they can be safely pruned.
    //
    // Reference: CPW — Mate Distance Pruning
    if !NT::ROOT {
        alpha = alpha.max(mated_in(ply as i32));
        beta = beta.min(mate_in(ply as i32 + 1));
        if alpha >= beta {
            tree_ret!(td, ply, crate::tree::X_MATE_DISTANCE, depth, alpha);
        }
    }

    // Follow-PV guard: determine whether this node lies on the previous
    // iteration's PV. At the root follow_pv is always true. At other plies,
    // true only if the parent was on the PV AND its played move matches the
    // PV move at that ply.
    let follow_pv = NT::ROOT
        || (ply > 0
            && td.ss(ply - 1).follow_pv
            && (ply - 1) < td.last_iteration_pv_len
            && td.ss(ply - 1).played_move == td.last_iteration_pv[ply - 1]);
    td.ss_mut(ply).follow_pv = follow_pv;
    // The child ply's fail-high count restarts with this node's move loop.
    if ply + 1 < MAX_PLY {
        td.ss_mut(ply + 1).failhighs = 0;
    }
    // The children's killers come from this node's searches only: its siblings'
    // refutations at that ply belong to another position. Cleared before the
    // null move and ProbCut, whose quiet refutations are threats worth trying.
    // The root keeps its own: there is only one node at ply 0.
    if ply < MAX_PLY {
        td.killers.clear_ply(ply + 1);
    }

    let in_check = td.pos.in_check();
    let orig_alpha = alpha;

    // Prefetch TT cluster into L1 cache
    shared.tt.prefetch(td.pos.tt_key());

    // TT probe
    let tt_move;
    let mut tt_pv = NT::PV;
    let mut tt_depth = 0i32;
    let mut tt_score = SCORE_NONE;
    let mut tt_eval = SCORE_NONE;
    let tt_bound;
    let tt_hit;
    let excluded = td.ss(ply).excluded;
    // What the probe found, for the telemetry later in the node.
    #[cfg(feature = "stats")]
    let tinfo: crate::ttstat::HitInfo;
    st!(td, s, s.tt_probes += 1;);
    if let Some(hit) = shared
        .tt
        .probe(td.pos.tt_key(), ply as i32, td.pos.halfmove_clock)
    {
        tt_hit = true;
        tt_move = hit.mv;
        tt_pv |= hit.pv;
        tt_depth = hit.depth;
        tt_score = hit.score;
        tt_eval = hit.eval;
        tt_bound = hit.bound;
        st!(td, s, {
            s.tt_hits += 1;
            if tt_move != Move::NONE {
                s.tt_move_available += 1;
            }
        });
        #[cfg(feature = "stats")]
        {
            tinfo = tt_telemetry::main_probe::<NT>(td, shared, Some(&hit), depth, alpha, beta, excluded);
        }
        // TT cutoff: skip at PV nodes, skip during SE search,
        // skip at high halfmove_clock (Graph History Interaction fix).
        // The score is checked as well as the bound: a slot read while another thread
        // writes it can pair SCORE_NONE with the bound of the entry it replaces.
        // A fail-high within TT_CUT_DEEPER_MARGIN of beta is taken only from an entry
        // searched one ply deeper than this node: at equal depth the node is searched.
        // The closer to beta the score, the more often that search lands below it.
        // A score further up, or at beta or below on any bound, is taken at equal
        // depth.
        let deeper_margin = tune::TT_CUT_DEEPER_MARGIN();
        debug_assert!(deeper_margin >= 0, "deeper-entry margin {deeper_margin}");
        debug_assert!(hit.score == SCORE_NONE || hit.score.abs() <= SCORE_INFINITE, "table score {}", hit.score);
        if !NT::PV
            && !NT::ROOT
            && hit.depth >= depth + (hit.score > beta && hit.score - beta <= deeper_margin) as i32
            && excluded == Move::NONE
            && td.pos.halfmove_clock < 96
            && hit.score != SCORE_NONE
        {
            let cutoff = match hit.bound {
                Bound::Exact => true,
                Bound::Lower => hit.score >= beta,
                Bound::Upper => hit.score <= alpha,
                _ => false,
            };
            // Up to depth TT_CUT_GUARD_DEPTH a fail-high is taken from the table only
            // where a cutoff is expected: at any other node it contradicts the
            // expectation and is searched instead. A fail-low is taken everywhere.
            // At 0 the guard is off, the depth being at least 1 here.
            debug_assert!(alpha == beta - 1, "TT cutoff outside a null window");
            debug_assert!(depth >= 1, "TT cutoff at depth {depth}");
            let guard_depth = tune::TT_CUT_GUARD_DEPTH();
            debug_assert!(guard_depth >= 0, "TT cutoff guard depth {guard_depth}");
            let expected = cut_node || hit.score <= alpha || depth > guard_depth;
            if cutoff && expected {
                st!(td, s, s.tt_cutoffs += 1;);
                #[cfg(feature = "stats")]
                crate::ttstat::inc(&crate::ttstat::C.cut[1]);
                tree_ret!(td, ply, crate::tree::X_TT_CUTOFF, depth, hit.score);
            }
        }
    } else {
        tt_hit = false;
        tt_move = Move::NONE;
        tt_bound = Bound::Upper;
        #[cfg(feature = "stats")]
        {
            tinfo = tt_telemetry::main_probe::<NT>(td, shared, None, depth, alpha, beta, excluded);
        }
    }

    // At the root the move searched first is the one this thread has established for
    // its line: the best move of its last iteration, or the fail-high it has just
    // promoted. The shared table can hold anything by now — another thread's move, a
    // later multi-PV line's, a fail-low's fail-soft argmax — and the move it displaces
    // is then searched second, reduced and on a null window (#35). The table's move is
    // kept until the line has been scored once. Score, bound and depth stay the table's.
    let tt_move = if NT::ROOT && td.root_moves[td.pv_index].depth > 0 {
        debug_assert!(td.pv_index < td.root_moves.len());
        td.root_moves[td.pv_index].mv
    } else {
        tt_move
    };

    // TT move validation
    if tt_move != Move::NONE {
        debug_assert!(
            tt_move.from_sq().0 < 64 && tt_move.to_sq().0 < 64,
            "alpha_beta: TT move squares OOB: {} -> {}",
            tt_move.from_sq().0,
            tt_move.to_sq().0
        );
    }

    // Online TB cache probe (prefetched DTM from Lichess API).
    // Highest priority: DTM exact for ≤7 pieces, prefetched during opponent's turn.
    // Probed BEFORE GaiaTB and Syzygy — more pieces and exact DTM.
    // Cheap filters (piece count, castling) BEFORE Mutex to avoid lock contention
    // at millions of NPS in middlegame positions.
    #[cfg(feature = "online-tb")]
    if !NT::ROOT
        && excluded == Move::NONE
        && crate::online_tb::is_enabled()
        && td.pos.castling_rights == 0
        && td.pos.occupied().count_ones() <= 7
        && let Some(score) = crate::online_tb::probe(td.pos.key)
            .and_then(|entry| entry.score(ply as i32, td.pos.halfmove_clock))
    {
        td.tb_hits += 1;
        let bound = if score >= beta {
            Bound::Lower
        } else if score <= alpha {
            Bound::Upper
        } else {
            Bound::Exact
        };
        #[cfg(feature = "stats")]
        crate::ttstat::set_origin(crate::ttstat::O_TB, NT::PV);
        shared.tt.store(
            td.pos.tt_key(),
            (depth + 6).min(MAX_PLY as i32 - 1),
            SCORE_NONE,
            score,
            bound,
            Move::NONE,
            ply as i32,
            tt_pv,
        );
        tree_ret!(td, ply, crate::tree::X_TB_ONLINE, depth, score);
    }

    // GaiaTB DTM probe (3+4 piece endgames, exact mate score).
    // A mate beyond the 50-move horizon is declined by the probe, as Nalimov does.
    // Don't probe at root (root move ranking is handled by Syzygy/search itself),
    // don't probe in SE (excluded != NONE).
    // Skip positions with en passant rights: the tables don't encode EP,
    // so the DTM could be wrong when an EP capture changes the outcome.
    #[cfg(feature = "gaiatb")]
    if !NT::ROOT
        && excluded == Move::NONE
        && td.pos.castling_rights == 0
        && td.pos.ep_square == Square::NONE
        && td.pos.occupied().count_ones() <= 4
        && crate::dtm::available()
        && let Some(score) = crate::dtm::probe_position(&td.pos, ply as i32)
    {
        td.tb_hits += 1;
        let bound = if score >= beta {
            Bound::Lower
        } else if score <= alpha {
            Bound::Upper
        } else {
            Bound::Exact
        };
        #[cfg(feature = "stats")]
        crate::ttstat::set_origin(crate::ttstat::O_TB, NT::PV);
        shared.tt.store(
            td.pos.tt_key(),
            (depth + 6).min(MAX_PLY as i32 - 1),
            SCORE_NONE,
            score,
            bound,
            Move::NONE,
            ply as i32,
            tt_pv,
        );
        tree_ret!(td, ply, crate::tree::X_TB_DTM, depth, score);
    }

    // Nalimov DTM probe (3-6 piece endgames, disk-based with LRU cache).
    // Supports en passant natively (disjoint index ranges in Nalimov tables).
    // Only probe at sufficient depth to amortize disk I/O cost (Crafty pattern:
    // main search only, no qsearch, depth threshold).
    // Don't probe at root (handled by search/Syzygy) or in SE.
    #[cfg(feature = "nalimov")]
    if !NT::ROOT
        && excluded == Move::NONE
        && depth >= 2
        && td.pos.castling_rights == 0
        && td.pos.occupied().count_ones() <= crate::nalimov::max_pieces()
        && crate::nalimov::available()
        && let Some(score) = crate::nalimov::probe_position(&td.pos, ply as i32)
    {
        td.tb_hits += 1;
        let bound = if score >= beta {
            Bound::Lower
        } else if score <= alpha {
            Bound::Upper
        } else {
            Bound::Exact
        };
        #[cfg(feature = "stats")]
        crate::ttstat::set_origin(crate::ttstat::O_TB, NT::PV);
        shared.tt.store(
            td.pos.tt_key(),
            (depth + 6).min(MAX_PLY as i32 - 1),
            SCORE_NONE,
            score,
            bound,
            Move::NONE,
            ply as i32,
            tt_pv,
        );
        tree_ret!(td, ply, crate::tree::X_TB_NALIMOV, depth, score);
    }

    // Syzygy TB probe (non-root, non-SE only).
    // When DTZ is available (cardinality=0), skip in-tree probing entirely —
    // Pyrrhic handles everything via root ranking.
    // PV narrowing: syzygy_min/syzygy_max bound the search result.
    #[cfg_attr(not(feature = "syzygy"), allow(unused_mut))]
    let mut syzygy_min = -SCORE_INFINITE;
    #[cfg_attr(not(feature = "syzygy"), allow(unused_mut))]
    let mut syzygy_max = SCORE_INFINITE;
    #[cfg(feature = "syzygy")]
    if !NT::ROOT
        && excluded == Move::NONE
        && !td.datagen_mode
        && td.tb_config.cardinality > 0
        && td.pos.occupied().count_ones() <= td.tb_config.cardinality
        && td.pos.halfmove_clock == 0
        && td.pos.castling_rights == 0
        && let Some(wdl) = crate::tb::probe_wdl(&td.pos)
    {
        td.tb_hits += 1;

        let (tb_score, bound) = match wdl {
            crate::tb::Wdl::Win => (tb_win_in(ply as i32), Bound::Lower),
            crate::tb::Wdl::Loss => (tb_loss_in(ply as i32), Bound::Upper),
            crate::tb::Wdl::Draw => (0, Bound::Exact),
        };

        if bound == Bound::Exact
            || (bound == Bound::Lower && tb_score >= beta)
            || (bound == Bound::Upper && tb_score <= alpha)
        {
            // Store in TT with depth bonus (depth + 6)
            #[cfg(feature = "stats")]
            crate::ttstat::set_origin(crate::ttstat::O_TB, NT::PV);
            shared.tt.store(
                td.pos.tt_key(),
                (depth + 6).min(MAX_PLY as i32 - 1),
                SCORE_NONE,
                tb_score,
                bound,
                Move::NONE,
                ply as i32,
                tt_pv,
            );
            tree_ret!(td, ply, crate::tree::X_TB_WDL, depth, tb_score);
        }

        // Narrow alpha/beta for PV nodes
        if NT::PV {
            if bound == Bound::Lower {
                syzygy_min = tb_score;
                alpha = alpha.max(tb_score);
            }
            if bound == Bound::Upper {
                syzygy_max = tb_score;
            }
        }
    }

    // Static eval with correction history
    // Store SCORE_NONE when in check so improving fallback skips it
    let raw_eval: i32;
    let correction_value: i32;
    let static_eval: i32;
    // Capture lazy eval flag before child searches overwrite td.used_lazy_eval.
    // When lazy eval fired, correction history is neither applied nor updated
    // (correction tables are trained against NNUE, not PeSTO).
    let lazy_eval_this_node: bool;
    let mut accumulators_owed = false;
    if in_check {
        raw_eval = SCORE_NONE;
        static_eval = SCORE_NONE;
        correction_value = 0;
        lazy_eval_this_node = false;
    } else if excluded != Move::NONE {
        // A singular verification searches the node that called it, on the same
        // position: that node has evaluated it already, and its slot holds the
        // evaluation and the correction. Reading them back keeps both searches on one
        // static eval, whatever the correction tables learned in between.
        raw_eval = SCORE_NONE;
        static_eval = td.ss(ply).static_eval;
        correction_value = td.ss(ply).correction_value;
        debug_assert!(
            static_eval != SCORE_NONE && !is_beyond_eval(static_eval),
            "alpha_beta: singular verification without its node's eval ({})",
            static_eval
        );
        // The main search never evaluates lazily, so only a handicap makes it so.
        lazy_eval_this_node = td.skill.active;
        if nnue::network::has_network() {
            td.nnue.ensure_all_updated(&td.pos);
        }
    } else {
        // Reuse TT eval if available (avoids recomputing eval).
        // NOTE: when tt_eval is used, evaluate_pos() is NOT called, so
        // td.nnue.ensure_updated() does NOT run. The NNUE accumulator at
        // this ply may hold stale values from a previous search iteration.
        // This is fine because push_null() marks accurate=[false;2], forcing
        // any null-move child to walk back to a truly-accurate ancestor.
        // Do NOT change push_null() to eagerly clone the accumulator with
        // accurate=true — it would propagate stale values.
        td.used_lazy_eval = false;
        raw_eval = if tt_eval != SCORE_NONE {
            st!(td, s, s.tt_eval_reused += 1;);
            #[cfg(feature = "stats")]
            tt_telemetry::eval_reuse(crate::ttstat::MAIN, tinfo);
            tt_eval
        } else {
            evaluate_pos(td, false)
        };
        // A handicapped eval counts as lazy whatever produced it: the TT can hand back a
        // score a weakened search stored, which never reaches evaluate_pos and so would
        // otherwise be fed to the correction tables as if it were the network's opinion.
        lazy_eval_this_node = td.used_lazy_eval || td.skill.active;
        // A TT eval leaves the accumulators behind: they are settled before the
        // first child, so that children update incrementally from this ply.
        accumulators_owed = tt_eval != SCORE_NONE && nnue::network::has_network();
        if lazy_eval_this_node {
            // Lazy eval: PeSTO score used, skip correction history (trained against NNUE)
            correction_value = 0;
            let scaled_eval = raw_eval as i64
                * (tune::FIFTY_MOVE_SCALE() - td.pos.halfmove_clock as i32) as i64
                / tune::FIFTY_MOVE_SCALE() as i64;
            static_eval = (scaled_eval as i32).clamp(-SCORE_EVAL_MAX, SCORE_EVAL_MAX);
        } else {
            // Pawn correction history (weighted sum / 65536)
            let stm = td.pos.side_to_move;
            let corr = shared.corr_of(td.numa_node);
            let pawn_entry = corr.get(pawn_corr_kind(&td.pos), td.pos.pawn_key, stm) as i64;
            // Non-pawn correction: sum of both colors' non-pawn keys
            let non_pawn_entry = corr.get(CorrKind::NonPawnWhite, td.pos.non_pawn_key[0], stm)
                as i64
                + corr.get(CorrKind::NonPawnBlack, td.pos.non_pawn_key[1], stm) as i64;
            // Minor piece correction: N+B+K combined key
            let minor_entry = corr.get(CorrKind::Minor, td.pos.minor_key, stm) as i64;
            // Continuation correction history: subtable[ply-offset] indexed by move at ply-1
            let cont_corr = {
                let base = ply + SS_OFFSET;
                let mut cc = 0i64;
                for &offset in &[2, 4] {
                    if base > offset {
                        let prev = &td.stack[base - offset];
                        let last = &td.stack[base - 1];
                        if prev.played_move != Move::NONE && last.played_move != Move::NONE {
                            cc += ContCorrectionHistory::get(
                                prev.cont_corr_ptr as *const _,
                                last.moved_piece,
                                last.played_move.to_sq(),
                            ) as i64;
                        }
                    }
                }
                cc
            };
            correction_value = (pawn_entry * tune::PAWN_CORR_FACTOR() as i64 / CORR_DIVISOR
                + non_pawn_entry * tune::NON_PAWN_CORR_FACTOR() as i64 / CORR_DIVISOR
                + minor_entry * tune::MINOR_CORR_FACTOR() as i64 / CORR_DIVISOR
                + cont_corr * tune::CONT_CORR_FACTOR() as i64 / CORR_DIVISOR)
                as i32;
            // Optimism blending: material-weighted blend of raw eval + optimism
            let stm = td.pos.side_to_move;
            let material = td.pos.material() / 32;
            let mat_mul = (tune::OPT_MAT_SCALE() + material) as i64;
            let opt_mul = (tune::OPT_MAT_BASE() + material) as i64;
            let blended = ((raw_eval as i64 * mat_mul
                + td.optimism[stm.index()] as i64 * opt_mul / 32)
                / 1024) as i32;
            // 50-move rule scaling: eval * (scale - rule50) / scale
            let scaled_eval = blended as i64
                * (tune::FIFTY_MOVE_SCALE() - td.pos.halfmove_clock as i32) as i64
                / tune::FIFTY_MOVE_SCALE() as i64;
            static_eval = (scaled_eval as i32 + correction_value)
                .clamp(-SCORE_EVAL_MAX, SCORE_EVAL_MAX);
        }
        debug_assert!(
            !is_beyond_eval(static_eval),
            "alpha_beta: static_eval {} looks like a proof",
            static_eval
        );
        // A node without an entry writes its evaluation at once, before any pruning:
        // a node that leaves by RFP, the null move or the multi-cut leaves nothing
        // else behind, and when the position comes back (transposition, re-search,
        // verification) the network is not asked again. The raw evaluation, as the
        // final store writes it, so that the correction is applied afresh on reading.
        if !tt_hit && excluded == Move::NONE && !td.used_lazy_eval {
            st!(td, s, s.tt_stores += 1;);
            #[cfg(feature = "stats")]
            crate::ttstat::set_origin(crate::ttstat::O_EVAL, NT::PV);
            shared.tt.store(
                td.pos.tt_key(),
                crate::tt::DEPTH_EVAL_ONLY,
                raw_eval,
                SCORE_NONE,
                Bound::None,
                Move::NONE,
                ply as i32,
                tt_pv,
            );
        }
    }
    td.ss_mut(ply).static_eval = static_eval;
    td.ss_mut(ply).correction_value = correction_value;
    // How far the search tends to land from this node's static evaluation: read from
    // the network's own value, so a node without one (in check, singular verification,
    // lazy shortcut) has none.
    let doubt = if lazy_eval_this_node {
        Doubt::NONE
    } else {
        let reading = crate::doubt::read(
            raw_eval,
            td.pos.occupied().count_ones(),
            !accumulators_owed,
            crate::doubt::Site::Main,
        );
        st!(td, s, s.doubt_tally(0, &reading););
        reading.doubt
    };

    // Improving detection with 4-ply fallback
    let mut improvement = 0i32;
    if !in_check && ply >= 2 && td.ss(ply - 2).static_eval != SCORE_NONE {
        improvement = static_eval - td.ss(ply - 2).static_eval;
    } else if !in_check && ply >= 4 && td.ss(ply - 4).static_eval != SCORE_NONE {
        improvement = static_eval - td.ss(ply - 4).static_eval;
    }
    let improving = improvement > 0;

    tr!(td, t, {
        if t.recording() {
            let mut f = 0u8;
            if tt_hit {
                f |= crate::tree::EF_TT_HIT;
            }
            f |= crate::tree::bound_bits(tt_bound) << 1;
            if tt_pv {
                f |= crate::tree::EF_TT_PV;
            }
            if improving {
                f |= crate::tree::EF_IMPROVING;
            }
            if in_check {
                f |= crate::tree::EF_IN_CHECK;
            }
            t.eval(
                ply as u8,
                static_eval,
                raw_eval,
                tt_move.0,
                tt_score,
                tt_eval,
                tt_depth,
                f,
            );
        }
    });

    // Opponent worsening: the opponent's position got worse than expected.
    // static_eval + prev_eval > threshold means our eval exceeds the negation
    // of the parent's eval (opponent worsening heuristic).
    let opponent_worsening = !in_check && ply >= 1 && {
        let prev_eval = td.ss(ply - 1).static_eval;
        prev_eval != SCORE_NONE && static_eval + prev_eval > tune::OW_THRESHOLD()
    };

    // Static history: update butterfly history of the opponent's previous quiet
    // move based on eval change.
    if !in_check
        && excluded == Move::NONE
        && ply >= 1
        && !td.ss(ply - 1).is_capture
        && td.ss(ply - 1).played_move != Move::NONE
        && td.ss(ply - 1).static_eval != SCORE_NONE
    {
        let bonus = (tune::STATIC_HIST_FACTOR() * -(static_eval + td.ss(ply - 1).static_eval)
            / 128)
            .clamp(tune::STATIC_HIST_MIN(), tune::STATIC_HIST_MAX());
        let prev_move = td.ss(ply - 1).played_move;
        td.history.update(
            td.pos.side_to_move.flip(),
            prev_move,
            td.pos.prior_threats(),
            bonus,
        );
        // The same signal to the pawn history, when the previous move left the pawn
        // structure as it was: the current pawn key is then the parent's.
        let prev_piece = td.ss(ply - 1).moved_piece;
        if !tt_hit
            && prev_piece.piece_type() != PieceType::Pawn
            && prev_move.move_type() != MT_PROMOTION
        {
            debug_assert!(prev_piece != Piece::NONE, "static history: no moved piece");
            debug_assert!(
                prev_move.move_type() == MT_CASTLING
                    || td.pos.board[prev_move.to_sq().index()] == prev_piece,
                "static history: moved piece not on its target square"
            );
            let pawn_bonus = bonus * tune::STATIC_PAWN_HIST_MUL() / 1024;
            td.pawn_history
                .update(td.pos.pawn_key, prev_piece, prev_move.to_sq(), pawn_bonus);
        }
    }

    // Hindsight depth adjustment:
    // read the parent's LMR reduction (1/1024 ply) and clear it.
    let prior_reduction = if ply >= 1 {
        let r = td.ss(ply - 1).reduction;
        td.ss_mut(ply - 1).reduction = 0;
        r
    } else {
        0
    };

    if !NT::PV && !in_check {
        // Parent reduced heavily and opponent isn't declining: reduction was wrong
        if prior_reduction >= tune::HINDSIGHT_INC_MIN_R() && !opponent_worsening {
            depth = (depth + 1).min(MAX_PLY as i32 - 1);
            st!(td, s, s.hindsight_inc += 1;);
        }
        // Both evals sum large (comfortable position): reduce depth
        if prior_reduction >= tune::HINDSIGHT_DEC_MIN_R()
            && depth >= tune::HINDSIGHT_DEC_MIN_DEPTH()
            && ply >= 1
            && td.ss(ply - 1).static_eval != SCORE_NONE
            && static_eval + td.ss(ply - 1).static_eval > tune::HINDSIGHT_DEC_THRESHOLD()
        {
            depth -= 1;
            st!(td, s, s.hindsight_dec += 1;);
        }
    }

    // TT-refined eval: a bound from a search estimates the position better than the
    // static eval when it points the right way (a lower bound above it, an upper bound
    // below it, or an exact score). Only the pruning decisions below read it; the
    // stack keeps the static eval for improving, opponent worsening, hindsight and the
    // correction history. A mate, tablebase or unproven score is not an evaluation and
    // is never taken.
    let eval = if !in_check
        && excluded == Move::NONE
        && tt_score != SCORE_NONE
        && !is_beyond_eval(tt_score)
        && match tt_bound {
            Bound::Lower => tt_score > static_eval,
            Bound::Upper => tt_score < static_eval,
            Bound::Exact => true,
            _ => false,
        } {
        tt_score
    } else {
        static_eval
    };
    debug_assert!(
        in_check || !is_beyond_eval(eval),
        "alpha_beta: refined eval {eval} beyond the evaluation band"
    );
    #[cfg(feature = "stats")]
    tt_telemetry::refine(tinfo, eval, static_eval);

    // RFP ttHit multiplier: the RFP multiplier is modulated by ttHit.
    // Without TT info, the discount shrinks the mult → smaller margin →
    // easier cutoff. The effect scales with depth (multiplicative).
    let rfp_mult = tune::RFP_MARGIN() - tune::RFP_NO_TT_DISCOUNT() * (!tt_hit) as i32;
    debug_assert!(rfp_mult > 0, "rfp_mult negative: {}", rfp_mult);
    // Tried = every node the RFP below is allowed to judge: its depth cap (lowered
    // in the mate hunt) and its bound guards included.
    st!(td, s, {
        let max_depth = if td.seek_mate {
            SEEK_MATE_RFP_DEPTH
        } else {
            tune::RFP_MAX_DEPTH()
        };
        if !NT::PV
            && !in_check
            && excluded == Move::NONE
            && depth <= max_depth
            && !is_loss_or_unproven(beta)
            && !is_win_or_unproven(eval)
        {
            s.rfp.tried[crate::stats::db(depth)] += 1;
        }
    });
    // The margin follows the node's doubt: wider where the search tends to land well
    // below the static evaluation, narrower where it does not.
    let rfp_margin = {
        let margin = (rfp_mult * (depth * 1024 - tune::RFP_IMPROVING_MUL() * improving as i32)
            / 1024)
            .max(tune::RFP_MIN());
        (margin + margin * (tune::DOUBT_RFP() * doubt.down / crate::doubt::NEUTRAL) / 1024)
            .max(tune::RFP_MIN())
    };
    // Never against a decisive bound: with beta a mate or tablebase loss the
    // margin test always passes, and `(eval + beta) / 2` would return a
    // score that is neither an evaluation nor a proof — it then lands in the
    // TT and drives singular extensions in the mate search around it.
    // Nor inside a singular verification: it asks a search whether the other moves
    // reach the singular beta, and the static eval answering instead made the TT move
    // never singular — and, through the multi-cut, could fail a PV node high without
    // a move searched (#33). Every other pre-move pruning already skips that search.
    if !NT::PV
        && !in_check
        && excluded == Move::NONE
        && depth
            <= if td.seek_mate {
                SEEK_MATE_RFP_DEPTH
            } else {
                tune::RFP_MAX_DEPTH()
            }
        && !is_loss_or_unproven(beta)
        && !is_win_or_unproven(eval)
        && eval - rfp_margin + tune::RFP_OW_BONUS() * opponent_worsening as i32 >= beta
    {
        st!(td, s, s.rfp.cut[crate::stats::db(depth)] += 1;);
        // The score returned sits between the eval and beta: beta's share, in 1024ths.
        let w = tune::RFP_RETURN_BETA();
        let ret = (eval * (1024 - w) + beta * w) / 1024;
        debug_assert!(
            !is_beyond_eval(ret),
            "RFP: decisive return {ret} from eval {eval}, beta {beta}"
        );
        tree_ret!(td, ply, crate::tree::X_RFP, depth, ret);
    }

    // Razoring: at low depths, when the TT-refined eval is far below alpha,
    // drop directly into qsearch.
    // The quadratic depth² margin naturally limits this to depths 1-3.
    // Guards: (1) no razor if the TT move is quiet (qsearch won't evaluate it)
    //         (2) no razor if the TT has a lower bound (position possibly better)
    st!(td, s, {
        if !NT::PV && !in_check && excluded == Move::NONE {
            s.razor.tried[crate::stats::db(depth)] += 1;
        }
    });
    if !NT::PV
        && !in_check
        && excluded == Move::NONE
        && eval < alpha - tune::RAZOR_BASE() - tune::RAZOR_QUAD() * depth * depth
        && alpha < tune::RAZOR_ALPHA_MAX()
        && !(tt_move != Move::NONE && is_quiet(&td.pos, tt_move))
        && tt_bound != Bound::Lower
    {
        debug_assert!(depth >= 1, "razoring: depth must be >= 1");
        st!(td, s, s.razor.cut[crate::stats::db(depth)] += 1;);
        tree_ret!(
            td,
            ply,
            crate::tree::X_RAZOR_TO_QS,
            depth,
            {
                qss! { crate::qsstat::call(crate::qsstat::K_RAZOR); }
                quiescence::<NT>(td, shared, alpha, beta, ply)
            }
        );
    }

    // Null move pruning (with verification search at high depths)
    // NMP valuable-capture TT guard:
    // Disable NMP when the TT indicates a fail-high whose best move
    // captures a valuable piece (Rook+). Passing the move would forfeit
    // that capture, making the null-move score unreliable.
    // The evaluation asked for follows the node's doubt: more where the search tends to
    // land well below the static evaluation, less where it does not.
    let nmp_doubt = tune::NMP_MARGIN_BASE()
        * (tune::DOUBT_NMP() * doubt.down / crate::doubt::NEUTRAL)
        / 1024;
    // NMP cut-node guard:
    // Restrict NMP to cut nodes only. Cut nodes are predicted to
    // fail high by the PVS alternation — NMP is more reliable there.
    // At all-nodes, NMP yields more false positives.
    if !NT::PV
        && cut_node
        && !skip_null
        && (td.nmp_min_ply == 0 || ply >= td.nmp_min_ply)
        && !in_check
        && excluded == Move::NONE
        && depth >= tune::NMP_MIN_DEPTH()
        && static_eval
            >= beta
                - tune::NMP_MARGIN_DEPTH() * depth
                - tune::NMP_MARGIN_IMPROVING() * improving as i32
                + tune::NMP_MARGIN_BASE()
                + nmp_doubt
        && td.pos.has_non_pawn_material(td.pos.side_to_move)
        && !(tt_bound == Bound::Lower && tt_move != Move::NONE && {
            let cap = td.pos.board[tt_move.to_sq().index()];
            tt_move.move_type() != MT_CASTLING
                && cap != Piece::NONE
                && (cap.piece_type() as u8) >= (PieceType::Rook as u8)
        })
    {
        debug_assert!(!in_check, "null move en echec");
        debug_assert!(!NT::PV, "null move en PV node");
        debug_assert!(excluded == Move::NONE, "null move pendant SE");
        debug_assert!(
            static_eval
                >= beta
                    - tune::NMP_MARGIN_DEPTH() * depth
                    - tune::NMP_MARGIN_IMPROVING() * improving as i32
                    + tune::NMP_MARGIN_BASE()
                    + nmp_doubt,
            "null move: eval {} under the margin over beta {}",
            static_eval,
            beta
        );
        // No two consecutive null moves
        debug_assert!(
            ply < 1 || td.ss(ply - 1).played_move != Move::NONE,
            "null move: consecutive null moves at ply {}",
            ply
        );

        let r = tune::NMP_BASE_R()
            + depth / tune::NMP_DEPTH_DIV()
            + ((static_eval - beta) / tune::NMP_EVAL_DIV()).min(tune::NMP_EVAL_MAX());

        // Record null move on stack
        {
            let sentinel_ptr = &raw const *td.sentinel_conthist;
            let se = td.ss_mut(ply);
            se.played_move = Move::NONE;
            se.moved_piece = Piece::NONE;
            se.is_capture = false;
            se.conthist_ptr = sentinel_ptr;
            se.cont_corr_ptr = std::ptr::null_mut();
        }

        // push_null/pop maintain the NNUE accumulator stack index.
        // push_null is lazy (no 2KB clone): it marks accurate=[false;2] and
        // defers the actual value copy to ensure_updated() when the child
        // node needs an eval. This also fixes a correctness bug: if THIS
        // node's eval came from a TT hit (line ~351: raw_eval = tt_eval),
        // ensure_updated() was never called and our accumulator is stale.
        // The lazy approach forces descendants to walk back to a truly-accurate
        // ancestor rather than trusting our potentially stale values.
        st!(td, s, s.nmp.tried[crate::stats::db(depth)] += 1;);
        tr!(td, t, t.mv(ply as u8, 0, 0, 255, crate::tree::A_NULL_SEARCH, r * 1024, depth - r););
        if nnue::network::has_network() {
            settle_accumulators(td, &mut accumulators_owed);
            td.nnue.push_null();
        }
        td.pos.make_null_move();
        let null_score = -alpha_beta::<NonPv>(
            td,
            shared,
            -beta,
            -beta + 1,
            depth - r,
            ply + 1,
            true,
            false,
        );
        td.pos.unmake_null_move();
        if nnue::network::has_network() {
            td.nnue.pop();
        }

        if td.should_stop() {
            tree_ret!(td, ply, crate::tree::X_STOPPED, depth, 0);
        }

        // A null search may prove a normal score, but never an unproven mate or
        // tablebase result. At high depth, verify the fail-high by searching this
        // same position again. NMP stays disabled in the verification subtree until
        // it has descended far enough (a minimum-ply gate); unlike merely reducing
        // `depth`, this actually tests that a legal move reaches beta.
        if null_score >= beta && !is_beyond_eval(null_score) {
            if td.nmp_min_ply != 0 || depth < tune::NMP_VERIF_DEPTH() {
                st!(td, s, s.nmp.cut[crate::stats::db(depth)] += 1;);
                tree_ret!(td, ply, crate::tree::X_NMP_CUTOFF, depth, null_score);
            }

            debug_assert_eq!(td.nmp_min_ply, 0, "recursive NMP verification");
            let verification_depth = depth - r;
            td.nmp_min_ply = ply + (3 * verification_depth.max(0) / 4) as usize;
            st!(td, s, s.nmp_verif_runs += 1;);
            tr!(td, t, t.mv(
                ply as u8,
                0,
                0,
                255,
                crate::tree::A_NMP_VERIF,
                0,
                verification_depth,
            ););
            let verification_score = alpha_beta::<NonPv>(
                td,
                shared,
                beta - 1,
                beta,
                verification_depth,
                ply,
                false,
                false,
            );
            td.nmp_min_ply = 0;

            if td.should_stop() {
                tree_ret!(td, ply, crate::tree::X_STOPPED, depth, 0);
            }

            if verification_score >= beta {
                st!(td, s, s.nmp.cut[crate::stats::db(depth)] += 1;);
                tree_ret!(td, ply, crate::tree::X_NMP_CUTOFF, depth, null_score);
            }
        } else if null_score < beta
            && null_score >= beta - tune::NMP_NEAR_MISS_MARGIN()
            && depth >= 2
        {
            // Near-miss null move: passing the move failed low by a few units only,
            // so a real move is likely to hold beta. The rest of the node (ProbCut,
            // the move loop, the TT store) is searched one ply shallower.
            // A margin of 0 disables it: no score is both below beta and at beta.
            debug_assert!(
                tune::NMP_NEAR_MISS_MARGIN() > 0,
                "near-miss null move: score {} taken with a zero margin",
                null_score
            );
            st!(td, s, s.nmp_near_miss += 1;);
            depth -= 1;
            debug_assert!(depth >= 1, "near-miss null move: depth {} after the reduction", depth);
        }
    }

    // Internal Iterative Reduction (IIR): without a TT move, move ordering is
    // degraded — reduce depth by 1. The TT gets populated for future iterations.
    // Replaces the older IID technique of doing a shallow search first.
    //
    // Reference: CPW — Internal Iterative Deepening (predecessor technique)
    // Follow-PV guard: do not apply the IIR reduction on the predicted PV line
    //
    // Decided here, ahead of ProbCut, which changes none of its terms; applied
    // before or after it according to `IIR_BEFORE_PROBCUT`.
    let iir = !follow_pv
        && (NT::PV || cut_node)
        && depth >= tune::IIR_DEPTH() + tune::IIR_CUTNODE_DEPTH() * cut_node as i32
        && tt_move == Move::NONE;
    let iir_before_probcut = tune::IIR_BEFORE_PROBCUT() != 0;
    if iir && iir_before_probcut {
        depth -= 1;
        st!(td, s, s.iir_applied += 1;);
    }

    // ProbCut: forward pruning via shallow search of winning captures.
    // If a capture proves score >= beta + margin at reduced depth, the
    // full-depth search would almost certainly also fail high.
    //
    // Two-pass approach:
    //   1. Quiescence search with null window [-probcut_beta, -probcut_beta+1]
    //   2. If qsearch passes, confirm with shallow alpha-beta at depth - reduction
    //
    // Entry: a TT score, however shallow, must already reach the ProbCut bound;
    // without one, the static eval must reach beta. A quiet TT move is a better
    // refutation than any capture ProbCut would try, so the node is left to it.
    //
    // An improving node may ask for a lower bound and a shallower confirmation
    // (`PROBCUT_IMPROVING_MARGIN`, `PROBCUT_IMPROVING_RED`, both neutral at zero),
    // and a static eval that already reaches beta may count as improving
    // (`PROBCUT_EVAL_IMPROVING`). The two guards that do not rest on a TT score,
    // the PV exclusion and the place of the internal iterative reduction are
    // switches (`PROBCUT_EVAL_GUARD`, `PROBCUT_QUIET_TT_GUARD`, `PROBCUT_PV`,
    // `IIR_BEFORE_PROBCUT`), all at the value that leaves the search unchanged.
    //
    // Reference: CPW — [ProbCut](https://www.chessprogramming.org/ProbCut)

    // In check there is no static eval to compare with beta (and no ProbCut).
    let pc_improving =
        improving || (tune::PROBCUT_EVAL_IMPROVING() != 0 && !in_check && static_eval >= beta);
    let probcut_beta =
        beta + tune::PROBCUT_MARGIN() - tune::PROBCUT_IMPROVING_MARGIN() * pc_improving as i32;
    if (!NT::PV || (tune::PROBCUT_PV() != 0 && !NT::ROOT && syzygy_max == SCORE_INFINITE))
        && !in_check
        && excluded == Move::NONE
        && depth >= tune::PROBCUT_MIN_DEPTH()
        && !is_beyond_eval(beta)
        && if tt_score != SCORE_NONE {
            tt_score >= probcut_beta && !is_beyond_eval(tt_score)
        } else {
            tune::PROBCUT_EVAL_GUARD() == 0 || static_eval >= beta
        }
        && !(tune::PROBCUT_QUIET_TT_GUARD() != 0
            && tt_move != Move::NONE
            && movegen::is_pseudo_legal(&td.pos, tt_move)
            && is_quiet(&td.pos, tt_move))
    {
        debug_assert!(probcut_beta > beta, "ProbCut bound {probcut_beta} not above beta {beta}");
        // Depth of the confirmation search, and so of what a cut proves. At zero
        // (only with `PROBCUT_VERIF_MIN_DEPTH` at 0) the quiescence verdict stands alone.
        let pc_depth = (depth
            - tune::PROBCUT_REDUCTION()
            - tune::PROBCUT_IMPROVING_RED() * pc_improving as i32)
            .max(tune::PROBCUT_VERIF_MIN_DEPTH());
        debug_assert!(
            (0..depth).contains(&pc_depth),
            "ProbCut verifies at {pc_depth} from depth {depth}"
        );
        // The gap between the static eval and the ProbCut bound is in search units,
        // the SEE counts centipawns: a capture qualifies when it wins at least that
        // gap converted.
        let see_threshold = td.eval_to_see(probcut_beta - static_eval);

        let pc_tt_move = probcut_tt_move(&td.pos, tt_move, see_threshold);

        let mut pc_picker = MovePicker::new_qsearch(pc_tt_move);
        st!(td, s, s.probcut.tried[crate::stats::db(depth)] += 1;);

        loop {
            let m = pc_picker.next::<true>(
                &td.pos,
                &td.history,
                &td.cap_history,
                &td.pawn_history,
                &shared.tt,
                0,
                &td.stack,
                td.pos.side_to_move,
            );
            if m == Move::NONE {
                break;
            }

            // Manual SEE filter: new_qsearch only drops captures under the good/bad split
            // threshold (GOOD_CAP_BASE - caphist / GOOD_CAP_HIST_DIV), ProbCut needs higher
            if m != pc_tt_move && !crate::see::see(&td.pos, m, see_threshold) {
                continue;
            }

            if !movegen::is_legal(&td.pos, m) {
                continue;
            }

            // Record move context on stack for child conthist/correction lookups
            let pc_piece = td.pos.board[m.from_sq().index()];
            debug_assert!(
                pc_piece != Piece::NONE,
                "probcut: piece NONE for {} at ply {}",
                m.to_uci(),
                ply
            );
            shared.tt.prefetch(child_tt_key(&td.pos, m, pc_piece));
            {
                // Only noisy moves reach here: the qsearch picker yields captures and
                // queen promotions, and the TT move is filtered alike.
                debug_assert!(!is_quiet(&td.pos, m), "probcut: quiet move {}", m.to_uci());
                let conthist_ptr = td.cont_history.subtable_ptr(true, pc_piece, m.to_sq());
                let cont_corr_ptr = td.cont_correction.subtable_ptr(pc_piece, m.to_sq());
                let se = td.ss_mut(ply);
                se.played_move = m;
                se.moved_piece = pc_piece;
                se.is_capture = true;
                se.conthist_ptr = conthist_ptr;
                se.cont_corr_ptr = cont_corr_ptr;
            }

            if nnue::network::has_network() {
                settle_accumulators(td, &mut accumulators_owed);
                td.nnue.push(m, &td.pos);
            }
            td.pos.make_move(m);
            prefetch_corrections(td, shared, ply);

            // Pass 1: qsearch verification (it counts its own node: counting the move
            // here as well made the counter skip a value, and a skipped multiple of
            // 512 was a skipped limit check)
            tr!(td, t, t.mv(ply as u8, m.0, 0, 255, crate::tree::A_PROBCUT_QS, 0, 0););
            qss! { crate::qsstat::call(crate::qsstat::K_PROBCUT); }
            let mut score =
                -quiescence::<NonPv>(td, shared, -probcut_beta, -probcut_beta + 1, ply + 1);

            // Pass 2: shallow alpha-beta confirmation
            if score >= probcut_beta && pc_depth > 0 {
                tr!(td, t, t.mv(ply as u8, m.0, 0, 255, crate::tree::A_PROBCUT_AB, 0, pc_depth););
                score = -alpha_beta::<NonPv>(
                    td,
                    shared,
                    -probcut_beta,
                    -probcut_beta + 1,
                    pc_depth,
                    ply + 1,
                    false,
                    !cut_node,
                );
            }

            td.pos.unmake_move(m);
            if nnue::network::has_network() {
                td.nnue.pop();
            }

            if td.should_stop() {
                tree_ret!(td, ply, crate::tree::X_STOPPED, depth, 0);
            }

            if score >= probcut_beta {
                st!(td, s, s.probcut.cut[crate::stats::db(depth)] += 1;);
                // The depth the cut proves: the child searched at pc_depth, so this
                // node at one more. A fixed `depth - 3` only matched a reduction of 4,
                // and the SPSA has moved the reduction since.
                #[cfg(feature = "stats")]
                crate::ttstat::set_origin(crate::ttstat::O_PROBCUT, NT::PV);
                shared.tt.store(
                    td.pos.tt_key(),
                    pc_depth + 1,
                    raw_eval,
                    score,
                    Bound::Lower,
                    m,
                    ply as i32,
                    tt_pv,
                );
                // What the cut returns: the score found, less a share of the gap
                // between the bound and beta. A mate or tablebase score is a proof
                // and goes back as it is.
                let cut_score = if is_beyond_eval(score) {
                    score
                } else {
                    score - (probcut_beta - beta) * tune::PROBCUT_RETURN_SUB() / 1024
                };
                debug_assert!(
                    (beta..=score).contains(&cut_score),
                    "ProbCut returns {cut_score} for a score of {score} and a beta of {beta}"
                );
                tree_ret!(td, ply, crate::tree::X_PROBCUT, depth, cut_score);
            }
        }
    }

    if iir && !iir_before_probcut {
        depth -= 1;
        st!(td, s, s.iir_applied += 1;);
    }

    // Small ProbCut: a TT lower bound far above beta, from a search a few plies
    // shallower, is taken as a cut without a move being tried. No capture is
    // searched, so it holds in check and in PV nodes as well; the root always
    // searches its moves, and a singular verification has set the TT move aside,
    // the very move the bound stands on. A PV node the tablebases cap (a loss
    // they have only narrowed the window with) is never cut above that cap,
    // here or by ProbCut.
    let small_probcut_margin = tune::SMALL_PROBCUT_MARGIN();
    if small_probcut_margin > 0
        && !NT::ROOT
        && syzygy_max == SCORE_INFINITE
        && excluded == Move::NONE
        && (tt_bound == Bound::Lower || tt_bound == Bound::Exact)
        && tt_depth >= depth - tune::SMALL_PROBCUT_DEPTH_GAP()
        && !is_beyond_eval(beta)
        && tt_score != SCORE_NONE
        && !is_beyond_eval(tt_score)
        && !td.seek_mate
    {
        st!(td, s, s.small_probcut.tried[crate::stats::db(depth)] += 1;);
        let small_probcut_beta = beta + small_probcut_margin;
        if tt_score >= small_probcut_beta {
            debug_assert!(
                !is_beyond_eval(small_probcut_beta),
                "small ProbCut returns {small_probcut_beta}, not an evaluation"
            );
            st!(td, s, s.small_probcut.cut[crate::stats::db(depth)] += 1;);
            tree_ret!(
                td,
                ply,
                crate::tree::X_SMALL_PROBCUT,
                depth,
                small_probcut_beta
            );
        }
    }

    let stm = td.pos.side_to_move;
    let mut best_score = syzygy_min; // -SCORE_INFINITE, or TB lower bound if set
    let mut mo_probe = crate::mostat::NodeProbe::new(depth, alpha, tt_move != Move::NONE);
    let mut best_move = Move::NONE;
    let mut move_count = 0u32;

    // Track quiet moves searched (for history malus on cutoff)
    let mut quiets_searched: ArrayBuf<Move, MAX_QUIETS_SEARCHED> = ArrayBuf::new();
    let mut quiet_count: usize = 0;
    // How many moves at this node have already raised alpha.
    let mut alpha_raises = 0i32;
    // The alpha the best move was searched against: on a fail-high, `alpha` itself
    // has already taken the score.
    let mut alpha_before_best = alpha;

    // Track capture moves searched (for capture history malus on cutoff)
    let mut captures_searched: ArrayBuf<Move, MAX_CAPTURES_SEARCHED> = ArrayBuf::new();
    let mut capture_count: usize = 0;
    // Reduced searches that failed high at this node, and PV null-window searches
    // at full depth that landed inside the window.
    let mut fail_high_researches = 0i32;

    // Look up countermove from previous ply
    let countermove = if ply >= 1 {
        let prev = td.ss(ply - 1);
        td.countermoves
            .get(prev.moved_piece, prev.played_move.to_sq())
    } else {
        Move::NONE
    };

    let killers = td.killers.get(ply);
    let mut picker = MovePicker::new(tt_move, killers, countermove, depth);
    // The child ply's fail-high count starts with the move loop, as its doc says: the
    // null move's child, the null-move verification and ProbCut's confirmations all
    // searched at ply + 1 since the reset at entry, and their cutoffs are not refutations
    // of this node's moves. The entry reset stays, so that those searches do not inherit
    // a stale count of their own.
    if ply + 1 < MAX_PLY {
        td.ss_mut(ply + 1).failhighs = 0;
    }
    // Whether the TT move takes something, read on this node's board. Inside the loop
    // the board is the child's: there the TT move's target square holds the piece that
    // has just moved to it, and every TT move but a castle read as a capture.
    let tt_capture = tt_move != Move::NONE
        && tt_move.move_type() != MT_CASTLING
        && (tt_move.move_type() == MT_EN_PASSANT
            || td.pos.board[tt_move.to_sq().index()] != Piece::NONE);

    let mut skip_quiets = false;

    // The loop reads its log tables at `(depth as usize).min(63)`: a depth below one
    // would wrap there into the last entry, not the first.
    debug_assert!(depth >= 1, "move loop entered at depth {depth}");

    // Child evaluation of the best quiets (see `child_eval_rescore`): once, when the
    // picker reaches the quiets of a deep node without a TT move. The picker pauses
    // there (it returns no move once), and the quiets are generated and rescored here.
    let mut child_eval_pending = !in_check
        && tt_move == Move::NONE
        && excluded == Move::NONE
        && depth >= tune::CHILD_EVAL_MIN_DEPTH()
        && raw_eval != SCORE_NONE
        && !td.skill.active
        && ply + 1 < MAX_PLY
        && nnue::network::has_network();

    if child_eval_pending {
        picker.pause_before_quiets();
    }

    loop {
        let mut m = picker.next::<false>(
            &td.pos,
            &td.history,
            &td.cap_history,
            &td.pawn_history,
            &shared.tt,
            ply,
            &td.stack,
            stm,
        );
        if m == Move::NONE && child_eval_pending && picker.at_quiet_generation() {
            child_eval_pending = false;
            picker.generate_quiets(
                &td.pos,
                &td.history,
                &td.pawn_history,
                &shared.tt,
                ply,
                &td.stack,
                stm,
            );
            settle_accumulators(td, &mut accumulators_owed);
            child_eval_rescore(td, shared, &mut picker, ply, raw_eval, beta);
            m = picker.next::<false>(
                &td.pos,
                &td.history,
                &td.cap_history,
                &td.pawn_history,
                &shared.tt,
                ply,
                &td.stack,
                stm,
            );
        }
        if m == Move::NONE {
            break;
        }

        // Skip excluded move during singular extension search
        if m == excluded {
            tr!(td, t, t.mv(ply as u8, m.0, move_count, 255, crate::tree::A_EXCLUDED_SE, 0, 0););
            continue;
        }

        // Legality check
        if !movegen::is_legal(&td.pos, m) {
            continue;
        }

        // The child's cluster is fetched now, so that by the time the child probes it
        // the pruning below and make_move have covered the latency.
        shared
            .tt
            .prefetch(child_tt_key(&td.pos, m, td.pos.board[m.from_sq().index()]));

        // At the root, root_moves is also the `go searchmoves` allow-list. Starting at
        // pv_index simultaneously excludes lines already assigned in Multi-PV mode, and
        // ending at pv_last the moves the tables rank below the line's group.
        if NT::ROOT
            && !td.root_moves[td.pv_index..td.pv_last]
                .iter()
                .any(|rm| rm.mv == m)
        {
            continue;
        }

        // A weak opponent simply does not notice some of the moves available to it.
        // Skipped before the count, so a move that never crossed its mind does not push
        // the ones that did further down the late-move thresholds. Evasions are never
        // skipped, and neither is the first legal move — which is also what keeps the
        // mate and stalemate tests below honest, since move_count == 0 then still means
        // there was genuinely nothing to play.
        if td.skill.blind
            && move_count >= 1
            && !in_check
            && !skill::sees_move(&td.skill, td.pos.key, m, ply, easy_to_notice(td, m, ply))
        {
            continue;
        }

        move_count += 1;

        if NT::ROOT {
            td.root_move = m;
            // Numbered in the whole root list: a MultiPV line skips the moves of the
            // lines before it, which still come first.
            td.root_move_number = move_count as usize + td.pv_index;
            debug_assert!(td.root_move_number <= td.root_moves.len());
        }
        // Counted over the whole pool, as the bound lines count them: the root moves
        // appear only once the bounds that go with them may (#46).
        let shows_currmove = td.id == 0 && !td.silent;
        if NT::ROOT
            && (shows_currmove || td.report_curr_line)
            && long_search(td.nodes.max(shared.nodes_searched()))
        {
            if shows_currmove {
                out!(
                    "info currmove {} currmovenumber {}",
                    m.to_uci_960(td.pos.chess960),
                    td.root_move_number
                );
                crate::threads::note_output(td.tm.elapsed_ms());
            }
            if td.report_curr_line {
                td.publish_curr_line(m);
            }
        }

        let is_quiet_move = is_quiet(&td.pos, m);

        // Whether the move checks is asked at most once: the three pruning tests
        // below all guard on it, it is the dearest of their terms, and nothing
        // between them touches the position or the move.
        let mut check_known: Option<bool> = None;
        let mut move_gives_check =
            |pos: &Position| -> bool { *check_known.get_or_insert_with(|| pos.gives_check(m)) };

        // Quiet skipping is enforced inside the MovePicker (skip_quiet_moves):
        // once armed, quiet stages are bypassed so skipped quiets never reach
        // this loop nor inflate move_count.
        let is_refutation =
            is_quiet_move && (m == killers[0] || m == killers[1] || m == countermove);
        debug_assert!(
            !(skip_quiets && is_quiet_move) || is_refutation,
            "search: picker yielded quiet {} while skip_quiets armed",
            m.to_uci()
        );

        // Compute move context before make_move (board changes after)
        let moved_piece = td.pos.board[m.from_sq().index()];
        debug_assert!(
            moved_piece != Piece::NONE,
            "alpha_beta: piece NONE for {} at ply {}",
            m.to_uci(),
            ply
        );
        debug_assert!(
            moved_piece.color() == td.pos.side_to_move,
            "alpha_beta: piece {:?} wrong color for stm {:?}",
            moved_piece,
            td.pos.side_to_move
        );
        let captured_pt = if !is_quiet_move {
            get_captured_pt(&td.pos, m)
        } else {
            PieceType::Pawn
        };

        // Compute combined history for LMR and pruning (before make_move — board intact).
        // Sums butterfly, pawn structure, and continuation histories for quiet moves,
        // or capture history for tactical moves.
        //
        // References:
        // - CPW: History Heuristic § Combined History
        // Combined history: butterfly + pawn + 4 continuation history offsets
        let combined_history = if is_quiet_move {
            let to = m.to_sq();
            td.history.get(stm, m, td.pos.threats)
                + td.pawn_history.get(td.pos.pawn_key, moved_piece, to)
                + td.conthist(ply, 1, moved_piece, to)
                + td.conthist(ply, 2, moved_piece, to)
                + td.conthist(ply, 4, moved_piece, to)
        } else {
            td.cap_history.get(td.pos.threats, moved_piece, m.to_sq(), captured_pt)
        };

        // Bad-noisy futility: on the losing-capture stage, if static eval plus
        // a margin that grows with the would-be LMR depth and the captured
        // piece still cannot reach alpha, the remaining worse captures will
        // not either. Skips the rest of the losing-capture stage.
        if !NT::ROOT
            && !in_check
            && !is_quiet_move
            && picker.in_bad_captures()
            && !is_loss(best_score)
            && alpha.abs() < tune::BNFP_ALPHA_MAX()
            && (m.move_type() == MT_EN_PASSANT || is_capture(&td.pos, m))
        {
            let ln_mc = LMR_LN[(move_count as usize).min(63)];
            let ln_d = LMR_LN[(depth as usize).min(63)];
            let mut r = tune::LMR_LOG_MUL() * ln_mc * ln_d / 1024 + tune::LMR_LOG_BASE();
            r += tune::LMR_CAPTURE_BASE();
            r -= tune::LMR_CAPTURE_HIST_MUL() * combined_history / 1024;
            let lmr_depth_cp = (depth * 1024 - r).max(0);
            debug_assert!(lmr_depth_cp >= 0, "bnfp: lmr_depth_cp {}", lmr_depth_cp);
            if lmr_depth_cp <= tune::BNFP_DEPTH_LIMIT() {
                // In search units, like the static eval it is added to.
                let captured_value = td.piece_value(captured_pt as usize);
                debug_assert!(
                    (captured_pt as usize) < 6,
                    "bnfp: captured_pt {:?}",
                    captured_pt
                );
                let futility = static_eval
                    + tune::BNFP_BASE()
                    + (lmr_depth_cp * tune::BNFP_MULT() + captured_value * tune::BNFP_CAPTURED())
                        / 1024;
                if futility <= alpha {
                    if !is_tb_score(best_score) && best_score < futility {
                        best_score = futility;
                    }
                    st!(td, s, s.bnfp_pruned[crate::stats::db(depth)] += 1;);
                    // The worse captures go too; the held-back bad quiets, if
                    // any, still come after them.
                    picker.skip_bad_captures();
                    continue;
                }
            }
        }

        // SEE pruning: use Static Exchange Evaluation to estimate material outcome.
        // Skip moves losing more than a depth-scaled threshold. Quiet moves use a
        // quadratic margin in lmr_depth — the effective depth the move would be
        // searched at after the expected LMR reduction, adjusted by history — so
        // a late or poorly-ranked quiet is judged at its real search depth, not
        // the nominal one. Captures use a linear margin in nominal depth.
        // Follow-PV guard: do not SEE-prune quiet moves on the predicted PV
        // line
        //
        // Reference: CPW — Static Exchange Evaluation, SEE - The Swap Algorithm
        if !NT::ROOT
            && !in_check
            && move_count > 1
            && !is_loss(best_score)
            && !(follow_pv && NT::PV && is_quiet_move)
        {
            let threshold = if is_quiet_move {
                let ln_mc = LMR_LN[(move_count as usize).min(63)];
                let ln_d = LMR_LN[(depth as usize).min(63)];
                let loglog = tune::LMR_LOG_MUL() * ln_mc * ln_d / 1024;
                let lmr_depth =
                    (depth - loglog / 1024 + combined_history / tune::PRUNE_HIST_DIV()).max(1);
                debug_assert!(lmr_depth >= 1);
                tune::SEE_QUIET_MARGIN() * lmr_depth * lmr_depth
            } else {
                tune::SEE_CAPTURE_MARGIN() * depth
            }
            // From depth ~49 the quadratic margin passes any material balance; held
            // inside the range `see` accepts, which changes no answer (it is true for
            // every move beyond that point).
            .max(-SCORE_MATE + 1);
            if !crate::see::see(&td.pos, m, threshold) {
                st!(td, s, s.see_pruned[crate::stats::db(depth)] += 1;);
                tr!(td, t, {
                    if t.recording() {
                        let cat =
                            crate::stats::move_category(&td.pos, m, tt_move, killers, countermove)
                                as u8;
                        t.mv(
                            ply as u8,
                            m.0,
                            move_count,
                            cat,
                            crate::tree::A_PRUNED_SEE,
                            threshold,
                            0,
                        );
                    }
                });
                continue;
            }
        }

        // History pruning: skip quiets whose combined history score (butterfly +
        // continuation) is below a depth-scaled threshold. The depth multiplier
        // drops by one when the position is not improving: a worsening position
        // deserves less benefit of the doubt, so its quiets are pruned one
        // depth step earlier. Killers and countermove are exempt — they proved
        // valuable in sibling nodes.
        // Check guard: spares the current move only. Pruning arms
        // skip_quiet_moves(), so quiet checks later in the list are skipped
        // with the other quiets — deliberate: searching them was measured
        // no better.
        //
        // Reference: CPW — History Leaf Pruning
        if !NT::PV
            && !in_check
            && is_quiet_move
            && !is_loss(best_score)
            && m != killers[0]
            && m != killers[1]
            && m != countermove
            && combined_history
                < (tune::HIST_PRUNE_MARGIN() + tune::HIST_PRUNE_DEPTH() * depth / 1024)
                    * (depth + improving as i32 - 1)
            && !move_gives_check(&td.pos)
        {
            st!(td, s, s.hist_pruned[crate::stats::db(depth)] += 1;);
            tr!(td, t, {
                if t.recording() {
                    let cat = crate::stats::move_category(&td.pos, m, tt_move, killers, countermove)
                        as u8;
                    t.mv(
                        ply as u8,
                        m.0,
                        move_count,
                        cat,
                        crate::tree::A_PRUNED_HIST,
                        combined_history.clamp(-32768, 32767),
                        0,
                    );
                }
            });
            skip_quiets = true;
            picker.skip_quiet_moves();
            continue;
        }

        // Late move pruning (move count pruning): after enough moves at a shallow
        // depth, remaining quiets are unlikely to be best. Threshold is quadratic
        // in depth, halved when not improving (be more selective), and moved by
        // the move's history: a quiet with a good record waits longer before
        // the cut, a bad one is cut sooner.
        // Check guard: spares the current move only. Pruning arms
        // skip_quiet_moves(), so quiet checks later in the list are skipped
        // with the other quiets — deliberate: searching them was measured
        // no better.
        //
        // Reference: CPW — Futility Pruning § Move Count Based Pruning
        let lmp_history = if is_quiet_move { combined_history } else { 0 };
        debug_assert!(lmp_history.abs() <= 8 * 16384, "lmp history {lmp_history}");
        // The killers and the countermove are exempt: they used to be searched
        // before any quiet, ahead of the cut, and keep that protection now that
        // they are sorted with the other quiets.
        if !NT::PV
            && !in_check
            && !is_loss(best_score)
            && !is_refutation
            && move_count as i32 * 1024
                >= (depth * depth + tune::LMP_BASE())
                    * if improving {
                        tune::LMP_IMPROVING_MUL()
                    } else {
                        tune::LMP_NOT_IMPROVING_MUL()
                    }
                    / 1024
                    * 1024
                    + tune::LMP_HIST_MUL() * lmp_history / 1024
                    - 512
            && !move_gives_check(&td.pos)
        {
            skip_quiets = true;
            picker.skip_quiet_moves();
            if is_quiet_move {
                st!(td, s, s.lmp_pruned[crate::stats::db(depth)] += 1;);
                tr!(td, t, {
                    if t.recording() {
                        let cat =
                            crate::stats::move_category(&td.pos, m, tt_move, killers, countermove)
                                as u8;
                        t.mv(
                            ply as u8,
                            m.0,
                            move_count,
                            cat,
                            crate::tree::A_PRUNED_LMP,
                            0,
                            0,
                        );
                    }
                });
                continue;
            }
        }

        // Futility pruning: at shallow depths, if static eval + a depth-scaled margin
        // can't reach alpha, skip remaining quiet moves. The margin grows linearly
        // with depth (deeper = more potential for score improvement).
        // Check guard: spares the current move only. Pruning arms
        // skip_quiet_moves(), so quiet checks later in the list are skipped
        // with the other quiets — deliberate: searching them was measured
        // no better.
        //
        // Reference: CPW — Futility Pruning
        // The margin also moves with the move's history: a quiet with a good record
        // is given more room before it is judged futile, a bad one less. The history
        // term of the reference's futility margin, on a combined history whose bounds
        // sum to about the reference's.
        if !NT::PV
            && !in_check
            && is_quiet_move
            && !is_loss(best_score)
            && depth <= tune::FP_MAX_DEPTH()
        {
            debug_assert!(
                combined_history.abs() <= 8 * 16384,
                "futility: combined history {combined_history}"
            );
            let fp_hist = tune::FP_HIST_MUL() * combined_history / 1024;
            // The depth margin follows the node's doubt: wider where the search tends
            // to land well above the static evaluation.
            let fp_depth = tune::FP_COEFF() * depth;
            let fp_value = static_eval + fp_depth - tune::FP_BASE()
                + fp_hist
                + fp_depth * (tune::DOUBT_FP() * doubt.up / crate::doubt::NEUTRAL) / 1024;
            if fp_value <= alpha && !move_gives_check(&td.pos) {
                if best_score < fp_value {
                    best_score = fp_value;
                }
                st!(td, s, s.fp_pruned[crate::stats::db(depth)] += 1;);
                tr!(td, t, {
                    if t.recording() {
                        let cat = crate::stats::move_category(&td.pos, m, tt_move, killers, countermove)
                            as u8;
                        t.mv(
                            ply as u8,
                            m.0,
                            move_count,
                            cat,
                            crate::tree::A_PRUNED_FUTILITY,
                            fp_value.clamp(-32768, 32767),
                            0,
                        );
                    }
                });
                skip_quiets = true;
                picker.skip_quiet_moves();
                continue;
            }
        }

        // Singular extension: test if TT move is significantly better than alternatives
        let mut singular_ext = 0i32;

        if m == tt_move
            && !NT::ROOT
            && excluded == Move::NONE
            && depth >= tune::SE_MIN_DEPTH()
            && tt_depth >= depth - tune::SE_TT_DEPTH_MARGIN()
            && !is_beyond_eval(tt_score)
            && (tt_bound == Bound::Lower || tt_bound == Bound::Exact)
            && (ply as i32) * 1024 < tune::SE_PLY_LIMIT() * td.root_depth
            && !td.seek_mate
        {
            debug_assert!(excluded == Move::NONE, "SE: nested SE");
            debug_assert!(m == tt_move, "SE on non-TT move");
            debug_assert!(tt_score != SCORE_NONE, "SE: tt_score is SCORE_NONE");
            debug_assert!(!is_decisive(tt_score), "SE on a mate or tablebase score");
            debug_assert!(
                tt_depth >= depth - tune::SE_TT_DEPTH_MARGIN(),
                "SE: tt_depth {} below the margin {}",
                tt_depth,
                depth - tune::SE_TT_DEPTH_MARGIN()
            );
            // Lower singular beta on ex-PV nodes: widen the margin there
            let se_ttpv_extra = if tt_pv && !NT::PV {
                tune::SE_TTPV_DEPTH() * depth / 128
            } else {
                0
            };
            debug_assert!(
                se_ttpv_extra >= 0,
                "SE: se_ttpv_extra negative: {}",
                se_ttpv_extra
            );
            let singular_beta = (tt_score - tune::SE_BETA_DEPTH() * depth / 128 - se_ttpv_extra)
                .max(-SCORE_MATE);
            // A share of the node's depth, cut down to whole plies and kept below it.
            debug_assert!(depth >= 2, "singular search at depth {depth}");
            let singular_depth = ((tune::SE_DEPTH_MUL() * depth - tune::SE_DEPTH_SUB()) / 1024)
                .clamp(1, depth - 1);

            st!(td, s, s.se_tried += 1;);
            tr!(td, t, t.mv(ply as u8, m.0, move_count, 255, crate::tree::A_SE_VERIF, 0, singular_depth););
            td.ss_mut(ply).excluded = m;
            let se_score = alpha_beta::<NonPv>(
                td,
                shared,
                singular_beta - 1,
                singular_beta,
                singular_depth,
                ply,
                false,
                cut_node,
            );
            td.ss_mut(ply).excluded = Move::NONE;

            if td.should_stop() {
                tree_ret!(td, ply, crate::tree::X_STOPPED, depth, 0);
            }

            if se_score < singular_beta {
                // TT move is singular — extend
                singular_ext = 1;
                let parent_de = if ply > 0 {
                    td.ss(ply - 1).double_extensions
                } else {
                    0
                };
                // Adjust SE margins by |correction_value|: when the correction is
                // large, the static eval is unreliable → shrink the margins so
                // extensions trigger more easily (corrValAdj-like idea).
                let corr_adj = correction_value.abs() / tune::SE_CORR_DIV();
                debug_assert!(corr_adj >= 0, "corr_adj must be non-negative");
                // How far below the singular bound the other moves must fall for a
                // second and a third ply. Each margin has a term for a quiet TT move
                // and one for PV nodes; the PV terms default to a gap no two scores
                // have, which keeps a PV node at one ply.
                let quiet_tt = is_quiet_move as i32;
                let double_margin = tune::SE_DOUBLE_MARGIN()
                    + tune::SE_DOUBLE_DEPTH() * depth / 1024
                    + tune::SE_DOUBLE_QUIET() * quiet_tt
                    + tune::SE_DOUBLE_PV() * NT::PV as i32
                    - corr_adj;
                let triple_margin = tune::SE_TRIPLE_MARGIN()
                    + tune::SE_TRIPLE_DEPTH() * depth / 1024
                    + tune::SE_TRIPLE_QUIET() * quiet_tt
                    + tune::SE_TRIPLE_PV() * NT::PV as i32
                    + tune::SE_TRIPLE_TTPV() * tt_pv as i32
                    - corr_adj;
                if se_score < singular_beta - double_margin
                    && parent_de < tune::SE_MAX_DOUBLE_EXT()
                {
                    singular_ext = 2;
                    if se_score < singular_beta - triple_margin {
                        singular_ext = 3;
                    }
                }
                debug_assert!(
                    singular_ext == 1 || !NT::PV || tune::SE_DOUBLE_PV() < 2 * SCORE_INFINITE,
                    "PV node extended {singular_ext} plies past a margin no score reaches"
                );
            } else if se_score >= beta && !is_beyond_eval(se_score) {
                // Multi-cut: alternatives also beat beta — prune. A decisive
                // se_score is a reduced-depth proof, not a softbound: fall
                // through and let the full search establish it.
                st!(td, s, s.se_multicut += 1;);
                tree_ret!(td, ply, crate::tree::X_SE_MULTICUT, depth, se_score);
            } else if tt_score >= beta {
                // Not singular, TT fail-high — negative extension
                singular_ext = (NT::PV as i32 - tune::SE_NEG_EXT_TT()).min(0);
            } else if cut_node {
                // Not singular at cut-node — negative extension
                singular_ext = -tune::SE_NEG_EXT_CUT();
            }
            st!(td, s, {
                match singular_ext {
                    1 => s.se_ext1 += 1,
                    2 => s.se_ext2 += 1,
                    3 => s.se_ext3 += 1,
                    x if x < 0 => s.se_negext += 1,
                    _ => {}
                }
            });
        }

        // Capture extension: extend recaptures on the same square as previous move
        // Extend only in PV nodes, only for TT move, only if recaptures on prev sq.
        // ply >= 1 guard: at root there is no previous move (in release the old
        // ply-1 underflow happened to land on a sentinel entry; this guard makes
        // that explicit and keeps debug builds alive).
        let recapture_ext =
            if singular_ext == 0 && NT::PV && m == tt_move && !is_quiet_move && ply >= 1 {
                let prev = td.ss(ply - 1);
                i32::from(prev.is_capture && m.to_sq() == prev.played_move.to_sq())
            } else {
                0
            };

        // Record move context on the stack (AFTER SE to avoid inner search overwriting it)
        {
            let conthist_ptr = td
                .cont_history
                .subtable_ptr(!is_quiet_move, moved_piece, m.to_sq());
            let cont_corr_ptr = td.cont_correction.subtable_ptr(moved_piece, m.to_sq());
            let se = td.ss_mut(ply);
            se.played_move = m;
            se.moved_piece = moved_piece;
            se.is_capture = !is_quiet_move;
            se.conthist_ptr = conthist_ptr;
            se.cont_corr_ptr = cont_corr_ptr;
        }

        mo_probe.on_move(td.nodes);
        // Node fraction TM: snapshot before recursive search
        let nodes_before = if NT::ROOT { td.nodes } else { 0 };

        // Move category for tree records must be computed BEFORE make_move
        // (classification reads the pre-move board and runs SEE).
        #[cfg(feature = "tree")]
        let tree_cat: u8 = if td.tree.as_deref().is_some_and(|t| t.recording()) {
            crate::stats::move_category(&td.pos, m, tt_move, killers, countermove) as u8
        } else {
            255
        };

        if nnue::network::has_network() {
            settle_accumulators(td, &mut accumulators_owed);
            td.nnue.push(m, &td.pos);
        }
        td.pos.make_move(m);
        prefetch_corrections(td, shared, ply);
        let gives_check = td.pos.in_check();
        // One move above the loaded Nalimov frontier, a root check can force the
        // exchange that makes the exact tables available. Search that forcing move
        // one ply deeper: issue #23 sits precisely at six pieces with five-man tables,
        // and an unextended checking line misses the perpetual by one iteration.
        // Captures that already enter the tables need no help.
        #[cfg(feature = "nalimov")]
        let nalimov_frontier_check_ext = i32::from(
            NT::ROOT
                && gives_check
                && crate::nalimov::available()
                && td.pos.occupied().count_ones() == crate::nalimov::max_pieces() + 1,
        );
        #[cfg(not(feature = "nalimov"))]
        let nalimov_frontier_check_ext = 0;
        let total_ext = singular_ext + recapture_ext + nalimov_frontier_check_ext;
        let mut new_depth = (depth - 1 + total_ext).max(0);

        // Propagate double extension counter to child ply
        {
            let parent_de = if ply > 0 {
                td.ss(ply - 1).double_extensions
            } else {
                0
            };
            td.ss_mut(ply).double_extensions = parent_de + if singular_ext >= 2 { 1 } else { 0 };
        }

        // PVS + LMR search logic
        let score;
        if NT::PV && move_count == 1 {
            // First move at PV node: full window, full depth
            tr!(td, t, t.mv(ply as u8, m.0, move_count, tree_cat, crate::tree::A_SEARCH_FULL, -total_ext * 1024, new_depth););
            score = -alpha_beta::<Pv>(td, shared, -beta, -alpha, new_depth, ply + 1, false, false);
        } else {
            let mut s;

            // Centipawn reduction signal (1024cp = 1 ply), computed for every
            // move: the LMR branch turns it into a reduced depth, the
            // full-depth branch gates its depth on it when it runs high.
            let r = {
                let ln_mc = LMR_LN[(move_count as usize).min(63)];
                let ln_d = LMR_LN[(depth as usize).min(63)];
                let mut r = tune::LMR_LOG_MUL() * ln_mc * ln_d / 1024
                    + tune::LMR_LOG_BASE()
                    + crate::mostat::placebo();

                if is_quiet_move {
                    r += tune::LMR_QUIET_BASE();
                    r -= tune::LMR_QUIET_HIST_MUL() * combined_history / 1024;
                } else {
                    r += tune::LMR_CAPTURE_BASE();
                    r -= tune::LMR_CAPTURE_HIST_MUL() * combined_history / 1024;
                }

                // PV: reduce less
                if NT::PV {
                    r -= tune::LMR_PV_WINDOW_MUL() * (beta - alpha) / td.root_delta;
                }

                // tt_pv: reduce less (node was PV in prior iteration)
                if tt_pv {
                    r -= tune::LMR_TTPV_SCORE_MUL()
                        * (tt_score != SCORE_NONE && tt_score > alpha) as i32;
                    r -= tune::LMR_TTPV_DEPTH_MUL()
                        * (tt_score != SCORE_NONE && tt_depth >= depth) as i32;
                    // Depth-dependent linear term: reduce ex-PV nodes less as the
                    // remaining depth grows, since over-reducing a deep ex-PV line
                    // costs exponentially more. Scale is 1024 = 1 ply.
                    debug_assert!(depth >= 1);
                    r -= tune::LMR_TTPV_DEPTH_LIN() * depth;
                }

                // Cut node depth gradient; the flat part is in the factorized term.
                if !tt_pv && cut_node {
                    r += tune::LMR_CUTNODE_DEPTH() * depth / 1024;
                }

                // Not improving: reduce more with magnitude
                if !improving {
                    r += (tune::LMR_NOT_IMPROVING_DEPTH() * depth / 1024
                        - tune::LMR_NOT_IMPROVING_MUL() * improvement / 128)
                        .min(tune::LMR_NOT_IMPROVING_MAX());
                }

                // Recapture reduction: reduce less for noisy recaptures.
                // ply >= 1 guard: at root there is no previous move (in release
                // the old ply-1 underflow happened to land on a sentinel entry;
                // this guard makes that explicit and keeps debug builds alive).
                if !is_quiet_move && ply >= 1 {
                    let prev = td.ss(ply - 1);
                    if prev.is_capture && m.to_sq() == prev.played_move.to_sq() {
                        r -= tune::RECAPTURE_LMR_BONUS();
                    }
                }

                // Bad TT score: reduce more
                if tt_score != SCORE_NONE && tt_score < alpha {
                    r += tune::LMR_BAD_TT_SCORE();
                }

                // Doubt: reduce less where the search tends to land far from the
                // node's static evaluation, more where it does not.
                r -= tune::DOUBT_LMR() * doubt.both() / crate::doubt::NEUTRAL;

                // Shallow TT depth is less reliable: reduce more
                r += tune::LMR_TT_SHALLOW_DEPTH()
                    * (tt_score != SCORE_NONE && tt_depth < depth) as i32;

                // Correction history: reduce less when the static evaluation is
                // unreliable (large |correction_value| → hard-to-evaluate
                // position → search deeper)
                r -= tune::LMR_CORR_HIST_MUL() * correction_value.abs() / 1024;

                // Terms the reference engine has and we did not. All default to
                // zero, so they cost nothing until the tuner moves them.
                if tt_capture {
                    r += tune::LMR_TTM_CAPTURE();
                }
                if m == killers[0] || m == killers[1] {
                    // The reference excludes the countermove here, deliberately:
                    // it tests both killer slots and not the refutation slot
                    // sitting next to them in the same list.
                    r -= tune::LMR_KILLER_SUB();
                }
                // Parent reduction, in 1/1024 ply like this coefficient, which is
                // the amount added per ply the parent was reduced. Read from
                // `prior_reduction` and not from the stack: the hindsight block at
                // the top of the node consumes that field and zeroes it, so the
                // stack slot is always 0 by the time the move loop runs.
                r += tune::LMR_PARENT_RED_MUL() * prior_reduction / 1024;
                if !is_quiet_move && picker.in_bad_captures() {
                    r += tune::LMR_BADCAP_EXTRA();
                }

                // Context term: one weight per canonical subset of nine booleans,
                // main effects, pairs and triples, summed over those the context
                // satisfies. A sum of independent terms cannot express that a
                // combination is worth anything but the sum of its parts; a full
                // table could, but each of its cells would only learn from the
                // nodes hitting it exactly. This is the middle path.
                let ctx = crate::lmr_factorized::context_mask(
                    NT::PV,
                    cut_node,
                    improving,
                    tt_move != Move::NONE,
                    tt_pv,
                    is_quiet_move,
                    gives_check,
                    NT::ROOT,
                    td.ss(ply).failhighs > 2,
                );
                r += crate::lmr_factorized::lmr_factorized(ctx);
                // Once this node has found improvements, the rest is late.
                r += tune::LMR_ALPHA_RAISE_MUL() * alpha_raises;
                r
            };

            // LMR: centipawn reduction system (1024cp = 1 ply)
            if depth >= tune::LMR_MIN_DEPTH() && move_count > tune::LMR_MIN_MOVE_COUNT() as u32 {
                debug_assert!(move_count >= 2);
                debug_assert!(depth >= 2);

                // LMR overextension for heavily boosted early moves:
                // if r is very negative (many accumulated bonuses) and move_count is
                // below a threshold, let reduced_depth reach new_depth+2 instead of new_depth+1.
                let lmr_overext = (r < tune::LMR_OVEREXT_THRESHOLD()
                    && move_count <= tune::LMR_OVEREXT_MAX_MC() as u32)
                    as i32;
                debug_assert!(lmr_overext == 0 || lmr_overext == 1);
                // In the mate hunt the bonuses of a forced line (history at its
                // limit, check, TT move) drive r below -1024 at every ply, and
                // an extension per ply is a tree that never ends: cap at the
                // nominal depth there.
                let max_depth = if td.seek_mate {
                    new_depth
                } else {
                    new_depth + 1 + lmr_overext
                };
                // A PV node searches its reduced moves one ply deeper. At the root
                // the late moves otherwise trailed the iteration by four to eight
                // plies, and a quiet move that wins only past that depth was never
                // searched deep enough to fail high (#237).
                let reduced_depth = (new_depth - (r + tune::LMR_ROUND()) / 1024)
                    .clamp(1, max_depth)
                    + NT::PV as i32;
                debug_assert!(reduced_depth >= 1 && reduced_depth <= max_depth + 1);

                // The child reads the reduction as it was computed, in 1/1024 ply,
                // before the rounding and the bounds of `reduced_depth`: its
                // hindsight thresholds and the parent-reduction term then see a
                // fraction of a ply, and a reduction the bounds took back.
                td.ss_mut(ply).reduction = r;
                st!(td, s, {
                    s.lmr_searches += 1;
                    if reduced_depth < new_depth {
                        s.lmr_reduced += 1;
                    }
                });
                tr!(td, t, t.mv(ply as u8, m.0, move_count, tree_cat, crate::tree::A_SEARCH_LMR, r, reduced_depth););
                s = -alpha_beta::<NonPv>(
                    td,
                    shared,
                    -alpha - 1,
                    -alpha,
                    reduced_depth,
                    ply + 1,
                    false,
                    true,
                );
                td.ss_mut(ply).reduction = 0;

                // Adaptive re-search: adjust depth based on score vs best
                if s > alpha {
                    fail_high_researches += 1;
                    if !NT::ROOT {
                        // Only a search that was really reduced is deepened: a
                        // move searched at full depth (or extended) has already
                        // proven its fail-high, and deepening it again would
                        // extend a late move.
                        let reduced = reduced_depth < new_depth;
                        // Two-tiered do-deeper: extend the re-search when the score beats
                        // best by a margin — tier 1 = moderate margin, tier 2 = wide margin for major tactical moves
                        st!(td, st_, {
                            st_.do_deeper += reduced as u64
                                * ((s > best_score + tune::DEEPER_BASE()) as u64
                                    + (s > best_score + tune::DEEPER2_BASE()) as u64);
                            st_.do_shallower +=
                                (s < best_score + tune::SHALLOWER_BASE() + reduced_depth) as u64;
                        });
                        // Not in the mate hunt: a decisive score beats any
                        // margin, so every fail-high would deepen by two.
                        if !td.seek_mate && reduced {
                            new_depth += (s > best_score + tune::DEEPER_BASE()) as i32;
                            new_depth += (s > best_score + tune::DEEPER2_BASE()) as i32;
                        }
                        // Reduced-depth shallower: threshold proportional to
                        // reduced_depth — less aggressive if the move was already heavily reduced
                        new_depth -=
                            (s < best_score + tune::SHALLOWER_BASE() + reduced_depth) as i32;
                    }
                    if new_depth > reduced_depth {
                        st!(td, st_, st_.lmr_research += 1;);
                        tr!(td, t, t.mv(ply as u8, m.0, move_count, tree_cat, crate::tree::A_RESEARCH_FULL, 0, new_depth););
                        s = -alpha_beta::<NonPv>(
                            td,
                            shared,
                            -alpha - 1,
                            -alpha,
                            new_depth,
                            ply + 1,
                            false,
                            !cut_node,
                        );
                    }
                }
            } else {
                // No LMR (first move, or shallow depth): null-window search,
                // gated on the reduction signal. When the accumulated
                // reduction runs high, the move does not deserve the full
                // depth even though the LMR branch is skipped. Moves without
                // a TT move behind them are extra suspect.
                let r_fds = r + tune::EMR_NOTM() * (tt_move == Move::NONE) as i32;
                let d = new_depth
                    - (r_fds > tune::EMR_R_ONE()) as i32
                    - (r_fds > tune::EMR_R_TWO() && new_depth > 2) as i32;
                debug_assert!(d >= new_depth - 2);
                tr!(td, t, t.mv(ply as u8, m.0, move_count, tree_cat, crate::tree::A_SEARCH_FULL, -total_ext * 1024, d););
                s = -alpha_beta::<NonPv>(
                    td,
                    shared,
                    -alpha - 1,
                    -alpha,
                    d,
                    ply + 1,
                    false,
                    !cut_node,
                );
                fail_high_researches += (NT::PV && s > alpha && s < beta) as i32;
            }

            // PV re-search with full window
            if NT::PV && s > alpha {
                st!(td, st_, st_.pvs_research += 1;);
                tr!(td, t, t.mv(ply as u8, m.0, move_count, tree_cat, crate::tree::A_RESEARCH_PV, 0, new_depth););
                s = -alpha_beta::<Pv>(td, shared, -beta, -alpha, new_depth, ply + 1, false, false);
            }
            score = s;
        }
        let refutation = if NT::ROOT && td.report_refutations {
            let mut line = [Move::NONE; MAX_PLY + 1];
            line[0] = m;
            let child_len = td.pv_len[ply + 1].min(MAX_PLY);
            #[cfg(feature = "stats")]
            {
                if child_len == 0 {
                    let probe = shared.tt.probe(td.pos.tt_key(), (ply + 1) as i32, td.pos.halfmove_clock);
                    let _ = crate::ttstat::probe(&shared.tt, crate::ttstat::OTHER, td.pos.tt_key(), probe.as_ref());
                }
            }
            let len = if child_len > 0 {
                line[1..=child_len].copy_from_slice(&td.pv[ply + 1][..child_len]);
                child_len + 1
            } else if let Some(reply) = shared
                .tt
                .probe(td.pos.tt_key(), (ply + 1) as i32, td.pos.halfmove_clock)
                .map(|hit| hit.mv)
                .filter(|&reply| movegen::is_playable_table_move(&td.pos, reply))
            {
                line[1] = reply;
                2
            } else {
                1
            };
            Some((line, len))
        } else {
            None
        };

        td.pos.unmake_move(m);
        if nnue::network::has_network() {
            td.nnue.pop();
        }

        // Node fraction TM: accumulate nodes for this root move
        if NT::ROOT
            && let Some(rm) = td.root_moves.iter_mut().find(|r| r.mv == m)
        {
            rm.nodes_spent += td.nodes - nodes_before;
            if let Some((line, len)) = refutation {
                rm.refutation = line;
                rm.refutation_len = len;
            }
        }

        if td.should_stop() {
            tree_ret!(td, ply, crate::tree::X_STOPPED, depth, 0);
        }

        debug_assert!(
            score > -SCORE_INFINITE && score < SCORE_INFINITE,
            "alpha_beta: invalid score {} from recursion at ply {}",
            score,
            ply
        );

        // Every root move the search finishes feeds its running average, bounds
        // included: the average centres the window of the line the move next heads,
        // and the next move's time management compares against it. Kept only for a
        // move that won a line, it was iterations old on a move back at the front,
        // and missing on a fail-high promoted before the iteration settled.
        if NT::ROOT
            && let Some(rm) = td.root_moves.iter_mut().find(|r| r.mv == m)
        {
            rm.avg_score = running_average(rm.avg_score, score);
        }

        // Track searched moves for history malus on a later cutoff. Recorded only
        // after the recursive search: moves rejected by the pruning tests above
        // never enter these lists, so they cannot receive an unearned malus.
        if is_quiet_move && quiet_count < MAX_QUIETS_SEARCHED {
            quiets_searched[quiet_count] = m;
            quiet_count += 1;
        }
        if !is_quiet_move && capture_count < MAX_CAPTURES_SEARCHED {
            captures_searched[capture_count] = m;
            capture_count += 1;
        }

        if score > best_score {
            best_score = score;

            // The best move is the one that raised alpha. A fail-low has none: the
            // fail-soft argmax is not a best move, and stored as one it replaced the
            // table's move under another search's score and bound, and turned off the
            // correction for any node whose least bad move was a good capture.
            //
            // The usual form: `if (value > alpha) bestMove = move`.
            if score > alpha {
                best_move = m;
                alpha_before_best = alpha;
                alpha = score;
                alpha_raises += 1;
                mo_probe.on_best();

                // A root move overtaking the one the previous iteration liked is
                // what time management calls instability. Counted on the first PV
                // line only: the others are asked for by the host, not by doubt.
                if NT::ROOT && move_count > 1 && td.pv_index == 0 {
                    shared
                        .best_move_changes
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }

                // Update PV (only at PV nodes)
                if NT::PV {
                    td.pv[ply][0] = m;
                    let child_len = td.pv_len[ply + 1];
                    let (current, rest) = td.pv[ply..].split_at_mut(1);
                    current[0][1..=child_len].copy_from_slice(&rest[0][..child_len]);
                    td.pv_len[ply] = child_len + 1;
                }

                // A root move that raises alpha inside the window is the best the
                // iteration has proved so far: it goes first, so that a search stopped
                // before the iteration settles plays it. A fail-high is promoted by
                // the aspiration loop, with its bound.
                if NT::ROOT && score < beta {
                    let (pv_idx, end, completed) = (td.pv_index, td.pv_last, td.completed_depth);
                    promote_root_move(td, pv_idx, end, completed, score, false);
                }

                if score >= beta {
                    let fh = td.ss(ply).failhighs;
                    if !NT::ROOT && excluded == Move::NONE {
                        let cat = if m == tt_move {
                            crate::mostat::CAT_TT
                        } else if is_quiet_move {
                            crate::mostat::CAT_QUIET
                        } else {
                            crate::mostat::CAT_NOISY
                        };
                        mo_probe.on_cut(cat, td.nodes);
                    }
                    td.ss_mut(ply).failhighs = fh.saturating_add(1);
                    st!(td, s, {
                        s.cutoffs += 1;
                        if move_count == 1 {
                            s.cutoff_first += 1;
                        }
                        s.fail_high_index[(move_count as usize - 1).min(63)] += 1;
                        let cat =
                            crate::stats::move_category(&td.pos, m, tt_move, killers, countermove);
                        s.cutoff_by_cat[cat] += 1;
                    });
                    // A cutoff that clears beta by a wide margin, or that the
                    // evaluation did not see coming, teaches as a deeper one would:
                    // one ply more for each, bonus and malus alike.
                    let hist_depth = depth
                        + (score > beta + tune::HIST_HIGH_MARGIN()) as i32
                        + (!in_check && eval <= score) as i32;
                    debug_assert!(hist_depth >= depth && hist_depth <= depth + 2);
                    let mut bonus = stat_bonus(hist_depth);
                    let mut malus = stat_malus(hist_depth);

                    // Non-PV best move history bonus move-count scaling:
                    // at non-PV nodes, amplify the bonus in proportion to the
                    // number of moves tried before the cutoff. The more we searched,
                    // the more "surprising" the best move is and the stronger the signal it deserves.
                    // Cast to i64 to avoid intermediate overflow.
                    if !NT::PV {
                        let total_searched = (quiet_count + capture_count) as i64;
                        debug_assert!(total_searched >= 0);
                        bonus +=
                            (bonus as i64 * total_searched / tune::BESTMOVE_MC_DIV() as i64) as i32;
                    }

                    // The more searches failed high before this cutoff, the more the
                    // node's order was wrong: bonus and malus grow with their number,
                    // `1 + min(n, cap) * 10 / div10`.
                    let fh = fail_high_researches.min(tune::NFH_CAP());
                    debug_assert!(fh >= 0);
                    bonus += bonus * fh * 10 / tune::NFH_DIV10();
                    malus += malus * fh * 10 / tune::NFH_DIV10();

                    if is_quiet_move {
                        // Killer + countermove update
                        td.killers.update(ply, m);
                        if ply >= 1 {
                            let prev = td.ss(ply - 1);
                            if prev.played_move != Move::NONE {
                                td.countermoves.update(
                                    prev.moved_piece,
                                    prev.played_move.to_sq(),
                                    m,
                                );
                            }
                        }

                        // Butterfly + pawn history bonus
                        td.history.update(stm, m, td.pos.threats, bonus);
                        td.pawn_history
                            .update(td.pos.pawn_key, moved_piece, m.to_sq(), bonus);
                        // Continuation history bonus
                        update_continuation_histories(
                            td,
                            ply,
                            moved_piece,
                            m.to_sq(),
                            bonus,
                            in_check,
                        );

                        // Malus for the other quiets tried, lighter for each one tried
                        // later: the first ones were the picker's best guesses, and
                        // their failure says the most. It starts at
                        // QUIET_MALUS_FIRST / 1024 of the malus and is multiplied by
                        // QUIET_MALUS_STEP / 1024 before each quiet, the first included.
                        let step = tune::QUIET_MALUS_STEP();
                        debug_assert!((0..=1024).contains(&step), "malus step {step}");
                        let mut decayed = malus * tune::QUIET_MALUS_FIRST() / 1024;
                        for &q in quiets_searched.filled(quiet_count) {
                            if q != m {
                                decayed = decayed * step / 1024;
                                debug_assert!(decayed >= 0, "decayed malus {decayed}");
                                let malus = decayed;
                                let q_piece = td.pos.board[q.from_sq().index()];
                                td.history.update(stm, q, td.pos.threats, -malus);
                                td.pawn_history
                                    .update(td.pos.pawn_key, q_piece, q.to_sq(), -malus);
                                update_continuation_histories(
                                    td,
                                    ply,
                                    q_piece,
                                    q.to_sq(),
                                    -malus,
                                    in_check,
                                );
                            }
                        }
                    } else {
                        // Capture cutoff: bonus for the best capture
                        td.cap_history.update(
                            td.pos.threats,
                            moved_piece,
                            m.to_sq(),
                            captured_pt,
                            bonus,
                        );
                    }

                    // Malus for all non-best captures that were tried
                    for &cap_m in captures_searched.filled(capture_count) {
                        if cap_m != m {
                            let cap_piece = td.pos.board[cap_m.from_sq().index()];
                            let cap_captured_pt = get_captured_pt(&td.pos, cap_m);
                            td.cap_history.update(
                                td.pos.threats,
                                cap_piece,
                                cap_m.to_sq(),
                                cap_captured_pt,
                                -malus,
                            );
                        }
                    }
                    break;
                }
            }
        }
    }

    st!(td, s, {
        let (skipped, ungenerated) = picker.skipped_quiets();
        s.quiets_skipped += skipped as u64;
        s.quiet_skips_ungenerated += ungenerated as u64;
    });

    if !NT::ROOT && excluded == Move::NONE {
        mo_probe.on_exit(NT::PV, best_move != Move::NONE, best_score, beta);
    }
    // Checkmate or stalemate
    if move_count == 0 {
        if excluded != Move::NONE {
            // SE search: the only legal move was the excluded one
            tree_ret!(td, ply, crate::tree::X_SE_NO_LEGAL, depth, alpha);
        }
        // Verify no legal moves exist (catches movegen/legality bugs)
        #[cfg(debug_assertions)]
        {
            let mut check_buf: ArrayBuf<Move, MAX_MOVES> = ArrayBuf::new();
            let check_count = movegen::generate_legal_moves(&td.pos, &mut check_buf);
            debug_assert!(
                check_count == 0,
                "move_count==0 but {} legal moves exist at ply {} (in_check={})",
                check_count,
                ply,
                in_check
            );
        }
        if in_check {
            tree_ret!(
                td,
                ply,
                crate::tree::X_CHECKMATE,
                depth,
                mated_in(ply as i32)
            );
        } else {
            tree_ret!(td, ply, crate::tree::X_STALEMATE, depth, 0);
        }
    }

    // Fail-high blend: a score that clears beta is pulled back towards it, `depth`
    // parts of the score for one of beta, so the shallower the search the less its
    // overshoot is believed. The blended value is the node's result: what it
    // returns, what the table stores and what the correction history learns from.
    // Never when the score, or the alpha it was searched against, is a proof rather
    // than an evaluation.
    if best_score >= beta && !is_beyond_eval(best_score) && !is_beyond_eval(alpha_before_best) {
        debug_assert!(depth >= 1, "fail-high blend at depth {depth}");
        debug_assert!(best_move != Move::NONE, "fail-high without a move");
        let blended = (best_score * depth + beta) / (depth + 1);
        debug_assert!(
            blended >= beta && blended <= best_score,
            "fail-high blend {blended} outside [{beta}, {best_score}]"
        );
        best_score = blended;
    }

    // A PV node in a tablebase loss returns at most the table's value. Capped here,
    // before the bound, the prior-countermove bonus and the table entry are computed —
    // the order of the reference engines: capped only at the return, the entry said
    // "Exact -900" for a position the table gives lost, and a non-PV transposition,
    // which cuts on the entry before it probes the tables, believed it. The correction
    // keeps the searched value: its guard has no direction filter for an exact bound,
    // and a table loss would drag it to its limit. Still above the original alpha: the
    // probe only narrows when the table's value is above it, a value at or below it cuts
    // first. Not always below beta: in a window deep in the loss range, a loss found
    // further down scores as less bad than this node's, fails high, and the cap at the
    // table's value can land on beta or above — failing high as the search did.
    let search_score = best_score;
    if NT::PV {
        best_score = best_score.min(syzygy_max);
    }
    debug_assert!(
        !NT::PV || best_score == search_score || best_score > orig_alpha,
        "capped PV value {best_score} fell to the original alpha {orig_alpha}"
    );

    // Correction history update during singular extension search:
    // the bound computation and the correction history update are placed BEFORE the
    // `excluded == Move::NONE` guard, so singular extension (SE) searches also
    // update the correction history tables. The TT store stays guarded to avoid
    // polluting the TT with partial SE results.
    // A PV node whose only gain over alpha is the tablebase lower bound
    // (`syzygy_min`, no searched move above it) has no move to store: keep
    // it an upper bound rather than an exact entry without a move.
    let bound = if best_score >= beta {
        Bound::Lower
    } else if NT::PV && best_score > orig_alpha && best_move != Move::NONE {
        Bound::Exact
    } else {
        Bound::Upper
    };

    // Prior countermove bonus on unexpected all-nodes:
    // bonus to the parent's quiet move when this node fails low unexpectedly —
    // predicted cut_node or PV but resolved as an all-node (bound == Upper).
    if !NT::ROOT && bound == Bound::Upper && (cut_node || NT::PV) && ply >= 1 {
        let idx = ply + SS_OFFSET;
        let prev = &td.stack[idx - 1];
        let prior_move = prev.played_move;
        if prior_move != Move::NONE
            && !prev.is_capture
            && prior_move.move_type() != MT_PROMOTION
            && prior_move.move_type() != MT_EN_PASSANT
        {
            // Butterfly history bonus for the parent's quiet move
            let pcm_bonus = tune::PCM_ALLNODE_FACTOR() * stat_bonus(depth) / 128;
            debug_assert!(
                pcm_bonus.abs() < 50000,
                "pcm_bonus out of range: {}",
                pcm_bonus
            );
            td.history
                .update(stm.flip(), prior_move, td.pos.prior_threats(), pcm_bonus);

            // Continuation history bonus via the grandparent (ss-2)
            if idx >= 2 {
                let grandparent = &td.stack[idx - 2];
                if grandparent.played_move != Move::NONE {
                    let ch_bonus = tune::PCM_ALLNODE_CONTHIST_FACTOR() * stat_bonus(depth) / 128;
                    debug_assert!(
                        ch_bonus.abs() < 50000,
                        "pcm ch_bonus out of range: {}",
                        ch_bonus
                    );
                    ContinuationHistory::update(
                        grandparent.conthist_ptr,
                        prev.moved_piece,
                        prior_move.to_sq(),
                        ch_bonus,
                    );
                }
            }
        // Noisy PCM: capture history bonus for the parent's capture move at
        // unexpected all-nodes
        } else if prev.is_capture && prior_move != Move::NONE {
            let cap_piece = td.pos.prior_captured_piece();
            if cap_piece != Piece::NONE {
                let pcm_cap_bonus = tune::PCM_ALLNODE_CAPTURE_FACTOR() * stat_bonus(depth) / 128;
                debug_assert!(
                    pcm_cap_bonus.abs() < 50000,
                    "pcm_cap_bonus out of range: {}",
                    pcm_cap_bonus
                );
                td.cap_history.update(
                    td.pos.prior_threats(),
                    prev.moved_piece,
                    prior_move.to_sq(),
                    cap_piece.piece_type(),
                    pcm_cap_bonus,
                );
            }
        }
    }

    // Update correction history tables (also during SE searches for more training data)
    // Guards: not in check, not lazy eval (PeSTO), best move quiet or absent (absent on a
    // fail-low: no move raised alpha), bound direction matches
    if !in_check && !lazy_eval_this_node {
        // Correction history update for losing captures:
        // allow the correction history update when the best move is a losing capture
        // (SEE < 0), since these are structurally similar to quiet moves from the
        // evaluation's point of view.
        let best_is_tactical = best_move != Move::NONE
            && best_move.move_type() != MT_CASTLING
            && (td.pos.board[best_move.to_sq().index()] != Piece::NONE
                || best_move.move_type() == MT_EN_PASSANT
                || best_move.move_type() == MT_PROMOTION);
        let skip_corr_for_capture = best_is_tactical && crate::see::see(&td.pos, best_move, 0);
        let fail_high = bound == Bound::Lower;
        let fail_low = bound == Bound::Upper;

        if !skip_corr_for_capture
            && (!fail_high || search_score > static_eval)
            && (!fail_low || search_score <= static_eval)
        {
            // In i64: a mate-sized gap at a deep node times a tuned factor overflows i32
            let bonus = ((search_score - static_eval) as i64
                * depth as i64
                * tune::CORR_UPDATE_FACTOR() as i64
                / 1024)
                .clamp(-(CORRHIST_LIMIT / 4) as i64, (CORRHIST_LIMIT / 4) as i64)
                as i32;
            give_corrections(td, shared, ply, bonus);
        }
    }

    // Store in TT (skip during SE search to avoid polluting with partial results).
    // Nor for the root of a multi-PV line past the first: its result answers "the best
    // move outside the lines already taken", which is not the value of the position,
    // and the next iteration's first line would start from its move.
    if excluded == Move::NONE && !(NT::ROOT && td.pv_index > 0) {
        // If alpha wasn't raised (fail-low), best_move is NONE and the table keeps
        // the move it had.
        debug_assert!(
            best_score > orig_alpha || bound == Bound::Upper,
            "alpha not raised but bound is {:?}",
            bound
        );
        debug_assert!(
            bound != Bound::Upper || best_move == Move::NONE,
            "a fail-low stores the move {}",
            best_move.to_uci()
        );
        // If we have an exact or lower bound, we must have a best move
        debug_assert!(
            bound == Bound::Upper || best_move != Move::NONE,
            "bound {:?} but no best_move at ply {}",
            bound,
            ply
        );

        // TT stores raw eval (not corrected) so correction is re-applied on future probes
        debug_assert!(best_score > -SCORE_INFINITE, "TT store: -INF score");
        debug_assert!(best_score < SCORE_INFINITE, "TT store: +INF score");
        debug_assert!(
            raw_eval == SCORE_NONE || raw_eval.abs() < SCORE_INFINITE,
            "TT store: raw_eval {} suspicious",
            raw_eval
        );
        debug_assert!(depth >= 0, "TT store: negative depth {}", depth);
        debug_assert!(
            best_move == Move::NONE || best_move.from_sq().0 < 64,
            "TT store: best_move from OOB {}",
            best_move.from_sq().0
        );
        st!(td, s, s.tt_stores += 1;);
        #[cfg(feature = "stats")]
        tt_telemetry::final_store(td, bound, best_move, tt_move, NT::PV, NT::ROOT);
        shared.tt.store(
            td.pos.tt_key(), depth, raw_eval, best_score, bound, best_move, ply as i32, tt_pv,
        );
    }

    tr!(td, t, t.exit(ply as u8, crate::tree::X_NORMAL, crate::tree::bound_bits(bound), best_move.0, best_score, move_count, depth););
    best_score
}

/// Quiescence search: resolve tactical sequences (captures, promotions, check
/// evasions) to avoid the horizon effect — where a fixed-depth search misses a
/// capture just beyond its horizon, returning a misleading eval.
///
/// Key differences from main search:
/// - No null move, no LMR, no extensions
/// - Stand-pat: use static eval as lower bound (not when in check)
/// - In check: generate ALL evasions (captures + quiets)
/// - Not in check: generate captures (every capture-promotion included) and queen
///   push-promotions, all yielded best score first; the loop's futility and SEE
///   gates decide which are searched
///
/// Reference: CPW — [Quiescence Search](https://www.chessprogramming.org/Quiescence_Search)
fn quiescence<NT: NodeType>(
    td: &mut ThreadData,
    shared: &SharedState,
    mut alpha: i32,
    mut beta: i32,
    ply: usize,
) -> i32 {
    debug_assert!(alpha < beta, "qsearch: alpha {} >= beta {}", alpha, beta);
    debug_assert!(
        alpha >= -SCORE_INFINITE && beta <= SCORE_INFINITE,
        "qsearch: bounds OOB alpha={} beta={}",
        alpha,
        beta
    );
    debug_assert!(ply < MAX_PLY, "qsearch: ply {} >= MAX_PLY", ply);
    debug_assert!(
        NT::PV || alpha == beta - 1,
        "qsearch: non-PV with non-null window [{}, {}]",
        alpha,
        beta
    );
    debug_assert!(
        !NT::ROOT,
        "qsearch: called with ROOT node type at ply {}",
        ply
    );

    #[cfg(feature = "stats")]
    let mut qn = crate::qsstat::Node::enter(NT::PV);

    td.check_limits(shared);
    if td.should_stop() {
        qss! { crate::qsstat::pre_exit(crate::qsstat::X_STOP); }
        return 0;
    }

    // The move that led here left its continuation-history context on the stack.
    #[cfg(debug_assertions)]
    if ply >= 1 {
        let prev = td.ss(ply - 1);
        let (mv, piece, cap, ptr) = (prev.played_move, prev.moved_piece, prev.is_capture, prev.conthist_ptr);
        if mv != Move::NONE {
            debug_assert!(
                ptr == td.cont_history.subtable_ptr(cap, piece, mv.to_sq()),
                "qsearch: stale continuation context for {} at ply {}",
                mv.to_uci(),
                ply - 1
            );
        }
    }

    // Ply overflow guard
    if ply >= MAX_PLY - 1 {
        qss! { crate::qsstat::pre_exit(crate::qsstat::X_PLY); }
        return if td.pos.in_check() {
            0
        } else {
            evaluate_pos(td, !td.datagen_mode)
        };
    }

    // The exits below come before the node counter; the tree records them as
    // leaves with the window this node received (without the `tree` feature the
    // macro drops these arguments unexpanded).
    #[cfg(feature = "tree")]
    let leaf_flags = crate::tree::F_QS | if NT::PV { crate::tree::F_PV } else { 0 };
    #[cfg(feature = "tree")]
    let alpha_in = alpha;

    // Upcoming repetition in qsearch
    if alpha < 0 && td.pos.upcoming_repetition(ply) {
        alpha = 0;
        if alpha >= beta {
            qss! { crate::qsstat::pre_exit(crate::qsstat::X_UPCOMING); }
            crate::tree::tree_leaf_ret!(
                td, ply, leaf_flags, alpha_in, beta, crate::tree::X_REPETITION, alpha
            );
        }
    }

    // Draw detection in qsearch
    if td.pos.is_draw(ply as i32) {
        qss! { crate::qsstat::pre_exit(crate::qsstat::X_DRAW); }
        crate::tree::tree_leaf_ret!(td, ply, leaf_flags, alpha_in, beta, crate::tree::X_DRAW, 0);
    }

    // GaiaTB DTM probe in qsearch: positions ≤4 pieces get exact DTM scores.
    // Skip EP positions (tables don't encode EP).
    #[cfg(feature = "gaiatb")]
    if td.pos.castling_rights == 0
        && td.pos.ep_square == Square::NONE
        && td.pos.occupied().count_ones() <= 4
        && crate::dtm::available()
        && let Some(score) = crate::dtm::probe_position(&td.pos, ply as i32)
    {
        td.tb_hits += 1;
        qss! { crate::qsstat::pre_exit(crate::qsstat::X_TB); }
        crate::tree::tree_leaf_ret!(
            td, ply, leaf_flags, alpha_in, beta, crate::tree::X_TB_DTM, score
        );
    }

    td.nodes += 1;
    td.qs_nodes += 1;
    td.seldepth = td.seldepth.max(ply as i32 + 1);
    st!(td, s, s.qs_nodes[!NT::PV as usize] += 1;);
    qss! { qn.counted(td.pos.in_check()); }
    tr!(td, t, {
        let mut f = crate::tree::F_QS;
        if NT::PV {
            f |= crate::tree::F_PV;
        }
        t.enter(ply as u8, 0, f, alpha, beta);
    });

    // Prefetch TT cluster into L1 cache
    shared.tt.prefetch(td.pos.tt_key());

    // TT probe in quiescence: reuse cached scores and eval. At non-PV nodes,
    // a sufficient-depth TT entry can produce an immediate cutoff. At PV nodes,
    // skip the cutoff to preserve the full PV line but still reuse the eval.
    // (CPW: Transposition Table)
    let tt_move;
    let mut tt_eval = SCORE_NONE;
    let mut tt_score = SCORE_NONE;
    let mut tt_bound = Bound::None;
    // Propagate the PV flag from the TT (mirrors the TT probe in alpha_beta)
    let mut tt_pv = NT::PV;
    // What the probe found, for the telemetry later in the node.
    #[cfg(feature = "stats")]
    let tinfo: crate::ttstat::HitInfo;
    if let Some(hit) = shared
        .tt
        .probe(td.pos.tt_key(), ply as i32, td.pos.halfmove_clock)
    {
        tt_move = hit.mv;
        tt_eval = hit.eval;
        tt_score = hit.score;
        tt_bound = hit.bound;
        tt_pv |= hit.pv;
        #[cfg(feature = "stats")]
        {
            tinfo = tt_telemetry::qs_probe(td, shared, Some(&hit), NT::PV, alpha, beta);
        }
        // TT cutoff: skip at PV nodes, skip at high halfmove_clock (GHI fix), and never
        // on SCORE_NONE, which a racing write can leave under a lower or upper bound
        qss! {
            let right = match hit.bound {
                Bound::Exact => true,
                Bound::Lower => hit.score >= beta,
                Bound::Upper => hit.score <= alpha,
                _ => false,
            };
            if !NT::PV && td.pos.halfmove_clock >= 96 && hit.score != SCORE_NONE && right {
                crate::qsstat::inc(&crate::qsstat::C.tt_cut_hm[0]);
            }
        }
        if !NT::PV && td.pos.halfmove_clock < 96 && hit.score != SCORE_NONE {
            let cutoff = match hit.bound {
                Bound::Exact => true,
                Bound::Lower => hit.score >= beta,
                Bound::Upper => hit.score <= alpha,
                _ => false,
            };
            if cutoff {
                qss! {
                    use crate::qsstat::{C, inc};
                    qn.out(crate::qsstat::O_TT);
                    inc(&C.tt_cut_depth[crate::qsstat::tt_depth_bucket(hit.depth)]);
                    inc(&C.tt_cut_bound[match hit.bound {
                        Bound::Exact => 0,
                        Bound::Lower => 1,
                        _ => 2,
                    }]);
                    inc(&C.tt_cut_origin[tinfo.origin as usize]);
                }
                st!(td, s, s.qs_tt_cutoffs += 1;);
                #[cfg(feature = "stats")]
                crate::ttstat::inc(&crate::ttstat::C.qs_cut[1]);
                tree_ret!(td, ply, crate::tree::X_QS_TT_CUTOFF, 0, hit.score);
            }
        }
    } else {
        tt_move = Move::NONE;
        #[cfg(feature = "stats")]
        {
            tinfo = tt_telemetry::qs_probe(td, shared, None, NT::PV, alpha, beta);
        }
    }

    let in_check = td.pos.in_check();

    // Stand-pat: skip when in check
    let stand_pat;
    // What this node writes to the TT as its eval: never the lazy shortcut's score,
    // which the main search would read back as the network's.
    let eval_for_tt: i32;
    let mut best_score;
    let mut best_move = Move::NONE;
    let mut accumulators_owed = false;
    // The node's doubt (`doubt.rs`): none in check or on the lazy shortcut's score.
    let mut qs_doubt = Doubt::NONE;
    if in_check {
        stand_pat = -SCORE_INFINITE;
        eval_for_tt = SCORE_NONE;
        best_score = -SCORE_INFINITE;
    } else {
        // Reuse TT eval if available (avoids NNUE forward pass)
        td.used_lazy_eval = false;
        // Never lazy when the score becomes a training label (datagen, relabel): a
        // decided position would be labelled on PeSTO's scale, half the network's.
        #[cfg(feature = "stats")]
        {
            if tt_eval != SCORE_NONE {
                tt_telemetry::eval_reuse(crate::ttstat::QS, tinfo);
            }
        }
        let raw_eval = if tt_eval != SCORE_NONE {
            tt_eval
        } else {
            evaluate_pos(td, !td.datagen_mode)
        };
        let lazy_eval_qs = td.used_lazy_eval || td.skill.active;
        if !lazy_eval_qs {
            let reading = crate::doubt::read(
                raw_eval,
                td.pos.occupied().count_ones(),
                tt_eval == SCORE_NONE,
                crate::doubt::Site::Quiescence,
            );
            st!(td, s, s.doubt_tally(2, &reading););
            qs_doubt = reading.doubt;
        }
        qss! {
            use crate::qsstat::{C, inc};
            let src = if tt_eval != SCORE_NONE {
                0
            } else if td.skill.active {
                3
            } else if td.used_lazy_eval {
                2
            } else {
                1
            };
            inc(&C.ev[src]);
            qn.lazy = src == 2;
            if qn.lazy {
                inc(&C.acc[3]);
            }
        }
        eval_for_tt = if td.used_lazy_eval && !td.skill.active { SCORE_NONE } else { raw_eval };
        // A TT eval leaves the accumulators behind: settled before the first capture
        // is searched, so a stand-pat cutoff skips the update.
        accumulators_owed = tt_eval != SCORE_NONE && nnue::network::has_network();
        qss! {
            if accumulators_owed {
                crate::qsstat::inc(&crate::qsstat::C.acc[0]);
            }
        }
        // Lazy eval: PeSTO score used, skip correction history (trained against NNUE)
        let corr_val = if lazy_eval_qs {
            0
        } else {
            // Stand-pat with correction history
            let qs_stm = td.pos.side_to_move;
            let corr = shared.corr_of(td.numa_node);
            let pawn_entry = corr.get(pawn_corr_kind(&td.pos), td.pos.pawn_key, qs_stm) as i64;
            let non_pawn_entry = corr.get(CorrKind::NonPawnWhite, td.pos.non_pawn_key[0], qs_stm)
                as i64
                + corr.get(CorrKind::NonPawnBlack, td.pos.non_pawn_key[1], qs_stm) as i64;
            let minor_entry = corr.get(CorrKind::Minor, td.pos.minor_key, qs_stm) as i64;
            let cont_corr = {
                let base = ply + SS_OFFSET;
                let mut cc = 0i64;
                for &offset in &[2, 4] {
                    if base > offset {
                        let prev = &td.stack[base - offset];
                        let last = &td.stack[base - 1];
                        if prev.played_move != Move::NONE && last.played_move != Move::NONE {
                            cc += ContCorrectionHistory::get(
                                prev.cont_corr_ptr as *const _,
                                last.moved_piece,
                                last.played_move.to_sq(),
                            ) as i64;
                        }
                    }
                }
                cc
            };
            (pawn_entry * tune::PAWN_CORR_FACTOR() as i64 / CORR_DIVISOR
                + non_pawn_entry * tune::NON_PAWN_CORR_FACTOR() as i64 / CORR_DIVISOR
                + minor_entry * tune::MINOR_CORR_FACTOR() as i64 / CORR_DIVISOR
                + cont_corr * tune::CONT_CORR_FACTOR() as i64 / CORR_DIVISOR) as i32
        };
        // Optimism blending in qsearch (skip for lazy eval / PeSTO)
        let blended_qs = if lazy_eval_qs {
            raw_eval
        } else {
            let qs_stm = td.pos.side_to_move;
            let material = td.pos.material() / 32;
            let mat_mul = (tune::OPT_MAT_SCALE() + material) as i64;
            let opt_mul = (tune::OPT_MAT_BASE() + material) as i64;
            ((raw_eval as i64 * mat_mul + td.optimism[qs_stm.index()] as i64 * opt_mul / 32) / 1024)
                as i32
        };
        // 50-move rule scaling: scale eval toward 0 as halfmove clock approaches 100,
        // reflecting increasing draw probability. (CPW: Fifty-move Rule)
        let scaled_qs = blended_qs as i64
            * (tune::FIFTY_MOVE_SCALE() - td.pos.halfmove_clock as i32) as i64
            / tune::FIFTY_MOVE_SCALE() as i64;
        stand_pat =
            (scaled_qs as i32 + corr_val).clamp(-SCORE_EVAL_MAX, SCORE_EVAL_MAX);
        debug_assert!(
            !is_beyond_eval(stand_pat),
            "qsearch: stand_pat {} looks like a proof",
            stand_pat
        );
        best_score = stand_pat;

        // TT stand-pat blending: use TT score as better position estimate when
        // the bound direction agrees.
        if tt_score != SCORE_NONE && !is_beyond_eval(tt_score) {
            let use_tt = match tt_bound {
                Bound::Exact => true,
                Bound::Lower => tt_score > best_score,
                Bound::Upper => tt_score < best_score,
                _ => false,
            };
            if use_tt {
                qss! {
                    use crate::qsstat::{C, inc};
                    inc(&C.sp[3]);
                    if stand_pat >= beta && tt_score < beta {
                        inc(&C.sp[2]);
                    }
                }
                best_score = tt_score;
                #[cfg(feature = "stats")]
                tt_telemetry::standpat_blend(tinfo);
            }
        }

        if best_score >= beta {
            st!(td, s, s.qs_standpat_cutoffs += 1;);
            // Beta midpoint: reduce overestimation (½ blending)
            let ret = if !is_beyond_eval(best_score) && !is_beyond_eval(beta) {
                (best_score + beta) / 2
            } else {
                best_score
            };
            qss! {
                use crate::qsstat::{C, inc};
                qn.out(crate::qsstat::O_STANDPAT);
                inc(&C.sp[if stand_pat >= beta { 0 } else { 1 }]);
                if qn.lazy {
                    inc(&C.sp[4]);
                }
                if ret != best_score {
                    crate::qsstat::midpoint(&C.sp_mid, best_score, ret);
                }
                // Stalemate missed by the stand-pat (#257)
                inc(&C.stale[3]);
                let mut buf: ArrayBuf<Move, MAX_MOVES> = ArrayBuf::new();
                if movegen::generate_legal_moves(&td.pos, &mut buf) == 0 {
                    inc(&C.stale[0]);
                }
                crate::qsstat::take_last_store();
            }
            // Only store to TT if no prior hit.
            // Overwriting a deeper entry with depth-0 stand-pat pollutes the TT.
            if tt_score == SCORE_NONE {
                #[cfg(feature = "stats")]
                crate::ttstat::set_origin(crate::ttstat::O_STANDPAT, NT::PV);
                shared.tt.store(
                    td.pos.tt_key(),
                    0,
                    eval_for_tt,
                    ret,
                    Bound::Lower,
                    Move::NONE,
                    ply as i32,
                    tt_pv,
                );
                qss! {
                    crate::qsstat::inc(&crate::qsstat::C.sp[5]);
                    crate::qsstat::store_found(&crate::qsstat::C.st_sp);
                }
            }
            tree_ret!(td, ply, crate::tree::X_QS_STANDPAT, 0, ret);
        }
        if best_score > alpha {
            alpha = best_score;
        }
    }

    // Mate distance pruning: tighten the window
    // when a forced mate is already known within a few plies. If we can't beat
    // the best known mating sequence, prune immediately. (CPW: Mate Distance Pruning)
    alpha = alpha.max(mated_in(ply as i32));
    beta = beta.min(mate_in(ply as i32 + 1));
    if alpha >= beta {
        qss! { qn.out(crate::qsstat::O_MDP); }
        tree_ret!(td, ply, crate::tree::X_QS_MATE_DISTANCE, 0, alpha);
    }

    let stm = td.pos.side_to_move;
    // When in check: generate ALL evasions (captures + quiets), not just captures
    let mut picker = if in_check {
        MovePicker::new(tt_move, [Move::NONE; 2], Move::NONE, 0)
    } else {
        MovePicker::new_qsearch_all(tt_move)
    };

    let mut move_count = 0u32;
    let mut skip_quiet_evasions = false;
    // Noisy moves searched, for the capture history malus on a fail-high
    let mut qs_captures: ArrayBuf<Move, MAX_CAPTURES_SEARCHED> = ArrayBuf::new();
    let mut qs_capture_count = 0usize;
    #[cfg(feature = "stats")]
    let mut picker_dry = false;

    // Futility base: what the stand-pat can reach with a margin, outside the loop
    let futility_base = if !in_check {
        // The margin follows the node's doubt, as the main search's futility margin does.
        stand_pat
            + tune::QS_FUTILITY_BASE()
            + tune::QS_FUTILITY_BASE() * (tune::DOUBT_QS() * qs_doubt.up / crate::doubt::NEUTRAL)
                / 1024
    } else {
        -SCORE_INFINITE
    };

    // Recapture square: exempt recaptures from pruning.
    // Only set when previous move was a capture.
    let recapture_sq = {
        let prev_ss = td.ss(ply - 1);
        if prev_ss.is_capture {
            prev_ss.played_move.to_sq()
        } else {
            Square::NONE
        }
    };

    loop {
        let m = if in_check {
            // In check: real ply for conthist evasion ordering
            picker.next::<false>(
                &td.pos,
                &td.history,
                &td.cap_history,
                &td.pawn_history,
                &shared.tt,
                ply,
                &td.stack,
                stm,
            )
        } else {
            // Not in check: ply irrelevant since QSEARCH=true eliminates quiet stages
            picker.next::<true>(
                &td.pos,
                &td.history,
                &td.cap_history,
                &td.pawn_history,
                &shared.tt,
                0,
                &td.stack,
                stm,
            )
        };
        if m == Move::NONE {
            qss! { picker_dry = true; }
            break;
        }
        qss! { crate::qsstat::inc(&crate::qsstat::C.picked[in_check as usize]); }

        if !movegen::is_legal(&td.pos, m) {
            qss! { crate::qsstat::inc(&crate::qsstat::C.illegal[in_check as usize]); }
            continue;
        }

        shared
            .tt
            .prefetch(child_tt_key(&td.pos, m, td.pos.board[m.from_sq().index()]));

        // The same blind spots the main search has (see the move loop there). This is
        // the one that matters most: a beginner who resolved every capture to the end
        // would never leave a piece en prise, however badly it judged the result.
        // Evasions are exempt, which also leaves the mate test below untouched.
        if td.skill.blind
            && move_count >= 1
            && !in_check
            && !skill::sees_move(&td.skill, td.pos.key, m, ply, easy_to_notice(td, m, ply))
        {
            qss! { crate::qsstat::inc(&crate::qsstat::C.blind[0]); }
            continue;
        }

        move_count += 1;

        // Skip quiet TT moves in qsearch when not in check.
        // The TTMove stage can yield quiets stored from deeper searches; they have
        // no tactical value in qsearch and waste nodes if searched recursively.
        if !in_check && is_quiet(&td.pos, m) {
            qss! {
                crate::qsstat::inc(&crate::qsstat::C.ttq_skip[match tt_bound {
                    Bound::Upper => 1,
                    Bound::Lower => 2,
                    Bound::Exact => 3,
                    _ => 0,
                }]);
                qn.ttq_counted = true;
            }
            continue;
        }

        // Castling is encoded as king-captures-rook; that square is not a recapture.
        let is_recapture = m.move_type() != MT_CASTLING && m.to_sq() == recapture_sq;

        // Skip the remaining quiet evasions once any move has stopped losing.
        // Prevents check chain explosion in Q vs Q endgames.
        let is_quiet_move = is_quiet(&td.pos, m);
        if in_check && skip_quiet_evasions && is_quiet_move {
            debug_assert!(m == tt_move, "qsearch: picker yielded a quiet evasion after the skip: {:?}", m);
            qss! { crate::qsstat::inc(&crate::qsstat::C.evas_skip[0]); }
            continue;
        }

        // Compute moved_pc early for history and the stack
        let moved_pc = td.pos.board[m.from_sq().index()];
        debug_assert!(
            moved_pc != Piece::NONE,
            "qsearch: moved_pc is NONE for move {:?}",
            m
        );

        // Futility pruning: when even the stand-pat plus a margin cannot reach alpha,
        // a capture that does not win material (SEE < 1) is not searched. A capture
        // that wins material always is. Exempt recaptures (tactically sharp).
        // (CPW: Futility Pruning)
        qss! {
            if !in_check {
                use crate::qsstat::{C, inc};
                inc(&C.fut[0]);
                let ours = !is_recapture
                    && !is_loss(best_score)
                    && futility_base <= alpha
                    && !crate::see::see(&td.pos, m, 1);
                // The victim-value form, in our units
                let prev = td.ss(ply - 1).played_move;
                let sf_exempt = td.pos.gives_check(m)
                    || (prev != Move::NONE && m.to_sq() == prev.to_sq())
                    || m.move_type() == MT_PROMOTION;
                let mut sf = 0;
                if !sf_exempt && !is_loss(best_score) {
                    let cap = get_captured_pt(&td.pos, m) as usize;
                    if futility_base + crate::qsstat::net_value(cap) <= alpha {
                        sf = 1;
                    } else {
                        let thr = ((alpha - futility_base) as i64 * crate::qsstat::NET_PER_CP_DEN as i64
                            / crate::qsstat::NET_PER_CP_NUM as i64)
                            .clamp(-20000, 20000) as i32;
                        if !crate::see::see(&td.pos, m, thr) {
                            sf = 2;
                        }
                    }
                }
                inc(&C.sf_fut[match (ours, sf != 0) {
                    (true, true) => 0,
                    (true, false) => 1,
                    (false, true) => 2,
                    (false, false) => 3,
                }]);
                if sf != 0 {
                    inc(&C.sf_why[sf - 1]);
                }
                if ours {
                    inc(&C.fut[1]);
                    if td.pos.gives_check(m) {
                        inc(&C.fut[2]);
                    }
                    if m.move_type() == MT_PROMOTION {
                        inc(&C.fut[3]);
                    }
                    if futility_base > best_score {
                        qn.best_src = crate::qsstat::B_FUTILITY;
                    }
                }
            }
        }
        if !in_check
            && !is_recapture
            && !is_loss(best_score)
            && futility_base <= alpha
            && !crate::see::see(&td.pos, m, 1)
        {
            best_score = best_score.max(futility_base);
            tr!(
                td,
                t,
                if t.qs_moves {
                    t.mv(
                        ply as u8,
                        m.0,
                        move_count,
                        255,
                        crate::tree::A_QS_PRUNED,
                        0,
                        0,
                    );
                }
            );
            continue;
        }

        // SEE pruning in qsearch: threshold adjusted by the capture history —
        // good history → lower threshold (more permissive), bad → higher (pruning).
        // A quiet evasion never gets here: in check, best_score only stops losing
        // when an evasion holds, and that raises skip_quiet_evasions above.
        // (CPW: Static Exchange Evaluation)
        qss! {
            if !is_loss(best_score) {
                use crate::qsstat::{C, inc};
                inc(&C.see_pr[4]);
                let h = td.cap_history.get(td.pos.threats, moved_pc, m.to_sq(), get_captured_pt(&td.pos, m));
                let with_hist = crate::see::see(&td.pos, m, tune::QS_SEE_THRESHOLD() - h / tune::QS_SEE_HIST_DIV());
                let plain = crate::see::see(&td.pos, m, tune::QS_SEE_THRESHOLD());
                if !with_hist {
                    inc(&C.see_pr[in_check as usize]);
                    if plain {
                        inc(&C.see_pr[2]);
                    }
                } else if !plain {
                    inc(&C.see_pr[3]);
                }
            }
        }
        if !is_loss(best_score)
            && !crate::see::see(&td.pos, m, {
                debug_assert!(!is_quiet_move, "qsearch: quiet evasion reached SEE pruning: {:?}", m);
                let qs_history = td.cap_history.get(td.pos.threats, moved_pc, m.to_sq(), get_captured_pt(&td.pos, m));
                tune::QS_SEE_THRESHOLD() - qs_history / tune::QS_SEE_HIST_DIV()
            })
        {
            tr!(
                td,
                t,
                if t.qs_moves {
                    t.mv(
                        ply as u8,
                        m.0,
                        move_count,
                        255,
                        crate::tree::A_QS_PRUNED,
                        2,
                        0,
                    );
                }
            );
            continue;
        }

        // Move count limit in qsearch: at non-PV nodes, stop after a few captures to
        // prevent search explosion. Exempt checks and recaptures (tactically sharp).
        // Never in check: the evasions after the first mated ones may hold, and stopping
        // there would return a mate that is not one — a proof to every guard above.
        // Check chains are bounded by `skip_quiet_evasions` instead. Out of check
        // `best_score` starts at the stand-pat; `is_loss` (the tablebase band) keeps a
        // proven loss from ending the moves all the same.
        // (qsearch move count limiting)
        if !NT::PV
            && !in_check
            && !is_recapture
            && move_count >= tune::QS_MOVE_COUNT_LIMIT() as u32
            && !is_loss(best_score)
            && !td.pos.gives_check(m)
        {
            qss! {
                use crate::qsstat::{C, add, inc};
                inc(&C.mcb[0]);
                if qn.ttq_counted {
                    inc(&C.mcb_why[0]);
                }
                if qn.underpromo_counted {
                    inc(&C.mcb_why[1]);
                }
                // The moves the break leaves, the one that triggered it included: the
                // picker is not used again by the node.
                let mut left = [0u64; 6];
                let mut mm = m;
                loop {
                    if movegen::is_legal(&td.pos, mm) && !is_quiet(&td.pos, mm) {
                        left[0] += 1;
                        if mm.move_type() != MT_CASTLING && mm.to_sq() == recapture_sq {
                            left[1] += 1;
                        }
                        if td.pos.gives_check(mm) {
                            left[2] += 1;
                        }
                        if mm.move_type() == MT_PROMOTION {
                            left[3] += 1;
                        }
                        if crate::see::see(&td.pos, mm, 1) {
                            left[4] += 1;
                        }
                        let pc = td.pos.board[mm.from_sq().index()];
                        let h = td.cap_history.get(td.pos.threats, pc, mm.to_sq(), get_captured_pt(&td.pos, mm));
                        if crate::see::see(&td.pos, mm, tune::QS_SEE_THRESHOLD() - h / tune::QS_SEE_HIST_DIV()) {
                            left[5] += 1;
                        }
                    }
                    mm = picker.next::<true>(
                        &td.pos,
                        &td.history,
                        &td.cap_history,
                        &td.pawn_history,
                        &shared.tt,
                        0,
                        &td.stack,
                        stm,
                    );
                    if mm == Move::NONE {
                        break;
                    }
                }
                for i in 0..6 {
                    add(&C.mcb[i + 1], left[i]);
                }
            }
            break;
        }

        // Record move on stack so child nodes can read recapture_sq, corr history and
        // the continuation history: a child in check orders its evasions by it. Left
        // unwritten, a child read the context of whatever move last stood at this
        // ply — a sibling's, or another branch's (#30).
        let is_cap = !is_quiet_move;
        let conthist_ptr = td.cont_history.subtable_ptr(is_cap, moved_pc, m.to_sq());
        let cont_corr_ptr = td.cont_correction.subtable_ptr(moved_pc, m.to_sq());
        let se = td.ss_mut(ply);
        se.played_move = m;
        se.moved_piece = moved_pc;
        se.is_capture = is_cap;
        se.conthist_ptr = conthist_ptr;
        se.cont_corr_ptr = cont_corr_ptr;

        qss! {
            use crate::qsstat::{C, inc};
            if accumulators_owed && nnue::network::has_network() {
                inc(&C.acc[1]);
            }
            if qn.lazy && qn.searched == 0 {
                inc(&C.acc[2]);
            }
            qn.searched += 1;
            let k = if m == tt_move {
                5
            } else if in_check {
                if is_quiet_move { 4 } else { 3 }
            } else if m.move_type() == MT_PROMOTION {
                if m.promo_type() == PieceType::Queen { 1 } else { 2 }
            } else {
                0
            };
            inc(&C.srch[k]);
            if m.move_type() == MT_PROMOTION && m.promo_type() != PieceType::Queen {
                qn.underpromo_counted = true;
            }
            qn.call_child();
        }
        if nnue::network::has_network() {
            settle_accumulators(td, &mut accumulators_owed);
            td.nnue.push(m, &td.pos);
        }
        td.pos.make_move(m);
        prefetch_corrections(td, shared, ply);
        tr!(
            td,
            t,
            if t.qs_moves {
                t.mv(
                    ply as u8,
                    m.0,
                    move_count,
                    255,
                    crate::tree::A_QS_SEARCH,
                    0,
                    0,
                );
            }
        );
        let score = -quiescence::<NT>(td, shared, -beta, -alpha, ply + 1);
        td.pos.unmake_move(m);
        if nnue::network::has_network() {
            td.nnue.pop();
        }

        if td.should_stop() {
            qss! { qn.out(crate::qsstat::O_STOPPED); }
            tree_ret!(td, ply, crate::tree::X_STOPPED, 0, 0);
        }

        if is_cap && qs_capture_count < MAX_CAPTURES_SEARCHED {
            qs_captures[qs_capture_count] = m;
            qs_capture_count += 1;
        }

        if score > best_score {
            best_score = score;
            qss! { qn.best_src = crate::qsstat::B_MOVE; }

            // Once any evasion stops losing, capture or not, skip the remaining quiet
            // ones: with no move count limit in check, the only brake on check chains.
            if in_check && !is_loss(best_score) && !skip_quiet_evasions {
                skip_quiet_evasions = true;
                // The picker stops generating, scoring and yielding the quiet
                // evasions the loop would skip anyway (bad captures still come).
                picker.skip_quiet_moves();
            }

            // As in the main search: only a move that raised alpha is a best move.
            if score > alpha {
                best_move = m;
                alpha = score;
                if score >= beta {
                    qss! {
                        use crate::qsstat::{C, inc};
                        inc(&C.fh_idx[(move_count as usize).clamp(1, 12) - 1]);
                        inc(&C.fh_srch[(qn.searched as usize).clamp(1, 8) - 1]);
                        let k = if m == tt_move {
                            0
                        } else if in_check {
                            if is_quiet_move { 3 } else { 4 }
                        } else if m.move_type() == MT_PROMOTION {
                            2
                        } else {
                            1
                        };
                        inc(&C.fh_kind[k]);
                    }
                    st!(td, s, {
                        s.qs_cutoffs += 1;
                        if move_count == 1 {
                            s.qs_cutoff_first += 1;
                        }
                    });
                    break;
                }
            }
        }
    }

    // Checkmate detection: in check with no legal evasions
    if in_check && move_count == 0 {
        // Verify it's a real checkmate
        #[cfg(debug_assertions)]
        {
            let mut check_buf: ArrayBuf<Move, MAX_MOVES> = ArrayBuf::new();
            let check_count = movegen::generate_legal_moves(&td.pos, &mut check_buf);
            debug_assert!(
                check_count == 0,
                "qsearch: mated_in but {} legal moves exist at ply {}",
                check_count,
                ply
            );
        }
        qss! { qn.out(crate::qsstat::O_MATED); }
        tree_ret!(td, ply, crate::tree::X_QS_MATED, 0, mated_in(ply as i32));
    }

    // Qsearch should never return -INF unless in check
    debug_assert!(
        best_score > -SCORE_INFINITE || in_check,
        "qsearch: -INF score without being in check at ply {}",
        ply
    );

    // A noisy move that fails high here is a capture that works: a small capture
    // history bonus, and optionally a malus to the noisy moves searched before it.
    if best_score >= beta && best_move != Move::NONE && !is_quiet(&td.pos, best_move) {
        let bonus = tune::QS_CAP_HIST_BONUS();
        let malus = tune::QS_CAP_HIST_MALUS();
        debug_assert!((0..=16384).contains(&bonus) && (0..=16384).contains(&malus));
        let piece = td.pos.board[best_move.from_sq().index()];
        debug_assert!(piece != Piece::NONE, "qsearch: best move {:?} has no piece", best_move);
        let captured_pt = get_captured_pt(&td.pos, best_move);
        td.cap_history
            .update(td.pos.threats, piece, best_move.to_sq(), captured_pt, bonus);
        if malus != 0 {
            for &cap_m in qs_captures.filled(qs_capture_count) {
                if cap_m != best_move {
                    let cap_piece = td.pos.board[cap_m.from_sq().index()];
                    let cap_pt = get_captured_pt(&td.pos, cap_m);
                    td.cap_history
                        .update(td.pos.threats, cap_piece, cap_m.to_sq(), cap_pt, -malus);
                }
            }
        }
    }

    // Beta midpoint: reduce overestimation (½ blending)
    // Never against a bound that is not an evaluation either: with beta the
    // unproven-loss sentinel the midpoint is a ghost score (issue #19).
    qss! {
        use crate::qsstat::{C, inc};
        // Out of check, no fail high: how far the moves took the stand-pat
        if !in_check && best_score < beta {
            inc(&C.dres[crate::qsstat::dres_bucket(best_score - stand_pat)]);
            inc(&C.best_src[qn.best_src as usize]);
        }
        // Stalemate missed: no legal capture, and no legal move at all (#257)
        if !in_check && move_count == 0 {
            inc(&C.stale[2]);
            let mut buf: ArrayBuf<Move, MAX_MOVES> = ArrayBuf::new();
            if movegen::generate_legal_moves(&td.pos, &mut buf) == 0 {
                inc(&C.stale[1]);
            }
        }
        // The picker ran dry out of check: what the good/bad split kept from the node
        if !in_check && picker_dry {
            inc(&C.split[0]);
            let mut caps: ArrayBuf<crate::types::ScoredMove, MAX_MOVES> = ArrayBuf::new();
            let n = movegen::generate_captures(&td.pos, &mut caps);
            let mut first = true;
            for i in 0..n {
                let mm = caps[i].mv;
                if mm == tt_move || !movegen::is_legal(&td.pos, mm) {
                    continue;
                }
                let mt = mm.move_type();
                let victim = td.pos.board[mm.to_sq().index()];
                if mt == MT_PROMOTION || (mt != MT_EN_PASSANT && victim == Piece::NONE) {
                    continue; // threshold 0, and the SEE passes every promotion
                }
                let pc = td.pos.board[mm.from_sq().index()];
                let cpt = get_captured_pt(&td.pos, mm);
                let h = td.cap_history.get(td.pos.threats, pc, mm.to_sq(), cpt);
                if crate::see::see(&td.pos, mm, tune::GOOD_CAP_BASE() - h / tune::GOOD_CAP_HIST_DIV()) {
                    continue;
                }
                inc(&C.split[1]);
                if crate::see::see(&td.pos, mm, 1) {
                    inc(&C.split[5]);
                }
                if crate::see::see(&td.pos, mm, tune::QS_SEE_THRESHOLD() - h / tune::QS_SEE_HIST_DIV()) {
                    inc(&C.split[2]);
                    let recap = mm.to_sq() == recapture_sq;
                    let fut = !recap
                        && !is_loss(best_score)
                        && futility_base <= alpha
                        && !crate::see::see(&td.pos, mm, 1);
                    if !fut {
                        inc(&C.split[3]);
                        if first
                            && (NT::PV
                                || recap
                                || move_count + 1 < tune::QS_MOVE_COUNT_LIMIT() as u32
                                || td.pos.gives_check(mm))
                        {
                            inc(&C.split[4]);
                        }
                        first = false;
                    }
                }
            }
        }
    }
    let pre_mid = best_score;
    if best_score >= beta && !is_beyond_eval(best_score) && !is_beyond_eval(beta) {
        best_score = (best_score + beta) / 2;
    }
    qss! {
        if pre_mid != best_score {
            crate::qsstat::midpoint(&crate::qsstat::C.fin_mid, pre_mid, best_score);
        }
        qn.out(if best_score >= beta {
            crate::qsstat::O_FAIL_HIGH
        } else if best_move != Move::NONE {
            crate::qsstat::O_RAISED
        } else {
            crate::qsstat::O_UPPER
        });
        crate::qsstat::take_last_store();
    }
    let _ = pre_mid;

    // Store to TT
    let bound = if best_score >= beta {
        Bound::Lower
    } else {
        Bound::Upper
    };
    #[cfg(feature = "stats")]
    crate::ttstat::set_origin(crate::ttstat::O_QS, NT::PV);
    shared.tt.store(
        td.pos.tt_key(), 0, eval_for_tt, best_score, bound, best_move, ply as i32, tt_pv,
    );
    qss! {
        let found = crate::qsstat::take_last_store();
        if found < 6 {
            crate::qsstat::inc(&crate::qsstat::C.st_all[found as usize]);
            if bound == Bound::Lower {
                crate::qsstat::inc(&crate::qsstat::C.st_fh[found as usize]);
            }
        }
    }

    tr!(td, t, t.exit(ply as u8, crate::tree::X_QS_NORMAL, crate::tree::bound_bits(bound), best_move.0, best_score, move_count, 0););
    best_score
}

/// Transposition-table telemetry of the search (`--features stats`, see
/// [`crate::ttstat`]): what the probes of the main search and of the quiescence find,
/// and what the node does with it. It reads the node and the table, and writes counters
/// only.
#[cfg(feature = "stats")]
mod tt_telemetry {
    use super::*;
    use crate::tt::TTHit;
    use crate::ttstat::{self as ts, C, HitInfo, inc};

    /// Whether a scored entry cuts on the window, ignoring depth.
    fn right_side(bound: Bound, score: i32, alpha: i32, beta: i32) -> bool {
        match bound {
            Bound::Exact => true,
            Bound::Lower => score >= beta,
            Bound::Upper => score <= alpha,
            Bound::None => false,
        }
    }

    /// The move of a hit: counted, checked as the picker checks it, and tested for
    /// legality when it comes from another position. `who` is 0 (main) or 1 (qs).
    fn hit_move(td: &ThreadData, h: &TTHit, info: HitInfo, who: usize) {
        if h.mv == Move::NONE {
            return;
        }
        inc(&C.mv_avail[who]);
        let pseudo_legal = h.mv.is_ok() && movegen::is_pseudo_legal(&td.pos, h.mv);
        if !pseudo_legal {
            inc(&C.mv_bad[who]);
            if info.false_hit {
                inc(&C.mv_bad_false[who]);
            }
        }
        if info.false_hit && pseudo_legal {
            inc(&C.false_move[who]);
            if movegen::is_legal(&td.pos, h.mv) {
                inc(&C.false_move_legal[who]);
            }
        }
        // A true hit can still hold another position's move: left by a write on its
        // 16-bit key (see `TT::store_stat`).
        if info.foreign_move {
            inc(&C.mv_foreign[who]);
            if !pseudo_legal {
                inc(&C.mv_bad_foreign[who]);
            }
        }
    }

    /// The main-search probe of the node: what it found, and whether it cuts.
    pub(super) fn main_probe<NT: NodeType>(
        td: &ThreadData,
        shared: &SharedState,
        hit: Option<&TTHit>,
        depth: i32,
        alpha: i32,
        beta: i32,
        excluded: Move,
    ) -> HitInfo {
        let mut info = ts::probe(&shared.tt, ts::MAIN, td.pos.tt_key(), hit);
        let b = ts::bucket(depth);
        inc(&C.main_probe_d[b]);
        if info.hit {
            inc(&C.main_hit_d[b]);
        }
        // A singular verification searches its node's position again at the same ply.
        if excluded != Move::NONE {
            inc(&C.main_probe_se[0]);
        }
        let Some(h) = hit else {
            return info;
        };
        hit_move(td, h, info, 0);

        // The pv flag, and whether a quiescence PV node put it there.
        if h.pv {
            let from_qs_pv =
                info.pv_writer && (info.origin == ts::O_STANDPAT || info.origin == ts::O_QS);
            inc(&C.pv_read[0]);
            if from_qs_pv {
                inc(&C.pv_read[1]);
            }
            if !NT::PV {
                inc(&C.pv_read[2]);
                if from_qs_pv {
                    inc(&C.pv_read[3]);
                }
            }
        }
        if info.origin == ts::O_STANDPAT && !info.false_hit {
            inc(&C.standpat_use[0]);
        }

        // The cutoff, under the conditions the node checks: non-PV, non-root, no excluded
        // move, a score.
        if NT::PV || excluded != Move::NONE || h.score == SCORE_NONE || h.bound == Bound::None {
            return info;
        }
        inc(&C.cut_cand[0]);
        if h.depth < depth {
            inc(&C.cut_cand[1]);
            return info;
        }
        inc(&C.cut_cand[2]);
        if !right_side(h.bound, h.score, alpha, beta) {
            inc(&C.cut_wrong[0]);
            if depth > 5 {
                inc(&C.cut_wrong[1]);
            }
            return info;
        }
        if td.pos.halfmove_clock >= 96 {
            inc(&C.cut_cand[3]);
            return info;
        }
        info.cut = true;
        inc(&C.cut[0]);
        inc(&C.cut_bound[h.bound as usize - 1]);
        inc(&C.cut_depth[b]);
        inc(&C.cut_origin[info.origin as usize]);
        if info.false_hit {
            inc(&C.false_cut[0]);
        }
        info
    }

    /// The evaluation a node takes from its entry instead of evaluating.
    pub(super) fn eval_reuse(consumer: usize, info: HitInfo) {
        debug_assert!(consumer == ts::MAIN || consumer == ts::QS);
        let origin = info.origin as usize;
        if consumer == ts::MAIN {
            inc(&C.eval_main_origin[origin]);
        } else {
            inc(&C.eval_qs_origin[origin]);
        }
        if info.false_hit {
            inc(&C.false_eval[consumer]);
        }
    }

    /// The main search's refined eval: the entry's score in place of the static eval.
    pub(super) fn refine(info: HitInfo, eval: i32, static_eval: i32) {
        if info.hit && eval != static_eval {
            inc(&C.refine_origin[info.origin as usize]);
            if info.origin == ts::O_STANDPAT && !info.false_hit {
                inc(&C.standpat_use[1]);
            }
        }
    }

    /// The main search's final write: its origin, and whether the TT move was the best one.
    pub(super) fn final_store(
        td: &ThreadData,
        bound: Bound,
        best_move: Move,
        tt_move: Move,
        pv: bool,
        root: bool,
    ) {
        ts::set_origin(ts::O_MAIN, pv);
        if bound != Bound::Upper
            && !root
            && tt_move != Move::NONE
            && tt_move.is_ok()
            && movegen::is_pseudo_legal(&td.pos, tt_move)
        {
            let i = if bound == Bound::Lower { 0 } else { 2 };
            inc(&C.mv_best[i]);
            if tt_move == best_move {
                inc(&C.mv_best[i + 1]);
            }
        }
    }

    /// The quiescence probe of the node: what it found, and whether it cuts.
    pub(super) fn qs_probe(
        td: &ThreadData,
        shared: &SharedState,
        hit: Option<&TTHit>,
        pv: bool,
        alpha: i32,
        beta: i32,
    ) -> HitInfo {
        let mut info = ts::probe(&shared.tt, ts::QS, td.pos.tt_key(), hit);
        let Some(h) = hit else {
            return info;
        };
        hit_move(td, h, info, 1);
        if info.origin == ts::O_STANDPAT && !info.false_hit {
            inc(&C.standpat_use[2]);
        }
        if !pv
            && td.pos.halfmove_clock < 96
            && h.score != SCORE_NONE
            && right_side(h.bound, h.score, alpha, beta)
        {
            info.cut = true;
            inc(&C.qs_cut[0]);
            inc(&C.qs_cut_origin[info.origin as usize]);
            if info.false_hit {
                inc(&C.false_cut[1]);
            }
            if info.origin == ts::O_STANDPAT && !info.false_hit {
                inc(&C.standpat_cut[0]);
                if h.eval == SCORE_NONE {
                    inc(&C.standpat_cut[1]);
                }
            }
        }
        info
    }

    /// The quiescence stand-pat replaced by the entry's score.
    pub(super) fn standpat_blend(info: HitInfo) {
        if info.origin == ts::O_STANDPAT && !info.false_hit {
            inc(&C.standpat_use[3]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ProbCut tries a TT move only if it is noisy and wins enough: a quiet
    /// underpromotion is refused like any quiet move, whatever SEE says of it.
    #[test]
    fn probcut_tries_only_a_noisy_tt_move() {
        let legal = |pos: &Position, uci: &str| {
            let mut buf = ArrayBuf::<Move, MAX_MOVES>::new();
            let n = movegen::generate_legal_moves(pos, &mut buf);
            (0..n).map(|i| buf[i]).find(|m| m.to_uci() == uci).expect(uci)
        };
        let cases = [
            ("k4r2/4P3/8/8/8/8/8/4K3 w - - 0 1", "e7e8n", false), // quiet underpromotion
            ("k4r2/4P3/8/8/8/8/8/4K3 w - - 0 1", "e7e8r", false),
            ("k7/4P3/8/8/8/8/8/4K3 w - - 0 1", "e7e8q", true), // queen promotion
            ("k4r2/4P3/8/8/8/8/8/4K3 w - - 0 1", "e7f8n", true), // underpromotion capturing
            ("k4r2/4P3/8/8/8/8/8/4K3 w - - 0 1", "e1d2", false), // quiet
            ("k7/8/8/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5", true),  // capture
            ("k7/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6", true),  // en passant
            ("k7/8/8/8/8/8/8/4K2R w K - 0 1", "e1g1", false),    // castling
        ];
        for (fen, uci, tried) in cases {
            let pos = Position::from_fen(fen).unwrap();
            let m = legal(&pos, uci);
            debug_assert_eq!(!is_quiet(&pos, m), tried, "{uci}: noisy?");
            let want = if tried { m } else { Move::NONE };
            assert_eq!(probcut_tt_move(&pos, m, 0), want, "{fen} {uci}");
        }
        // Noisy but short of the threshold: refused too.
        let pos = Position::from_fen("k7/8/8/3p4/4P3/8/8/4K3 w - - 0 1").unwrap();
        assert_eq!(probcut_tt_move(&pos, legal(&pos, "e4d5"), 500), Move::NONE);
        // A queen promotion taken back at once (Rxe8, SEE -100) is short of zero.
        let pos = Position::from_fen("k4r2/4P3/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        assert_eq!(probcut_tt_move(&pos, legal(&pos, "e7e8q"), 0), Move::NONE);
        assert_eq!(probcut_tt_move(&pos, Move::NONE, 0), Move::NONE);
    }

    /// Issue #28: with the root in the tables every non-mate line shows the table
    /// score. A table draw (0) used to fall through to the search eval, so a
    /// five-man draw with a material edge printed +4.
    #[test]
    fn a_table_draw_at_the_root_prints_zero_not_the_eval() {
        let mate = mate_in(3);
        assert_eq!(
            displayed_root_score(Some((785, 20)), Some(0), 20),
            Some((0, 20))
        );
        assert_eq!(
            displayed_root_score(Some((-240, 18)), Some(0), 20),
            Some((0, 18))
        );
        assert_eq!(
            displayed_root_score(Some((300, 20)), Some(SCORE_TB_WIN), 20),
            Some((SCORE_TB_WIN, 20))
        );
        assert_eq!(
            displayed_root_score(Some((mate, 20)), Some(0), 20),
            Some((mate, 20))
        );
        assert_eq!(displayed_root_score(None, Some(0), 7), Some((0, 7)));
        assert_eq!(
            displayed_root_score(Some((785, 20)), None, 20),
            Some((785, 20))
        );
        assert_eq!(displayed_root_score(None, None, 20), None);
    }
    use crate::threads::SharedState;
    use crate::timeman::SearchLimits;

    /// Only a plain centipawn score rides the display scale. Mate and tablebase values
    /// mean something the win-rate model cannot express, and must survive untouched.
    #[test]
    fn format_score_normalizes_only_plain_scores() {
        let pos =
            Position::from_fen("rnb1kbnr/pp1ppppp/8/8/8/8/PP1PPPPP/RNB1KBNR w KQkq - 0 1").unwrap();

        assert_eq!(format_score(mate_in(5), &pos, true), "mate 3");
        assert_eq!(format_score(mate_in(5), &pos, false), "mate 3");

        let tb = crate::types::SCORE_TB_WIN_IN_MAX + 1;
        assert_eq!(format_score(tb, &pos, true), "cp 20000");
        assert_eq!(format_score(-tb, &pos, true), "cp -20000");

        // A 400-move DTM used to leak as `cp 31200`. It must print as a TB score.
        assert_eq!(format_score(dtm_score(0, 800), &pos, true), "cp 20000");
        assert_eq!(format_score(dtm_score(0, -800), &pos, true), "cp -20000");
        assert_eq!(format_score(dtm_score(0, 800), &pos, false), "cp 20000");

        assert_eq!(format_score(300, &pos, false), "cp 300");
        assert_eq!(
            format_score(300, &pos, true),
            format!("cp {}", crate::wdl::to_cp(300, &pos))
        );
    }

    /// The unproven-win sentinel shows the same whatever the material, and stays raw
    /// on the internal scale.
    #[test]
    fn the_unproven_win_shows_as_a_fixed_score() {
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "1n2R3/bP6/8/1K6/4B3/4k3/8/8 w - - 35 102",
        ] {
            let pos = Position::from_fen(fen).unwrap();
            assert_eq!(format_score(SCORE_UNPROVEN_WIN, &pos, true), "cp 10000", "{fen}");
            assert_eq!(format_score(-SCORE_UNPROVEN_WIN, &pos, true), "cp -10000", "{fen}");
            assert_eq!(
                format_score(SCORE_UNPROVEN_WIN, &pos, false),
                format!("cp {SCORE_UNPROVEN_WIN}"),
                "{fen}"
            );
            // An evaluation beyond any the network gives (the largest seen is ~2250)
            // still shows below it.
            let eval = crate::wdl::to_cp(3000, &pos);
            assert!(eval < UNPROVEN_WIN_CP, "{fen}: an evaluation of 3000 shows as {eval}");
        }
    }

    #[test]
    fn the_wdl_suffix_is_empty_unless_asked_for() {
        let pos =
            Position::from_fen("rnb1kbnr/pp1ppppp/8/8/8/8/PP1PPPPP/RNB1KBNR w KQkq - 0 1").unwrap();
        assert_eq!(wdl_suffix(120, &pos, false), "");

        let suffix = wdl_suffix(120, &pos, true);
        let parts: Vec<i32> = suffix
            .split_whitespace()
            .skip(1)
            .map(|n| n.parse().unwrap())
            .collect();
        assert!(suffix.starts_with(" wdl "), "unexpected suffix {suffix:?}");
        assert_eq!(parts.len(), 3);
        assert_eq!(parts.iter().sum::<i32>(), 1000);
    }


    /// A search stopped in the middle of a fail-high series plays the promoted move,
    /// and its last line reports the bound at the iteration that produced it — the
    /// depth of the bound lines just printed — not one ply back at the depth it sorts.
    #[test]
    fn a_promoted_fail_high_is_reported_at_the_iteration_of_its_bound() {
        let _guard = skill::lock_level();
        let mut promoted = 0;
        // Whether a search stops inside a fail-high series depends on the exact tree:
        // two fixed budgets per position broke with every change to the search or to
        // the network. The budgets are swept instead, every stop on the way is
        // checked, and a position is left at its first stop on a promoted fail-high.
        for fen in [
            "6k1/pp1b2r1/3p1B1p/3Pnp1B/PqP1r1p1/1P5P/2Q3PK/3R1R2 b - - 0 1",
            "r1bqk2r/pppnbpp1/3p1n1p/3Pp3/2P1P3/2NB1N2/PP3PPP/R1BQK2R w KQkq - 0 1",
            "3r2k1/pp2ppbp/2q3p1/3nP3/5B2/N1P3PP/PP2QP2/3R2K1 b - - 0 1",
            "3r3k/6pn/4Q2p/1p2P3/6PP/1P2qRK1/PB1r4/5R2 b - - 0 1",
        ] {
            for n in (10_000..=200_000).step_by(5_000) {
                let pos = Position::from_fen(fen).unwrap();
                let shared = SharedState::new(4, 1);
                let mut td = ThreadData::new(0);
                td.silent = true;
                crate::threads::STOP.store(false, std::sync::atomic::Ordering::Relaxed);
                td.prepare_search(&pos, &SearchLimits::nodes(n));
                shared.tt.new_search();
                search(&mut td, &shared);
                let front = &td.root_moves[0];
                let (_, depth) = reported_line(&td, front).expect("a scored front line");
                let at = format!("{fen} at {n}");
                if front.in_progress {
                    assert_eq!(front.depth, td.completed_depth, "{at}: sorts one ply back");
                    assert_eq!(depth, td.root_depth, "{at}: reported behind its bound");
                    if front.lower_bound {
                        promoted += 1;
                        break;
                    }
                } else {
                    assert_eq!(depth, front.depth, "{at}");
                }
            }
        }
        assert!(promoted >= 2, "{promoted} of 4 stopped on a fail-high");
    }

    /// A search stopped in the middle of an iteration plays the root move that raised
    /// alpha inside the window in that iteration, with its exact score, reported at the
    /// iteration in progress — not the previous iteration's best.
    ///
    /// The stop is built, not hoped for: a search to depth `d` ends after N nodes, and
    /// the same search held to N − 1 nodes stops one node short of settling iteration
    /// `d`, after the raise that settles it. Fixed budgets left it to chance, and the
    /// chance moves with the network: with t6, 5 stops in 308 between 10 000 and
    /// 200 000 nodes fell after a raise, none of the 12 budgets the test used.
    #[test]
    fn a_stopped_search_plays_the_move_that_raised_alpha_in_the_window() {
        let _guard = skill::lock_level();
        let run = |fen: &str, limits: SearchLimits| {
            let pos = Position::from_fen(fen).unwrap();
            let shared = SharedState::new(4, 1);
            let mut td = ThreadData::new(0);
            td.silent = true;
            crate::threads::STOP.store(false, std::sync::atomic::Ordering::Relaxed);
            td.prepare_search(&pos, &limits);
            shared.tt.new_search();
            search(&mut td, &shared);
            td
        };
        for fen in [
            "6k1/pp1b2r1/3p1B1p/3Pnp1B/PqP1r1p1/1P5P/2Q3PK/3R1R2 b - - 0 1",
            "r1bqk2r/pppnbpp1/3p1n1p/3Pp3/2P1P3/2NB1N2/PP3PPP/R1BQK2R w KQkq - 0 1",
            "3r2k1/pp2ppbp/2q3p1/3nP3/5B2/N1P3PP/PP2QP2/3R2K1 b - - 0 1",
            "3r3k/6pn/4Q2p/1p2P3/6PP/1P2qRK1/PB1r4/5R2 b - - 0 1",
        ] {
            for depth in [8, 10] {
                let full = run(fen, SearchLimits::depth(depth));
                assert_eq!(full.completed_depth, depth, "{fen}: depth {depth}");
                let nodes = full.nodes - 1;
                let td = run(fen, SearchLimits::nodes(nodes));
                let at = format!("{fen} at {nodes}");
                assert_eq!(td.root_depth, depth, "{at}: stopped in iteration {depth}");
                assert_eq!(td.completed_depth, depth - 1, "{at}");
                let front = &td.root_moves[0];
                let raised = front.in_progress && !front.lower_bound;
                assert!(raised, "{at}: stopped after a raise inside the window");
                assert_eq!(td.best_move, front.mv, "{at}: plays the front line");
                assert_eq!(front.pv[0], front.mv, "{at}");
                assert_eq!(td.best_move, full.best_move, "{at}: the move that settles");
                assert_eq!(td.best_score, full.best_score, "{at}: with its exact score");
                let (score, reported) = reported_line(&td, front).expect("a scored line");
                assert_eq!(score, td.best_score, "{at}: exact window score");
                assert_eq!(reported, depth, "{at}: reported in progress");
            }
        }
    }

    /// Aspiration bounds reach the interface only from a long search, and never in
    /// MultiPV, where the window score of one line would sit among exact ones.
    #[test]
    fn bound_lines_wait_for_a_long_single_line_search() {
        assert!(!bound_line_wanted(1, 25_000, BOUND_LINE_MIN_NODES), "a blitz search");
        assert!(!bound_line_wanted(1, BOUND_LINE_MIN_NODES, BOUND_LINE_MIN_NODES));
        assert!(bound_line_wanted(1, BOUND_LINE_MIN_NODES + 1, BOUND_LINE_MIN_NODES));
        assert!(!bound_line_wanted(2, u64::MAX, BOUND_LINE_MIN_NODES), "MultiPV 2");
        assert!(!bound_line_wanted(3, 1, 0), "MultiPV 3, any threshold");
        assert!(bound_line_wanted(1, 1, 0));
    }

    /// The root move under search shows from the very node count the bound lines do
    /// (#46): a `currmove` before it named a fail-high candidate that no line carried.
    #[test]
    fn the_root_move_shows_with_the_bound_lines() {
        let min = BOUND_LINE_MIN_NODES;
        for nodes in [0, 1, 25_000, 4_750_336, min, min + 1, u64::MAX] {
            let bound = bound_line_wanted(1, nodes, min);
            assert_eq!(long_search(nodes), bound, "{nodes} nodes");
        }
        // The first line with the fail-high move, 2.5 s in, then its first bound line.
        assert!(!long_search(4_750_336), "the fail-high of the report");
        assert!(long_search(11_617_792), "its first bound line");
    }

    /// In MultiPV the root moves are numbered in the whole list: line 2 skips the
    /// move of line 1, which keeps number 1. Its last move is the last of the list.
    #[test]
    fn currmovenumber_counts_the_moves_of_the_earlier_lines() {
        let _guard = skill::lock_level();
        let pos =
            Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap();
        let shared = SharedState::new(4, 1);
        let mut td = ThreadData::new(0);
        td.silent = true;
        td.multi_pv = 2;
        crate::threads::STOP.store(false, std::sync::atomic::Ordering::Relaxed);
        td.prepare_search(&pos, &SearchLimits::depth(3));
        shared.tt.new_search();
        search(&mut td, &shared);
        assert_eq!(td.pv_index, 1, "the last line searched is the second");
        assert_eq!(td.root_move_number, td.root_moves.len(), "every root move searched, numbered from 1");
    }

    /// Every root move the search finishes has a running average, not only the moves
    /// that won a line: a move that comes back to the front centres its window on its
    /// own recent scores. The first iteration has a full window and searches them all.
    #[test]
    fn every_searched_root_move_has_a_running_average() {
        let _guard = skill::lock_level();
        let pos = Position::from_fen(
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        )
        .unwrap();
        let shared = SharedState::new(4, 1);
        let mut td = ThreadData::new(0);
        td.silent = true;
        crate::threads::STOP.store(false, std::sync::atomic::Ordering::Relaxed);
        td.prepare_search(&pos, &SearchLimits::depth(6));
        shared.tt.new_search();
        search(&mut td, &shared);
        assert!(td.root_moves.len() > 20, "a middlegame root");
        for rm in &td.root_moves {
            assert!(known_score(rm.avg_score), "{} has no running average", rm.mv.to_uci());
        }
        assert!(known_score(td.best_previous_avg_score));
    }

    /// A front move that never finished a search hands the score on instead of a
    /// sentinel: read as a drop of thirty thousand, it gave the next move the time
    /// ceiling.
    #[test]
    fn the_next_move_never_inherits_an_unknown_average() {
        let mut promoted = crate::threads::RootMove::new(Move::NONE);
        promoted.score = 120;
        promoted.depth = 7;
        promoted.in_progress = true;
        promoted.lower_bound = true;
        assert_eq!(promoted.avg_score, SCORE_NONE);
        assert_eq!(previous_avg_score(std::slice::from_ref(&promoted), 95), 95);
        promoted.avg_score = 80;
        assert_eq!(previous_avg_score(std::slice::from_ref(&promoted), 95), 80);
        // The first move of a game: nothing to compare against, on either side.
        assert_eq!(previous_avg_score(&[], SCORE_NONE), SCORE_NONE);
    }

    /// Bounds enter the average like exact scores; a decisive score replaces it.
    #[test]
    fn the_running_average_keeps_decisive_scores_apart() {
        assert_eq!(running_average(SCORE_NONE, 40), 40);
        assert_eq!(running_average(40, 100), 70);
        assert_eq!(running_average(40, -20), 10);
        let mate = SCORE_INFINITE - 10;
        assert!(is_beyond_eval(mate));
        assert_eq!(running_average(40, mate), mate);
        assert_eq!(running_average(mate, 40), 40);
    }

    /// In MultiPV each line follows the previous PV of its own move, not the PV of
    /// line 1, which the later lines never search.
    #[test]
    fn every_multipv_line_follows_its_own_previous_pv() {
        let _guard = skill::lock_level();
        let pos = Position::from_fen(
            "r1bq1rk1/pp2ppbp/2np2p1/2n5/P3PP2/N1P2N2/1PB3PP/R1B1QRK1 b - - 0 1",
        )
        .unwrap();
        let shared = SharedState::new(4, 1);
        let mut td = ThreadData::new(0);
        td.silent = true;
        td.multi_pv = 3;
        crate::threads::STOP.store(false, std::sync::atomic::Ordering::Relaxed);
        td.prepare_search(&pos, &SearchLimits::depth(6));
        shared.tt.new_search();
        search(&mut td, &shared);
        for rm in &td.root_moves {
            if rm.previous_pv_len > 0 {
                assert_eq!(rm.previous_pv[0], rm.mv, "a snapshot heads with its own move");
            }
        }
        // The last line searched walked the PV of the move that headed it.
        let len = td.last_iteration_pv_len;
        assert!(len > 0, "line 3 had a previous PV to follow");
        let owner = td
            .root_moves
            .iter()
            .find(|rm| rm.mv == td.last_iteration_pv[0])
            .expect("the PV followed starts with a root move");
        assert_eq!(&td.last_iteration_pv[..len], &owner.previous_pv[..owner.previous_pv_len]);
        assert_ne!(
            td.last_iteration_pv[0], td.root_moves[0].previous_pv[0],
            "line 3 followed the PV of line 1"
        );
    }

    fn search_depth(fen: &str, depth: i32) -> (Move, i32) {
        // Full strength is a global, and the tests that weaken it run in parallel with
        // this one: without the lock they would hand this search a handicap.
        let _guard = skill::lock_level();
        let pos = Position::from_fen(fen).unwrap();
        let shared = SharedState::new(4, 1);
        let mut td = ThreadData::new(0);
        td.silent = true;
        // STOP is a process global and other tests leave it raised — an interface
        // engine dropped by its test aborts through it and nothing lowers it after.
        // Searching without clearing it returns the -infinity sentinel instantly.
        crate::threads::STOP.store(false, std::sync::atomic::Ordering::Relaxed);
        td.prepare_search(&pos, &SearchLimits::depth(depth));
        shared.tt.new_search();
        search(&mut td, &shared);
        assert_eq!(
            td.nmp_min_ply, 0,
            "NMP verification state leaked out of search"
        );
        let best = td.best_move;
        let score = td.best_score;
        (best, score)
    }

    #[cfg(feature = "nnue")]
    #[test]
    fn david_drawn_endgame_does_not_play_kd6() {
        // A stronger engine and the game continuation agree that 64...Kd6? loses,
        // while the position before it is drawn.  It is not reproduced with e017 but
        // becomes the stable depth-23 choice with e044 when a deep null fail-high is
        // accepted without the verification search.
        let (best, _) = search_depth("8/4k1K1/N7/1p1p3b/p1pP4/P1P5/1P6/8 b - - 35 64", 23);
        assert_ne!(best.to_uci(), "e7d6", "64...Kd6 throws away the draw");
    }

    /// The tester's game: 41...Qh6+ 42.Kg1 Qc1+ 43.Kh2 and now 43...Qh6+ recreates the
    /// position after 41...Qh6+ — a second occurrence. White is winning and escaped
    /// with 45.Qf1, yet the engine published 0.00 from depth 1 to 48 in one second,
    /// the whole tree collapsing on a draw claim that needed a third occurrence.
    // The network's judgement, not PeSTO's: a build with the NNUE code and no weights
    // has none to give.
    #[cfg(all(feature = "nnue", net_embedded))]
    #[test]
    fn a_queen_check_that_repeats_once_is_not_scored_as_a_draw() {
        let _guard = skill::lock_level();
        let mut pos = Position::from_fen("8/2P2pkp/p2P2p1/p3p3/P4q2/6PQ/7K/8 b - - 0 40").unwrap();
        for uci in ["f4d2", "h3g2", "d2h6", "h2g1", "h6c1", "g1h2"] {
            let mut buf = ArrayBuf::<Move, MAX_MOVES>::new();
            let count = crate::movegen::generate_legal_moves(&pos, &mut buf);
            let m = (0..count)
                .map(|i| buf[i])
                .find(|m| m.to_uci() == uci)
                .expect("legal");
            pos.make_move(m);
        }
        let shared = SharedState::new(4, 1);
        let mut td = ThreadData::new(0);
        td.silent = true;
        crate::threads::STOP.store(false, std::sync::atomic::Ordering::Relaxed);
        td.prepare_search(&pos, &SearchLimits::depth(12));
        shared.tt.new_search();
        search(&mut td, &shared);
        assert!(
            td.best_score < 0,
            "Black is lost here, got {}",
            td.best_score
        );
        assert!(
            td.root_moves[0].pv_len >= 2,
            "a real search has a reply in its PV, got {} move(s)",
            td.root_moves[0].pv_len
        );
    }

    /// A mate in one must survive the tablebase probes that fire from depth 3 on:
    /// the mated child used to come back from the tables as a draw, and the engine
    /// then preferred any "mate in two" it could find — for forty-five moves in the
    /// tester's game.
    #[cfg(all(feature = "gaiatb", gaiatb_embedded))]
    #[test]
    fn a_table_mate_in_one_is_played_at_every_depth() {
        assert!(crate::dtm::init(), "embedded tables must load");
        for depth in 1..=8 {
            let (best, score) = search_depth("7k/8/6K1/8/8/8/8/R7 w - - 0 1", depth);
            assert_eq!(best.to_uci(), "a1a8", "depth {depth}: Ra8# is the move");
            assert_eq!(score, mate_in(1), "depth {depth}: and it is a mate in one");
        }
    }

    /// Same check on the disk tables, when the machine has them: `GAIA_NALIMOV` names
    /// the 3-4-5 directory, otherwise the test is skipped. The second position is the
    /// tester's last move: a mate in one at halfmove clock 99, once reported as 0.00.
    #[cfg(feature = "nalimov")]
    #[test]
    fn nalimov_regressions_keep_mates_and_find_the_frontier_perpetual() {
        let Ok(dir) = std::env::var("GAIA_NALIMOV") else {
            eprintln!("skipped: GAIA_NALIMOV not set");
            return;
        };
        if !std::path::Path::new(&dir).is_dir() {
            eprintln!("skipped: {dir} is not a directory");
            return;
        }
        assert!(crate::nalimov::init(&dir), "tables must load from {dir}");
        for depth in 3..=8 {
            let (best, score) = search_depth("7k/5R2/6K1/8/8/p7/p7/8 w - - 0 1", depth);
            assert_eq!(best.to_uci(), "f7f8", "depth {depth}: Rf8# is the move");
            assert_eq!(score, mate_in(1), "depth {depth}: and it is a mate in one");
        }
        let (best, score) = search_depth("8/k1K5/5p2/3R1P2/8/8/8/8 w - - 99 205", 8);
        let cursed = Position::from_fen("8/8/7n/2B2k2/8/8/1K6/3B4 b - - 0 64").unwrap();
        let cursed_score = crate::nalimov::probe_position(&cursed, 0);
        // Issue #23: at six pieces with five-man tables, depth 13 used to stop one
        // iteration before seeing the checking perpetual and chose 147...Qd4+, which
        // loses immediately. The extra root-check ply must already keep 147...Qc3+.
        let (frontier_best, _) = search_depth("8/7k/4QK2/2q4P/8/6P1/8/8 b - - 78 147", 13);
        crate::nalimov::free();
        assert_eq!(best.to_uci(), "d5a5", "Ra5# at halfmove clock 99");
        assert_eq!(score, mate_in(1));
        assert_eq!(
            cursed_score, None,
            "issue #24: DTM 138 does not prove KBBKN before the 50-move deadline"
        );
        assert_eq!(
            frontier_best.to_uci(),
            "c5c3",
            "issue #23: only 147...Qc3+ keeps the draw"
        );
    }

    /// A search stopped in the middle of an iteration plays and reports the deepest
    /// completed result: the tester's engine once published depth 13 on one move,
    /// then played another with its depth-12 score. The node budget lands inside an
    /// aspiration re-search of this position (see the transcript test in uci.rs).
    #[cfg(feature = "nnue")]
    #[test]
    fn a_stopped_iteration_keeps_the_deepest_completed_result() {
        let _guard = skill::lock_level();
        let pos = Position::from_fen("4K3/3Q4/2k5/2p5/1pPb4/1P6/8/8 b - - 7 70").unwrap();
        let shared = SharedState::new(4, 1);
        let mut td = ThreadData::new(0);
        td.silent = true;
        crate::threads::STOP.store(false, std::sync::atomic::Ordering::Relaxed);
        td.prepare_search(&pos, &SearchLimits::nodes(100_000));
        shared.tt.new_search();
        search(&mut td, &shared);
        let front = &td.root_moves[0];
        assert_eq!(td.best_move, front.mv);
        assert_eq!(td.best_score, front.score);
        assert_eq!(
            front.depth, td.completed_depth,
            "the front line is the last completed one"
        );
        assert!(
            td.root_moves
                .iter()
                .all(|rm| rm.depth <= td.completed_depth),
            "a root move carries a score from an iteration that never completed"
        );
        assert!(
            td.root_moves
                .iter()
                .all(|rm| rm.depth > 0 || rm.score == -SCORE_INFINITE),
            "an unscored move must not carry a score"
        );
    }

    /// A search asked for every iteration there is stops at the deepest one a table
    /// entry can store, and runs it without tripping the depth invariants: depth 128
    /// used to be searched and written into the entry's i8 as -128.
    #[test]
    fn the_deepest_iteration_is_the_deepest_a_table_entry_holds() {
        // A mate in one: mate-distance pruning keeps every iteration a few dozen nodes.
        {
            let fen = "7k/8/6K1/8/8/8/8/R7 w - - 0 1";
            let _guard = skill::lock_level();
            let pos = Position::from_fen(fen).unwrap();
            let shared = SharedState::new(4, 1);
            let mut td = ThreadData::new(0);
            td.silent = true;
            crate::threads::STOP.store(false, std::sync::atomic::Ordering::Relaxed);
            td.prepare_search(&pos, &SearchLimits::depth(MAX_PLY as i32));
            shared.tt.new_search();
            search(&mut td, &shared);
            assert_eq!(td.completed_depth, MAX_PLY as i32 - 1, "{fen}");
            assert_eq!(td.best_score, mate_in(1), "{fen}");
        }
    }

    /// A label is the network's judgement: the lazy PeSTO shortcut of the quiescence,
    /// which fires on a decided position like this queen up, is off when the search is
    /// producing training data.
    // The network's judgement, not PeSTO's: a build with the NNUE code and no weights
    // has none to give.
    #[cfg(all(feature = "nnue", net_embedded))]
    #[test]
    fn a_training_label_never_comes_from_the_lazy_evaluation() {
        let _guard = skill::lock_level();
        let pos = Position::from_fen("6k1/5pp1/7p/8/8/8/5PPP/Q5K1 w - - 0 1").unwrap();
        let quiet_score = |datagen: bool| {
            let shared = SharedState::new(4, 1);
            let mut td = ThreadData::new(0);
            td.silent = true;
            td.datagen_mode = datagen;
            crate::threads::STOP.store(false, std::sync::atomic::Ordering::Relaxed);
            td.prepare_search(&pos, &SearchLimits::depth(1));
            shared.tt.new_search();
            quiescence::<Pv>(&mut td, &shared, -SCORE_INFINITE, SCORE_INFINITE, 1)
        };
        assert!(pos.lazy_eval().abs() > tune::LAZY_EVAL_THRESHOLD(), "the shortcut applies");
        let (lazy, label) = (quiet_score(false), quiet_score(true));
        assert_ne!(lazy, label, "the label must not be the PeSTO shortcut");
        assert!(label > lazy, "the network values the extra queen more than PeSTO");
    }

    /// In check, the quiescence used to stop after two evasions like anywhere else:
    /// when both were mated it returned a mate that a later evasion refutes, and every
    /// guard above took it for a proof. Found in the bench tree. Which windows showed
    /// it depends on the evaluation, so all null windows are tried.
    #[test]
    fn a_quiescence_in_check_proves_no_mate_a_later_evasion_refutes() {
        let _guard = skill::lock_level();
        // White is in check from the queen on b6.
        let pos =
            Position::from_fen("4r1k1/pp3pp1/1q4p1/8/P4B2/1P1N1P2/2Q1p1PP/6K1 w - - 0 9")
                .unwrap();
        assert!(pos.in_check());
        let quiet_score = |alpha: i32| {
            let shared = SharedState::new(4, 1);
            let mut td = ThreadData::new(0);
            td.silent = true;
            crate::threads::STOP.store(false, std::sync::atomic::Ordering::Relaxed);
            td.prepare_search(&pos, &SearchLimits::depth(1));
            shared.tt.new_search();
            quiescence::<NonPv>(&mut td, &shared, alpha, alpha + 1, 1)
        };
        for alpha in (-4000..=4000).step_by(25) {
            let score = quiet_score(alpha);
            assert!(!is_loss(score), "window {alpha}: {score} is not a mate");
        }
    }

    /// A search depends on its position and its tables, not on the searches before it:
    /// with the histories cleared, a thread that has searched elsewhere searches like a
    /// fresh one. The root's fail-high count used to survive from search to search.
    #[test]
    fn a_reused_thread_searches_like_a_fresh_one() {
        let _guard = skill::lock_level();
        // Many aspiration fail-highs at the root: a winning sacrifice.
        let before = Position::from_fen(
            "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1",
        )
        .unwrap();
        let after = Position::from_fen(
            "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 0 8",
        )
        .unwrap();
        let run = |td: &mut ThreadData, pos: &Position| {
            let shared = SharedState::new(4, 1);
            crate::threads::STOP.store(false, std::sync::atomic::Ordering::Relaxed);
            td.clear_histories();
            td.new_game();
            td.prepare_search(pos, &SearchLimits::depth(11));
            shared.tt.new_search();
            search(td, &shared);
            td.nodes
        };
        let mut fresh = ThreadData::new(0);
        fresh.silent = true;
        let expected = run(&mut fresh, &after);
        let mut reused = ThreadData::new(0);
        reused.silent = true;
        run(&mut reused, &before);
        assert_eq!(run(&mut reused, &after), expected, "the earlier search leaked into this one");
    }

    /// Runs a search at a given level, leaving full strength in force afterwards.
    ///
    /// The caller must hold [`skill::lock_level`]: the level is one global for the whole
    /// process and the test harness runs tests in parallel.
    fn search_at_level(fen: &str, level: i32, seed: u64, depth: i32) -> (Move, i32, u64) {
        let pos = Position::from_fen(fen).unwrap();
        let shared = SharedState::new(4, 1);
        let mut td = ThreadData::new(0);
        td.silent = true;
        // Same residue as in `search_depth`: cleared, or the search never starts.
        crate::threads::STOP.store(false, std::sync::atomic::Ordering::Relaxed);
        skill::set(level, seed);
        td.prepare_search(&pos, &SearchLimits::depth(depth));
        shared.tt.new_search();
        search(&mut td, &shared);
        skill::set(skill::FULL_STRENGTH, 0);
        (td.best_move, td.best_score, td.nodes)
    }

    /// The one thing a handicap must never do: talk the search into believing a position
    /// is over when it is not. Blindness skips moves, so if it ever skipped the last one
    /// the search would report a mate or a stalemate that is not on the board.
    #[test]
    fn overlooking_moves_never_invents_a_mate_or_a_stalemate() {
        let _guard = skill::lock_level();
        // Two positions with a single legal move each — the case that would break first
        // if the last move could ever be skipped — and two ordinary ones that are
        // neither mate nor stalemate and must not be reported as either.
        let corners = [
            "7k/6Q1/8/8/8/8/8/K7 b - - 0 1", // only Kxg7
            "7K/8/8/8/8/8/1Q6/k7 b - - 0 1", // only Kxb2
            // Five pieces so 3+4 DTM cannot score a real mate and trip the assertion
            // when another test has already loaded GaiaTB.
            "4k3/ppp5/8/8/8/8/PPP5/4K3 w - - 0 1",
            "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
        ];
        for fen in corners {
            let (legal, only) = {
                let pos = Position::from_fen(fen).unwrap();
                let mut buf = ArrayBuf::<Move, MAX_MOVES>::new();
                let n = movegen::generate_legal_moves(&pos, &mut buf);
                (n, buf[0])
            };
            assert!(legal > 0, "{fen} has no legal move: pick another position");

            for level in [1, 2, 3, 5, 8] {
                for seed in [0, 0x1234, 0xdead_beef, 0x5eed_5eed] {
                    let (m, score, _) = search_at_level(fen, level, seed, 4);
                    assert!(
                        m.is_ok(),
                        "level {level} seed {seed} found no move in {fen}"
                    );
                    if legal == 1 {
                        assert_eq!(
                            m, only,
                            "level {level} seed {seed} missed the only move in {fen}"
                        );
                    }
                    assert!(
                        score.abs() < SCORE_MATE_IN_MAX,
                        "level {level} seed {seed} claimed mate ({score}) in {fen}"
                    );
                }
            }
        }
    }

    /// A level plus a seed is one specific opponent, and the same one every time. This is
    /// the property that makes a level mean the same thing on every machine.
    /// A level that picks another line than the first hands back that line's score
    /// at the last completed iteration, not the one before it.
    #[test]
    fn a_varied_pick_carries_its_own_score() {
        let _guard = skill::lock_level();
        let pos = Position::from_fen(
            "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 0 8",
        )
        .unwrap();
        for level in 14..=19 {
            for seed in 0..6u64 {
                let shared = SharedState::new(4, 1);
                let mut td = ThreadData::new(0);
                td.silent = true;
                crate::threads::STOP.store(false, std::sync::atomic::Ordering::Relaxed);
                skill::set(level, seed * 0x9E37);
                td.prepare_search(&pos, &SearchLimits::depth(MAX_PLY as i32));
                shared.tt.new_search();
                search(&mut td, &shared);
                skill::set(skill::FULL_STRENGTH, 0);
                assert_eq!(td.best_move, td.root_moves[0].mv);
                assert_eq!(td.best_score, td.root_moves[0].score, "level {level} seed {seed}");
            }
        }
    }

    #[test]
    fn a_level_and_a_seed_are_the_same_opponent_twice() {
        let _guard = skill::lock_level();
        let fen = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 0 1";
        for level in [1, 4, 9, 15] {
            let first = search_at_level(fen, level, 0xabcd, 4);
            let again = search_at_level(fen, level, 0xabcd, 4);
            assert_eq!(first, again, "level {level} played two different games");
        }
        // A different seed is allowed to be a different opponent, and at the weak end
        // where the handicap actually bites it had better be one at least sometimes.
        let seeds: Vec<Move> = (0..8)
            .map(|s| search_at_level(fen, 1, 0x1000 * s + 7, 4).0)
            .collect();
        assert!(
            seeds.iter().any(|&m| m != seeds[0]),
            "every seed played the same move"
        );
    }

    /// A level looks exactly as far as its rung allows and no further, whatever budget
    /// the caller asked for. Worth its own test because the ceiling is applied where the
    /// root position is known, and anything that installs a time manager afterwards can
    /// quietly drop it.
    #[test]
    fn a_level_never_looks_further_than_its_rung_allows() {
        let _guard = skill::lock_level();
        let fen = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 0 1";
        let pos = Position::from_fen(fen).unwrap();
        for level in [1, 4, 8, 12, 16, 19] {
            let allowed = skill::depth_for(level);
            for seed in 0..8u64 {
                let shared = SharedState::new(4, 1);
                let mut td = ThreadData::new(0);
                skill::set(level, seed * 0x9E37);
                // Ask for far more than the rung permits: the rung must still win.
                td.prepare_search(&pos, &SearchLimits::depth(MAX_PLY as i32));
                shared.tt.new_search();
                search(&mut td, &shared);
                assert!(
                    td.completed_depth <= allowed,
                    "level {level} reached depth {} with a ceiling of {allowed}",
                    td.completed_depth
                );
            }
            skill::set(skill::FULL_STRENGTH, 0);
        }
        // That the extra ply does get taken, and about as often as the rung says, is
        // checked over enough positions to mean something in `skill`: a rung that takes
        // it one position in ten would pass or fail here on the luck of the draw.
    }

    /// Full strength must not merely play well — it must search the identical tree it
    /// searched before any of this existed. The bench is the real check; this is the
    /// cheap one that runs on every `cargo test`.
    #[test]
    fn full_strength_searches_the_same_tree_whatever_the_handicap_was_set_to() {
        let _guard = skill::lock_level();
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        ];
        for fen in fens {
            let (_, _, baseline) = search_at_level(fen, skill::FULL_STRENGTH, 0, 8);
            // Leave a weakened level in force, then ask for full strength again.
            search_at_level(fen, 1, 0xfeed, 3);
            let (_, _, again) = search_at_level(fen, skill::FULL_STRENGTH, 0xfeed, 8);
            assert_eq!(baseline, again, "full strength changed its tree for {fen}");
        }
    }

    /// Being asked to search a finished game must produce an answer, not a crash.
    ///
    /// No sane interface asks — it has seen the mate itself — but one that does used to
    /// take the engine down with it, because iterative deepening reads `root_moves[0]`
    /// on the way past and there is no such move.
    #[test]
    fn a_finished_game_is_answered_rather_than_crashed_on() {
        // Mate, then stalemate, from both colours.
        let over = [
            (
                "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",
                true,
            ),
            ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", false),
            ("k7/P7/K7/8/8/8/8/8 b - - 0 1", false),
        ];
        for (fen, mated) in over {
            let (m, score) = search_depth(fen, 6);
            assert!(!m.is_ok(), "{fen} has no move to play, got {}", m.to_uci());
            if mated {
                assert!(score <= -SCORE_MATE_IN_MAX, "{fen} is mate, scored {score}");
            } else {
                assert_eq!(score, 0, "{fen} is stalemate");
            }
        }
    }

    #[test]
    fn test_lmr_ln_table() {
        // The table is trunc(20.13 * ln(i)) for i >= 1; entry 0 is unused.
        for (i, &entry) in LMR_LN.iter().enumerate().skip(1) {
            assert_eq!(entry, (20.13 * (i as f64).ln()) as i32, "LMR_LN[{i}]");
        }
        // Monotone non-decreasing over the used range.
        for i in 2..64usize {
            assert!(LMR_LN[i] >= LMR_LN[i - 1]);
        }
    }

    #[test]
    fn test_startpos_returns_move() {
        let (m, _) = search_depth(
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            4,
        );
        assert!(m.is_ok(), "Search should return a valid move");
    }

    #[test]
    fn soft_nodes_finish_the_iteration_hard_nodes_cut_it() {
        let _guard = skill::lock_level();
        let pos =
            Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap();

        // Soft budget: the iteration that crosses it is allowed to finish,
        // so the search overshoots the budget but stays under the hard cap.
        let shared = SharedState::new(4, 1);
        let mut td = ThreadData::new(0);
        crate::threads::STOP.store(false, std::sync::atomic::Ordering::Relaxed);
        td.prepare_search(&pos, &SearchLimits::soft_nodes(2000, 200_000));
        shared.tt.new_search();
        search(&mut td, &shared);
        assert!(td.best_move.is_ok(), "soft-node search must return a move");
        assert!(
            td.nodes >= 2000,
            "budget crossed then finished: {} nodes",
            td.nodes
        );
        assert!(
            td.nodes < 200_000,
            "hard cap never reached: {} nodes",
            td.nodes
        );
        assert!(td.completed_depth >= 1);

        // Bare node limit stays hard: the search aborts within one 512-node
        // tick of the limit instead of finishing the iteration.
        let shared = SharedState::new(4, 1);
        let mut td = ThreadData::new(0);
        crate::threads::STOP.store(false, std::sync::atomic::Ordering::Relaxed);
        td.prepare_search(&pos, &SearchLimits::nodes(2000));
        shared.tt.new_search();
        search(&mut td, &shared);
        assert!(td.best_move.is_ok(), "hard-node search must return a move");
        // Every count is seen once, so the first check at or past the limit stops it.
        assert!(
            td.nodes <= 2000 + 512,
            "hard limit overshot: {} nodes",
            td.nodes
        );
        crate::threads::STOP.store(false, std::sync::atomic::Ordering::Relaxed);
    }

    #[test]
    fn test_mate_in_1() {
        // White to move, Qh7# is mate in 1
        let (m, _) = search_depth("6k1/5ppp/8/8/8/8/8/4Q2K w - - 0 1", 3);
        assert!(m.is_ok(), "Should find a move in mate-in-1 position");
    }

    #[test]
    fn test_avoid_stalemate() {
        // Simple position where search shouldn't stall
        let (m, _) = search_depth("8/8/8/8/8/5k2/4p3/4K3 w - - 0 1", 3);
        // Just verify it doesn't crash; king has limited moves
        let _ = m;
    }

    #[test]
    fn test_kqk_finds_mate_low_halfmove() {
        // KQ vs K, halfmove_clock = 0: must find mate
        // Ke6, Qa1, black Kd8 — queen doesn't attack king
        let (mv, score) = search_depth("3k4/8/4K3/8/8/8/8/Q7 w - - 0 1", 10);
        assert!(mv.is_ok(), "KQK must find a move");
        assert!(
            is_mate_score(score),
            "KQK must find mate score, got {score}"
        );
    }

    #[test]
    fn test_kqk_finds_mate_high_halfmove() {
        // KQ vs K, halfmove_clock = 88: GHI fix must still find the win
        // (this is the exact bug scenario from the tournament game)
        let (mv, score) = search_depth("3k4/8/4K3/8/8/8/8/Q7 w - - 88 100", 10);
        assert!(mv.is_ok(), "KQK hmc=88 must find a move");
        assert!(
            score > 10000,
            "KQK hmc=88 must be clearly winning, got {score}"
        );
    }

    #[test]
    fn test_kqk_finds_mate_hmc_95() {
        // KQ vs K, halfmove_clock = 95: 5 half-moves left, short mates still OK
        // Kf6, Qd1, black Kh8
        let (mv, score) = search_depth("7k/8/5K2/8/8/8/8/3Q4 w - - 95 100", 10);
        assert!(mv.is_ok(), "KQK hmc=95 must find a move");
        assert!(score > 5000, "KQK hmc=95 must be winning, got {score}");
    }

    #[test]
    fn test_kqk_hmc_99_no_crash() {
        // KQ vs K at hmc=99: next move hits 50-move rule. Should not crash.
        // Kf6, Qd1, black Kh8
        let (mv, _score) = search_depth("7k/8/5K2/8/8/8/8/3Q4 w - - 99 100", 8);
        assert!(mv.is_ok(), "KQK hmc=99 must find a move without crashing");
    }
}
