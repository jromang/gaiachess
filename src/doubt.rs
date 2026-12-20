//! Doubt: how far the search tends to land from the static evaluation, read from
//! what a node has at hand before it searches anything.
//!
//! The static evaluation is wrong by very different amounts from one position to the
//! next, and a shallow search corrects most of that error. Where the search lands,
//! relative to the static value, is measured offline over positions taken from search
//! trees, on two sides:
//!
//! - *down*: how far below the static evaluation the search lands (the evaluation
//!   flattered the side to move) — what a cutoff taken on the static evaluation risks:
//!   reverse futility pruning, the null-move precondition;
//! - *up*: how far above (the evaluation undersold the side to move) — what pruning
//!   moves for hopelessness risks: futility pruning.
//!
//! Two readings of it, both relative sizes in 256ths (256 is the average node, 512 a
//! node where the search moves twice as far):
//!
//! - the tables `DOWN` and `UP`, over the evaluation and the number of pieces: free,
//!   and available wherever an evaluation is, the transposition table's included;
//! - the head, two rows more in the network's last layer, trained with the evaluation
//!   on what a shallow search changed to it: it is read only on a node the network has
//!   just evaluated, and only if the network in service was trained with it
//!   (`DOUBT_HEAD`).
//!
//! Most of what either reading says is the size of the evaluation: the search moves far
//! from a decided evaluation and little from a level one. Scaling a margin by that alone
//! would narrow it wherever the game is still open. Each reading is therefore centred
//! within its evaluation bucket, over the engine's own nodes (`CENTRE`): a margin
//! scaled by the doubt stays the same on average among nodes of like evaluation, and
//! moves, among them, from those the evaluation gets right to those it does not. Every
//! use sits behind a parameter that is neutral at 0 (`DOUBT_*` in `tune.rs`).

use std::cell::Cell;

use crate::nnue::DOUBT_OUTPUTS;
use crate::tune;
use crate::types::SCORE_NONE;

/// Evaluation buckets: the mover behind by more than each edge, level, ahead.
pub const BUCKETS: usize = 2 * (EVAL_EDGES.len() + 1);
/// Piece-count bands of four pieces, as the network's layer stacks.
pub const BANDS: usize = 8;
/// The average node.
pub const NEUTRAL: i32 = 256;
/// Bounds of a relative size: a quarter of the average node to four times it.
const MIN_RATIO: i32 = 64;
const MAX_RATIO: i32 = 1024;

const EVAL_EDGES: [i32; 11] = [25, 50, 100, 150, 200, 300, 400, 600, 800, 1200, 2000];

// Generated offline (doubt_table.py); rows are evaluation buckets (the mover
// most behind first), columns piece-count bands (fewest pieces first).
// BEGIN GENERATED TABLES
/// Relative size of the search's fall below the static evaluation, 256ths.
#[rustfmt::skip]
static DOWN: [[u16; BANDS]; BUCKETS] = [
    [1024,  325,  162,  166,  109,   93,  147,  242],
    [1024,  446,  385,  376,  433,  395,  430,  408],
    [1024,  504,  464,  499,  537,  502,  499,  491],
    [1017,  490,  401,  396,  401,  404,  425,  388],
    [ 584,  429,  325,  294,  269,  273,  289,  281],
    [ 367,  356,  267,  236,  209,  206,  203,  202],
    [ 301,  295,  221,  196,  172,  167,  158,  146],
    [ 261,  235,  192,  169,  148,  149,  135,  132],
    [ 238,  200,  175,  144,  136,  126,  122,  121],
    [ 233,  137,  127,  117,  118,  112,  113,  118],
    [ 169,   89,   87,   87,  104,  104,  108,  129],
    [  64,   64,   64,   64,   90,  105,  104,  120],
    [  64,   64,   64,   64,   82,   99,  111,  131],
    [ 207,   76,   64,   75,   96,  105,   99,  123],
    [ 249,  116,   86,   85,   93,  100,   98,  116],
    [ 283,  161,  118,  108,  107,  102,   99,  101],
    [ 282,  197,  141,  129,  117,  106,   98,   84],
    [ 269,  220,  164,  138,  122,  105,   87,   71],
    [ 266,  232,  176,  151,  137,  114,   81,   69],
    [ 167,  224,  200,  169,  144,  115,   86,   83],
    [  98,  230,  226,  198,  162,  128,  105,  119],
    [  64,  288,  281,  246,  233,  185,  163,  178],
    [  64,  493,  520,  491,  503,  418,  344,  221],
    [  64,  910,  836,  836, 1003,  955,  868,  362],
];

/// Relative size of the search's rise above the static evaluation, 256ths.
#[rustfmt::skip]
static UP: [[u16; BANDS]; BUCKETS] = [
    [  64,  421,  520,  567,  646,  654,  491,  281],
    [  64,  250,  256,  282,  291,  297,  258,  211],
    [  64,  220,  237,  236,  223,  208,  186,  167],
    [ 119,  244,  272,  273,  267,  230,  191,  210],
    [ 234,  282,  287,  295,  297,  264,  211,  182],
    [ 255,  285,  272,  277,  288,  247,  204,  159],
    [ 280,  257,  248,  256,  258,  236,  194,  149],
    [ 266,  218,  211,  230,  236,  219,  186,  155],
    [ 260,  179,  175,  202,  213,  214,  186,  153],
    [ 241,  125,  141,  167,  209,  202,  197,  166],
    [ 201,   85,  101,  138,  192,  222,  212,  192],
    [  64,   64,   64,  110,  188,  226,  220,  220],
    [  64,   64,   67,  133,  201,  241,  229,  222],
    [ 161,  115,  161,  199,  239,  248,  247,  222],
    [ 238,  196,  229,  255,  278,  274,  249,  226],
    [ 232,  281,  290,  298,  301,  295,  265,  232],
    [ 265,  328,  318,  321,  329,  303,  271,  235],
    [ 310,  397,  349,  355,  344,  324,  288,  238],
    [ 345,  449,  386,  384,  365,  340,  322,  271],
    [ 545,  481,  416,  406,  395,  388,  374,  336],
    [ 740,  474,  424,  434,  440,  432,  441,  403],
    [ 906,  433,  418,  443,  437,  442,  438,  418],
    [ 990,  249,  250,  283,  301,  276,  299,  362],
    [ 954,  160,  144,  187,  131,   93,   98,  218],
];
// END GENERATED TABLES

/// What the head's outputs are divided by to give a relative size: the mean excursion
/// of the positions it was trained on, down then up, in internal score units. The
/// centring factors absorb whatever is left.
const HEAD_MEAN: [i32; 2] = [65, 92];

// Generated offline (doubt_centre.py): [site][reading][bucket][side], the main
// search then quiescence, the tables alone then the tables times the head, the
// evaluation buckets as the tables' rows, down then up.
// BEGIN GENERATED CENTRE
/// Factors (256ths) that bring the mean of each reading to the average node within
/// every evaluation bucket, over the engine's own nodes.
#[rustfmt::skip]
static CENTRE: [[[[u16; 2]; BUCKETS]; 2]; 2] = [
    [
        [[276, 135], [154, 251], [131, 291], [159, 255], [216, 235], [278, 250], [343, 273], [401, 303], [454, 334], [551, 368], [675, 410], [885, 581], [933, 634], [777, 332], [687, 262], [592, 228], [539, 214], [521, 197], [486, 182], [444, 164], [375, 150], [275, 151], [138, 239], [74, 429]],
        [[229, 126], [144, 267], [116, 286], [138, 240], [193, 219], [257, 235], [331, 265], [403, 303], [475, 343], [601, 394], [773, 460], [1133, 713], [1289, 784], [964, 369], [841, 278], [713, 232], [640, 211], [609, 190], [555, 170], [493, 149], [403, 132], [287, 133], [141, 231], [75, 425]],
    ],
    [
        [[280, 134], [161, 241], [131, 296], [160, 259], [220, 238], [284, 252], [350, 274], [406, 303], [458, 332], [551, 366], [679, 415], [911, 631], [960, 705], [789, 339], [688, 263], [586, 227], [529, 212], [506, 195], [468, 179], [428, 162], [366, 150], [274, 151], [138, 238], [73, 437]],
        [[280, 162], [161, 271], [112, 295], [130, 249], [182, 227], [242, 244], [312, 273], [380, 310], [449, 350], [573, 403], [755, 479], [1177, 806], [1352, 903], [961, 381], [812, 279], [673, 228], [597, 205], [564, 183], [513, 164], [460, 146], [385, 133], [282, 137], [138, 266], [73, 549]],
    ],
];
// END GENERATED CENTRE

const NO_READOUT: i32 = i32::MIN;

const _: () = assert!(DOUBT_OUTPUTS == 2, "the head has a down and an up output");

thread_local! {
    /// The head's two outputs for the position this thread's network evaluated last,
    /// in internal score units, until the node that asked for the evaluation takes them.
    static READOUT: Cell<[i32; 2]> = const { Cell::new([NO_READOUT; 2]) };
}

/// Called by the network's dense layers on every evaluation when the head is on: the
/// two doubt outputs for this position (unit 2^14) and the network's doubt scale
/// (internal score units per unit, 0 when the network was not trained with a head).
#[inline]
pub fn record(outputs: [i32; DOUBT_OUTPUTS], scale: i32) {
    if scale == 0 {
        READOUT.with(|r| r.set([NO_READOUT; 2]));
        return;
    }
    let units = |out: i32| crate::nnue::to_centipawns(out, scale).clamp(0, scale);
    READOUT.with(|r| r.set([units(outputs[0]), units(outputs[1])]));
}

/// Called before an evaluation that may not reach the network (a drawn material
/// balance, a shortcut): no stale sums for the node to take.
#[inline]
pub fn forget() {
    READOUT.with(|r| r.set([NO_READOUT; 2]));
}

/// The relative size, in 256ths, of a head output of `units` internal score units.
#[inline]
fn relative(units: i32, side: usize) -> i32 {
    debug_assert!(units >= 0, "doubt: head output {units}");
    units * NEUTRAL / HEAD_MEAN[side]
}

/// Where a node is searched: the centring factors are measured for each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Site {
    Main = 0,
    Quiescence = 1,
}

/// What a node's doubt says to its pruning decisions; see the module documentation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Doubt {
    /// The down side minus the average: positive where a cutoff on the evaluation is
    /// riskier than at the average node.
    pub down: i32,
    /// The up side minus the average: positive where giving up on the node is riskier.
    pub up: i32,
}

impl Doubt {
    /// A node without a network evaluation (in check, or its value came from elsewhere).
    pub const NONE: Doubt = Doubt { down: 0, up: 0 };

    /// The two sides together, for decisions that lose either way: their mean, which
    /// is zero at the average node as each side is.
    #[inline]
    pub fn both(self) -> i32 {
        (self.down + self.up) / 2
    }
}

/// Table cell of a raw network evaluation (mover's view) with `pieces` on the board.
#[inline]
fn cell(raw_eval: i32, pieces: u32) -> (usize, usize) {
    debug_assert!((2..=32).contains(&pieces), "doubt: {pieces} pieces");
    let mut mag = 0;
    let abs = raw_eval.abs();
    while mag < EVAL_EDGES.len() && abs >= EVAL_EDGES[mag] {
        mag += 1;
    }
    let half = EVAL_EDGES.len() + 1;
    let bucket = if raw_eval >= 0 { half + mag } else { half - 1 - mag };
    let band = ((pieces as usize - 1) / 4).min(BANDS - 1);
    debug_assert!(bucket < BUCKETS && band < BANDS, "doubt: cell {bucket}, {band}");
    (bucket, band)
}

/// The two relative sizes before centring, whether the head contributed, and the
/// evaluation bucket.
#[inline]
fn ratios(raw_eval: i32, pieces: u32, fresh: bool) -> ([i32; 2], bool, usize) {
    let (bucket, band) = cell(raw_eval, pieces);
    let table = [DOWN[bucket][band] as i32, UP[bucket][band] as i32];
    if fresh && tune::DOUBT_HEAD() != 0 {
        let units = READOUT.with(|r| r.replace([NO_READOUT; 2]));
        if units[0] != NO_READOUT {
            return ([relative(units[0], 0), relative(units[1], 1)], true, bucket);
        }
    }
    (table, false, bucket)
}

/// A node's doubt with what it was made of, for the counters that measure the centring
/// factors (`stats` feature).
#[derive(Clone, Copy, Debug)]
pub struct Reading {
    pub doubt: Doubt,
    /// The two relative sizes before centring; `None` without an evaluation.
    pub raw: Option<[i32; 2]>,
    /// Whether the head contributed.
    pub head: bool,
    /// The evaluation bucket the reading was centred in.
    pub bucket: usize,
}

impl Reading {
    pub const NONE: Reading = Reading { doubt: Doubt::NONE, raw: None, head: false, bucket: 0 };
}

/// The doubt of a node whose raw network evaluation is `raw_eval` (`SCORE_NONE` when it
/// has none), with `pieces` on the board. `fresh`: the network has just computed that
/// evaluation for this node, so the head's sums are this position's. `site`: the main
/// search or quiescence, whose nodes do not have the same means.
#[inline]
pub fn read(raw_eval: i32, pieces: u32, fresh: bool, site: Site) -> Reading {
    if raw_eval == SCORE_NONE {
        return Reading::NONE;
    }
    let (r, head, bucket) = ratios(raw_eval, pieces, fresh);
    let c = &CENTRE[site as usize][head as usize][bucket];
    debug_assert!(r[0] >= 0 && r[1] >= 0, "doubt: relative sizes {r:?}");
    let doubt = Doubt {
        down: (r[0] * c[0] as i32 / NEUTRAL).clamp(MIN_RATIO, MAX_RATIO) - NEUTRAL,
        up: (r[1] * c[1] as i32 / NEUTRAL).clamp(MIN_RATIO, MAX_RATIO) - NEUTRAL,
    };
    Reading { doubt, raw: Some(r), head, bucket }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cells_cover_the_evaluation_range() {
        assert_eq!(cell(0, 32), (BUCKETS / 2, BANDS - 1));
        assert_eq!(cell(-1, 32), (BUCKETS / 2 - 1, BANDS - 1));
        assert_eq!(cell(24, 2).0, BUCKETS / 2);
        assert_eq!(cell(25, 2).0, BUCKETS / 2 + 1);
        assert_eq!(cell(-25, 2).0, BUCKETS / 2 - 2);
        assert_eq!(cell(30_000, 5), (BUCKETS - 1, 1));
        assert_eq!(cell(-30_000, 5), (0, 1));
        assert_eq!(cell(100, 4).1, 0);
        assert_eq!(cell(100, 5).1, 1);
    }

    #[test]
    fn no_evaluation_is_neutral() {
        assert_eq!(read(SCORE_NONE, 32, true, Site::Main).doubt, Doubt::NONE);
        assert_eq!(Doubt::NONE.both(), 0);
    }

    #[test]
    fn tables_and_factors_stay_in_range() {
        for table in [&DOWN, &UP] {
            for row in table.iter() {
                for &v in row {
                    assert!((MIN_RATIO..=MAX_RATIO).contains(&(v as i32)), "doubt table entry {v}");
                }
            }
        }
        for factor in CENTRE.iter().flatten().flatten().flatten() {
            assert!((MIN_RATIO..=4 * MAX_RATIO).contains(&(*factor as i32)), "doubt: centring factor {factor}");
        }
    }

    #[test]
    fn a_readout_is_taken_once() {
        forget();
        record([0; DOUBT_OUTPUTS], crate::nnue::DOUBT_SCALE);
        assert_ne!(READOUT.with(|r| r.get())[0], NO_READOUT);
        let _ = READOUT.with(|r| r.replace([NO_READOUT; 2]));
        assert_eq!(READOUT.with(|r| r.get()), [NO_READOUT; 2]);
    }

    #[test]
    fn the_head_outputs_are_score_units_within_the_scale() {
        let scale = crate::nnue::DOUBT_SCALE;
        // One network unit is 2^14: half a unit is half the scale, and both ends clip.
        record([1 << 13, 1 << 20], scale);
        assert_eq!(READOUT.with(|r| r.get()), [scale / 2, scale]);
        record([-5_000, 0], scale);
        assert_eq!(READOUT.with(|r| r.get()), [0, 0]);
        // A network without a head leaves nothing to read.
        record([1 << 13, 1 << 13], 0);
        assert_eq!(READOUT.with(|r| r.get()), [NO_READOUT; 2]);
        // The mean output is the average node.
        assert_eq!(relative(HEAD_MEAN[0], 0), NEUTRAL);
        assert_eq!(relative(2 * HEAD_MEAN[1], 1), 2 * NEUTRAL);
    }
}
