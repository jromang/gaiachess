use std::sync::OnceLock;

use super::*;
use crate::movegen::generate_legal_moves;
use crate::types::{ArrayBuf, MAX_MOVES};

/// One random network for every test, never the one in service: tests run side by side.
fn params() -> &'static NNUEParams {
    static PARAMS: OnceLock<&'static NNUEParams> = OnceLock::new();
    PARAMS.get_or_init(|| Box::leak(NNUEParams::random(0x5eed)))
}

fn network() -> Network {
    let mut net = Network::new();
    net.use_params(Some(params()));
    net
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Start, castling both ways, promotions with and without captures, en passant.
const FENS: [&str; 4] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
];

/// The sums of `pos` counted from nothing: the biases and one row per piece.
fn reference(params: &NNUEParams, pos: &Position) -> [[i16; L1_SIZE]; 2] {
    let mut values = [params.ft_biases; 2];
    for (pov, perspective) in [Color::White, Color::Black].into_iter().enumerate() {
        let king_sq = pos.king_sq(perspective);
        for pc in 0..12u8 {
            let piece = Piece(pc);
            let mut bb = pos.pieces[pc as usize];
            while bb != 0 {
                let sq = bitboard::pop_lsb(&mut bb);
                let f = features::feature_index(
                    piece.color(),
                    piece.piece_type(),
                    sq,
                    king_sq,
                    perspective,
                );
                for (v, &w) in values[pov].iter_mut().zip(&params.ft_weights[f]) {
                    *v = v.wrapping_add(w as i16);
                }
            }
        }
    }
    values
}

/// Random walks through the tree, back and forth, with null moves, evaluating now and then
/// so that the updates chain over several plies: the sums are always those of the board.
#[test]
fn incremental_sums_are_those_of_the_board() {
    let params = params();
    let mut moves = ArrayBuf::<Move, MAX_MOVES>::new();
    for (n, fen) in FENS.iter().enumerate() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ n as u64);
        let mut pos = Position::from_fen(fen).expect("FEN");
        let mut net = network();
        net.refresh(&pos);
        let mut line: Vec<Option<Move>> = Vec::new();
        for step in 0..3000 {
            let r = rng.next();
            let count = generate_legal_moves(&pos, &mut moves);
            if !line.is_empty() && (r.is_multiple_of(4) || line.len() >= 40 || count == 0) {
                match line.pop().expect("a ply") {
                    Some(m) => pos.unmake_move(m),
                    None => pos.unmake_null_move(),
                }
                net.pop();
            } else if pos.checkers == 0 && r.is_multiple_of(11) && line.last() != Some(&None) {
                net.push_null();
                pos.make_null_move();
                line.push(None);
            } else {
                let m = moves[(r >> 8) as usize % count];
                net.push(m, &pos);
                pos.make_move(m);
                line.push(Some(m));
            }
            if (r >> 24).is_multiple_of(3) {
                net.ensure_all_updated(&pos);
                let acc = &net.accumulators[net.index];
                assert_eq!(acc.values, reference(params, &pos), "{fen}, step {step}");
                if pos.checkers == 0 {
                    let mut fresh = network();
                    fresh.refresh(&pos);
                    assert_eq!(
                        net.evaluate(&pos),
                        fresh.evaluate(&pos),
                        "{fen}, step {step}"
                    );
                }
            }
        }
    }
}

/// T7's dense layers, every input read.
fn dense(params: &NNUEParams, ft: &[u8; L1_SIZE], stack: usize) -> i32 {
    let mut l1 = [0i32; L1_OUT];
    for (o, out) in l1.iter_mut().enumerate() {
        let mut sum = params.l1_biases[stack][o];
        for (i, &x) in ft.iter().enumerate() {
            sum += x as i32 * params.l1_weights[stack][i / 4][o * 4 + i % 4] as i32;
        }
        *out = sum;
    }
    let mut a1 = [0i32; A1_SIZE];
    for o in 0..L1_OUT {
        let x = l1[o] as i64;
        a1[o] = ((x * x) >> L1_SQR_SHIFT).min(HIDDEN_MAX as i64) as i32;
        a1[L1_OUT + o] = (l1[o] >> L1_SHIFT).clamp(0, HIDDEN_MAX);
    }
    let mut l2 = [0i32; L2_OUT];
    for (o, out) in l2.iter_mut().enumerate() {
        let mut sum = params.l2_biases[stack][o];
        for (i, &a) in a1.iter().enumerate() {
            sum += a * params.l2_weights[stack][i / 4][o * 4 + i % 4] as i32;
        }
        *out = sum;
    }
    let mut out = params.l3_biases[stack];
    for (i, &a) in a1.iter().enumerate() {
        out += a * params.l3_weights_a[stack][i] as i32;
    }
    for j in 0..GATED {
        let g = (l2[j] >> L2_SHIFT).clamp(0, HIDDEN_MAX);
        let v = (l2[GATED + j] >> L2_SHIFT).clamp(-HIDDEN_MAX, HIDDEN_MAX);
        out += ((g * g * v) >> GATE_SHIFT) * params.l3_weights_h[stack][j];
    }
    out + l1[SKIP_POS] - l1[SKIP_NEG]
}

#[test]
fn skipping_zero_inputs_changes_nothing() {
    let params = params();
    let mut rng = Rng(42);
    for _ in 0..200 {
        let mut ft = [0u8; L1_SIZE];
        for x in ft.iter_mut() {
            if rng.next().is_multiple_of(3) {
                *x = (rng.next() % 128) as u8;
            }
        }
        for stack in 0..STACKS {
            assert_eq!(forward(params, &ft, stack), dense(params, &ft, stack));
        }
    }
}

/// The position with the colours swapped: ranks reversed, pieces of the other colour, the
/// other side to move.
fn colour_flipped(fen: &str) -> String {
    let fields: Vec<&str> = fen.split(' ').collect();
    let swap = |s: &str| {
        s.chars()
            .map(|c| {
                if c.is_ascii_uppercase() {
                    c.to_ascii_lowercase()
                } else {
                    c.to_ascii_uppercase()
                }
            })
            .collect::<String>()
    };
    let board = fields[0]
        .split('/')
        .rev()
        .map(swap)
        .collect::<Vec<_>>()
        .join("/");
    let side = if fields[1] == "w" { "b" } else { "w" };
    let castling = if fields[2] == "-" {
        "-".to_string()
    } else {
        swap(fields[2])
    };
    let ep = match fields[3].as_bytes() {
        [f, r] => format!("{}{}", *f as char, (b'1' + b'8' - r) as char),
        _ => "-".to_string(),
    };
    format!("{board} {side} {castling} {ep} {} {}", fields[4], fields[5])
}

/// The same position with the colours swapped, or mirrored left to right, is the same
/// position for the side to move: each perspective sees itself at the bottom, its king on
/// the left half.
#[test]
fn the_evaluation_ignores_colour_and_side() {
    let fens = [
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w - - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "4k3/8/8/3q4/8/2N5/8/1K6 b - - 0 1",
    ];
    let eval = |fen: &str| {
        let pos = Position::from_fen(fen).expect("FEN");
        let mut net = network();
        net.refresh(&pos);
        net.evaluate(&pos)
    };
    for fen in fens {
        assert_eq!(eval(fen), eval(&colour_flipped(fen)), "{fen}");
        let fields: Vec<&str> = fen.split(' ').collect();
        let mirrored = fields[0]
            .split('/')
            .map(|rank| {
                let mut squares = String::new();
                for c in rank.chars() {
                    match c.to_digit(10) {
                        Some(n) => squares.push_str(&".".repeat(n as usize)),
                        None => squares.push(c),
                    }
                }
                // Reversed, the empty squares counted again.
                let mut out = String::new();
                let mut empty = 0;
                for c in squares.chars().rev() {
                    if c == '.' {
                        empty += 1;
                    } else {
                        if empty > 0 {
                            out.push_str(&empty.to_string());
                            empty = 0;
                        }
                        out.push(c);
                    }
                }
                if empty > 0 {
                    out.push_str(&empty.to_string());
                }
                out
            })
            .collect::<Vec<_>>()
            .join("/");
        let mirrored = format!("{mirrored} {}", fields[1..].join(" "));
        assert_eq!(eval(fen), eval(&mirrored), "{fen} mirrored");
    }
}

/// The digest names P4-B, not T7: a T7 network is refused for its architecture. The trainer
/// that exports P4-B pins the same literal: a change of architecture updates both.
#[test]
fn the_architecture_is_p4b() {
    assert_ne!(integrity::ARCH_HASH, crate::nnue::integrity::ARCH_HASH);
    assert_eq!(
        integrity::ARCH_HASH,
        0xfc13_b42d,
        "update the trainer in lockstep"
    );
    assert_eq!(network::NNUE_FILE_SIZE, 3_249_248);
}

/// The random network is about as sparse as a trained one, so that it measures speed (see
/// `NNUEParams::random`).
#[test]
fn random_weights_are_as_sparse_as_trained_ones() {
    let mut moves = ArrayBuf::<Move, MAX_MOVES>::new();
    let (mut groups, mut nonzero) = (0u32, 0u32);
    for (n, fen) in FENS.iter().enumerate() {
        let mut rng = Rng(77 ^ n as u64);
        let mut pos = Position::from_fen(fen).expect("FEN");
        let mut net = network();
        for _ in 0..60 {
            let count = generate_legal_moves(&pos, &mut moves);
            if count == 0 {
                break;
            }
            pos.make_move(moves[(rng.next() >> 8) as usize % count]);
            net.refresh(&pos);
            let ft = activate(&net.accumulators[0].values, pos.side_to_move);
            for g in ft.as_chunks::<4>().0 {
                groups += 1;
                nonzero += (u32::from_ne_bytes(*g) != 0) as u32;
            }
        }
    }
    let density = nonzero as f64 / groups as f64;
    assert!(
        (0.5..0.7).contains(&density),
        "{density:.3} of the groups are not zero"
    );
}

/// Weights and biases drawn over their whole range, far from a trained network's: every
/// clamp of the head is reached. The biases and L3's weights stay small enough that the
/// scalar sums do not overflow.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
fn extreme_params(rng: &mut Rng) -> Box<NNUEParams> {
    let mut p = NNUEParams::zeroed_box();
    let mut wide = |range: i64| (rng.next() % (2 * range as u64 + 1)) as i64 - range;
    for stack in 0..STACKS {
        p.l1_weights[stack]
            .iter_mut()
            .flatten()
            .for_each(|w| *w = wide(128) as i8);
        p.l2_weights[stack]
            .iter_mut()
            .flatten()
            .for_each(|w| *w = wide(128) as i8);
        p.l3_weights_a[stack]
            .iter_mut()
            .for_each(|w| *w = wide(128) as i8);
        p.l1_biases[stack]
            .iter_mut()
            .for_each(|b| *b = wide(1 << 20) as i32);
        p.l2_biases[stack]
            .iter_mut()
            .for_each(|b| *b = wide(1 << 17) as i32);
        p.l3_weights_h[stack]
            .iter_mut()
            .for_each(|w| *w = wide(1 << 16) as i32);
        p.l3_biases[stack] = wide(1 << 20) as i32;
    }
    p
}

/// The AVX2 head is the scalar one to the bit: on a trained-like network and on extreme
/// weights, inputs from all zero to all 127 at every density.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[test]
fn the_avx2_head_is_the_scalar_one() {
    let mut rng = Rng(0xa5a5);
    let extreme = [extreme_params(&mut rng), extreme_params(&mut rng)];
    let all: [&NNUEParams; 3] = [params(), &extreme[0], &extreme[1]];
    for (n, params) in all.into_iter().enumerate() {
        for round in 0..600 {
            let (every, top) = (
                [1, 2, 5, 20, 100][round % 5],
                [1, 8, 40, 127][round / 5 % 4],
            );
            let mut ft = [0u8; L1_SIZE];
            for x in ft.iter_mut() {
                if rng.next().is_multiple_of(every) {
                    *x = (rng.next() % (top + 1)) as u8;
                }
            }
            if round == 0 {
                ft = [127; L1_SIZE];
            }
            for stack in 0..STACKS {
                assert_eq!(
                    avx2::forward(params, &ft, stack),
                    scalar::forward(params, &ft, stack),
                    "params {n}, round {round}, stack {stack}"
                );
            }
        }
    }
}

/// The AVX2 pairwise product and accumulator rows are the scalar ones, over the whole i16
/// range (sums that wrap included).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[test]
fn the_avx2_accumulator_kernels_are_the_scalar_ones() {
    let mut rng = Rng(0x5a5a);
    let mut values = || -> [i16; L1_SIZE] {
        let range = [300u64, 1 << 12, 1 << 16][(rng.next() % 3) as usize];
        std::array::from_fn(|_| ((rng.next() % range) as i64 - (range / 2) as i64) as i16)
    };
    for _ in 0..500 {
        let sums = [values(), values()];
        for stm in [Color::White, Color::Black] {
            assert_eq!(avx2::activate(&sums, stm), scalar::activate(&sums, stm));
        }
        let rows: [[i8; L1_SIZE]; 3] =
            std::array::from_fn(|k| sums[k % 2].map(|v| (v >> (k + 3)) as i8));
        let src = values();
        let (mut fast, mut slow) = ([0i16; L1_SIZE], [0i16; L1_SIZE]);
        avx2::add_sub(&mut fast, &src, &rows[0], &rows[1]);
        scalar::add_sub(&mut slow, &src, &rows[0], &rows[1]);
        assert_eq!(fast, slow);
        avx2::add_sub2(&mut fast, &src, &rows[0], &rows[1], &rows[2]);
        scalar::add_sub2(&mut slow, &src, &rows[0], &rows[1], &rows[2]);
        assert_eq!(fast, slow);
        avx2::add_row(&mut fast, &rows[2]);
        scalar::add_row(&mut slow, &rows[2]);
        avx2::sub_row(&mut fast, &rows[0]);
        scalar::sub_row(&mut slow, &rows[0]);
        assert_eq!(fast, slow);
    }
}

/// Under `embedded`, every array a host's kernels are given is 16-byte aligned: the weights'
/// rows and each head's blocks, both perspectives' sums on every ply, and the Finny table's.
#[cfg(feature = "embedded")]
#[test]
fn the_kernels_arrays_are_aligned_under_embedded() {
    fn aligned<T>(x: &T) -> bool {
        (x as *const T as usize).is_multiple_of(16)
    }
    let p = params();
    assert!(aligned(p));
    assert!(p.ft_weights.iter().all(aligned));
    assert!(aligned(&p.ft_biases));
    for stack in 0..STACKS {
        assert!(aligned(&p.l1_weights[stack]));
        assert!(aligned(&p.l1_biases[stack]));
        assert!(aligned(&p.l2_weights[stack]));
        assert!(aligned(&p.l2_biases[stack]));
        assert!(aligned(&p.l3_weights_a[stack]));
        assert!(aligned(&p.l3_weights_h[stack]));
    }
    let net = network();
    assert!(
        net.accumulators
            .iter()
            .all(|a| a.values.iter().all(aligned))
    );
    assert!(
        net.cache
            .entries
            .iter()
            .flatten()
            .all(|e| aligned(&e.values))
    );
}

/// A host's kernels run in place of the reference's once installed, and give the same
/// evaluations here (they are the reference's, counted); none installed again afterwards.
/// Other tests may run meanwhile: they then run these kernels too, the same to the bit.
#[cfg(feature = "embedded")]
#[test]
fn a_host_s_kernels_replace_the_reference() {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static CALLS: [AtomicUsize; 5] = [const { AtomicUsize::new(0) }; 5];
    static COUNTED: hook::Kernels = hook::Kernels {
        add_sub: Some(|d, s, a, r| {
            CALLS[0].fetch_add(1, Relaxed);
            scalar::add_sub(d, s, a, r)
        }),
        add_sub2: Some(|d, s, a, r0, r1| {
            CALLS[1].fetch_add(1, Relaxed);
            scalar::add_sub2(d, s, a, r0, r1)
        }),
        add_row: Some(|v, row| {
            CALLS[2].fetch_add(1, Relaxed);
            scalar::add_row(v, row)
        }),
        sub_row: Some(|v, row| {
            CALLS[3].fetch_add(1, Relaxed);
            scalar::sub_row(v, row)
        }),
        output: Some(|params, values, stm, stack| {
            CALLS[4].fetch_add(1, Relaxed);
            scalar::forward(params, &scalar::activate(values, stm), stack)
        }),
    };
    // Every kind of move: quiet ones, captures, a king that changes block, castling.
    let walk = |net: &mut Network| -> Vec<i32> {
        let mut evals = Vec::new();
        let mut moves = ArrayBuf::<Move, MAX_MOVES>::new();
        for (n, fen) in FENS.iter().enumerate() {
            let mut rng = Rng(0x0dd_ba11 ^ n as u64);
            let mut pos = Position::from_fen(fen).expect("FEN");
            net.refresh(&pos);
            let mut line = Vec::new();
            for _ in 0..400 {
                let r = rng.next();
                let count = generate_legal_moves(&pos, &mut moves);
                if !line.is_empty() && (r.is_multiple_of(3) || line.len() >= 30 || count == 0) {
                    pos.unmake_move(line.pop().expect("a ply"));
                    net.pop();
                } else {
                    let m = moves[(r >> 8) as usize % count];
                    net.push(m, &pos);
                    pos.make_move(m);
                    line.push(m);
                }
                if pos.checkers == 0 {
                    evals.push(net.evaluate(&pos));
                }
            }
        }
        evals
    };
    assert!(hook::installed().is_none());
    let reference = walk(&mut network());
    hook::install(Some(&COUNTED));
    let hosted = walk(&mut network());
    hook::install(None);
    assert_eq!(hosted, reference);
    for (k, calls) in CALLS.iter().enumerate() {
        assert!(calls.load(Relaxed) > 0, "kernel {k} never called");
    }
    assert!(hook::installed().is_none());
}
