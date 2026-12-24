use crate::nnue::{Evaluator, Nnue, Score, Value};
use crate::search::{ControlFlow::*, *};
use crate::syzygy::{Syzygy, Wdl};
use crate::{chess::*, params::Params, simd::*, util::*};
use bytemuck::{Zeroable, fill_zeroes, zeroed};
use derive_more::with_trait::{Debug, Deref, DerefMut, Display, Error};
use futures::channel::mpsc::{UnboundedReceiver, unbounded};
use futures::stream::{FusedStream, Stream, StreamExt};
use std::ops::{Add, Mul, Range, Sub};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use std::{array, debug_assert_matches, path::Path, pin::Pin, ptr::NonNull, slice, str::FromStr};
use std::{cell::SyncUnsafeCell, cmp::Ordering, hint::unreachable_unchecked, mem::MaybeUninit};

#[cfg(test)]
use proptest::prelude::*;

#[inline(always)]
const fn convolve<const N: usize>(data: [(f32, &[f32]); N]) -> f32 {
    let mut acc = 0.0;

    let mut i = N;
    while i > 0 {
        i -= 1;
        let mut j = N;
        while j > i {
            j -= 1;
            acc = unsafe { data[i].1.get_unchecked(j - i) }
                .algebraic_mul(data[i].0)
                .algebraic_mul(data[j].0)
                .algebraic_add(acc);
        }
    }

    acc
}

#[inline(always)]
#[cfg(not(feature = "spsa"))]
const fn convolve_index<const N: usize>(features: [bool; N]) -> usize {
    let mut index = 0;

    let mut i = 1;
    while i < N {
        index = (index << 1) | features[i] as usize;
        i += 1;
    }

    index
}

#[inline(always)]
#[cfg(not(feature = "spsa"))]
const fn convolve_table<const N: usize, const M: usize>(params: [&[f32]; N]) -> [f32; M] {
    const { assert!(1 << (N - 1) == M) }

    let mut table = [0.0; M];
    let mut mask = 0;

    while mask < M {
        let mut data = [(1.0, params[0]); N];

        let mut i = 1;
        while i < N {
            let feature = (mask >> (N - 1 - i)) & 1 != 0;
            data[i] = (feature.cast(), params[i]);
            i += 1;
        }

        table[mask] = convolve(data);
        mask += 1;
    }

    table
}

#[inline(always)]
fn lmr_is_root(features: [bool; 6]) -> f32 {
    static PARAMS: [&[f32]; 6] = [
        Params::lmr_is_root(..),
        Params::lmr_was_quiet(..),
        Params::lmr_is_quiet(..),
        Params::lmr_is_check(..),
        Params::lmr_gives_check(..),
        Params::lmr_raised_alpha(..),
    ];

    #[cfg(not(feature = "spsa"))]
    static TABLE: [f32; 1 << 5] = convolve_table(PARAMS);

    #[cfg(not(feature = "spsa"))]
    return unsafe { *TABLE.get_unchecked(convolve_index(features)) };

    #[cfg(feature = "spsa")]
    return convolve::<6>(array::from_fn(|i| (features[i].cast(), PARAMS[i])));
}

#[inline(always)]
fn lmr_not_root(features: [bool; 14]) -> f32 {
    static PARAMS: [&[f32]; 14] = [
        Params::lmr_not_root(..),
        Params::lmr_was_pv(..),
        Params::lmr_was_all(..),
        Params::lmr_is_all(..),
        Params::lmr_was_cut(..),
        Params::lmr_is_cut(..),
        Params::lmr_is_fl(..),
        Params::lmr_is_fh(..),
        Params::lmr_is_improving(..),
        Params::lmr_was_quiet(..),
        Params::lmr_is_quiet(..),
        Params::lmr_is_check(..),
        Params::lmr_gives_check(..),
        Params::lmr_raised_alpha(..),
    ];

    #[cfg(not(feature = "spsa"))]
    static TABLE: [f32; 1 << 13] = convolve_table(PARAMS);

    #[cfg(not(feature = "spsa"))]
    return unsafe { *TABLE.get_unchecked(convolve_index(features)) };

    #[cfg(feature = "spsa")]
    return convolve::<14>(array::from_fn(|i| (features[i].cast(), PARAMS[i])));
}

#[derive(Debug, Display, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Error)]
#[display("the search was interrupted")]
struct Interrupted;

#[derive(Debug)]
struct SharedData {
    tt: TranspositionTable,
    vt: ValueTable,
    syzygy: Syzygy,
    overhead: Duration,
    starting_material: f32,
}

#[derive(Debug, Zeroable)]
struct Histories {
    butterfly: ButterflyHistory,
    noisy: NoisyHistory,
    quiet: QuietHistory,
    continuation: ContinuationHistory,
}

#[derive(Debug, Zeroable)]
struct Corrections {
    pawns: Correction<16384>,
    minor: Correction<16384>,
    major: Correction<16384>,
    white: Correction<16384>,
    black: Correction<16384>,
    history: Correction<16384>,
    continuation: ContinuationCorrection,
}

#[derive(Debug, Zeroable)]
#[cfg_attr(target_os = "linux", repr(align(2097152)))]
struct LocalData {
    histories: Histories,
    corrections: Corrections,
}

#[derive(Debug)]
struct Stack {
    pv: Pv,
    pos: Evaluator,
    ctx: [Option<MoveContext>; Ply::LEN],
    attention: Option<NonNull<Nodes>>,
    continuation: [Option<NonNull<PieceToHistory>>; Ply::LEN],
    correction: [Option<NonNull<PieceToHistory>>; Ply::LEN],
    killers: [Killers; Ply::LEN],
    eval: [f32; Ply::LEN],
    cuts: [u32; Ply::LEN],
    nmr_prior: [u32; Ply::LEN],
    nmr_min_ply: Ply,
}

impl Stack {
    #[inline(always)]
    fn new(pos: Evaluator, pv: Pv) -> Self {
        Self {
            pv,
            pos,
            ctx: [None; Ply::LEN],
            attention: zeroed(),
            continuation: zeroed(),
            correction: zeroed(),
            killers: zeroed(),
            eval: zeroed(),
            cuts: zeroed(),
            nmr_prior: zeroed(),
            nmr_min_ply: zeroed(),
        }
    }

    /// A measure for how much the position is improving.
    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn improvement(&self) -> f32 {
        let ply = self.pos.ply();
        if self.pos.is_check() {
            zeroed()
        } else if ply >= 2 && !self.pos[ply - 2].is_check() {
            self.eval(0) - self.eval(2)
        } else if ply >= 4 && !self.pos[ply - 4].is_check() {
            self.eval(0) - self.eval(4)
        } else {
            zeroed()
        }
    }

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn zobrists(&self, i: usize) -> &Zobrists {
        let idx = self.pos.ply().cast::<usize>().wrapping_sub(i);
        self.pos[idx].zobrists()
    }

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn eval(&self, i: usize) -> f32 {
        let idx = self.pos.ply().cast::<usize>().wrapping_sub(i);
        unsafe { *self.eval.get_unchecked(idx) }
    }

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn continuation(&self, i: usize) -> Option<NonNull<PieceToHistory>> {
        let idx = self.pos.ply().cast::<usize>().wrapping_sub(i);
        self.continuation.get(idx).copied().flatten()
    }

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn correction(&self, i: usize) -> Option<NonNull<PieceToHistory>> {
        let idx = self.pos.ply().cast::<usize>().wrapping_sub(i);
        self.correction.get(idx).copied().flatten()
    }

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn ctx(&self, i: usize) -> Option<MoveContext> {
        let idx = self.pos.ply().cast::<usize>().wrapping_sub(i);
        self.ctx.get(idx).copied().flatten()
    }
}

#[derive(Debug, Deref, DerefMut)]
struct RecursionGuard<'e, 'a>(&'e mut Searcher<'a>);

impl Drop for RecursionGuard<'_, '_> {
    #[inline(always)]
    fn drop(&mut self) {
        self.stack.pos.pop();
    }
}

#[derive(Debug)]
struct Searcher<'a> {
    ctrl: LocalControl<'a>,
    shared: &'a SharedData,
    local: &'a mut LocalData,
    stack: Stack,
}

#[derive(Debug)]
#[expect(clippy::large_enum_variant)]
enum MovePicker {
    PendingAll,
    PendingQuiescent,
    Rated(RatedMoves),
}

impl MovePicker {
    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn new(moves: Moves) -> Self {
        MovePicker::Rated(moves.into())
    }

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn rate(&mut self, searcher: &Searcher<'_>, head: Option<Move>) {
        let pos = &searcher.stack.pos;
        let continuation1 = searcher.stack.continuation(1);
        let continuation2 = searcher.stack.continuation(2);
        let continuation4 = searcher.stack.continuation(4);
        let killer = searcher.stack.killers[pos.ply()];

        let ctx = PositionContext::new(pos);
        for (&m, r) in self.assume().unrated_with_head(head) {
            let mut rating = 0.0;

            let ctx = MoveContext::new(ctx, pos, m);
            let butterfly = searcher.local.histories.butterfly.get(ctx);
            rating = Params::move_rating_butterfly_history(0).fma(butterfly, rating);

            if ctx.is_quiet {
                let quiet = searcher.local.histories.quiet.get(ctx);
                rating = Params::move_rating_quiet_history(0).fma(quiet, rating);
                rating = Params::move_rating_continuation(0).fma(continuation1.get(ctx), rating);
                rating = Params::move_rating_continuation(1).fma(continuation2.get(ctx), rating);
                rating = Params::move_rating_continuation(3).fma(continuation4.get(ctx), rating);
                rating = Params::move_rating_is_killer(0).fma(killer.contains(m).cast(), rating);
            } else {
                let noisy = searcher.local.histories.noisy.get(ctx);
                rating = Params::move_rating_noisy_history(0).fma(noisy, rating);

                if pos.is_gaining(m, 0.0) {
                    rating += Rating::MAX.cast::<f32>() / 2.0;
                    rating += pos.gain(m);
                }
            }

            let role = m.promotion().unwrap_or_else(|| ctx.piece.role());
            let gives_check = pos.gives_direct_check(role, ctx.whence, ctx.whither);
            rating = Params::move_rating_gives_check(0).fma(gives_check.cast(), rating);

            *r = rating.saturate();
        }
    }

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn sorted(&mut self, searcher: &Searcher<'_>, head: Option<Move>) -> SortedRatedMovesIter<'_> {
        #[inline(never)]
        fn bootstrap<'a, const ALL: bool>(
            picker: &'a mut MovePicker,
            searcher: &Searcher<'_>,
            head: Option<Move>,
        ) -> SortedRatedMovesIter<'a> {
            *picker = MovePicker::Rated(RatedMoves::default());

            let pos = &searcher.stack.pos;
            if let MovePicker::Rated(rated) = picker {
                if ALL || pos.is_check() {
                    pos.moves_into(Bitboard::full(), rated.moves_mut());
                } else {
                    pos.noisy_into(Bitboard::full(), rated.moves_mut());
                }
            }

            picker.rate(searcher, head);
            picker.assume().sorted()
        }

        match self {
            MovePicker::Rated(moves) => moves.sorted(),
            MovePicker::PendingAll => bootstrap::<true>(self, searcher, head),
            MovePicker::PendingQuiescent => bootstrap::<false>(self, searcher, head),
        }
    }
}

impl<'a> Assume for &'a mut MovePicker {
    type Assumed = &'a mut RatedMoves;

    #[track_caller]
    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn assume(self) -> Self::Assumed {
        debug_assert_matches!(self, MovePicker::Rated(_));

        match self {
            MovePicker::Rated(moves) => moves,
            _ => unsafe { unreachable_unchecked() },
        }
    }
}

impl<'a> Searcher<'a> {
    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn new(
        ctrl: LocalControl<'a>,
        shared: &'a SharedData,
        local: &'a mut LocalData,
        stack: Stack,
    ) -> Self {
        Self {
            ctrl,
            shared,
            local,
            stack,
        }
    }

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn update_history(&mut self, depth: f32, best: Move, moves: &RatedMoves) {
        let pos = &self.stack.pos;
        let mut continuation1 = self.stack.continuation(1);
        let mut continuation2 = self.stack.continuation(2);

        let gamma = *Params::history_bonus(0);
        let delta = *Params::history_bonus(1);
        let bonus = depth.fma(gamma, delta).clip(
            *Params::history_bonus_limits(0),
            *Params::history_bonus_limits(1),
        );

        let best_ctx = MoveContext::new(PositionContext::new(pos), pos, best);
        let delta = bonus * Params::butterfly_history_gradient(0);
        self.local.histories.butterfly.update(best_ctx, delta);

        if !best_ctx.is_quiet {
            let delta = bonus * Params::noisy_history_gradient(0);
            self.local.histories.noisy.update(best_ctx, delta);
        } else {
            let delta = bonus * Params::quiet_history_gradient(0);
            self.local.histories.quiet.update(best_ctx, delta);
            let delta = bonus * Params::continuation1_gradient(0);
            continuation1.update(best_ctx, delta);
            let delta = bonus * Params::continuation2_gradient(0);
            continuation2.update(best_ctx, delta);
        }

        let gamma = *Params::history_malus(0);
        let delta = *Params::history_malus(1);
        let malus = depth.fma(gamma, delta).clip(
            *Params::history_malus_limits(0),
            *Params::history_malus_limits(1),
        );

        let mut decay = [1.0, 1.0];
        for m in moves.iter().take_while(|m| **m != best) {
            let ctx = MoveContext::new(*best_ctx, pos, *m);
            let malus = malus / decay[ctx.is_quiet as usize];
            decay[ctx.is_quiet as usize] += Params::history_malus_decay(ctx.is_quiet as usize);

            if !ctx.is_quiet {
                let delta = malus * Params::butterfly_history_gradient(1);
                self.local.histories.butterfly.update(ctx, delta);
                let delta = malus * Params::noisy_history_gradient(1);
                self.local.histories.noisy.update(ctx, delta);
            } else if best_ctx.is_quiet {
                let delta = malus * Params::butterfly_history_gradient(1);
                self.local.histories.butterfly.update(ctx, delta);
                let delta = malus * Params::quiet_history_gradient(1);
                self.local.histories.quiet.update(ctx, delta);
                let delta = malus * Params::continuation1_gradient(1);
                continuation1.update(ctx, delta);
                let delta = malus * Params::continuation2_gradient(1);
                continuation2.update(ctx, delta);
            }
        }
    }

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn update_correction(&mut self, depth: f32, score: ScoreBound) {
        let pos = &self.stack.pos;
        let (ply, zbs) = (pos.ply(), pos.zobrists());
        let error = depth * (score.bound(ply).cast::<f32>() - self.stack.eval(0));

        let gradient = error
            .mul(*Params::correction_gradient(0))
            .max(*Params::correction_gradient(1))
            .min(*Params::correction_gradient(2));

        let ctx = CorrectionContext::new(pos, zbs.pawns);
        self.local.corrections.pawns.update(ctx, gradient);
        let ctx = CorrectionContext::new(pos, zbs.minor);
        self.local.corrections.minor.update(ctx, gradient);
        let ctx = CorrectionContext::new(pos, zbs.major);
        self.local.corrections.major.update(ctx, gradient);
        let ctx = CorrectionContext::new(pos, zbs.white);
        self.local.corrections.white.update(ctx, gradient);
        let ctx = CorrectionContext::new(pos, zbs.black);
        self.local.corrections.black.update(ctx, gradient);

        if ply >= 2 {
            let key = self.stack.zobrists(2).hash ^ zbs.hash;
            let ctx = CorrectionContext::new(pos, key);
            self.local.corrections.history.update(ctx, gradient);
        }

        if let Some(ctx) = self.stack.ctx(1) {
            self.stack.correction(2).update(ctx, gradient);
            self.stack.correction(4).update(ctx, gradient);
        }
    }

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn correction(&self) -> f32 {
        let pos = &self.stack.pos;
        let (ply, zbs) = (pos.ply(), pos.zobrists());

        let ctx = CorrectionContext::new(pos, zbs.pawns);
        let pawns = self.local.corrections.pawns.get(ctx);
        let ctx = CorrectionContext::new(pos, zbs.minor);
        let minor = self.local.corrections.minor.get(ctx);
        let ctx = CorrectionContext::new(pos, zbs.major);
        let major = self.local.corrections.major.get(ctx);
        let ctx = CorrectionContext::new(pos, zbs.white);
        let white = self.local.corrections.white.get(ctx);
        let ctx = CorrectionContext::new(pos, zbs.black);
        let black = self.local.corrections.black.get(ctx);

        let mut correction = 0.0;
        correction = Params::pawns_correction(0).fma(pawns, correction);
        correction = Params::minor_correction(0).fma(minor, correction);
        correction = Params::major_correction(0).fma(major, correction);
        correction = Params::pieces_correction(0).fma(white, correction);
        correction = Params::pieces_correction(0).fma(black, correction);

        if ply >= 2 {
            let ctx = CorrectionContext::new(pos, self.stack.zobrists(2).hash ^ zbs.hash);
            let history2 = self.local.corrections.history.get(ctx);
            correction = Params::history_correction(0).fma(history2, correction);
        }

        if let Some(ctx) = self.stack.ctx(1) {
            let continuation2 = self.stack.correction(2).get(ctx);
            let continuation4 = self.stack.correction(4).get(ctx);
            correction = Params::continuation_correction(0).fma(continuation2, correction);
            correction = Params::continuation_correction(1).fma(continuation4, correction);
        }

        correction
    }

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn evaluate(&mut self, correction: f32) -> f32 {
        let zobrist = self.stack.pos.zobrists().hash;
        let value = self.shared.vt.load(zobrist).unwrap_or_else(|| {
            let value = self.stack.pos.evaluate().saturate();
            self.shared.vt.store(zobrist, value);
            value
        });

        let pos = &self.stack.pos;
        let piece_counts = f32x8::from_array(array::from_fn(|i| match i.convert() {
            Some(r) => pos.by_role(r).count().cast(),
            None => 0.0,
        }));

        let piece_values = f32x8::load_or_default(Params::piece_values_scaling(..));
        let material = piece_counts.mul(piece_values).reduce_sum() / self.shared.starting_material;

        let halfmoves = pos.halfmove().cast::<f32>() / Halfmove::MAX.cast::<f32>();
        let mut scale = halfmoves.lerp(*Params::halfmove_scaling(0), *Params::halfmove_scaling(1));
        scale *= material.lerp(*Params::material_scaling(0), *Params::material_scaling(1));
        let eval = scale.fma(value.cast(), correction);
        eval.clip(Value::MIN.cast(), Value::MAX.cast())
    }

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn transposition(&self) -> Option<Transposition> {
        let pos = &self.stack.pos;
        let hm = pos.halfmove();
        let zobrist = pos.zobrists().tt();
        let tpos = self.shared.tt.load(zobrist)?.downgrade(hm);
        tpos.best.is_none_or(|m| pos.is_legal(m)).then_some(tpos)
    }

    /// The mate distance pruning.
    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn mdp(&self, bounds: Range<Score>) -> (Score, Score) {
        let ply = self.stack.pos.ply();
        let lower = Score::mated(ply);
        let upper = Score::mating(ply + 1i8); // One can't mate in 0 plies!
        (bounds.start.max(lower), bounds.end.min(upper))
    }

    /// Computes the SEE pruning margin.
    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn see_pruning(depth: f32, m: Move) -> f32 {
        if m.is_quiet() {
            convolve([
                (depth, Params::see_margin_quiet_depth(..)),
                (1.0, Params::see_margin_quiet_scalar(..)),
            ])
        } else {
            convolve([
                (depth, Params::see_margin_noisy_depth(..)),
                (1.0, Params::see_margin_noisy_scalar(..)),
            ])
        }
    }

    /// Computes the late move reduction.
    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn lmr(depth: f32, index: usize) -> f32 {
        #[expect(clippy::approx_constant)]
        const LN: [f32; 256] = include!(concat!(env!("OUT_DIR"), "/ln.rs"));

        let depth = if depth > 0.0 { depth.ln() } else { 0.0 };
        let index = unsafe { *LN.get_unchecked(index) };

        convolve([
            (1.0, Params::lmr_scalar(..)),
            (index, Params::lmr_index(..)),
            (depth, Params::lmr_depth(..)),
        ])
    }

    #[must_use]
    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn next(&mut self, m: Option<Move>) -> RecursionGuard<'_, 'a> {
        let ply = self.stack.pos.ply();
        self.stack.ctx[ply] = match m {
            None => None,
            Some(m) => {
                let ctx = PositionContext::new(&self.stack.pos);
                Some(MoveContext::new(ctx, &self.stack.pos, m))
            }
        };

        self.stack.continuation[ply] = match self.stack.ctx[ply] {
            Some(ctx) => Some(self.local.histories.continuation.get(ctx)),
            None => None,
        };

        self.stack.correction[ply] = match self.stack.ctx[ply] {
            Some(ctx) => Some(self.local.corrections.continuation.get(ctx)),
            None => None,
        };

        self.stack.pos.push(m);
        self.shared.vt.prefetch(self.stack.pos.zobrists().hash);
        self.shared.tt.prefetch(self.stack.pos.zobrists().tt());

        RecursionGuard(self)
    }

    /// The alpha-beta search.
    #[inline(always)]
    fn ab<const IS_PV: bool, const N: usize>(
        &mut self,
        depth: f32,
        bounds: Range<Score>,
        is_cut: bool,
    ) -> Result<Pv<N>, Interrupted> {
        const { assert!(IS_PV || N == 0) }

        if depth < 1.0 {
            Ok(self.quiesce::<IS_PV>(bounds, is_cut)?.truncate())
        } else if self.stack.pos.ply() >= N as i32 {
            Ok(self.pvs::<IS_PV, 0>(depth, bounds, is_cut)?.truncate())
        } else {
            self.pvs::<IS_PV, N>(depth, bounds, is_cut)
        }
    }

    /// The zero-window alpha-beta search.
    #[inline(always)]
    fn nw(&mut self, depth: f32, beta: Score, is_cut: bool) -> Result<Pv<0>, Interrupted> {
        if depth >= 1.0 {
            self.pvs::<false, 0>(depth, beta - 1i8..beta, is_cut)
        } else {
            self.qnw(beta, is_cut)
        }
    }

    /// The zero-window quiescent search.
    #[inline(always)]
    fn qnw(&mut self, beta: Score, is_cut: bool) -> Result<Pv<0>, Interrupted> {
        self.quiesce::<false>(beta - 1i8..beta, is_cut)
    }

    /// The quiescent search.
    #[inline(always)]
    fn quiesce<const IS_PV: bool>(
        &mut self,
        bounds: Range<Score>,
        is_cut: bool,
    ) -> Result<Pv<0>, Interrupted> {
        self.stack.attention.update(1);
        let ply = self.stack.pos.ply();
        if self.ctrl.visit(ply, &self.stack.pv) == Abort {
            return Err(Interrupted);
        }

        if self.stack.pos.is_draw_by_50_move_rule() || self.stack.pos.is_draw_by_repetition() {
            return Ok(Pv::empty(Score::drawn()));
        }

        let (mut alpha, beta) = self.mdp(bounds);
        if alpha < Score::drawn() && self.stack.pos.has_upcoming_repetition() {
            alpha = alpha.max(Score::drawn());
        }

        if alpha >= beta {
            return Ok(Pv::empty(alpha));
        }

        let correction = self.correction();
        let eval = self.evaluate(correction);
        self.stack.eval[ply] = eval;

        // IMPORTANT: must come after evaluate due to memory latency.
        let tpos = self.transposition();
        if !IS_PV && let Some(t) = tpos {
            let (lower, upper) = t.score.range(ply).into_inner();
            if upper <= alpha || lower >= beta {
                return Ok(t.transpose(ply).truncate());
            }
        }

        let value: Score = eval.saturate();
        let is_check = self.stack.pos.is_check();
        let stand_pat = match tpos {
            _ if is_check => Score::lower(),
            Some(t) if t.score.bound(ply).is_decisive() => value,
            Some(t) if !t.score.range(ply).contains(&value) => t.score.bound(ply),
            _ => value,
        };

        if ply >= Ply::MAX {
            return if is_check {
                Ok(Pv::empty(Score::drawn()))
            } else {
                Ok(Pv::empty(stand_pat))
            };
        }

        let alpha = alpha.max(stand_pat);
        if alpha >= beta {
            return if !stand_pat.is_decisive() && !beta.is_decisive() {
                let blended = Params::quiescence_sp_lerp(0).lerp(beta.cast(), stand_pat.cast());
                Ok(Pv::empty(blended.saturate()))
            } else {
                Ok(Pv::empty(stand_pat))
            };
        }

        let tt_move = tpos.and_then(|t| t.best.filter(|m| is_check || m.is_noisy()));
        let was_pv = tpos.is_some_and(|t| t.was_pv);

        let mut moves = MovePicker::PendingQuiescent;
        let (mut head, mut tail) = match tt_move.or_else(|| moves.sorted(self, None).next()) {
            None if is_check => return Ok(Pv::empty(Score::mated(ply))),
            None if self.stack.pos.is_stalemate() => return Ok(Pv::empty(Score::drawn())),
            None => return Ok(Pv::empty(stand_pat)),
            Some(m) => {
                let mut next = self.next(Some(m));
                let pv = -next.ab::<IS_PV, _>(zeroed(), -beta..-alpha, !IS_PV && !is_cut)?;
                (m, pv.raise(stand_pat))
            }
        };

        for m in moves.sorted(self, Some(head)).skip(1) {
            let alpha = match tail.score() {
                s if s >= beta => break,
                s => s.max(alpha),
            };

            let pos = &self.stack.pos;
            let (wc, wt) = (m.whence(), m.whither());
            let role = m.promotion().unwrap_or_else(|| pos[wc].role().assume());
            let gives_check = pos.gives_direct_check(role, wc, wt);
            if !is_check && !gives_check && !tail.is_losing() {
                let delta = alpha.cast::<f32>() - eval;
                let margin = delta - Params::futility_margin_quiescence(0);
                if margin >= 0.0 && !pos.is_gaining(m, margin) {
                    continue;
                }
            }

            if !is_check && !tail.is_losing() {
                let margin = *Params::see_margin_quiescence(0);
                if !pos.is_gaining(m, margin) {
                    continue;
                }
            }

            let mut next = self.next(Some(m));
            let pv = match -next.qnw(-alpha, !is_cut)? {
                pv if pv <= alpha || pv >= beta => pv,
                _ => -next.ab::<IS_PV, _>(zeroed(), -beta..-alpha, false)?,
            };

            if pv > tail {
                (head, tail) = (m, pv);
            }
        }

        if tail >= beta && !tail.is_decisive() && !beta.is_decisive() {
            let blended = Params::quiescence_fh_lerp(0).lerp(beta.cast(), tail.cast());
            tail = tail.clip(beta, blended.saturate());
        }

        let score = if tail >= beta {
            ScoreBound::lower_bound(tail.score(), ply)
        } else {
            ScoreBound::upper_bound(tail.score(), ply)
        };

        let best = (tail.score() > stand_pat).then_some(head);
        let tpos = Transposition::new(score, zeroed(), best, IS_PV || was_pv);
        self.shared.tt.store(self.stack.pos.zobrists().tt(), tpos);
        Ok(tail.transpose(head))
    }

    /// The principal variation search.
    #[inline(always)]
    fn pvs<const IS_PV: bool, const N: usize>(
        &mut self,
        mut depth: f32,
        bounds: Range<Score>,
        is_cut: bool,
    ) -> Result<Pv<N>, Interrupted> {
        const { assert!(IS_PV || N == 0) }

        self.stack.attention.update(1);
        let ply = self.stack.pos.ply();
        if self.ctrl.visit(ply, &self.stack.pv) == Abort {
            return Err(Interrupted);
        }

        if self.stack.pos.is_draw_by_50_move_rule() || self.stack.pos.is_draw_by_repetition() {
            return Ok(Pv::empty(Score::drawn()));
        }

        let (mut alpha, beta) = self.mdp(bounds);
        if alpha < Score::drawn() && self.stack.pos.has_upcoming_repetition() {
            alpha = alpha.max(Score::drawn());
        }

        if alpha >= beta {
            return Ok(Pv::empty(alpha));
        }

        let correction = self.correction();
        let eval = self.evaluate(correction);
        self.stack.eval[ply] = eval;

        // IMPORTANT: must come after evaluate due to memory latency.
        let tpos = self.transposition();
        if !IS_PV && self.stack.pos.halfmove().cast::<f32>() <= *Params::tt_cutoff_hm_limit(0) {
            if let Some(t) = tpos.filter(|t| t.depth.cast::<f32>() >= depth) {
                let (lower, upper) = t.score.range(ply).into_inner();
                if upper <= alpha || (is_cut && lower >= beta) {
                    return Ok(t.transpose(ply).truncate());
                }
            }
        }

        let value: Score = eval.saturate();
        let is_check = self.stack.pos.is_check();
        let stand_pat = match tpos {
            _ if is_check => Score::lower(),
            Some(t) if !t.score.range(ply).contains(&value) => t.score.bound(ply),
            _ => value,
        };

        if ply >= Ply::MAX {
            return if is_check {
                Ok(Pv::empty(Score::drawn()))
            } else {
                Ok(Pv::empty(stand_pat))
            };
        }

        self.stack.nmr_prior[ply + 1] = 0;
        self.stack.cuts[ply + 2] = 0;

        let is_all = !IS_PV && !is_cut;
        let was_pv = tpos.is_some_and(|t| t.was_pv);
        let (lower, upper) = match self.shared.syzygy.wdl_after_zeroing(&self.stack.pos) {
            None => (Score::lower(), Score::upper()),
            Some(wdl) => {
                let bounds = Score::losing(Ply::upper())..Score::winning(Ply::upper());
                let score = ScoreBound::new(bounds, wdl.to_score(ply), ply);
                let (lower, upper) = score.range(ply).into_inner();
                if lower >= upper || upper <= alpha || lower >= beta {
                    let best = tpos.and_then(|t| t.best);
                    let depth = Params::tb_depth_bonus(0).add(depth).truncate();
                    let tpos = Transposition::new(score, depth, best, IS_PV || was_pv);
                    self.shared.tt.store(self.stack.pos.zobrists().tt(), tpos);
                    return Ok(tpos.transpose(ply).truncate());
                }

                if !IS_PV {
                    (Score::lower(), Score::upper())
                } else if lower.is_winning() {
                    (lower, Score::upper())
                } else {
                    (Score::lower(), upper)
                }
            }
        };

        if !is_check && tpos.is_none() {
            depth += convolve([
                (1.0, Params::iir_scalar(..)),
                (is_all.cast(), Params::iir_is_all(..)),
                (is_cut.cast(), Params::iir_is_cut(..)),
            ]);
        }

        let depth = depth.max(1.0);
        let alpha = alpha.max(lower);
        let is_improving = self.stack.improvement() > 0.0;
        if !IS_PV && !is_check {
            if alpha.get().abs() < 1000 && depth < *Params::razoring_depth_limit(0) {
                let margin = convolve([
                    (1.0, Params::razoring_scalar(..)),
                    (depth, Params::razoring_depth(..)),
                ]);

                if eval + margin <= alpha.cast::<f32>() {
                    let pv = self.qnw(beta, false)?;
                    if pv <= alpha {
                        return Ok(pv.truncate());
                    }
                }
            }

            if !beta.is_losing() && depth < *Params::rfp_depth_limit(0) && !was_pv {
                let correction = correction.abs();
                let gamma = *Params::rfp_margin_corrplexity_model(0);
                let delta = *Params::rfp_margin_corrplexity_model(1);
                let corrplexity = correction * correction.fma(gamma, delta).sigmoid();

                let margin = convolve([
                    (1.0, Params::rfp_margin_scalar(..)),
                    (depth, Params::rfp_margin_depth(..)),
                    (is_improving.cast(), Params::rfp_margin_is_improving(..)),
                    (corrplexity, Params::rfp_margin_corrplexity(..)),
                ]);

                if eval - margin.max(0.0) >= beta.cast::<f32>() {
                    let blended = Params::rfp_lerp(0).lerp(beta.cast(), eval.cast());
                    return Ok(Pv::empty(blended.saturate()));
                }
            }

            if let Some(t) = tpos {
                if !beta.is_losing() && !stand_pat.is_winning() && is_cut {
                    if depth < t.depth.cast::<f32>() + Params::fhp_depth_limit(0) {
                        let margin = convolve([
                            (1.0, Params::fhp_margin_scalar(..)),
                            (depth - t.depth.cast::<f32>(), Params::fhp_margin_depth(..)),
                        ]);

                        if t.score.lower(ply) - margin.cast::<i16>() >= beta {
                            return Ok(t.transpose(ply).truncate());
                        }
                    }
                }
            }

            if (!beta.is_losing() && !stand_pat.is_winning() && is_cut)
                && depth >= *Params::nmr_depth_limit(0)
                && ply >= self.stack.nmr_min_ply
            {
                let turn = self.stack.pos.turn();
                let ours = self.stack.pos.by_color(turn);
                let pawns = self.stack.pos.by_role(Role::Pawn);
                let kings = self.stack.pos.by_role(Role::King);
                if (ours & !(pawns ^ kings)).any() {
                    let gamma = *Params::nmr_prior_model(0);
                    let delta = *Params::nmr_prior_model(1);
                    let prior = self.stack.nmr_prior[ply].cast::<f32>();
                    let prior = prior.fma(gamma, delta).sigmoid();
                    let cuts = self.stack.cuts[ply + 1] < 2;

                    let margin = convolve([
                        (1.0, Params::nmr_margin_scalar(..)),
                        (depth, Params::nmr_margin_depth(..)),
                        (is_improving.cast(), Params::nmr_margin_is_improving(..)),
                        (prior, Params::nmr_margin_prior(..)),
                        (cuts.cast(), Params::nmr_margin_cuts(..)),
                    ]);

                    let margin = margin.max(0.0);
                    if stand_pat - margin.cast::<i16>() >= beta {
                        let reduction = convolve([
                            (1.0, Params::nmr_depth_scalar(..)),
                            (stand_pat.sub(beta).cast(), Params::nmr_depth_margin(..)),
                            (is_improving.cast(), Params::nmr_depth_is_improving(..)),
                        ]);

                        let nmr_depth =
                            Params::nmr_depth(0).fma(depth, -reduction.min(*Params::nmr_limit(0)));

                        let pv = -self.next(None).nw(nmr_depth - 1.0, -beta + 1i8, false)?;
                        if pv >= beta && !pv.is_winning() {
                            if self.stack.nmr_min_ply > 0 || depth < *Params::nmv_depth_limit(0) {
                                self.stack.nmr_prior[ply] += 1;
                                return Ok(pv.truncate());
                            }

                            let gamma = *Params::nmv_draft(0);
                            let delta = *Params::nmv_draft(1);
                            let draft = nmr_depth.fma(gamma, delta);
                            self.stack.nmr_min_ply = ply + draft.truncate::<i16>();
                            let verified = self.nw(nmr_depth - 1.0, beta, false);
                            self.stack.nmr_min_ply = zeroed();

                            if verified? >= beta {
                                self.stack.nmr_prior[ply] += 1;
                                return Ok(pv.truncate());
                            }
                        }
                    }
                }
            }
        }

        let tt_move = tpos.and_then(|t| t.best);
        let was_quiet = tt_move.is_none_or(Move::is_quiet);

        let mut moves = MovePicker::PendingAll;
        if is_cut && !is_check && !beta.is_decisive() && depth >= *Params::probcut_depth_limit(0) {
            let gamma = *Params::probcut_depth_is_improving(0);
            let delta = *Params::probcut_depth_is_improving(1);
            let pc_depth = depth + gamma.fma(is_improving.cast(), delta);

            let gamma = *Params::probcut_margin_is_improving(0);
            let delta = *Params::probcut_margin_is_improving(1);
            let pc_beta = beta + gamma.fma(is_improving.cast(), delta).cast::<i16>();

            #[expect(clippy::or_fun_call)]
            let should_cut = tpos.map_or(eval >= beta.cast(), |t| {
                let score = t.score.bound(ply);
                !was_quiet && !score.is_decisive() && score >= pc_beta
            });

            if should_cut && !pc_beta.is_decisive() {
                for m in moves.sorted(self, tt_move) {
                    let margin = pc_beta.cast::<f32>() - eval;
                    if m.is_quiet() || !self.stack.pos.is_gaining(m, margin) {
                        continue;
                    }

                    let mut next = self.next(Some(m));
                    let pv = match -next.qnw(-pc_beta + 1i8, !is_cut)? {
                        pv if pv < pc_beta || pc_depth < 2.0 => pv,
                        _ => -next.nw(pc_depth - 1.0, -pc_beta + 1i8, !is_cut)?,
                    };

                    drop(next);
                    if pv >= pc_beta {
                        let depth = pc_depth.truncate();
                        let score = ScoreBound::lower_bound(pv.score(), ply);
                        let tpos = Transposition::new(score, depth, Some(m), IS_PV || was_pv);
                        self.shared.tt.store(self.stack.pos.zobrists().tt(), tpos);
                        return if !pv.is_decisive() {
                            Ok(Pv::empty(pv.score() - pc_beta + beta))
                        } else {
                            Ok(pv.truncate())
                        };
                    }
                }
            }
        }

        let is_fl = tpos.is_some_and(|t| t.score.upper(ply) <= alpha);
        let is_fh = tpos.is_some_and(|t| t.score.lower(ply) >= beta);
        let was_all = tpos.is_some_and(|t| matches!(t.score, ScoreBound::Upper(_)));
        let was_cut = tpos.is_some_and(|t| matches!(t.score, ScoreBound::Lower(_)));
        let (mut head, mut tail) = match tt_move.or_else(|| moves.sorted(self, None).next()) {
            None if is_check => return Ok(Pv::empty(Score::mated(ply))),
            None => return Ok(Pv::empty(Score::drawn())),
            Some(m) => {
                let mut extension = 0f32;
                if let Some(t) = tpos {
                    let is_quiet = m.is_quiet();
                    let max_depth = t.depth.cast::<f32>() + Params::sext_depth_bounds(1);
                    let depth_bounds = *Params::sext_depth_bounds(0)..max_depth;
                    if !was_all && depth_bounds.contains(&depth) {
                        let gamma = *Params::sext_depth(0);
                        let delta = *Params::sext_depth(1);
                        let se_depth = gamma.fma(depth, delta);

                        let gamma = *Params::sext_margin_depth(0);
                        let delta = *Params::sext_margin_depth(1);
                        let margin = gamma.fma(depth, delta);
                        let se_beta = t.score.bound(ply) - margin.cast::<i16>();

                        let mut se_score = Score::lower();
                        for n in moves.sorted(self, Some(m)).skip(1) {
                            let mut next = self.next(Some(n));
                            let pv = -next.nw(se_depth - 1.0, -se_beta + 1i8, !is_cut)?;
                            se_score = pv.score().max(se_score);
                            if se_score.min(se_beta) >= beta {
                                return Ok(pv.truncate());
                            } else if se_score >= se_beta {
                                break;
                            }
                        }

                        let is_singular = se_score < se_beta;
                        let is_singular_cut = is_singular && is_cut;
                        let is_singular_fh = is_singular && is_fh;

                        let gamma = *Params::sext_dominance_model(0);
                        let delta = *Params::sext_dominance_model(1);
                        let diff = se_beta.cast::<f32>() - se_score.cast::<f32>();
                        let dominance = diff.fma(gamma, delta).sigmoid();

                        extension = convolve([
                            (1.0, Params::sext_scalar(..)),
                            (is_quiet.cast(), Params::sext_is_quiet(..)),
                            (is_cut.cast(), Params::sext_is_cut(..)),
                            (is_fh.cast(), Params::sext_is_fh(..)),
                            (is_singular.cast(), Params::sext_is_singular(..)),
                            (is_singular_cut.cast(), Params::sext_is_singular_cut(..)),
                            (is_singular_fh.cast(), Params::sext_is_singular_fh(..)),
                            (dominance, Params::sext_dominance(..)),
                        ]);
                    }
                }

                let mut next = self.next(Some(m));
                let pv = -next.ab::<IS_PV, _>(
                    depth + extension - 1.0,
                    -beta..-alpha,
                    !IS_PV && !is_cut,
                )?;

                (m, pv)
            }
        };

        let ctx = PositionContext::new(&self.stack.pos);
        for (index, m) in moves.sorted(self, Some(head)).skip(1).enumerate() {
            let alpha = match tail.score() {
                s if s >= beta => break,
                s => s.max(alpha),
            };

            let pos = &self.stack.pos;
            let ctx = MoveContext::new(ctx, pos, m);
            let role = m.promotion().unwrap_or_else(|| ctx.piece.role());
            let gives_check = pos.gives_direct_check(role, ctx.whence, ctx.whither);
            if !IS_PV && !is_check && !gives_check && !tail.is_losing() {
                let lmp = convolve([
                    (1.0, Params::lmp_scalar(..)),
                    (depth.powi(2), Params::lmp_depth(..)),
                    (is_improving.cast(), Params::lmp_is_improving(..)),
                ]);

                if index.cast::<f32>() > lmp {
                    break;
                }
            }

            let mut lmr = Self::lmr(depth, index);
            let lmr_depth = depth.sub(lmr).max(0.0);
            if !is_check && !gives_check && !tail.is_losing() {
                if depth < *Params::futility_depth_limit(0) {
                    let futility = convolve([
                        (1.0, Params::futility_margin_scalar(..)),
                        (lmr_depth, Params::futility_margin_depth(..)),
                    ]);

                    let margin = alpha.cast::<f32>() - eval.cast::<f32>() - futility;
                    if margin >= 0.0 && !pos.is_gaining(m, margin) {
                        continue;
                    }
                }
            }

            if !tail.is_losing() {
                let margin = Self::see_pruning(lmr_depth, m);
                if !pos.is_gaining(m, margin) {
                    continue;
                }
            }

            let correction = correction.abs();
            let gamma = *Params::lmr_corrplexity_model(0);
            let delta = *Params::lmr_corrplexity_model(1);
            let corrplexity = correction * correction.fma(gamma, delta).sigmoid();
            lmr = Params::lmr_corrplexity(0).fma(corrplexity, lmr);

            let butterfly = self.local.histories.butterfly.get(ctx);
            lmr = Params::lmr_butterfly(0).fma(butterfly, lmr);

            if ctx.is_quiet && pos.ply() > 0 {
                let counter = self.stack.continuation(1).get(ctx);
                lmr = Params::lmr_counter(0).fma(counter, lmr);
            }

            if ctx.is_quiet && pos.ply() > 1 {
                let followup = self.stack.continuation(2).get(ctx);
                lmr = Params::lmr_followup(0).fma(followup, lmr);
            }

            let mut next = self.next(Some(m));

            lmr += lmr_not_root([
                true,
                was_pv,
                was_all,
                is_all,
                was_cut,
                is_cut,
                is_fl,
                is_fh,
                is_improving,
                was_quiet,
                ctx.is_quiet,
                is_check,
                next.stack.pos.is_check(),
                tail >= alpha,
            ]);

            let lmr = Params::lmr_extension(0).max(lmr);
            let next_depth = depth.sub(1.0).max(0.0);
            let mut pv = if next_depth - lmr < 1.0 && next_depth < 1.0 {
                -next.qnw(-alpha, !is_cut)?.truncate()
            } else {
                match -next.nw(next_depth - lmr, -alpha, true)? {
                    pv if pv <= alpha || lmr <= 0.0 => pv.truncate(),
                    _ => -next.nw(next_depth, -alpha, !is_cut)?.truncate(),
                }
            };

            if pv > alpha && pv < beta {
                pv = -next.ab::<IS_PV, _>(next_depth, -beta..-alpha, false)?;
            }

            if pv > tail {
                (head, tail) = (m, pv);
            }
        }

        tail = tail.clip(lower, upper);
        if tail >= beta && !tail.is_decisive() && !alpha.is_decisive() {
            let s = tail.cast();
            let b = beta.cast();
            let t = depth / (depth + Params::fail_firm_pivot(0));
            tail = tail.clip(beta, t.lerp(b, s).saturate());
        }

        let score = ScoreBound::new(alpha..beta, tail.score(), ply);
        let tpos = Transposition::new(score, depth.truncate(), Some(head), IS_PV || was_pv);
        self.shared.tt.store(self.stack.pos.zobrists().tt(), tpos);

        if !matches!(score, ScoreBound::Upper(_)) {
            self.update_history(depth, head, moves.assume());
            if matches!(score, ScoreBound::Lower(_)) {
                self.stack.cuts[ply] += 1;
                if head.is_quiet() {
                    self.stack.killers[ply].insert(head);
                }
            }
        }

        if !is_check && head.is_quiet() && !score.range(ply).contains(&value) {
            self.update_correction(depth, score);
        }

        Ok(tail.transpose(head))
    }

    /// The root of the principal variation search.
    #[inline(always)]
    fn root(
        &mut self,
        moves: &mut MovePicker,
        depth: f32,
        bounds: Range<Score>,
    ) -> Result<Pv, Interrupted> {
        self.stack.nmr_prior[1] = 0;
        self.stack.cuts[2] = 0;

        let pv_move = self.stack.pv.head();
        let is_check = self.stack.pos.is_check();
        let was_quiet = pv_move.is_none_or(Move::is_quiet);
        let (alpha, beta) = (bounds.start, bounds.end);

        let mut head = match pv_move {
            Some(m) if moves.assume().contains(&m) => m,
            _ => moves.sorted(self, None).next().assume(),
        };

        let correction = self.correction();
        self.stack.eval[0] = self.evaluate(correction);
        self.stack.attention = self.ctrl.attention(head);

        let mut next = self.next(Some(head));
        let mut tail = -next.ab::<true, _>(depth - 1.0, -beta..-alpha, false)?;
        drop(next);

        moves.rate(self, Some(head));
        let ctx = PositionContext::new(&self.stack.pos);
        for (index, m) in moves.sorted(self, Some(head)).skip(1).enumerate() {
            let alpha = match tail.score() {
                s if s >= beta => break,
                s => s.max(alpha),
            };

            self.stack.attention = self.ctrl.attention(m);

            let pos = &self.stack.pos;
            let mut lmr = Self::lmr(depth, index);

            let correction = correction.abs();
            let gamma = *Params::lmr_corrplexity_model(0);
            let delta = *Params::lmr_corrplexity_model(1);
            let corrplexity = correction * correction.fma(gamma, delta).sigmoid();
            lmr = Params::lmr_corrplexity(0).fma(corrplexity, lmr);

            let ctx = MoveContext::new(ctx, pos, m);
            let butterfly = self.local.histories.butterfly.get(ctx);
            lmr = Params::lmr_butterfly(0).fma(butterfly, lmr);

            let mut next = self.next(Some(m));

            lmr += lmr_is_root([
                true,
                was_quiet,
                ctx.is_quiet,
                is_check,
                next.stack.pos.is_check(),
                tail >= alpha,
            ]);

            let lmr = lmr.max(0.0);
            let next_depth = depth.sub(1.0).max(0.0);
            let mut pv = if next_depth - lmr < 1.0 && next_depth < 1.0 {
                -next.qnw(-alpha, true)?.truncate()
            } else {
                match -next.nw(next_depth - lmr, -alpha, true)? {
                    pv if pv <= alpha || lmr <= 0.0 => pv.truncate(),
                    _ => -next.nw(next_depth, -alpha, true)?.truncate(),
                }
            };

            if pv > alpha && pv < beta {
                pv = -next.ab::<true, _>(next_depth, -beta..-alpha, false)?;
            }

            if pv > tail {
                (head, tail) = (m, pv);
            }
        }

        let score = ScoreBound::new(alpha..beta, tail.score(), zeroed());
        let tpos = Transposition::new(score, depth.truncate(), Some(head), true);
        self.shared.tt.store(self.stack.pos.zobrists().tt(), tpos);

        if !matches!(score, ScoreBound::Upper(_)) {
            self.update_history(depth, head, moves.assume());
            if matches!(score, ScoreBound::Lower(_)) {
                self.stack.cuts[0] += 1;
                if head.is_quiet() {
                    self.stack.killers[0].insert(head);
                }
            }
        }

        let value: Score = self.stack.eval(0).saturate();
        if !is_check && head.is_quiet() && !score.range(zeroed()).contains(&value) {
            self.update_correction(depth, score);
        }

        Ok(tail.transpose(head))
    }

    /// An implementation of aspiration windows with iterative deepening.
    #[inline(always)]
    fn aw(&mut self, moves: &Moves) -> impl Iterator<Item = Info> {
        #[inline(always)]
        gen move {
            let mut moves = MovePicker::new(moves.clone());
            moves.rate(self, self.stack.pv.head());

            for depth in Depth::iter() {
                let score_trend = if self.ctrl.last_pv().head().is_some() {
                    self.ctrl.last_pv().cmp(&self.stack.pv.truncate())
                } else {
                    Ordering::Equal
                };

                let is_pv_stable = self.ctrl.is_pv_stable(&self.stack.pv);
                if self.ctrl.enter(depth, &self.stack.pv) != Continue {
                    return;
                }

                let mut reduction = 0.0;
                let center = self.stack.pv.cast::<f32>();
                let mut window = self.stack.pv.head().map_or(f32::INFINITY, |_| {
                    let scale = if is_pv_stable {
                        *Params::aw_pv_stability(0)
                    } else {
                        *Params::aw_pv_stability(1)
                    };

                    let gamma = *Params::aw_baseline(0);
                    let delta = *Params::aw_baseline(1);
                    center.powi(2).fma(gamma, delta) * scale
                });

                let (lower_scale, upper_scale) = match score_trend {
                    Ordering::Greater => (-1.0, *Params::aw_score_trend(1)),
                    Ordering::Less => (*Params::aw_score_trend(0), 1.0),
                    Ordering::Equal => (-1.0, 1.0),
                };

                let mut lower = window.fma(lower_scale, center);
                let mut upper = window.fma(upper_scale, center);

                loop {
                    let (alpha, beta) = (lower.saturate(), upper.saturate());
                    let aw_depth = depth.cast::<f32>() - Params::aw_fh_reduction(2).min(reduction);
                    let Ok(partial) = self.root(&mut moves, aw_depth, alpha..beta) else {
                        let stats = Stats::new(
                            depth - 1i8,
                            self.ctrl.seldepth(),
                            self.ctrl.elapsed(),
                            self.ctrl.visited(),
                            self.shared.syzygy.hits(),
                            self.shared.tt.hashfull(),
                        );

                        return yield Info::new(stats, self.stack.pv);
                    };

                    match partial.score() {
                        score if (-alpha..Score::upper()).contains(&-score) => {
                            upper = Params::aw_fl_lerp(0).lerp(lower, upper);
                            lower = score.cast::<f32>() - window;
                            window *= Params::aw_stretch(1);
                            reduction *= Params::aw_fh_reduction(1);
                        }

                        score if (beta..Score::upper()).contains(&score) => {
                            self.stack.pv = partial;
                            upper = score.cast::<f32>() + window;
                            lower = lower.max(beta.cast::<f32>() - window);
                            window *= Params::aw_stretch(0);
                            reduction = if !score.is_decisive() {
                                reduction + Params::aw_fh_reduction(0)
                            } else {
                                0.0
                            };

                            let stats = Stats::new(
                                depth - 1i8,
                                self.ctrl.seldepth(),
                                self.ctrl.elapsed(),
                                self.ctrl.visited(),
                                self.shared.syzygy.hits(),
                                self.shared.tt.hashfull(),
                            );

                            yield Info::new(stats, partial);
                        }

                        _ => {
                            self.stack.pv = partial;
                            let stats = Stats::new(
                                depth,
                                self.ctrl.seldepth(),
                                self.ctrl.elapsed(),
                                self.ctrl.visited(),
                                self.shared.syzygy.hits(),
                                self.shared.tt.hashfull(),
                            );

                            break yield Info::new(stats, partial);
                        }
                    }
                }
            }
        }
    }
}

/// A handle to an ongoing search.
#[derive(Debug)]
pub struct Search<'e, 'p> {
    engine: &'e mut Engine,
    pos: &'p Evaluator,
    ctrl: GlobalControl,
    result: Info,
    channel: Option<UnboundedReceiver<Info>>,
    execution: Option<Execution<'e>>,
}

impl<'e, 'p> Search<'e, 'p> {
    #[inline(always)]
    fn new(engine: &'e mut Engine, pos: &'p Evaluator, limits: Limits) -> Self {
        let ctrl = GlobalControl::new(pos, limits, engine.shared.overhead);

        Search {
            engine,
            pos,
            ctrl,
            result: Pv::empty(Score::lower()).into(),
            channel: None,
            execution: None,
        }
    }

    /// Returns lower and upper WDL bounds accounting for halfmove clock.
    fn wdl_bounds(&self, pos: &Position) -> Option<(Wdl, Wdl)> {
        let dtz = self.engine.shared.syzygy.dtz(pos)?;
        let wdl = Wdl::from(dtz);
        let draw = match wdl {
            Wdl::Win => Wdl::CursedWin,
            Wdl::Loss => Wdl::BlessedLoss,
            wdl => wdl,
        };

        let plies = 100 - dtz.get().abs();
        match pos.halfmove().cast::<i16>().cmp(&plies) {
            Ordering::Less => Some((wdl, wdl)),
            Ordering::Greater => Some((draw, draw)),
            Ordering::Equal => Some((wdl.min(draw), wdl.max(draw))),
        }
    }

    /// Moves to search.
    #[inline(always)]
    fn moves_to_search(&self) -> Moves {
        let mut moves = Moves::default();
        self.pos.moves_into(Bitboard::full(), &mut moves);
        self.engine.shared.syzygy.reset_hits();
        if moves.is_empty() {
            return moves;
        }

        let mut bounds = StaticSeq::<_, 255>::new();
        let mut guaranteed = Wdl::Loss;
        for m in &moves {
            let mut next = **self.pos;
            next.play(*m);
            let (lower, upper) = if next.is_checkmate() {
                (Wdl::Win, Wdl::Win)
            } else if let Some((lower, upper)) = self.wdl_bounds(&next) {
                (-upper, -lower)
            } else {
                (Wdl::Loss, Wdl::Win)
            };

            guaranteed = guaranteed.max(lower);
            bounds.push(upper);
        }

        let mut index = 0;
        moves.retain(|_| {
            let keep = bounds[index] >= guaranteed;
            index += 1;
            keep
        });

        moves
    }

    /// Aborts the search.
    ///
    /// Returns true if the search had not already been aborted.
    #[inline(always)]
    pub fn abort(&self) {
        self.ctrl.abort();
    }

    /// Concludes the search and returns [`Info`] about the best [`Pv`].
    #[inline(always)]
    pub fn conclude(self) -> Info {
        self.result
    }
}

impl Drop for Search<'_, '_> {
    #[inline(always)]
    fn drop(&mut self) {
        if let Some(t) = self.execution.take() {
            self.abort();
            drop(t);
        }
    }
}

impl !Unpin for Search<'_, '_> {}

impl FusedStream for Search<'_, '_> {
    #[inline(always)]
    fn is_terminated(&self) -> bool {
        self.channel
            .as_ref()
            .is_some_and(FusedStream::is_terminated)
    }
}

impl Stream for Search<'_, '_> {
    type Item = Info;

    #[inline(always)]
    fn poll_next(self: Pin<&mut Self>, ctx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = unsafe { self.get_unchecked_mut() };
        if let Some(rx) = &mut this.channel {
            let info = match rx.poll_next_unpin(ctx) {
                Poll::Ready(Some(info)) => info,
                poll => return poll,
            };

            this.result = info;
            return Poll::Ready(Some(info));
        }

        #[inline(never)]
        #[expect(clippy::deref_addrof)]
        fn bootstrap(search: &mut Search<'_, '_>, ctx: &mut Context<'_>) -> Poll<Option<Info>> {
            let (tx, rx) = unbounded();
            search.channel = Some(rx);

            let pos: &Evaluator = unsafe { &*(&raw const *search.pos) };
            let ctrl: &GlobalControl = unsafe { &*(&raw const search.ctrl) };
            let executor: &mut Executor = unsafe { &mut *(&raw mut search.engine.executor) };
            let shared: &SharedData = unsafe { &*(&raw const search.engine.shared) };
            let local: &[SyncUnsafeCell<LocalData>] =
                unsafe { &*(&raw mut *search.engine.local as *const _) };

            let moves = search.moves_to_search();
            if moves.is_empty() {
                search.result = if pos.is_check() {
                    Pv::empty(Score::mated(zeroed())).into()
                } else {
                    Pv::empty(Score::drawn()).into()
                };

                return Poll::Ready(Some(search.result));
            }

            search.engine.shared.tt.age();
            search.execution = Some(executor.execute(move |idx| {
                let mut attention = Attention::default();
                let local_ctrl = if idx == 0 {
                    LocalControl::active(ctrl, &mut attention)
                } else {
                    LocalControl::passive(ctrl)
                };

                let local = unsafe { &mut *local.get_unchecked(idx).get() };
                let stack = Stack::new(pos.clone(), Pv::empty(Score::drawn()));
                for info in Searcher::new(local_ctrl, shared, local, stack).aw(&moves) {
                    if idx == 0 {
                        tx.unbounded_send(info).assume();
                    }
                }

                if idx == 0 {
                    ctrl.abort();
                }
            }));

            unsafe { Pin::new_unchecked(search).poll_next(ctx) }
        }

        bootstrap(this, ctx)
    }
}

/// A chess engine.
#[derive(Debug)]
pub struct Engine {
    executor: Executor,
    shared: SharedData,
    local: HugePages<LocalData>,
}

#[cfg(test)]
impl Arbitrary for Engine {
    type Parameters = ();
    type Strategy = BoxedStrategy<Self>;

    fn arbitrary_with((): Self::Parameters) -> Self::Strategy {
        any::<Options>()
            .prop_map(|o| Engine::with_options(&o))
            .boxed()
    }
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

impl Engine {
    /// Initializes the engine with the default [`Options`].
    pub fn new() -> Self {
        Self::with_options(&Options::default())
    }

    /// Initializes the engine with the given [`Options`].
    pub fn with_options(options: &Options) -> Self {
        Engine {
            executor: Executor::new(options.threads),
            local: HugePages::zeroed(options.threads.cast()),
            shared: SharedData {
                tt: TranspositionTable::new(options.hash),
                vt: ValueTable::new(options.hash),
                syzygy: Syzygy::new(&options.syzygy),
                overhead: options.overhead.into(),
                starting_material: f32x8::load_or_default(Params::piece_values_scaling(..))
                    .mul(f32x8::from_array([16.0, 4.0, 4.0, 4.0, 2.0, 2.0, 0.0, 0.0]))
                    .reduce_sum(),
            },
        }
    }

    /// Resets the hash size.
    pub fn set_hash(&mut self, hash: HashSize) {
        self.shared.tt.resize(hash);
        self.shared.vt.resize(hash);
    }

    /// Resets the thread count.
    pub fn set_threads(&mut self, threads: ThreadCount) {
        self.executor = Executor::new(threads);
        self.local.zeroed_in_place(threads.cast());
    }

    /// Resets the move overhead.
    pub fn set_overhead(&mut self, overhead: MoveOverhead) {
        self.shared.overhead = overhead.into();
    }

    /// Resets the Syzygy path.
    pub fn set_syzygy<I: IntoIterator<Item: AsRef<Path>>>(&mut self, paths: I) {
        self.shared.syzygy = Syzygy::new(paths);
    }

    /// Resets the engine state.
    pub fn reset(&mut self) {
        let local: &[SyncUnsafeCell<LocalData>] = unsafe { &*(&raw mut *self.local as *const _) };

        let vt: &[SyncUnsafeCell<MaybeUninit<u32>>] =
            unsafe { &*(&raw mut *self.shared.vt as *const _) };
        let tt: &[SyncUnsafeCell<MaybeUninit<u64>>] =
            unsafe { &*(&raw mut *self.shared.tt as *const _) };

        let vt_chunk_size = vt.len().div_ceil(local.len());
        let tt_chunk_size = tt.len().div_ceil(local.len());

        self.executor.execute(move |idx| unsafe {
            let offset = idx * vt_chunk_size;
            let len = vt.len().saturating_sub(offset).min(vt_chunk_size);
            let ptr = vt.as_ptr().add(offset) as *mut MaybeUninit<u32>;
            fill_zeroes(slice::from_raw_parts_mut(ptr, len));

            let offset = idx * tt_chunk_size;
            let len = tt.len().saturating_sub(offset).min(tt_chunk_size);
            let ptr = tt.as_ptr().add(offset) as *mut MaybeUninit<u64>;
            fill_zeroes(slice::from_raw_parts_mut(ptr, len));

            *local.get(idx).assume().get() = zeroed();
        });

        Nnue::populate();
        self.shared.tt.collapse();
        self.shared.vt.collapse();
        self.local.collapse();
    }

    /// Initiates a [`Search`].
    #[inline(always)]
    pub fn search<'p>(&mut self, pos: &'p Evaluator, limits: Limits) -> Search<'_, 'p> {
        Search::new(self, pos, limits)
    }

    /// Benches the engine.
    pub async fn bench(&mut self, limits: Limits) -> Stats {
        const FENS: &[&str] = &[
            "r3k2r/2pb1ppp/2pp1q2/p7/1nP1B3/1P2P3/P2N1PPP/R2QK2R w KQkq a6 0 14",
            "4rrk1/2p1b1p1/p1p3q1/4p3/2P2n1p/1P1NR2P/PB3PP1/3R1QK1 b - - 2 24",
            "r3qbrk/6p1/2b2pPp/p3pP1Q/PpPpP2P/3P1B2/2PB3K/R5R1 w - - 16 42",
            "6k1/1R3p2/6p1/2Bp3p/3P2q1/P7/1P2rQ1K/5R2 b - - 4 44",
            "8/8/1p2k1p1/3p3p/1p1P1P1P/1P2PK2/8/8 w - - 3 54",
            "7r/2p3k1/1p1p1qp1/1P1Bp3/p1P2r1P/P7/4R3/Q4RK1 w - - 0 36",
            "r1bq1rk1/pp2b1pp/n1pp1n2/3P1p2/2P1p3/2N1P2N/PP2BPPP/R1BQ1RK1 b - - 2 10",
            "3r3k/2r4p/1p1b3q/p4P2/P2Pp3/1B2P3/3BQ1RP/6K1 w - - 3 87",
            "2r4r/1p4k1/1Pnp4/3Qb1pq/8/4BpPp/5P2/2RR1BK1 w - - 0 42",
            "4q1bk/6b1/7p/p1p4p/PNPpP2P/KN4P1/3Q4/4R3 b - - 0 37",
            "2q3r1/1r2pk2/pp3pp1/2pP3p/P1Pb1BbP/1P4Q1/R3NPP1/4R1K1 w - - 2 34",
            "1r2r2k/1b4q1/pp5p/2pPp1p1/P3Pn2/1P1B1Q1P/2R3P1/4BR1K b - - 1 37",
            "r3kbbr/pp1n1p1P/3ppnp1/q5N1/1P1pP3/P1N1B3/2P1QP2/R3KB1R b KQkq b3 0 17",
            "8/6pk/2b1Rp2/3r4/1R1B2PP/P5K1/8/2r5 b - - 16 42",
            "1r4k1/4ppb1/2n1b1qp/pB4p1/1n1BP1P1/7P/2PNQPK1/3RN3 w - - 8 29",
            "8/p2B4/PkP5/4p1pK/4Pb1p/5P2/8/8 w - - 29 68",
            "3r4/ppq1ppkp/4bnp1/2pN4/2P1P3/1P4P1/PQ3PBP/R4K2 b - - 2 20",
            "5rr1/4n2k/4q2P/P1P2n2/3B1p2/4pP2/2N1P3/1RR1K2Q w - - 1 49",
            "1r5k/2pq2p1/3p3p/p1pP4/4QP2/PP1R3P/6PK/8 w - - 1 51",
            "q5k1/5ppp/1r3bn1/1B6/P1N2P2/BQ2P1P1/5K1P/8 b - - 2 34",
            "r1b2k1r/5n2/p4q2/1ppn1Pp1/3pp1p1/NP2P3/P1PPBK2/1RQN2R1 w - - 0 22",
            "r1bqk2r/pppp1ppp/5n2/4b3/4P3/P1N5/1PP2PPP/R1BQKB1R w KQkq - 0 5",
            "r1bqr1k1/pp1p1ppp/2p5/8/3N1Q2/P2BB3/1PP2PPP/R3K2n b Q - 1 12",
            "r1bq2k1/p4r1p/1pp2pp1/3p4/1P1B3Q/P2B1N2/2P3PP/4R1K1 b - - 2 19",
            "r4qk1/6r1/1p4p1/2ppBbN1/1p5Q/P7/2P3PP/5RK1 w - - 2 25",
            "r7/6k1/1p6/2pp1p2/7Q/8/p1P2K1P/8 w - - 0 32",
            "r3k2r/ppp1pp1p/2nqb1pn/3p4/4P3/2PP4/PP1NBPPP/R2QK1NR w KQkq - 1 5",
            "3r1rk1/1pp1pn1p/p1n1q1p1/3p4/Q3P3/2P5/PP1NBPPP/4RRK1 w - - 0 12",
            "5rk1/1pp1pn1p/p3Brp1/8/1n6/5N2/PP3PPP/2R2RK1 w - - 2 20",
            "8/1p2pk1p/p1p1r1p1/3n4/8/5R2/PP3PPP/4R1K1 b - - 3 27",
            "8/4pk2/1p1r2p1/p1p4p/Pn5P/3R4/1P3PP1/4RK2 w - - 1 33",
            "8/5k2/1pnrp1p1/p1p4p/P6P/4R1PK/1P3P2/4R3 b - - 1 38",
            "8/8/1p1kp1p1/p1pr1n1p/P6P/1R4P1/1P3PK1/1R6 b - - 15 45",
            "8/8/1p1k2p1/p1prp2p/P2n3P/6P1/1P1R1PK1/4R3 b - - 5 49",
            "8/8/1p4p1/p1p2k1p/P2npP1P/4K1P1/1P6/3R4 w - - 6 54",
            "8/8/1p4p1/p1p2k1p/P2n1P1P/4K1P1/1P6/6R1 b - - 6 59",
            "8/5k2/1p4p1/p1pK3p/P2n1P1P/6P1/1P6/4R3 b - - 14 63",
            "8/1R6/1p1K1kp1/p6p/P1p2P1P/6P1/1Pn5/8 w - - 0 67",
            "1rb1rn1k/p3q1bp/2p3p1/2p1p3/2P1P2N/PP1RQNP1/1B3P2/4R1K1 b - - 4 23",
            "4rrk1/pp1n1pp1/q5p1/P1pP4/2n3P1/7P/1P3PB1/R1BQ1RK1 w - - 3 22",
            "r2qr1k1/pb1nbppp/1pn1p3/2ppP3/3P4/2PB1NN1/PP3PPP/R1BQR1K1 w - - 4 12",
            "2r2k2/8/4P1R1/1p6/8/P4K1N/7b/2B5 b - - 0 55",
            "6k1/5pp1/8/2bKP2P/2P5/p4PNb/B7/8 b - - 1 44",
            "2rqr1k1/1p3p1p/p2p2p1/P1nPb3/2B1P3/5P2/1PQ2NPP/R1R4K w - - 3 25",
            "r1b2rk1/p1q1ppbp/6p1/2Q5/8/4BP2/PPP3PP/2KR1B1R b - - 2 14",
            "6r1/5k2/p1b1r2p/1pB1p1p1/1Pp3PP/2P1R1K1/2P2P2/3R4 w - - 1 36",
            "rnbqkb1r/pppppppp/5n2/8/2PP4/8/PP2PPPP/RNBQKBNR b KQkq c3 0 2",
            "2rr2k1/1p4bp/p1q1p1p1/4Pp1n/2PB4/1PN3P1/P3Q2P/2RR2K1 w - f6 0 20",
            "3br1k1/p1pn3p/1p3n2/5pNq/2P1p3/1PN3PP/P2Q1PB1/4R1K1 w - - 0 23",
            "2r2b2/5p2/5k2/p1r1pP2/P2pB3/1P3P2/K1P3R1/7R w - - 23 93",
        ];

        let mut stats = Stats::default();

        for fen in FENS {
            self.reset();
            let pos = Evaluator::from_str(fen).unwrap();

            let timer = Instant::now();
            let mut search = self.search(&pos, limits);
            let mut pinned = unsafe { Pin::new_unchecked(&mut search) };

            let mut info = None;
            while let i @ Some(_) = pinned.next().await {
                info = i;
            }

            stats.time += timer.elapsed();
            stats.nodes += info.map_or(0, |i| i.nodes);
            stats.tbhits += info.map_or(0, |i| i.tbhits);
            stats.hashfull += info.map_or(0.0, |i| i.hashfull / FENS.len().cast::<f32>());
            stats.depth = info.map_or_else(zeroed, |i| i.depth).max(stats.depth);
            stats.seldepth = info.map_or(0, |i| i.seldepth).max(stats.seldepth);
        }

        stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fmt::Debug, thread};
    use test_strategy::proptest;

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn tt_can_be_resized(s: HashSize, t: HashSize) {
        let mut tt = TranspositionTable::new(s);
        tt.resize(t);
        assert_eq!(tt.len(), TranspositionTable::new(t).len());
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn vt_can_be_resized(s: HashSize, t: HashSize) {
        let mut vt = ValueTable::new(s);
        vt.resize(t);
        assert_eq!(vt.len(), ValueTable::new(t).len());
    }

    #[proptest(cases = 1)]
    #[cfg_attr(miri, ignore)]
    fn ab_aborts_if_time_is_up(
        #[by_ref] mut e: Engine,
        #[filter(#pos.outcome().is_none())] pos: Evaluator,
        m: Move,
        o: Duration,
        #[filter(!#b.is_empty())] b: Range<Score>,
        d: Depth,
        s: Score,
        is_cut: bool,
    ) {
        let global = GlobalControl::new(&pos, Limits::time(Duration::ZERO), o);
        let mut attention = Attention::default();
        let ctrl = LocalControl::active(&global, &mut attention);
        let stack = Stack::new(pos, Pv::new(s, Line::singular(m)));
        let mut searcher = Searcher::new(ctrl, &e.shared, &mut e.local[0], stack);
        searcher.stack.attention = searcher.ctrl.attention(m);
        thread::sleep(Duration::from_millis(1));

        assert_eq!(
            searcher.ab::<true, 1>(d.cast(), b, is_cut),
            Err(Interrupted)
        );
    }

    #[proptest(cases = 1)]
    #[cfg_attr(miri, ignore)]
    fn ab_can_be_aborted_upon_request(
        mut e: Engine,
        #[filter(#pos.outcome().is_none())] pos: Evaluator,
        m: Move,
        o: Duration,
        #[filter(!#b.is_empty())] b: Range<Score>,
        d: Depth,
        s: Score,
        is_cut: bool,
    ) {
        let global = GlobalControl::new(&pos, Limits::none(), o);
        let mut attention = Attention::default();
        let ctrl = LocalControl::active(&global, &mut attention);
        let stack = Stack::new(pos, Pv::new(s, Line::singular(m)));
        let mut searcher = Searcher::new(ctrl, &e.shared, &mut e.local[0], stack);
        searcher.stack.attention = searcher.ctrl.attention(m);
        global.abort();

        assert_eq!(
            searcher.ab::<true, 1>(d.cast(), b, is_cut),
            Err(Interrupted)
        );
    }

    #[proptest(cases = 1)]
    #[cfg_attr(miri, ignore)]
    fn ab_returns_drawn_score_if_game_ends_in_one(
        mut e: Engine,
        #[filter(#pos.outcome().is_some_and(Outcome::is_draw))] pos: Evaluator,
        m: Move,
        o: Duration,
        #[filter(!#b.is_empty())] b: Range<Score>,
        d: Depth,
        s: Score,
        is_cut: bool,
    ) {
        let global = GlobalControl::new(&pos, Limits::none(), o);
        let mut attention = Attention::default();
        let ctrl = LocalControl::active(&global, &mut attention);
        let stack = Stack::new(pos, Pv::new(s, Line::singular(m)));
        let mut searcher = Searcher::new(ctrl, &e.shared, &mut e.local[0], stack);
        searcher.stack.attention = searcher.ctrl.attention(m);

        assert_eq!(
            searcher.ab::<true, 1>(d.cast(), b, is_cut),
            Ok(Pv::empty(Score::drawn()))
        );
    }

    #[proptest(cases = 1)]
    #[cfg_attr(miri, ignore)]
    fn ab_returns_lost_score_if_game_ends_in_checkmate(
        mut e: Engine,
        #[filter(#pos.is_checkmate() && #pos.ply() < Ply::upper())] pos: Evaluator,
        m: Move,
        o: Duration,
        #[filter(!#b.is_empty())] b: Range<Score>,
        d: Depth,
        s: Score,
        is_cut: bool,
    ) {
        let ply = pos.ply();
        let global = GlobalControl::new(&pos, Limits::none(), o);
        let mut attention = Attention::default();
        let ctrl = LocalControl::active(&global, &mut attention);
        let stack = Stack::new(pos, Pv::new(s, Line::singular(m)));
        let mut searcher = Searcher::new(ctrl, &e.shared, &mut e.local[0], stack);
        searcher.stack.attention = searcher.ctrl.attention(m);

        assert_eq!(
            searcher.ab::<true, 1>(d.cast(), b, is_cut),
            Ok(Pv::empty(Score::mated(ply)))
        );
    }

    #[proptest(cases = 1)]
    #[cfg_attr(miri, ignore)]
    fn aw_extends_time_to_find_some_pv(
        #[by_ref] mut e: Engine,
        #[filter(#pos.outcome().is_none())] pos: Position,
        o: Duration,
        s: Score,
    ) {
        let pos = Evaluator::new(pos);
        let global = GlobalControl::new(&pos, Limits::time(Duration::ZERO), o);
        let mut attention = Attention::default();
        let ctrl = LocalControl::active(&global, &mut attention);
        let stack = Stack::new(pos, Pv::empty(s));
        let mut searcher = Searcher::new(ctrl, &e.shared, &mut e.local[0], stack);
        let last = searcher.aw(&searcher.stack.pos.moves()).last();
        assert_ne!(last.and_then(|info| info.pv.head()), None);
    }

    #[proptest(cases = 1)]
    #[cfg_attr(miri, ignore)]
    fn aw_extends_depth_to_find_some_pv(
        mut e: Engine,
        #[filter(#pos.outcome().is_none())] pos: Position,
        o: Duration,
        s: Score,
    ) {
        let pos = Evaluator::new(pos);
        let global = GlobalControl::new(&pos, Limits::depth(Depth::lower()), o);
        let mut attention = Attention::default();
        let ctrl = LocalControl::active(&global, &mut attention);
        let stack = Stack::new(pos, Pv::empty(s));
        let mut searcher = Searcher::new(ctrl, &e.shared, &mut e.local[0], stack);
        let last = searcher.aw(&searcher.stack.pos.moves()).last();
        assert_ne!(last.and_then(|info| info.pv.head()), None);
    }

    #[proptest(cases = 1)]
    #[cfg_attr(miri, ignore)]
    fn aw_extends_nodes_to_find_some_pv(
        mut e: Engine,
        #[filter(#pos.outcome().is_none())] pos: Position,
        o: Duration,
        s: Score,
    ) {
        let pos = Evaluator::new(pos);
        let global = GlobalControl::new(&pos, Limits::nodes(0), o);
        let mut attention = Attention::default();
        let ctrl = LocalControl::active(&global, &mut attention);
        let stack = Stack::new(pos, Pv::empty(s));
        let mut searcher = Searcher::new(ctrl, &e.shared, &mut e.local[0], stack);
        let last = searcher.aw(&searcher.stack.pos.moves()).last();
        assert_ne!(last.and_then(|info| info.pv.head()), None);
    }
}
