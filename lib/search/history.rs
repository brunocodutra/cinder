use crate::chess::{Butterfly, Color, Move, Piece, PieceTo, Position, Role, Square};
use crate::search::{Graviton, Stat, Statistics};
use crate::util::{Assume, Binary, Bits, Num, Unsigned};
use bytemuck::{Zeroable, zeroed};
use derive_more::with_trait::{Debug, Deref};
use std::cell::SyncUnsafeCell;
use std::ptr::{NonNull, addr_of_mut};

/// Context about a [`Position`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PositionContext {
    pub turn: Color,
    pub is_check: bool,
}

impl PositionContext {
    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    pub fn new(pos: &Position) -> Self {
        PositionContext {
            turn: pos.turn(),
            is_check: pos.is_check(),
        }
    }
}

/// Context about a [`Move`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deref)]
pub struct MoveContext {
    #[deref]
    pos: PositionContext,
    pub piece: Piece,
    pub whence: Square,
    pub whither: Square,
    pub whence_is_attacked: bool,
    pub whither_is_attacked: bool,
    pub is_quiet: bool,
    pub victim: Role,
}

impl MoveContext {
    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    pub fn new(ctx: PositionContext, pos: &Position, m: Move) -> Self {
        let (wc, wt) = (m.whence(), m.whither());
        let piece = pos[wc].piece().assume();

        MoveContext {
            pos: ctx,
            piece,
            whence: wc,
            whither: wt,
            whence_is_attacked: !pos.attackers(wc).is_empty(),
            whither_is_attacked: !pos.attackers(wt).is_empty(),
            is_quiet: m.is_quiet(),
            victim: if m.is_capture() {
                pos[wt].role().unwrap_or(Role::Pawn)
            } else {
                Role::King
            },
        }
    }
}

/// Historical statistics about a [`Move`] in butterfly form.
#[derive(Debug, Zeroable)]
#[debug("ButterflyHistory")]
#[expect(clippy::type_complexity)]
pub struct ButterflyHistory([[[Butterfly<[[Graviton; 2]; 2]>; 2]; 2]; 2]);

impl Default for ButterflyHistory {
    #[inline(always)]
    fn default() -> Self {
        zeroed()
    }
}

impl ButterflyHistory {
    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn get_ref(&self, ctx: MoveContext) -> &Graviton {
        &self.0[ctx.turn][ctx.is_check as usize][ctx.is_quiet as usize][ctx.whence][ctx.whither]
            [ctx.whence_is_attacked as usize][ctx.whither_is_attacked as usize]
    }

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn get_mut(&mut self, ctx: MoveContext) -> &mut Graviton {
        &mut self.0[ctx.turn][ctx.is_check as usize][ctx.is_quiet as usize][ctx.whence][ctx.whither]
            [ctx.whence_is_attacked as usize][ctx.whither_is_attacked as usize]
    }
}

impl Statistics<MoveContext> for ButterflyHistory {
    type Stat = Graviton;

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn get(&self, ctx: MoveContext) -> <Self::Stat as Stat>::Value {
        self.get_ref(ctx).get()
    }

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn update(&mut self, ctx: MoveContext, delta: <Self::Stat as Stat>::Value) {
        self.get_mut(ctx).update(delta);
    }
}

/// Historical statistics about a [`Move`] in piece-to form.
#[derive(Debug, Zeroable)]
#[debug("PieceToHistory")]
pub struct PieceToHistory(PieceTo<Graviton>);

impl Default for PieceToHistory {
    #[inline(always)]
    fn default() -> Self {
        zeroed()
    }
}

impl Statistics<MoveContext> for PieceToHistory {
    type Stat = Graviton;

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn get(&self, ctx: MoveContext) -> <Self::Stat as Stat>::Value {
        self.0[ctx.piece][ctx.whither].get()
    }

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn update(&mut self, ctx: MoveContext, delta: <Self::Stat as Stat>::Value) {
        self.0[ctx.piece][ctx.whither].update(delta);
    }
}

/// Historical statistics about noisy [`Move`]s in relation to their victims.
#[derive(Debug, Zeroable)]
#[debug("NoisyHistory")]
pub struct NoisyHistory([[[PieceToHistory; 2]; Role::LEN]; 2]);

impl Default for NoisyHistory {
    #[inline(always)]
    fn default() -> Self {
        zeroed()
    }
}

impl Statistics<MoveContext> for NoisyHistory {
    type Stat = Graviton;

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn get(&self, ctx: MoveContext) -> <Self::Stat as Stat>::Value {
        self.0[ctx.is_check as usize][ctx.victim][ctx.whither_is_attacked as usize].get(ctx)
    }

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn update(&mut self, ctx: MoveContext, delta: <Self::Stat as Stat>::Value) {
        self.0[ctx.is_check as usize][ctx.victim][ctx.whither_is_attacked as usize]
            .update(ctx, delta);
    }
}

/// Historical statistics about quiet [`Move`]s.
#[derive(Debug, Zeroable)]
#[debug("QuietHistory")]
pub struct QuietHistory([[PieceToHistory; 2]; 2]);

impl Default for QuietHistory {
    #[inline(always)]
    fn default() -> Self {
        zeroed()
    }
}

impl Statistics<MoveContext> for QuietHistory {
    type Stat = Graviton;

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn get(&self, ctx: MoveContext) -> <Self::Stat as Stat>::Value {
        self.0[ctx.is_check as usize][ctx.whither_is_attacked as usize].get(ctx)
    }

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn update(&mut self, ctx: MoveContext, delta: <Self::Stat as Stat>::Value) {
        self.0[ctx.is_check as usize][ctx.whither_is_attacked as usize].update(ctx, delta);
    }
}

/// Historical statistics about [`Move`] continuations.
#[derive(Debug)]
#[debug("ContinuationHistory")]
pub struct ContinuationHistory(SyncUnsafeCell<[PieceTo<[PieceToHistory; 2]>; 2]>);

unsafe impl Zeroable for ContinuationHistory {}

impl Default for ContinuationHistory {
    #[inline(always)]
    fn default() -> Self {
        Self(SyncUnsafeCell::new(zeroed()))
    }
}

impl ContinuationHistory {
    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    pub fn get(&self, ctx: MoveContext) -> NonNull<PieceToHistory> {
        unsafe {
            NonNull::new_unchecked(addr_of_mut!(
                (*self.0.get())[ctx.is_quiet as usize][ctx.piece as usize][ctx.whither as usize]
                    [ctx.whither_is_attacked as usize]
            ))
        }
    }
}

/// Learned corrections to evaluation relative to position structure.
#[derive(Debug, Zeroable)]
#[debug("Correction")]
pub struct Correction<const N: usize>([[Graviton; N]; 2]);

impl<const N: usize> Default for Correction<N> {
    #[inline(always)]
    fn default() -> Self {
        zeroed()
    }
}

/// Context about a [`Position`] for the purpose of correcting evaluations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CorrectionContext<T> {
    pub turn: Color,
    pub key: T,
}

impl<T> CorrectionContext<T> {
    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    pub fn new(pos: &Position, key: T) -> Self {
        CorrectionContext {
            turn: pos.turn(),
            key,
        }
    }
}

impl<T, U, const B: u32, const N: usize> Statistics<CorrectionContext<T>> for Correction<N>
where
    T: Binary<Bits = Bits<U, B>>,
    U: Unsigned,
{
    type Stat = Graviton;

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn get(&self, ctx: CorrectionContext<T>) -> <Self::Stat as Stat>::Value {
        const { assert!(N > 0) }
        const { assert!(N.is_power_of_two()) }
        const { assert!(N.trailing_zeros() <= B) }
        let idx = ctx.key.encode().slice(..N.trailing_zeros()).cast::<usize>();
        self.0[ctx.turn][idx].get()
    }

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn update(&mut self, ctx: CorrectionContext<T>, delta: <Self::Stat as Stat>::Value) {
        const { assert!(N > 0) }
        const { assert!(N.is_power_of_two()) }
        const { assert!(N.trailing_zeros() <= B) }
        let idx = ctx.key.encode().slice(..N.trailing_zeros()).cast::<usize>();
        self.0[ctx.turn][idx].update(delta);
    }
}

/// Learned corrections to evaluation relative to historical move pairs.
#[derive(Debug)]
#[debug("ContinuationCorrection")]
pub struct ContinuationCorrection(SyncUnsafeCell<[[[[PieceToHistory; 2]; 64]; 6]; 2]>);

unsafe impl Zeroable for ContinuationCorrection {}

impl Default for ContinuationCorrection {
    #[inline(always)]
    fn default() -> Self {
        Self(SyncUnsafeCell::new(zeroed()))
    }
}

impl ContinuationCorrection {
    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    pub fn get(&self, ctx: MoveContext) -> NonNull<PieceToHistory> {
        unsafe {
            NonNull::new_unchecked(addr_of_mut!(
                (*self.0.get())[ctx.is_check as usize][ctx.piece.role() as usize]
                    [ctx.whither as usize][ctx.whither_is_attacked as usize]
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuation_history_get_preserves_pointer() {
        let pos = Position::default();
        let history = ContinuationHistory::default();
        let m = *pos.moves().iter().next().unwrap();
        let ctx = MoveContext::new(PositionContext::new(&pos), &pos, m);
        let ptr = history.get(ctx);
        history.get(ctx);
        unsafe { ptr.as_ptr().read() };
    }

    #[test]
    fn continuation_correction_get_preserves_pointer() {
        let pos = Position::default();
        let correction = ContinuationCorrection::default();
        let m = *pos.moves().iter().next().unwrap();
        let ctx = MoveContext::new(PositionContext::new(&pos), &pos, m);
        let ptr = correction.get(ctx);
        correction.get(ctx);
        unsafe { ptr.as_ptr().read() };
    }
}
