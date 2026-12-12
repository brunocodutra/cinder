use crate::chess::{Color, PieceTo, Position};
use crate::search::{Graviton, MoveContext, Stat, Statistics};
use crate::util::{Binary, Bits, Num, Unsigned};
use bytemuck::{Zeroable, zeroed};
use derive_more::with_trait::Debug;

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

/// Learned corrections to evaluation relative to a [`Move`] in piece-to form.
#[derive(Debug, Zeroable)]
#[debug("PieceToCorrection")]
pub struct PieceToCorrection(PieceTo<Graviton>);

impl Default for PieceToCorrection {
    #[inline(always)]
    fn default() -> Self {
        zeroed()
    }
}

impl Statistics<MoveContext> for PieceToCorrection {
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

/// Learned corrections to evaluation relative to historical move pairs.
#[derive(Debug, Zeroable)]
#[debug("ContinuationCorrection")]
pub struct ContinuationCorrection(PieceTo<PieceToCorrection>);

impl Default for ContinuationCorrection {
    #[inline(always)]
    fn default() -> Self {
        zeroed()
    }
}

impl ContinuationCorrection {
    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    pub fn get(&mut self, ctx: MoveContext) -> &mut PieceToCorrection {
        &mut self.0[ctx.piece][ctx.whither]
    }
}
