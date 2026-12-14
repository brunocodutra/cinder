use crate::util::{Int, IntRepr, Num, NumRepr};
use std::{hint::unreachable_unchecked, mem::transmute_copy, ops::*};

/// Trait for types that can be represented by a int range of primitive floats.
///
/// # Safety
///
/// * Must never be `NaN`.
/// * Must only be implemented for types that can be safely transmuted to and from [`Num::Repr`].
pub unsafe trait Float: Num
where
    Self::Repr: FloatRepr,
{
    /// Converts to an [`Int`] with truncation.
    #[inline(always)]
    fn truncate<N: Int<Repr: IntRepr>>(self) -> N {
        self.get().truncate()
    }
}

/// Marker trait for primitive floats.
pub trait FloatRepr:
    NumRepr
    + Float<Repr = Self>
    + PartialEq
    + PartialOrd
    + Neg<Output = Self>
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + SubAssign
    + Mul<Output = Self>
    + MulAssign
    + Div<Output = Self>
    + DivAssign
{
    /// Fused multiply-add.
    fn fma(self, a: Self, b: Self) -> Self;

    /// Linearly interpolates between `a` and `b`.
    ///
    /// When `self` is 0, returns `a`. When `self` is 1, returns `b`.
    fn lerp(self, a: Self, b: Self) -> Self;

    /// The logistic sigmoid function.
    fn sigmoid(self) -> Self;
}

macro_rules! impl_float_repr_for {
    ($f: ty) => {
        impl NumRepr for $f {
            const IS_FLOAT: bool = true;
            const IS_SIGNED: bool = true;
        }

        unsafe impl Num for $f {
            type Repr = $f;

            const MIN: Self::Repr = <$f>::NEG_INFINITY;
            const MAX: Self::Repr = <$f>::INFINITY;

            #[inline(always)]
            fn clip(self, min: Self, max: Self) -> Self {
                debug_assert!(min <= max);
                <$f>::clamp(self, min, max)
            }

            #[inline(always)]
            fn cast<N: NumRepr>(self) -> N {
                if N::IS_FLOAT {
                    match size_of::<N>() {
                        4 => unsafe { transmute_copy(&(self as f32)) },
                        8 => unsafe { transmute_copy(&(self as f64)) },
                        _ => unsafe { unreachable_unchecked() },
                    }
                } else if N::IS_SIGNED {
                    match size_of::<N>() {
                        1 => unsafe { transmute_copy(&(self as i8)) },
                        2 => unsafe { transmute_copy(&(self as i16)) },
                        4 => unsafe { transmute_copy(&(self as i32)) },
                        8 => unsafe { transmute_copy(&(self as i64)) },
                        16 => unsafe { transmute_copy(&(self as i128)) },
                        _ => unsafe { unreachable_unchecked() },
                    }
                } else {
                    match size_of::<N>() {
                        1 => unsafe { transmute_copy(&(self as u8)) },
                        2 => unsafe { transmute_copy(&(self as u16)) },
                        4 => unsafe { transmute_copy(&(self as u32)) },
                        8 => unsafe { transmute_copy(&(self as u64)) },
                        16 => unsafe { transmute_copy(&(self as u128)) },
                        _ => unsafe { unreachable_unchecked() },
                    }
                }
            }

            #[inline(always)]
            fn convert<N: Num<Repr: NumRepr>>(self) -> Option<N> {
                let f = self.cast();

                #[expect(clippy::float_cmp)]
                if (N::MIN..=N::MAX).contains(&f) && f.cast::<Self>() == self {
                    Some(N::new(f))
                } else {
                    None
                }
            }

            #[inline(always)]
            fn saturate<N: Num<Repr: NumRepr>>(self) -> N {
                if N::Repr::IS_FLOAT {
                    if (<N::Repr as Num>::MIN, <N::Repr as Num>::MAX) == (N::MIN, N::MAX) {
                        N::new(self.cast())
                    } else {
                        N::new(self.cast::<N::Repr>().clip(N::MIN, N::MAX))
                    }
                } else {
                    let min = N::MIN.cast::<Self>();
                    let max = N::MAX.cast::<Self>();
                    if min.cast::<f64>() <= N::MIN.cast::<f64>() - 0.5
                        || max.cast::<f64>() >= N::MAX.cast::<f64>() + 0.5
                    {
                        let rounded = self.round_ties_even();
                        if (<N::Repr as Num>::MIN, <N::Repr as Num>::MAX) != (N::MIN, N::MAX)
                            && (min.cast::<N::Repr>(), max.cast::<N::Repr>()) == (N::MIN, N::MAX)
                        {
                            N::new(rounded.clip(min, max).cast())
                        } else {
                            N::new(rounded.cast::<N::Repr>().clip(N::MIN, N::MAX))
                        }
                    } else {
                        let clipped = self.clip(min, max).round_ties_even();

                        if N::Repr::IS_SIGNED {
                            match size_of::<N::Repr>() {
                                1 => unsafe { N::new(clipped.to_int_unchecked::<i8>().cast()) },
                                2 => unsafe { N::new(clipped.to_int_unchecked::<i16>().cast()) },
                                4 => unsafe { N::new(clipped.to_int_unchecked::<i32>().cast()) },
                                8 => unsafe { N::new(clipped.to_int_unchecked::<i64>().cast()) },
                                16 => unsafe { N::new(clipped.to_int_unchecked::<i128>().cast()) },
                                _ => unsafe { unreachable_unchecked() },
                            }
                        } else {
                            match size_of::<N::Repr>() {
                                1 => unsafe { N::new(clipped.to_int_unchecked::<u8>().cast()) },
                                2 => unsafe { N::new(clipped.to_int_unchecked::<u16>().cast()) },
                                4 => unsafe { N::new(clipped.to_int_unchecked::<u32>().cast()) },
                                8 => unsafe { N::new(clipped.to_int_unchecked::<u64>().cast()) },
                                16 => unsafe { N::new(clipped.to_int_unchecked::<u128>().cast()) },
                                _ => unsafe { unreachable_unchecked() },
                            }
                        }
                    }
                }
            }
        }

        impl FloatRepr for $f {
            #[inline(always)]
            fn fma(self, a: Self, b: Self) -> Self {
                self.algebraic_mul(a).algebraic_add(b)
            }

            #[inline(always)]
            fn lerp(self, a: Self, b: Self) -> Self {
                self.fma(b.algebraic_sub(a), a)
            }

            #[inline(always)]
            fn sigmoid(self) -> Self {
                if self >= 0.0 {
                    (<$f>::exp(-self).algebraic_add(1.0)).recip()
                } else {
                    let exp = <$f>::exp(self);
                    exp.algebraic_div(exp.algebraic_add(1.0))
                }
            }
        }

        unsafe impl Float for $f {
            #[inline(always)]
            fn truncate<N: Int<Repr: IntRepr>>(self) -> N {
                let min = N::MIN.cast::<Self>();
                let max = N::MAX.cast::<Self>();
                if min.cast::<f64>() <= N::MIN.cast::<f64>() - 1.0
                    || max.cast::<f64>() >= N::MAX.cast::<f64>() + 1.0
                {
                    N::new(self.cast::<N::Repr>().clip(N::MIN, N::MAX))
                } else {
                    let clipped = self.clip(min, max);

                    if N::Repr::IS_SIGNED {
                        match size_of::<N::Repr>() {
                            1 => N::new(unsafe { clipped.to_int_unchecked::<i8>() }.cast()),
                            2 => N::new(unsafe { clipped.to_int_unchecked::<i16>() }.cast()),
                            4 => N::new(unsafe { clipped.to_int_unchecked::<i32>() }.cast()),
                            8 => N::new(unsafe { clipped.to_int_unchecked::<i64>() }.cast()),
                            16 => N::new(unsafe { clipped.to_int_unchecked::<i128>() }.cast()),
                            _ => unsafe { unreachable_unchecked() },
                        }
                    } else {
                        match size_of::<N::Repr>() {
                            1 => N::new(unsafe { clipped.to_int_unchecked::<u8>() }.cast()),
                            2 => N::new(unsafe { clipped.to_int_unchecked::<u16>() }.cast()),
                            4 => N::new(unsafe { clipped.to_int_unchecked::<u32>() }.cast()),
                            8 => N::new(unsafe { clipped.to_int_unchecked::<u64>() }.cast()),
                            16 => N::new(unsafe { clipped.to_int_unchecked::<u128>() }.cast()),
                            _ => unsafe { unreachable_unchecked() },
                        }
                    }
                }
            }
        }
    };
}

impl_float_repr_for!(f32);
impl_float_repr_for!(f64);

#[cfg(test)]
mod tests {
    use super::*;
    use test_strategy::{Arbitrary, proptest};

    #[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Arbitrary)]
    #[repr(transparent)]
    struct Unit(#[strategy(Self::MIN..=Self::MAX)] <Unit as Num>::Repr);

    unsafe impl Num for Unit {
        type Repr = f64;
        const MIN: Self::Repr = -1.0;
        const MAX: Self::Repr = 1.0;
    }

    unsafe impl Float for Unit {}

    #[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
    #[repr(transparent)]
    struct Percent(<Percent as Num>::Repr);

    unsafe impl Num for Percent {
        type Repr = i8;
        const MIN: Self::Repr = -100;
        const MAX: Self::Repr = 100;
    }

    unsafe impl Int for Percent {}

    #[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
    #[repr(transparent)]
    struct Nonnegative(<Nonnegative as Num>::Repr);

    unsafe impl Num for Nonnegative {
        type Repr = i64;
        const MIN: Self::Repr = 0;
        const MAX: Self::Repr = i64::MAX;
    }

    unsafe impl Int for Nonnegative {}

    #[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
    #[repr(transparent)]
    struct Signed64(<Signed64 as Num>::Repr);

    unsafe impl Num for Signed64 {
        type Repr = i64;
        const MIN: Self::Repr = -100;
        const MAX: Self::Repr = 100;
    }

    unsafe impl Int for Signed64 {}

    #[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
    #[repr(transparent)]
    struct Unsigned64(<Unsigned64 as Num>::Repr);

    unsafe impl Num for Unsigned64 {
        type Repr = u64;
        const MIN: Self::Repr = 0;
        const MAX: Self::Repr = 100;
    }

    unsafe impl Int for Unsigned64 {}

    #[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
    #[repr(transparent)]
    struct Signed128(<Signed128 as Num>::Repr);

    unsafe impl Num for Signed128 {
        type Repr = i128;
        const MIN: Self::Repr = -100;
        const MAX: Self::Repr = 100;
    }

    unsafe impl Int for Signed128 {}

    #[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
    #[repr(transparent)]
    struct Unsigned128(<Unsigned128 as Num>::Repr);

    unsafe impl Num for Unsigned128 {
        type Repr = u128;
        const MIN: Self::Repr = 0;
        const MAX: Self::Repr = 100;
    }

    unsafe impl Int for Unsigned128 {}

    #[proptest]
    fn float_can_be_cast_from_repr(#[strategy(Unit::MIN..Unit::MAX)] f: f64) {
        assert_eq!(Unit::new(f).get(), f);
    }

    #[proptest]
    fn float_can_be_cast_to_repr(f: Unit) {
        assert_eq!(Unit::new(f.get()), f);
    }

    #[proptest]
    fn float_can_be_cast_to_float(f: Unit) {
        assert_eq!(f.cast::<f32>(), f.get() as f32);
    }

    #[proptest]
    fn float_can_be_cast_to_int(f: Unit) {
        assert_eq!(f.cast::<i8>(), f.get() as i8);
    }

    #[proptest]
    fn float_can_be_truncated_to_int(f: Unit) {
        assert_eq!(f.truncate::<i8>(), f.get() as i8);
    }

    #[proptest]
    #[expect(clippy::float_cmp)]
    fn float_is_eq_by_repr(a: Unit, b: Unit) {
        assert_eq!(a == b, a.get() == b.get());
    }

    #[proptest]
    fn float_is_ord_by_repr(a: Unit, b: Unit) {
        assert_eq!(a < b, a.get() < b.get());
    }

    #[proptest]
    fn primitive_can_be_cast(f: f64) {
        assert_eq!(f.cast::<u8>(), f as u8);
        assert_eq!(f.cast::<u16>(), f as u16);
        assert_eq!(f.cast::<u32>(), f as u32);
        assert_eq!(f.cast::<u64>(), f as u64);
        assert_eq!(f.cast::<u128>(), f as u128);

        assert_eq!(f.cast::<i8>(), f as i8);
        assert_eq!(f.cast::<i16>(), f as i16);
        assert_eq!(f.cast::<i32>(), f as i32);
        assert_eq!(f.cast::<i64>(), f as i64);
        assert_eq!(f.cast::<i128>(), f as i128);

        assert_eq!(f.cast::<f32>(), f as f32);
        assert_eq!(f.cast::<f64>(), f);
    }

    #[proptest]
    #[expect(clippy::float_cmp)]
    fn primitive_can_be_converted(#[strategy(i32::MIN as f64..=i32::MAX as f64)] f: f64) {
        assert_eq!(
            f.convert::<u32>(),
            (f == f as u32 as f64).then_some(f as u32)
        );

        assert_eq!(
            f.convert::<i32>(),
            (f == f as i32 as f64).then_some(f as i32)
        );

        assert_eq!(
            f.convert::<f32>(),
            (f == f as f32 as f64).then_some(f as f32)
        );

        assert_eq!(
            f.convert::<Unit>(),
            (Unit::MIN..=Unit::MAX).contains(&f).then(|| Unit::new(f))
        );
    }

    #[proptest]
    fn primitive_can_be_converted_with_saturation(#[filter(!#f.is_nan())] f: f64) {
        assert_eq!(f.saturate::<u8>(), f.round_ties_even() as u8);
        assert_eq!(f.saturate::<u16>(), f.round_ties_even() as u16);
        assert_eq!(f.saturate::<u32>(), f.round_ties_even() as u32);
        assert_eq!(f.saturate::<u64>(), f.round_ties_even() as u64);
        assert_eq!(f.saturate::<u128>(), f.round_ties_even() as u128);

        assert_eq!(f.saturate::<i8>(), f.round_ties_even() as i8);
        assert_eq!(f.saturate::<i16>(), f.round_ties_even() as i16);
        assert_eq!(f.saturate::<i32>(), f.round_ties_even() as i32);
        assert_eq!(f.saturate::<i64>(), f.round_ties_even() as i64);
        assert_eq!(f.saturate::<i128>(), f.round_ties_even() as i128);

        assert_eq!(f.saturate::<f32>(), f as f32);
        assert_eq!(f.saturate::<f64>(), f);

        assert_eq!(
            f.saturate::<Unit>(),
            Unit::new(f.clamp(Unit::MIN, Unit::MAX))
        );

        assert_eq!(
            f.saturate::<Percent>(),
            Percent::new(
                f.round_ties_even()
                    .clamp(Percent::MIN as f64, Percent::MAX as f64) as i8
            )
        );

        assert_eq!(
            f.saturate::<Nonnegative>(),
            Nonnegative::new(
                f.round_ties_even()
                    .clamp(Nonnegative::MIN as f64, Nonnegative::MAX as f64) as i64
            )
        );

        assert_eq!(
            f.saturate::<Signed64>(),
            Signed64::new(
                f.round_ties_even()
                    .clamp(Signed64::MIN as f64, Signed64::MAX as f64) as i64
            )
        );

        assert_eq!(
            f.saturate::<Unsigned64>(),
            Unsigned64::new(
                f.round_ties_even()
                    .clamp(Unsigned64::MIN as f64, Unsigned64::MAX as f64) as u64
            )
        );

        assert_eq!(
            f.saturate::<Signed128>(),
            Signed128::new(
                f.round_ties_even()
                    .clamp(Signed128::MIN as f64, Signed128::MAX as f64) as i128
            )
        );

        assert_eq!(
            f.saturate::<Unsigned128>(),
            Unsigned128::new(
                f.round_ties_even()
                    .clamp(Unsigned128::MIN as f64, Unsigned128::MAX as f64)
                    as u128
            )
        );
    }

    #[proptest]
    fn primitive_can_be_truncated(#[filter(!#f.is_nan())] f: f64) {
        assert_eq!(f.truncate::<u8>(), f as u8);
        assert_eq!(f.truncate::<u16>(), f as u16);
        assert_eq!(f.truncate::<u32>(), f as u32);
        assert_eq!(f.truncate::<u64>(), f as u64);
        assert_eq!(f.truncate::<u128>(), f as u128);

        assert_eq!(f.truncate::<i8>(), f as i8);
        assert_eq!(f.truncate::<i16>(), f as i16);
        assert_eq!(f.truncate::<i32>(), f as i32);
        assert_eq!(f.truncate::<i64>(), f as i64);
        assert_eq!(f.truncate::<i128>(), f as i128);

        assert_eq!(
            f.truncate::<Percent>(),
            Percent::new(f.clip(Percent::MIN as f64, Percent::MAX as f64) as i8)
        );

        assert_eq!(
            f.truncate::<Nonnegative>(),
            Nonnegative::new(f.clip(Nonnegative::MIN as f64, Nonnegative::MAX as f64) as i64)
        );

        assert_eq!(
            f.truncate::<Signed64>(),
            Signed64::new(f.clip(Signed64::MIN as f64, Signed64::MAX as f64) as i64)
        );

        assert_eq!(
            f.truncate::<Unsigned64>(),
            Unsigned64::new(f.clip(Unsigned64::MIN as f64, Unsigned64::MAX as f64) as u64)
        );

        assert_eq!(
            f.truncate::<Signed128>(),
            Signed128::new(f.clip(Signed128::MIN as f64, Signed128::MAX as f64) as i128)
        );

        assert_eq!(
            f.truncate::<Unsigned128>(),
            Unsigned128::new(f.clip(Unsigned128::MIN as f64, Unsigned128::MAX as f64) as u128)
        );
    }
}
