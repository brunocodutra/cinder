use crate::util::{Num, NumRepr};
use bytemuck::zeroed;
use std::{cmp::Ordering, hint::unreachable_unchecked, iter::FusedIterator, mem::transmute_copy};
use std::{num::*, ops::*};

/// Trait for types that represent a contiguous range of integers.
///
/// # Safety
///
/// Must only be implemented for types that can be safely transmuted to and from [`Num::Repr`].
pub const unsafe trait Int: [const] Num
where
    Self::Repr: [const] IntRepr,
{
    /// An iterator over all values in the range [`Num::MIN`]..=[`Num::MAX`].
    #[inline(always)]
    fn iter() -> Ints<Self> {
        Ints::new()
    }
}

#[derive(Debug)]
pub struct Ints<I: Int<Repr: IntRepr>> {
    start: I::Repr,
    end: I::Repr,
    is_empty: bool,
}

const impl<I: [const] Int<Repr: [const] IntRepr>> Default for Ints<I> {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

const impl<I: [const] Int<Repr: [const] IntRepr>> Ints<I> {
    #[inline(always)]
    pub fn new() -> Self {
        Self {
            start: I::MIN,
            end: I::MAX,
            is_empty: false,
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        if I::MAX < <I::Repr as Num>::MAX {
            (self.end.cast::<isize>() - self.start.cast::<isize>() + 1).cast()
        } else {
            let len = (self.end.cast::<isize>() - self.start.cast::<isize>() + 1).cast::<usize>();
            let mask = (self.is_empty as usize).wrapping_neg();
            len & !mask
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        if I::MAX < <I::Repr as Num>::MAX {
            self.start > self.end
        } else {
            self.is_empty
        }
    }
}

const impl<I: [const] Int<Repr: [const] IntRepr>> Iterator for Ints<I> {
    type Item = I;

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        if self.is_empty() {
            None
        } else {
            let next = I::new(self.start);

            if I::MAX < <I::Repr as Num>::MAX || self.start != self.end {
                self.start += ones::<u8>(1).cast();
            } else {
                self.is_empty = true;
            }

            Some(next)
        }
    }

    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.len();
        (len, Some(len))
    }
}

const impl<I: [const] Int<Repr: [const] IntRepr>> DoubleEndedIterator for Ints<I> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.is_empty() {
            None
        } else {
            let next = I::new(self.end);

            if self.start != self.end {
                self.end -= ones::<u8>(1).cast();
            } else if I::MAX < <I::Repr as Num>::MAX {
                self.start += ones::<u8>(1).cast();
            } else {
                self.is_empty = true;
            }

            Some(next)
        }
    }
}

impl<I: Int<Repr: IntRepr>> ExactSizeIterator for Ints<I> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.len()
    }
}

impl<I: Int<Repr: IntRepr>> FusedIterator for Ints<I> {}

#[inline(always)]
pub const fn ones<U: [const] Unsigned>(n: u32) -> U {
    if n >= U::BITS {
        U::MAX
    } else {
        let one = 1.cast::<U>();
        (one << n) - 1.cast::<U>()
    }
}

/// Marker trait for primitive integers.
pub const trait IntRepr:
    [const] NumRepr
    + [const] Int<Repr = Self>
    + [const] Eq
    + [const] PartialEq
    + [const] Ord
    + [const] PartialOrd
    + [const] Add<Output = Self>
    + [const] AddAssign
    + [const] Sub<Output = Self>
    + [const] SubAssign
    + [const] Mul<Output = Self>
    + [const] MulAssign
    + [const] Div<Output = Self>
    + [const] DivAssign
    + [const] BitAnd<Output = Self>
    + [const] BitAndAssign
    + [const] BitOr<Output = Self>
    + [const] BitOrAssign
    + [const] BitXor<Output = Self>
    + [const] BitXorAssign
    + [const] Shl<u32, Output = Self>
    + [const] ShlAssign
    + [const] Shr<u32, Output = Self>
    + [const] ShrAssign
    + [const] Not<Output = Self>
{
    /// This primitive's size in number of bits.
    const BITS: u32;

    fn count_ones(self) -> u32;

    fn leading_zeros(self) -> u32;
    fn trailing_zeros(self) -> u32;

    fn wrapping_add(self, rhs: Self) -> Self;
    fn wrapping_sub(self, rhs: Self) -> Self;
}

/// Marker trait for signed primitive integers.
pub const trait Signed: [const] IntRepr {}

/// Marker trait for unsigned primitive integers.
pub const trait Unsigned: [const] IntRepr {}

const unsafe impl<I: [const] IntRepr> Num for Saturating<I> {
    type Repr = I;
    const MIN: Self::Repr = I::MIN;
    const MAX: Self::Repr = I::MAX;
}

const unsafe impl<I: [const] IntRepr> Int for Saturating<I> {}

const unsafe impl Num for bool {
    type Repr = u8;
    const MIN: Self::Repr = 0x00;
    const MAX: Self::Repr = 0x01;
}

const unsafe impl Int for bool {}

const unsafe impl Num for Ordering {
    type Repr = i8;
    const MIN: Self::Repr = Ordering::Less as i8;
    const MAX: Self::Repr = Ordering::Greater as i8;
}

const unsafe impl Int for Ordering {}

macro_rules! impl_int_for_non_zero {
    ($nz: ty, $repr: ty) => {
        const unsafe impl Num for $nz {
            type Repr = $repr;
            const MIN: Self::Repr = <$nz>::MIN.get();
            const MAX: Self::Repr = <$nz>::MAX.get();
        }

        const unsafe impl Int for $nz {}
    };
}

impl_int_for_non_zero!(NonZeroU8, u8);
impl_int_for_non_zero!(NonZeroI8, i8);
impl_int_for_non_zero!(NonZeroU16, u16);
impl_int_for_non_zero!(NonZeroI16, i16);
impl_int_for_non_zero!(NonZeroU32, u32);
impl_int_for_non_zero!(NonZeroI32, i32);
impl_int_for_non_zero!(NonZeroU64, u64);
impl_int_for_non_zero!(NonZeroI64, i64);
impl_int_for_non_zero!(NonZeroU128, u128);
impl_int_for_non_zero!(NonZeroI128, i128);
impl_int_for_non_zero!(NonZeroUsize, usize);
impl_int_for_non_zero!(NonZeroIsize, isize);

macro_rules! impl_num_for {
    ($i: ty) => {
        const unsafe impl Num for $i {
            type Repr = $i;

            const MIN: Self::Repr = <$i>::MIN;
            const MAX: Self::Repr = <$i>::MAX;

            #[inline(always)]
            fn clip(self, min: Self, max: Self) -> Self {
                debug_assert!(min <= max);
                self.max(min).min(max)
            }

            #[inline(always)]
            fn cast<N: NumRepr>(self) -> N {
                if N::IS_FLOAT {
                    match size_of::<N>() {
                        4 => unsafe { transmute_copy(&(self as f32)) },
                        8 => unsafe { transmute_copy(&(self as f64)) },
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
            fn convert<N: [const] Num<Repr: [const] NumRepr>>(self) -> Option<N> {
                let i = self.cast();

                if (N::MIN..=N::MAX).contains(&i)
                    && i.cast::<Self>() == self
                    && (Self::Repr::IS_SIGNED == N::Repr::IS_SIGNED
                        || (i < zeroed()) == (self < zeroed()))
                {
                    Some(N::new(i))
                } else {
                    None
                }
            }

            #[inline(always)]
            fn saturate<N: [const] Num<Repr: [const] NumRepr>>(self) -> N {
                let min = N::MIN.cast::<Self>();
                let max = N::MAX.cast::<Self>();

                if min <= max && min.cast::<N::Repr>() == N::MIN && max.cast::<N::Repr>() == N::MAX
                {
                    N::new(self.clip(min, max).cast())
                } else {
                    let min = N::MIN.convert().unwrap_or(Self::MIN);
                    let max = N::MAX.convert().unwrap_or(Self::MAX);
                    N::new(self.clip(min, max).cast())
                }
            }
        }
    };
}

macro_rules! impl_signed_for {
    ($i: ty) => {
        impl_num_for!($i);

        const impl NumRepr for $i {
            const IS_FLOAT: bool = false;
            const IS_SIGNED: bool = true;
        }

        const unsafe impl Int for $i {}

        const impl IntRepr for $i {
            const BITS: u32 = <$i>::BITS;

            #[inline(always)]
            fn count_ones(self) -> u32 {
                <$i>::count_ones(self)
            }

            #[inline(always)]
            fn leading_zeros(self) -> u32 {
                <$i>::leading_zeros(self)
            }

            #[inline(always)]
            fn trailing_zeros(self) -> u32 {
                <$i>::trailing_zeros(self)
            }

            #[inline(always)]
            fn wrapping_add(self, rhs: Self) -> Self {
                <$i>::wrapping_add(self, rhs)
            }

            #[inline(always)]
            fn wrapping_sub(self, rhs: Self) -> Self {
                <$i>::wrapping_sub(self, rhs)
            }
        }

        const impl Signed for $i {}
    };
}

impl_signed_for!(i8);
impl_signed_for!(i16);
impl_signed_for!(i32);
impl_signed_for!(i64);
impl_signed_for!(i128);
impl_signed_for!(isize);

macro_rules! impl_unsigned_for {
    ($i: ty) => {
        impl_num_for!($i);

        const impl NumRepr for $i {
            const IS_FLOAT: bool = false;
            const IS_SIGNED: bool = false;
        }

        const unsafe impl Int for $i {}

        const impl IntRepr for $i {
            const BITS: u32 = <$i>::BITS;

            #[inline(always)]
            fn count_ones(self) -> u32 {
                <$i>::count_ones(self)
            }

            #[inline(always)]
            fn leading_zeros(self) -> u32 {
                <$i>::leading_zeros(self)
            }

            #[inline(always)]
            fn trailing_zeros(self) -> u32 {
                <$i>::trailing_zeros(self)
            }

            #[inline(always)]
            fn wrapping_add(self, rhs: Self) -> Self {
                <$i>::wrapping_add(self, rhs)
            }

            #[inline(always)]
            fn wrapping_sub(self, rhs: Self) -> Self {
                <$i>::wrapping_sub(self, rhs)
            }
        }

        const impl Unsigned for $i {}
    };
}

impl_unsigned_for!(u8);
impl_unsigned_for!(u16);
impl_unsigned_for!(u32);
impl_unsigned_for!(u64);
impl_unsigned_for!(u128);
impl_unsigned_for!(usize);

#[cfg(test)]
mod tests {
    use super::*;
    use test_strategy::{Arbitrary, proptest};

    #[derive(Debug, Copy, Hash, Arbitrary)]
    #[derive_const(Clone, PartialEq, Eq, PartialOrd, Ord)]
    #[repr(u16)]
    enum Digit {
        One = 1,
        Two,
        Three,
        Four,
        Five,
        Six,
        Seven,
        Eight,
        Nine,
    }

    const unsafe impl Num for Digit {
        type Repr = u16;
        const MIN: Self::Repr = Digit::One as u16;
        const MAX: Self::Repr = Digit::Nine as u16;
    }

    const unsafe impl Int for Digit {}

    #[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
    #[repr(transparent)]
    struct Negative(<Negative as Num>::Repr);

    unsafe impl Num for Negative {
        type Repr = i8;
        const MIN: Self::Repr = -100;
        const MAX: Self::Repr = -1;
    }

    unsafe impl Int for Negative {}

    #[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
    #[repr(transparent)]
    struct Positive(<Positive as Num>::Repr);

    unsafe impl Num for Positive {
        type Repr = i8;
        const MIN: Self::Repr = 1;
        const MAX: Self::Repr = 100;
    }

    unsafe impl Int for Positive {}

    #[proptest]
    fn int_can_be_cast_from_repr(#[strategy(1u16..10)] i: u16) {
        assert_eq!(Digit::new(i).get(), i);
    }

    #[proptest]
    fn int_can_be_cast_to_repr(d: Digit) {
        assert_eq!(Digit::new(d.get()), d);
    }

    #[proptest]
    fn int_can_be_cast_to_int(d: Digit) {
        assert_eq!(d.cast::<i8>(), d.get() as i8);
    }

    #[proptest]
    fn int_can_be_cast_to_float(d: Digit) {
        assert_eq!(d.cast::<f32>(), d.get() as f32);
    }

    #[proptest]
    fn int_can_be_converted_if_within_bounds(#[strategy(1i8..10)] i: i8) {
        assert_eq!(i.convert(), Some(Digit::new(i as u16)));
    }

    #[proptest]
    fn int_conversion_fails_if_smaller_than_min(#[strategy(..1i8)] i: i8) {
        assert_eq!(i.convert::<Digit>(), None);
    }

    #[proptest]
    fn int_conversion_fails_if_greater_than_max(#[strategy(10i8..)] i: i8) {
        assert_eq!(i.convert::<Digit>(), None);
    }

    #[proptest]
    fn int_can_be_converted_with_saturation(i: u8) {
        assert_eq!(i.saturate::<Digit>(), Digit::new(i.clip(1, 9).into()));
    }

    #[test]
    fn int_can_be_iterated_in_order() {
        assert_eq!(
            Vec::from_iter(Digit::iter()),
            vec![
                Digit::One,
                Digit::Two,
                Digit::Three,
                Digit::Four,
                Digit::Five,
                Digit::Six,
                Digit::Seven,
                Digit::Eight,
                Digit::Nine,
            ],
        );
    }

    #[test]
    fn int_can_be_iterated_in_reverse_order() {
        assert_eq!(
            Vec::from_iter(Digit::iter().rev()),
            vec![
                Digit::Nine,
                Digit::Eight,
                Digit::Seven,
                Digit::Six,
                Digit::Five,
                Digit::Four,
                Digit::Three,
                Digit::Two,
                Digit::One,
            ],
        );
    }

    #[test]
    fn int_can_be_iterated_with_exact_len() {
        let mut ints = Digit::iter();
        assert_eq!(ints.len(), 9);
        assert_eq!(ints.next(), Some(Digit::lower()));
        assert_eq!(ints.len(), 8);
        assert_eq!(ints.next_back(), Some(Digit::upper()));
        assert_eq!(ints.len(), 7);
    }

    #[proptest]
    fn int_is_eq_by_repr(a: Digit, b: Digit) {
        assert_eq!(a == b, a.get() == b.get());
    }

    #[proptest]
    fn int_is_ord_by_repr(a: Digit, b: Digit) {
        assert_eq!(a < b, a.get() < b.get());
    }

    #[proptest]
    fn primitive_can_be_cast(i: i16) {
        assert_eq!(i.cast::<u8>(), i as u8);
        assert_eq!(i.cast::<u16>(), i as u16);
        assert_eq!(i.cast::<u32>(), i as u32);
        assert_eq!(i.cast::<u64>(), i as u64);
        assert_eq!(i.cast::<u128>(), i as u128);

        assert_eq!(i.cast::<i8>(), i as i8);
        assert_eq!(i.cast::<i16>(), i);
        assert_eq!(i.cast::<i32>(), i as i32);
        assert_eq!(i.cast::<i64>(), i as i64);
        assert_eq!(i.cast::<i128>(), i as i128);

        assert_eq!(i.cast::<f32>(), i as f32);
        assert_eq!(i.cast::<f64>(), i as f64);

        assert_eq!(i.cast::<u8>().cast::<i32>(), i as u8 as i32);
        assert_eq!(i.cast::<i8>().cast::<u32>(), i as i8 as u32);

        assert_eq!(i.cast::<u32>().cast::<i8>(), i as u32 as i8);
        assert_eq!(i.cast::<i32>().cast::<u8>(), i as i32 as u8);
    }

    #[proptest]
    fn primitive_can_be_converted(i: u16) {
        assert_eq!(i.convert::<u8>(), u8::try_from(i).ok());
        assert_eq!(i.convert::<i8>(), i8::try_from(i).ok());
        assert_eq!(i.convert::<u16>(), Some(i));
        assert_eq!(i.convert::<i16>(), i16::try_from(i).ok());
        assert_eq!(i.convert::<u32>(), Some(u32::from(i)));

        assert_eq!(i.convert::<f32>(), Some(f32::from(i)));
        assert_eq!(i.convert::<f64>(), Some(f64::from(i)));
    }

    #[proptest]
    fn primitive_can_be_converted_from_signed(i: i16) {
        assert_eq!(i.convert::<u8>(), u8::try_from(i).ok());
        assert_eq!(i.convert::<i8>(), i8::try_from(i).ok());
        assert_eq!(i.convert::<i32>(), Some(i32::from(i)));

        assert_eq!(i.convert::<f32>(), Some(f32::from(i)));
    }

    #[proptest]
    fn primitive_can_be_converted_from_wide(i: u128) {
        assert_eq!(i.convert::<i8>(), i8::try_from(i).ok());
        assert_eq!(i.convert::<i128>(), i128::try_from(i).ok());
        assert_eq!(i.convert::<Negative>(), None);

        assert_eq!(
            i.convert::<Positive>(),
            (Positive::MIN as u128..=Positive::MAX as u128)
                .contains(&i)
                .then(|| Positive::new(i as i8))
        );

        assert_eq!(
            i.convert::<f32>(),
            (i == i as f32 as u128).then_some(i as f32)
        );
    }

    #[proptest]
    fn primitive_can_be_converted_with_saturation(i: u16) {
        assert_eq!(i.saturate::<i8>(), i.min(i8::MAX as u16) as i8);
        assert_eq!(i.saturate::<i16>(), i.min(i16::MAX as u16) as i16);
        assert_eq!(i.saturate::<u32>(), u32::from(i));
        assert_eq!(i.saturate::<f32>(), f32::from(i));
        assert_eq!(i.saturate::<f64>(), f64::from(i));
    }

    #[proptest]
    fn primitive_can_be_converted_with_saturation_from_signed(i: i16) {
        assert_eq!(i.saturate::<u16>(), i.max(0) as u16);
        assert_eq!(
            i.saturate::<i8>(),
            i.clamp(i8::MIN as i16, i8::MAX as i16) as i8
        );
        assert_eq!(i.saturate::<i32>(), i32::from(i));
        assert_eq!(i.saturate::<f32>(), f32::from(i));

        assert_eq!(
            i.saturate::<Negative>(),
            Negative::new(i.clamp(Negative::MIN as i16, Negative::MAX as i16) as i8)
        );

        assert_eq!(
            i.saturate::<Positive>(),
            Positive::new(i.clamp(Positive::MIN as i16, Positive::MAX as i16) as i8)
        );
    }

    #[proptest]
    fn primitive_can_be_converted_with_saturation_from_byte(i: u8) {
        assert_eq!(i.saturate::<u8>(), i);
        assert_eq!(i.saturate::<i8>(), i.min(i8::MAX as u8) as i8);
        assert_eq!(i.saturate::<u16>(), u16::from(i));
    }

    #[proptest]
    fn ones_returns_trailing_ones(#[strategy(0u32..=32)] n: u32) {
        assert_eq!(ones::<u32>(n).trailing_ones(), n);
    }
}
