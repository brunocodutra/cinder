use crate::util::{Int, Num, Signed};
use bytemuck::{NoUninit, Zeroable};
use derive_more::with_trait::{Debug, Display, Error};
use std::fmt::{self, Formatter};
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use std::{cmp::Ordering, num::Saturating as S, str::FromStr};

/// A saturating bounded integer.
#[derive(Debug, Copy, Hash, Zeroable)]
#[derive_const(Default, Clone)]
#[cfg_attr(test, derive(test_strategy::Arbitrary))]
#[cfg_attr(test, arbitrary(bound(T, Self: Debug)))]
#[debug("Bounded({self})")]
#[debug(bounds(T::Repr: Display))]
#[repr(transparent)]
pub struct Bounded<T>(T)
where
    T: Int<Repr: Signed>;

unsafe impl<T: Int<Repr: Signed>> NoUninit for Bounded<T> {}

const unsafe impl<T: Int<Repr: [const] Signed>> Num for Bounded<T> {
    type Repr = T::Repr;
    const MIN: Self::Repr = T::MIN;
    const MAX: Self::Repr = T::MAX;
}

const unsafe impl<T: Int<Repr: [const] Signed>> Int for Bounded<T> {}

const impl<T> Eq for Bounded<T> where T: [const] Int<Repr: [const] Signed> {}

const impl<T, U> PartialEq<U> for Bounded<T>
where
    T: [const] Int<Repr: [const] Signed>,
    U: [const] Int<Repr: [const] Signed>,
{
    #[inline(always)]
    fn eq(&self, other: &U) -> bool {
        if size_of::<T>() > size_of::<U>() {
            T::Repr::eq(&self.get(), &other.cast())
        } else {
            U::Repr::eq(&self.cast(), &other.get())
        }
    }
}

const impl<T> Ord for Bounded<T>
where
    T: [const] Int<Repr: [const] Signed>,
{
    #[inline(always)]
    fn cmp(&self, other: &Self) -> Ordering {
        self.get().cmp(&other.get())
    }
}

const impl<T, U> PartialOrd<U> for Bounded<T>
where
    T: [const] Int<Repr: [const] Signed>,
    U: [const] Int<Repr: [const] Signed>,
{
    #[inline(always)]
    fn partial_cmp(&self, other: &U) -> Option<Ordering> {
        if size_of::<T>() > size_of::<U>() {
            T::Repr::partial_cmp(&self.get(), &other.cast())
        } else {
            U::Repr::partial_cmp(&self.cast(), &other.get())
        }
    }
}

const impl<T> Neg for Bounded<T>
where
    T: [const] Int<Repr: [const] Signed>,
    S<T::Repr>: [const] Neg<Output = S<T::Repr>>,
{
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self::Output {
        if size_of::<T::Repr>() <= size_of::<i16>() {
            self.cast::<i32>().neg().saturate()
        } else if size_of::<T::Repr>() <= size_of::<i32>() {
            self.cast::<i64>().neg().saturate()
        } else {
            S(self.get()).neg().0.saturate()
        }
    }
}

const impl<T, U> Add<U> for Bounded<T>
where
    T: [const] Int<Repr: [const] Signed>,
    U: [const] Int<Repr: [const] Signed>,
    S<T::Repr>: [const] Add<Output = S<T::Repr>>,
    S<U::Repr>: [const] Add<Output = S<U::Repr>>,
{
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: U) -> Self::Output {
        if size_of::<T::Repr>() <= size_of::<i16>() && size_of::<U::Repr>() <= size_of::<i16>() {
            i32::add(self.cast::<i32>(), rhs.cast::<i32>()).saturate()
        } else if size_of::<T::Repr>() <= size_of::<i32>()
            && size_of::<U::Repr>() <= size_of::<i32>()
        {
            i64::add(self.cast::<i64>(), rhs.cast::<i64>()).saturate()
        } else if size_of::<T>() > size_of::<U>() {
            S::add(S(self.get()), S(rhs.cast())).0.saturate()
        } else {
            S::add(S(self.cast()), S(rhs.get())).0.saturate()
        }
    }
}

const impl<T, U> AddAssign<U> for Bounded<T>
where
    T: [const] Int<Repr: [const] Signed>,
    Self: [const] Add<U, Output = Self>,
{
    #[inline(always)]
    fn add_assign(&mut self, rhs: U) {
        *self = *self + rhs;
    }
}

const impl<T, U> Sub<U> for Bounded<T>
where
    T: [const] Int<Repr: [const] Signed>,
    U: [const] Int<Repr: [const] Signed>,
    S<T::Repr>: [const] Sub<Output = S<T::Repr>>,
    S<U::Repr>: [const] Sub<Output = S<U::Repr>>,
{
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: U) -> Self::Output {
        if size_of::<T::Repr>() <= size_of::<i16>() && size_of::<U::Repr>() <= size_of::<i16>() {
            i32::sub(self.cast::<i32>(), rhs.cast::<i32>()).saturate()
        } else if size_of::<T::Repr>() <= size_of::<i32>()
            && size_of::<U::Repr>() <= size_of::<i32>()
        {
            i64::sub(self.cast::<i64>(), rhs.cast::<i64>()).saturate()
        } else if size_of::<T>() > size_of::<U>() {
            S::sub(S(self.get()), S(rhs.cast())).0.saturate()
        } else {
            S::sub(S(self.cast()), S(rhs.get())).0.saturate()
        }
    }
}

const impl<T, U> SubAssign<U> for Bounded<T>
where
    T: [const] Int<Repr: [const] Signed>,
    Self: [const] Sub<U, Output = Self>,
{
    #[inline(always)]
    fn sub_assign(&mut self, rhs: U) {
        *self = *self - rhs;
    }
}

const impl<T, U> Mul<U> for Bounded<T>
where
    T: [const] Int<Repr: [const] Signed>,
    U: [const] Int<Repr: [const] Signed>,
    S<T::Repr>: [const] Mul<Output = S<T::Repr>>,
    S<U::Repr>: [const] Mul<Output = S<U::Repr>>,
{
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: U) -> Self::Output {
        if size_of::<T::Repr>() <= size_of::<i16>() && size_of::<U::Repr>() <= size_of::<i16>() {
            i32::mul(self.cast::<i32>(), rhs.cast::<i32>()).saturate()
        } else if size_of::<T::Repr>() <= size_of::<i32>()
            && size_of::<U::Repr>() <= size_of::<i32>()
        {
            i64::mul(self.cast::<i64>(), rhs.cast::<i64>()).saturate()
        } else if size_of::<T>() > size_of::<U>() {
            S::mul(S(self.get()), S(rhs.cast())).0.saturate()
        } else {
            S::mul(S(self.cast()), S(rhs.get())).0.saturate()
        }
    }
}

const impl<T, U> MulAssign<U> for Bounded<T>
where
    T: [const] Int<Repr: [const] Signed>,
    Self: [const] Mul<U, Output = Self>,
{
    #[inline(always)]
    fn mul_assign(&mut self, rhs: U) {
        *self = *self * rhs;
    }
}

const impl<T, U> Div<U> for Bounded<T>
where
    T: [const] Int<Repr: [const] Signed>,
    U: [const] Int<Repr: [const] Signed>,
    S<T::Repr>: [const] Div<Output = S<T::Repr>>,
    S<U::Repr>: [const] Div<Output = S<U::Repr>>,
{
    type Output = Self;

    #[inline(always)]
    fn div(self, rhs: U) -> Self::Output {
        if size_of::<T::Repr>() <= size_of::<i16>() && size_of::<U::Repr>() <= size_of::<i16>() {
            i32::div(self.cast::<i32>(), rhs.cast::<i32>()).saturate()
        } else if size_of::<T>() > size_of::<U>() {
            S::div(S(self.get()), S(rhs.cast())).0.saturate()
        } else {
            S::div(S(self.cast()), S(rhs.get())).0.saturate()
        }
    }
}

const impl<T, U> DivAssign<U> for Bounded<T>
where
    T: [const] Int<Repr: [const] Signed>,
    Self: [const] Div<U, Output = Self>,
{
    #[inline(always)]
    fn div_assign(&mut self, rhs: U) {
        *self = *self / rhs;
    }
}

impl<T: Int<Repr: Signed + Display>> Display for Bounded<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(&self.get(), f)
    }
}

/// The reason why parsing [`Bounded`] failed.
#[derive(Debug, Display, Copy, Error)]
#[derive_const(Default, Clone, PartialEq, Eq)]
#[display("failed to parse bounded integer")]
pub struct ParseBoundedIntegerError;

impl<T: Int<Repr: Signed + FromStr>> FromStr for Bounded<T> {
    type Err = ParseBoundedIntegerError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        T::Repr::from_str(s)
            .ok()
            .and_then(Num::convert)
            .ok_or(ParseBoundedIntegerError)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Debug;
    use test_strategy::proptest;

    #[derive(Debug, Copy, Hash)]
    #[derive_const(Default, Clone, PartialEq, Eq, PartialOrd, Ord)]
    #[cfg_attr(test, derive(test_strategy::Arbitrary))]
    #[repr(transparent)]
    struct Asymmetric(#[cfg_attr(test, strategy(Self::MIN..=Self::MAX))] <Self as Num>::Repr);

    const unsafe impl Num for Asymmetric {
        type Repr = i16;
        const MIN: Self::Repr = -89;
        const MAX: Self::Repr = 131;
    }

    const unsafe impl Int for Asymmetric {}

    #[proptest]
    fn comparison_coerces_from_narrower(a: Bounded<Asymmetric>, b: i8) {
        assert_eq!(a == b, a.get() == i16::from(b));
        assert_eq!(a <= b, a.get() <= i16::from(b));
    }

    #[proptest]
    fn comparison_coerces_from_wider(a: Bounded<Asymmetric>, b: i32) {
        assert_eq!(a == b, i32::from(a.get()) == b);
        assert_eq!(a <= b, i32::from(a.get()) <= b);
    }

    #[proptest]
    fn negation_saturates(s: Bounded<Asymmetric>) {
        assert_eq!(-s, s.get().saturating_neg().saturate::<Asymmetric>());
    }

    #[proptest]
    fn addition_saturates(a: Bounded<Asymmetric>, b: Bounded<i32>) {
        let r: Asymmetric = i32::saturating_add(a.cast(), b.cast()).saturate();
        assert_eq!(a + b, r);

        let r: i32 = i32::saturating_add(b.cast(), a.cast()).saturate();
        assert_eq!(b + a, r);

        let mut c = a;
        c += b;
        assert_eq!(c, a + b);

        let mut c = b;
        c += a;
        assert_eq!(c, b + a);
    }

    #[proptest]
    fn subtraction_saturates(a: Bounded<Asymmetric>, b: Bounded<i32>) {
        let r: Asymmetric = i32::saturating_sub(a.cast(), b.cast()).saturate();
        assert_eq!(a - b, r);

        let r: i32 = i32::saturating_sub(b.cast(), a.cast()).saturate();
        assert_eq!(b - a, r);

        let mut c = a;
        c -= b;
        assert_eq!(c, a - b);

        let mut c = b;
        c -= a;
        assert_eq!(c, b - a);
    }

    #[proptest]
    fn multiplication_saturates(a: Bounded<Asymmetric>, b: Bounded<i32>) {
        let r: Asymmetric = i32::saturating_mul(a.cast(), b.cast()).saturate();
        assert_eq!(a * b, r);

        let r: i32 = i32::saturating_mul(b.cast(), a.cast()).saturate();
        assert_eq!(b * a, r);

        let mut c = a;
        c *= b;
        assert_eq!(c, a * b);

        let mut c = b;
        c *= a;
        assert_eq!(c, b * a);
    }

    #[proptest]
    fn division_saturates(
        #[filter(#a != 0)] a: Bounded<Asymmetric>,
        #[filter(#b != 0)] b: Bounded<i32>,
    ) {
        let r: Asymmetric = i32::saturating_div(a.cast(), b.cast()).saturate();
        assert_eq!(a / b, r);

        let r: i32 = i32::saturating_div(b.cast(), a.cast()).saturate();
        assert_eq!(b / a, r);

        let mut c = a;
        c /= b;
        assert_eq!(c, a / b);

        let mut c = b;
        c /= a;
        assert_eq!(c, b / a);
    }

    #[proptest]
    fn parsing_printed_bounded_integer_is_an_identity(a: Bounded<Asymmetric>) {
        assert_eq!(a.to_string().parse(), Ok(a));
    }

    #[proptest]
    fn parsing_bounded_integer_fails_for_numbers_too_small(
        #[strategy(..Bounded::<Asymmetric>::MIN)] n: i16,
    ) {
        assert_eq!(
            n.to_string().parse::<Bounded<Asymmetric>>(),
            Err(ParseBoundedIntegerError)
        );
    }

    #[proptest]
    fn parsing_bounded_integer_fails_for_numbers_too_large(
        #[strategy(Bounded::<Asymmetric>::MAX + 1..)] n: i16,
    ) {
        assert_eq!(
            n.to_string().parse::<Bounded<Asymmetric>>(),
            Err(ParseBoundedIntegerError)
        );
    }

    #[proptest]
    fn parsing_bounded_integer_fails_for_invalid_number(
        #[filter(#s.parse::<i16>().is_err())] s: String,
    ) {
        assert_eq!(
            s.parse::<Bounded<Asymmetric>>(),
            Err(ParseBoundedIntegerError)
        );
    }
}
