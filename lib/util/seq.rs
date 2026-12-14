use crate::{simd::*, util::*};
use bytemuck::{NoUninit, Zeroable, zeroed};
use derive_more::with_trait::Debug;
use std::hash::{Hash, Hasher};
use std::marker::{ConstParamTy, Destruct, PhantomData};
use std::mem::{ManuallyDrop, needs_drop};
use std::ops::{Deref, DerefMut};
use std::{iter::FusedIterator, ptr, slice};

#[cfg(test)]
use proptest::{collection::*, prelude::*};

/// A const-allocated collection of raw bytes.
pub type ConstBytes<const S: usize> = Bytes<ConstMemory<S>>;

/// A collection of raw bytes.
#[derive(Debug, Copy, Hash, ConstParamTy)]
#[derive_const(Default, Clone, PartialEq, Eq)]
pub struct Bytes<M> {
    len: <ConstCapacity as Capacity>::Usize,
    mem: M,
}

const impl<T: NoUninit, const N: usize, const S: usize> From<[T; N]> for Bytes<ConstMemory<S>> {
    #[inline(always)]
    fn from(data: [T; N]) -> Self {
        const { assert!(!needs_drop::<T>()) }

        Bytes {
            len: Num::new(N.cast()),
            mem: data.into(),
        }
    }
}

/// A [`Seq`] backed by [`ConstMemory`].
pub type ConstSeq<T, const S: usize> = Seq<T, ConstMemory<S>>;

/// A [`Seq`] backed by [`StaticMemory`].
pub type StaticSeq<T, const N: usize> = Seq<T, StaticMemory<T, N>>;

/// A const-allocated sequence of objects of type `T`.
#[derive(Debug)]
#[debug("Seq({:?})", self.deref())]
#[debug(bounds(T: Debug))]
#[repr(transparent)]
pub struct Seq<T, M: Memory<T, Capacity = ConstCapacity>> {
    bytes: Bytes<M>,
    phantom: PhantomData<T>,
}

#[cfg(test)]
impl<T: Arbitrary + 'static, const N: usize> Arbitrary for StaticSeq<T, N> {
    type Parameters = ();
    type Strategy = BoxedStrategy<Self>;

    fn arbitrary_with((): Self::Parameters) -> Self::Strategy {
        vec(any::<T>(), 0..=N)
            .prop_map(move |items| {
                let mut seq = Self::new();

                for i in items {
                    seq.push(i);
                }

                seq
            })
            .boxed()
    }
}

const impl<T: Zeroable, M: [const] Memory<T, Capacity = ConstCapacity>> Seq<T, M> {
    /// Allocates a new [`Seq`] with `len` zero-initialized objects of type `T`.
    #[inline(always)]
    pub fn zeroed(len: usize) -> Self {
        let mem = M::zeroed(ConstCapacity);
        debug_assert!(len <= mem.as_ref().len());

        Seq {
            phantom: PhantomData,
            bytes: Bytes {
                len: len.cast(),
                mem,
            },
        }
    }
}

const impl<T, M: [const] Memory<T, Capacity = ConstCapacity>> Seq<T, M> {
    /// Allocates a new [`Seq`] for up to `capacity` objects of type `T`.
    #[inline(always)]
    pub fn new() -> Self {
        Seq {
            phantom: PhantomData,
            bytes: Bytes {
                len: zeroed(),
                mem: M::uninit(ConstCapacity),
            },
        }
    }

    /// Reifies raw [`Bytes`] into a sequence of `T`.
    ///
    /// # Safety
    ///
    /// The caller must guarantee `bytes` contains objects of type `T`.
    #[inline(always)]
    pub unsafe fn reify(bytes: Bytes<M>) -> Self {
        Seq {
            phantom: PhantomData,
            bytes,
        }
    }

    /// The total capacity of the underlying [`Memory`].
    #[inline(always)]
    pub fn capacity(&self) -> usize {
        self.bytes.mem.as_ref().len()
    }

    /// This sequence's current length.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.bytes.len.cast()
    }

    /// Whether this sequence's current length is zero.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns a raw pointer to the sequence's full capacity.
    #[inline(always)]
    pub fn as_ptr(&self) -> *const T {
        // IMPORTANT: do not go through trait Deref to preserve provenance to the whole memory range.
        self.bytes.mem.as_ref().as_ptr().cast()
    }

    /// Returns a mutable raw pointer to the sequence's full capacity.
    #[inline(always)]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        // IMPORTANT: do not go through trait DerefMut to preserve provenance to the whole memory range.
        self.bytes.mem.as_mut().as_mut_ptr().cast()
    }

    /// Pushes a new item into this sequence.
    #[inline(always)]
    pub fn push(&mut self, item: T) {
        let idx = self.len();
        self.bytes.len = self.bytes.len.wrapping_add(1);
        self.bytes.mem.as_mut().get_mut(idx).assume().write(item);
    }

    /// Pushes `item` if it is [`Some`].
    ///
    /// The sequence must have spare capacity even when `item` is [`None`].
    #[inline(always)]
    pub fn push_maybe(&mut self, item: Option<T>)
    where
        T: Zeroable + Copy,
    {
        let idx = self.len();
        debug_assert!(idx < self.capacity());

        let is_present = item.is_some().cast();
        let value = item.unwrap_or_else(zeroed);
        self.bytes.len = self.bytes.len.wrapping_add(is_present);
        self.bytes.mem.as_mut().get_mut(idx).assume().write(value);
    }

    /// Pops an item from the back of this sequence.
    #[inline(always)]
    pub fn pop(&mut self) -> Option<T> {
        self.bytes.len = self.bytes.len.checked_sub(1)?;

        let idx = self.len();
        let items = self.bytes.mem.as_mut();
        unsafe { Some(items.get_unchecked(idx).assume_init_read()) }
    }

    /// Truncates this sequence to the prefix of length `len`.
    #[inline(always)]
    pub fn truncate(&mut self, len: usize)
    where
        T: [const] Destruct,
    {
        if len < self.len() {
            unsafe { self.resize(len) }
        }
    }

    /// Resizes this sequence to `len`.
    ///
    /// # Safety
    ///
    /// If `len > self.len()` the extra elements must be initialized prior to access.
    #[inline(always)]
    pub unsafe fn resize(&mut self, len: usize)
    where
        T: [const] Destruct,
    {
        if len < self.len() {
            unsafe { ptr::drop_in_place(self.get_unchecked_mut(len..)) };
        }

        self.bytes.len = len.cast();
    }

    /// Retains only the elements specified by the predicate.
    #[inline(always)]
    pub fn retain<F>(&mut self, mut f: F)
    where
        T: [const] Destruct,
        F: [const] Destruct + [const] FnMut(&T) -> bool,
    {
        let mut i = 0;
        let mut len = 0;
        while i < self.len() {
            if f(&self[i]) {
                unsafe { self.swap_unchecked(len, i) };
                len += 1;
            }
            i += 1;
        }

        self.truncate(len);
    }
}

impl<T, M: Memory<T, Capacity = ConstCapacity>> Seq<T, M> {
    /// Extends this sequence with the elements in a `Simd` vector enabled by `mask`.
    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    pub fn extend_from_simd_masked<E, const N: usize>(
        &mut self,
        vec: Simd<E, N>,
        mask: <Simd<E, N> as Compress>::Bitmask,
    ) where
        E: SimdElement,
        Simd<E, N>: Compress,
    {
        const { assert!(align_of::<T>() >= align_of::<E>()) }
        const { assert!(size_of::<T>() == size_of::<E>()) }
        debug_assert!(self.capacity() >= self.len() + N);

        let end = self.len();
        let ptr = self.as_mut_ptr().wrapping_add(end).cast();
        vec.compress_store(mask, unsafe { slice::from_raw_parts_mut(ptr, N) });
        unsafe { self.resize(end + mask.count_ones().cast::<usize>()) };
    }

    /// Extends this sequence with the first `len` elements of a `Simd` vector.
    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    pub fn extend_from_simd<E, const N: usize>(&mut self, vec: Simd<E, N>, len: usize)
    where
        E: SimdElement,
    {
        const { assert!(align_of::<T>() >= align_of::<E>()) }
        const { assert!(size_of::<T>() == size_of::<E>()) }
        debug_assert!(self.capacity() >= self.len() + N);
        debug_assert!(len <= N);

        let end = self.len();
        let ptr = self.as_mut_ptr().wrapping_add(end).cast();
        vec.copy_to_slice(unsafe { slice::from_raw_parts_mut(ptr, N) });
        unsafe { self.resize(end + len) };
    }
}

const impl<T, M> Drop for Seq<T, M>
where
    T: [const] Destruct,
    M: [const] Destruct + [const] Memory<T, Capacity = ConstCapacity>,
{
    #[inline(always)]
    fn drop(&mut self) {
        self.truncate(zeroed());
    }
}

const impl<T, M> Default for Seq<T, M>
where
    M: [const] Memory<T, Capacity = ConstCapacity>,
{
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

const impl<T, M> Clone for Seq<T, M>
where
    T: Copy,
    M: [const] Memory<T, Capacity = ConstCapacity>,
{
    #[inline(always)]
    fn clone(&self) -> Self {
        let mut seq = Self::new();
        seq.bytes.len = self.bytes.len;
        let prefix = seq.len();
        let src = unsafe { self.bytes.mem.as_ref().get_unchecked(..prefix) };
        let dst = unsafe { seq.bytes.mem.as_mut().get_unchecked_mut(..prefix) };
        dst.copy_from_slice(src);
        seq
    }
}

const impl<T, M> Eq for Seq<T, M>
where
    T: [const] Eq,
    M: [const] Memory<T, Capacity = ConstCapacity>,
{
}

const impl<T, M> PartialEq for Seq<T, M>
where
    T: [const] PartialEq,
    M: [const] Memory<T, Capacity = ConstCapacity>,
{
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.deref() == other.deref()
    }
}

impl<T, M> Hash for Seq<T, M>
where
    T: Hash,
    M: Memory<T, Capacity = ConstCapacity>,
{
    #[inline(always)]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.deref().hash(state);
    }
}

const impl<T, M> Deref for Seq<T, M>
where
    M: [const] Memory<T, Capacity = ConstCapacity>,
{
    type Target = [T];

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        let len = self.bytes.len.cast();
        let uninit = self.bytes.mem.as_ref();
        unsafe { uninit.get_unchecked(..len).assume_init_ref() }
    }
}

const impl<T, M> DerefMut for Seq<T, M>
where
    M: [const] Memory<T, Capacity = ConstCapacity>,
{
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        let len = self.bytes.len.cast();
        let uninit = self.bytes.mem.as_mut();
        unsafe { uninit.get_unchecked_mut(..len).assume_init_mut() }
    }
}

impl<T, M: Memory<T, Capacity = ConstCapacity>> Extend<T> for Seq<T, M> {
    #[inline(always)]
    fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        for i in iter {
            self.push(i);
        }
    }
}

impl<T, M: Memory<T, Capacity = ConstCapacity>> FromIterator<T> for Seq<T, M> {
    #[inline(always)]
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let mut seq = Self::new();
        seq.extend(iter);
        seq
    }
}

const impl<'a, T, M: [const] Memory<T, Capacity = ConstCapacity>> IntoIterator for &'a Seq<T, M> {
    type Item = &'a T;
    type IntoIter = slice::Iter<'a, T>;

    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

const impl<'a, T, M: [const] Memory<T, Capacity = ConstCapacity>> IntoIterator
    for &'a mut Seq<T, M>
{
    type Item = &'a mut T;
    type IntoIter = slice::IterMut<'a, T>;

    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

const impl<T, M: [const] Memory<T, Capacity = ConstCapacity>> IntoIterator for Seq<T, M> {
    type Item = T;
    type IntoIter = SeqIter<T, M>;

    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        SeqIter::new(self)
    }
}

/// An iterator over a [`ConstSeq`].
pub type ConstSeqIter<T, const S: usize> = SeqIter<T, ConstMemory<S>>;

/// An iterator over a [`StaticSeq`].
pub type StaticSeqIter<T, const N: usize> = SeqIter<T, StaticMemory<T, N>>;

/// An iterator over a [`Seq`].
#[derive(Debug)]
pub struct SeqIter<T, M: Memory<T, Capacity = ConstCapacity>> {
    cursor: <ConstCapacity as Capacity>::Usize,
    seq: ManuallyDrop<Seq<T, M>>,
}

const impl<T, M: [const] Memory<T, Capacity = ConstCapacity>> SeqIter<T, M> {
    #[inline(always)]
    fn new(seq: Seq<T, M>) -> Self {
        SeqIter {
            seq: ManuallyDrop::new(seq),
            cursor: zeroed(),
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.seq.len().cast::<usize>() - self.cursor.cast::<usize>()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

const impl<T, M> Drop for SeqIter<T, M>
where
    T: [const] Destruct,
    M: [const] Memory<T, Capacity = ConstCapacity>,
{
    #[inline(always)]
    fn drop(&mut self) {
        const { assert!(!needs_drop::<M>()) }
        self.seq.truncate(self.cursor.cast());
    }
}

const impl<T, M> Iterator for SeqIter<T, M>
where
    M: [const] Memory<T, Capacity = ConstCapacity>,
{
    type Item = T;

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        if Self::is_empty(self) {
            None
        } else {
            let idx = self.cursor.cast::<usize>();
            let items = self.seq.bytes.mem.as_mut();
            let item = unsafe { items.get_unchecked(idx).assume_init_read() };
            self.cursor += 1;
            Some(item)
        }
    }

    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = Self::len(self);
        (len, Some(len))
    }
}

const impl<T, M> DoubleEndedIterator for SeqIter<T, M>
where
    M: [const] Memory<T, Capacity = ConstCapacity>,
{
    #[inline(always)]
    fn next_back(&mut self) -> Option<Self::Item> {
        if Self::is_empty(self) {
            None
        } else {
            self.seq.pop()
        }
    }
}

impl<T, M: Memory<T, Capacity = ConstCapacity>> ExactSizeIterator for SeqIter<T, M> {
    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn len(&self) -> usize {
        Self::len(self)
    }
}

impl<T, M: Memory<T, Capacity = ConstCapacity>> FusedIterator for SeqIter<T, M> {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Debug;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use test_strategy::proptest;

    #[derive(Debug)]
    struct IncOnDrop<'a>(&'a AtomicUsize);

    impl Drop for IncOnDrop<'_> {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn capacity_returns_maximum_number_of_elements() {
        assert_eq!(StaticSeq::<u32, 16>::new().capacity(), 16);
        assert_eq!(ConstSeq::<u32, 64>::new().capacity(), 16);
    }

    #[test]
    fn empty_by_default() {
        assert!(StaticSeq::<u32, 16>::default().is_empty());
        assert!(ConstSeq::<u32, 64>::default().is_empty());
    }

    #[proptest]
    fn can_be_zero_initialized(#[strategy(..10usize)] n: usize) {
        assert!(StaticSeq::<u32, 16>::zeroed(n).iter().all(|x| *x == 0));
        assert!(ConstSeq::<u32, 64>::zeroed(n).iter().all(|x| *x == 0));
    }

    #[proptest]
    fn len_is_capacity_when_zero_initialized(#[strategy(..10usize)] n: usize) {
        assert_eq!(StaticSeq::<u32, 16>::zeroed(n).len(), n);
        assert_eq!(ConstSeq::<u32, 64>::zeroed(n).len(), n);
    }

    #[proptest]
    fn can_be_cloned(seq: StaticSeq<u32, 16>) {
        assert_eq!(seq.clone(), seq);
    }

    #[proptest]
    fn push_appends_element(
        #[filter(#seq.capacity() > #seq.len())] mut seq: StaticSeq<u32, 16>,
        e: u32,
    ) {
        let len = seq.len();
        seq.push(e);

        assert_eq!(seq.len(), len + 1);
        assert_eq!(seq.last().copied(), Some(e));
    }

    #[proptest]
    fn push_maybe_appends_element_if_some(
        #[filter(#seq.capacity() > #seq.len())] mut seq: StaticSeq<u32, 16>,
        e: Option<u32>,
    ) {
        let len = seq.len();
        seq.push_maybe(e);

        assert_eq!(seq.len(), len + e.is_some().cast::<usize>());

        if e.is_some() {
            assert_eq!(seq.last().copied(), e);
        }
    }

    #[proptest]
    fn pop_removes_last_element(mut seq: StaticSeq<u32, 16>) {
        let len = seq.len();
        assert_eq!(seq.last().copied(), seq.pop());
        assert_eq!(seq.len(), len.saturating_sub(1));
    }

    #[proptest]
    fn truncate_resets_length(mut seq: StaticSeq<u32, 16>, n: usize) {
        let len = seq.len();
        seq.truncate(n);
        assert_eq!(seq.len(), len.min(n));
    }

    #[proptest]
    fn truncate_drops_excess_elements(#[strategy(..10usize)] m: usize, n: usize) {
        let counter = AtomicUsize::new(0);
        let mut seq = StaticSeq::<IncOnDrop<'_>, 16>::default();

        for _ in 0..m {
            seq.push(IncOnDrop(&counter));
        }

        seq.truncate(n);
        assert_eq!(counter.load(Ordering::SeqCst), m.max(n) - n);
    }

    #[proptest]
    fn retain_keeps_matching_elements(mut seq: StaticSeq<u32, 16>) {
        seq.retain(|x| x % 2 == 0);

        assert_eq!(
            Vec::from_iter(seq.iter().copied()),
            Vec::from_iter(seq.iter().copied().filter(|x| x % 2 == 0))
        );
    }

    #[proptest]
    fn drops_elements_when_dropped(#[strategy(..10usize)] n: usize) {
        let counter = AtomicUsize::new(0);
        let mut seq = StaticSeq::<IncOnDrop<'_>, 16>::default();

        for _ in 0..n {
            seq.push(IncOnDrop(&counter));
        }

        drop(seq);
        assert_eq!(counter.load(Ordering::SeqCst), n);
    }

    #[proptest]
    fn can_be_consumed_as_iterator(seq: StaticSeq<u32, 16>) {
        assert_eq!(&*Vec::from_iter(seq.clone().into_iter()), &*seq);
    }

    #[proptest]
    fn drops_elements_when_consumed_as_iterator(
        #[strategy(..10usize)] m: usize,
        #[strategy(..10usize)] n: usize,
    ) {
        let counter = AtomicUsize::new(0);
        let mut seq = StaticSeq::<IncOnDrop<'_>, 16>::default();

        for _ in 0..m {
            seq.push(IncOnDrop(&counter));
        }

        for _ in seq.into_iter().take(n.cast()) {}
        assert_eq!(counter.load(Ordering::SeqCst), m);
    }

    #[proptest]
    fn can_be_extended(
        #[filter(#seq.capacity() > #seq.len())] mut seq: StaticSeq<u32, 16>,
        #[strategy(vec(any::<u32>(), ..#seq.capacity() - #seq.len()))] v: Vec<u32>,
    ) {
        let len = seq.len().cast::<usize>();
        seq.extend(v.iter().copied());
        assert_eq!(&seq[len..], &*v);
    }
}
