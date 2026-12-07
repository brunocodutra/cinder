use crate::search::{Age, HashSize, Relevance, Transposition};
use crate::util::{Assume, Atomic, HugePages, Memory, Num, Prefetch, Vault};
use crate::{chess::Zobrist, nnue::Value};
use bytemuck::zeroed;
use derive_more::with_trait::{Debug, Deref, DerefMut};
use std::sync::atomic::Ordering::Relaxed;
use std::{cell::UnsafeCell, cmp::Ordering::Less, mem::MaybeUninit, ptr, slice};

#[inline(always)]
const fn tt_size(size: HashSize) -> usize {
    size.get() - vt_size(size)
}

#[inline(always)]
const fn vt_size(size: HashSize) -> usize {
    const G: u128 = 5 << 30; // ~ 766mb * (tpm=45s)^0.5
    let h = size.cast::<u128>();
    let s = G * h / (2 * G + h);
    s.saturate()
}

#[derive(Debug)]
#[debug("TranspositionTable({})", entries.len())]
pub struct TranspositionTable {
    entries: HugePages<Atomic<Vault<Transposition, u64>>>,
    age: Atomic<Age>,
}

impl TranspositionTable {
    const BUCKETS: usize = 4;

    #[inline(always)]
    fn capacity(size: HashSize) -> usize {
        tt_size(size) / size_of::<u64>()
    }

    #[inline(always)]
    pub fn new(size: HashSize) -> Self {
        Self {
            entries: HugePages::zeroed(Self::capacity(size)),
            age: zeroed(),
        }
    }

    #[inline(always)]
    pub fn resize(&mut self, size: HashSize) {
        self.entries.zeroed_in_place(Self::capacity(size));
    }

    #[inline(always)]
    pub fn collapse(&self) {
        self.entries.collapse();
    }

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    pub fn store(&self, zobrist: Zobrist, mut new: Transposition) {
        new.age = self.age.load(Relaxed);

        let mut idx = 0;
        let mut worst = Relevance::upper();
        let bucket = self.bucket(zobrist);
        for (i, slot) in bucket.iter().enumerate() {
            let vault = slot.load(Relaxed);

            let Some(old) = vault.peek() else {
                return slot.store(Vault::close(zobrist, new), Relaxed);
            };

            if vault.matches(zobrist) {
                if new.age != old.age || new.quality().partial_cmp(&old.quality()) != Some(Less) {
                    new.best = new.best.or(old.best);
                    slot.store(Vault::close(zobrist, new), Relaxed);
                }

                return;
            }

            let relevance = old.relevance(new.age);
            if relevance < worst {
                worst = relevance;
                idx = i;
            }
        }

        let slot = bucket.get(idx).assume();
        slot.store(Vault::close(zobrist, new), Relaxed);
    }

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    pub fn load(&self, zobrist: Zobrist) -> Option<Transposition> {
        self.bucket(zobrist).iter().find_map(|slot| {
            let vault = slot.load(Relaxed);
            vault.open(zobrist)
        })
    }

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    pub fn prefetch(&self, zobrist: Zobrist) {
        ptr::from_ref(self.bucket(zobrist)).prefetch();
    }

    /// The bucket for `key`.
    #[inline(always)]
    pub fn bucket(&self, key: Zobrist) -> &[Atomic<Vault<Transposition, u64>>; Self::BUCKETS] {
        let (buckets, _) = self.entries.as_chunks::<{ Self::BUCKETS }>();
        &buckets[key]
    }

    /// The mutable bucket for `key`.
    #[inline(always)]
    #[cfg(test)]
    fn bucket_mut(
        &mut self,
        key: Zobrist,
    ) -> &mut [Atomic<Vault<Transposition, u64>>; Self::BUCKETS] {
        let (buckets, _) = self.entries.as_chunks_mut::<{ Self::BUCKETS }>();
        &mut buckets[key]
    }

    /// The fraction of slots holding an entry written during the current search.
    #[inline(always)]
    pub fn hashfull(&self) -> f32 {
        let age = self.age.load(Relaxed);
        let len = self.entries.len().min(1000);
        let live = self.entries.iter().take(len).filter(|slot| {
            let transposition = slot.load(Relaxed).peek();
            transposition.is_some_and(|t| t.is_live(age))
        });

        live.count().cast::<f32>() / len.max(1).cast::<f32>()
    }

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    pub fn age(&mut self) {
        let age = self.age.get_mut();
        *age = Age::new(age.get().wrapping_add(1) & Age::MAX);
    }
}

impl Deref for TranspositionTable {
    type Target = [UnsafeCell<MaybeUninit<u64>>];

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn deref(&self) -> &Self::Target {
        unsafe { slice::from_raw_parts(self.entries.as_ptr().cast(), self.entries.len()) }
    }
}

impl DerefMut for TranspositionTable {
    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        unsafe { slice::from_raw_parts_mut(self.entries.as_mut_ptr().cast(), self.entries.len()) }
    }
}

#[derive(Debug)]
#[debug("ValueTable({})", entries.len())]
pub struct ValueTable {
    entries: HugePages<Atomic<Vault<Value, u32>>>,
}

impl ValueTable {
    const BASELINE: usize = 8 << 20;

    #[inline(always)]
    fn capacity(size: HashSize) -> usize {
        (vt_size(size) + Self::BASELINE) / size_of::<u32>()
    }

    #[inline(always)]
    pub fn new(size: HashSize) -> Self {
        Self {
            entries: HugePages::zeroed(Self::capacity(size)),
        }
    }

    #[inline(always)]
    pub fn resize(&mut self, size: HashSize) {
        self.entries.zeroed_in_place(Self::capacity(size));
    }

    #[inline(always)]
    pub fn collapse(&self) {
        self.entries.collapse();
    }

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    pub fn store(&self, key: Zobrist, value: Value) {
        self.entries[key].store(Vault::close(key, value), Relaxed);
    }

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    pub fn load(&self, key: Zobrist) -> Option<Value> {
        self.entries[key].load(Relaxed).open(key)
    }

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    pub fn prefetch(&self, key: Zobrist) {
        ptr::from_ref(&self.entries[key]).prefetch();
    }
}

impl Deref for ValueTable {
    type Target = [UnsafeCell<MaybeUninit<u32>>];

    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn deref(&self) -> &Self::Target {
        unsafe { slice::from_raw_parts(self.entries.as_ptr().cast(), self.entries.len()) }
    }
}

impl DerefMut for ValueTable {
    #[inline(always)]
    #[cfg_attr(feature = "no_panic", no_panic::no_panic)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        unsafe { slice::from_raw_parts_mut(self.entries.as_mut_ptr().cast(), self.entries.len()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Debug;
    use test_strategy::proptest;

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn hash_size_is_split_between_tables(s: HashSize) {
        assert!(s.get() >= tt_size(s) + vt_size(s));
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn tt_allocates_up_to_tt_size(s: HashSize) {
        assert!(tt_size(s) >= TranspositionTable::new(s).len() * size_of::<u64>());
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn tt_resizes_up_to_tt_size(s: HashSize, t: HashSize) {
        let mut tt = TranspositionTable::new(s);
        tt.resize(t);
        assert!(tt_size(t) >= tt.len() * size_of::<u64>());
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn tt_load_returns_none_if_slot_is_empty(s: HashSize, k: Zobrist) {
        let mut tt = TranspositionTable::new(s);
        tt.bucket_mut(k)[0] = zeroed();
        assert_eq!(tt.load(k), None);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn tt_load_returns_none_if_key_does_not_match(s: HashSize, k: Zobrist, v: Transposition) {
        let mut tt = TranspositionTable::new(s);
        *tt.bucket_mut(k)[0].get_mut() = Vault::close(!k, v);
        assert_eq!(tt.load(k), None);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn tt_load_returns_some_if_key_matches(s: HashSize, k: Zobrist, v: Transposition) {
        let mut tt = TranspositionTable::new(s);
        *tt.bucket_mut(k)[0].get_mut() = Vault::close(k, v);
        assert_eq!(tt.load(k), Some(v));
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn tt_stores_value_if_slot_is_empty(s: HashSize, k: Zobrist, mut v: Transposition) {
        let mut tt = TranspositionTable::new(s);
        tt.bucket_mut(k)[0] = zeroed();
        tt.store(k, v);
        v.age = *tt.age.get_mut();
        assert_eq!(tt.load(k), Some(v));
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn tt_store_replaces_value_if_key_does_not_match(
        s: HashSize,
        k: Zobrist,
        u: Transposition,
        mut v: Transposition,
    ) {
        let mut tt = TranspositionTable::new(s);
        *tt.bucket_mut(k)[0].get_mut() = Vault::close(!k, u);
        tt.store(k, v);
        v.age = *tt.age.get_mut();
        assert_eq!(tt.load(k), Some(v));
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn tt_store_replaces_value_if_age_is_different(
        s: HashSize,
        k: Zobrist,
        #[filter(#u.age != zeroed())] u: Transposition,
        mut v: Transposition,
    ) {
        let mut tt = TranspositionTable::new(s);
        tt.store(k, u);
        tt.age();
        tt.store(k, v);
        v.age = *tt.age.get_mut();
        v.best = v.best.or(u.best);
        assert_eq!(tt.load(k), Some(v));
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn tt_store_replaces_value_by_quality(
        s: HashSize,
        k: Zobrist,
        u: Transposition,
        #[filter(#v.quality().partial_cmp(&#u.quality()) != Some(Less))] mut v: Transposition,
    ) {
        let mut tt = TranspositionTable::new(s);
        tt.store(k, u);
        tt.store(k, v);
        v.age = *tt.age.get_mut();
        v.best = v.best.or(u.best);
        assert_eq!(tt.load(k), Some(v));
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn tt_store_prefers_empty_slot_over_evicting(
        s: HashSize,
        k: Zobrist,
        u: Transposition,
        mut v: Transposition,
    ) {
        let mut tt = TranspositionTable::new(s);
        *tt.bucket_mut(k)[1].get_mut() = Vault::close(!k, u);

        tt.store(k, v);
        v.age = *tt.age.get_mut();
        assert_eq!(tt.load(k), Some(v));
        assert_eq!(tt.bucket(k)[0].load(Relaxed).open(k), Some(v));
        assert_eq!(tt.bucket(k)[1].load(Relaxed).open(!k), Some(u));
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn tt_store_evicts_least_relevant_entry(
        s: HashSize,
        k: Zobrist,
        b: [Transposition; TranspositionTable::BUCKETS],
        mut u: Transposition,
    ) {
        let mut tt = TranspositionTable::new(s);
        for (i, t) in b.iter().enumerate() {
            *tt.bucket_mut(k)[i].get_mut() = Vault::close(!k, *t);
        }

        let age = *tt.age.get_mut();
        let worst = b.iter().enumerate().min_by_key(|(_, u)| u.relevance(age));
        let idx = worst.map(|(i, _)| i).unwrap();

        tt.store(k, u);
        u.age = *tt.age.get_mut();
        assert_eq!(tt.bucket(k)[idx].load(Relaxed).open(k), Some(u));
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn vt_allocates_up_to_vt_size(s: HashSize) {
        assert!(vt_size(s) + ValueTable::BASELINE >= ValueTable::new(s).len() * size_of::<u32>());
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn vt_resizes_up_to_vt_size(s: HashSize, t: HashSize) {
        let mut vt = ValueTable::new(s);
        vt.resize(t);
        assert!(vt_size(t) + ValueTable::BASELINE >= vt.len() * size_of::<u32>());
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn vt_load_returns_none_if_slot_is_empty(s: HashSize, k: Zobrist) {
        let mut vt = ValueTable::new(s);
        *vt.entries[k].get_mut() = zeroed();
        assert_eq!(vt.load(k), None);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn vt_load_returns_none_if_key_does_not_match(s: HashSize, k: Zobrist, v: Value) {
        let mut vt = ValueTable::new(s);
        *vt.entries[k].get_mut() = Vault::close(!k, v);
        assert_eq!(vt.load(k), None);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn vt_load_returns_some_if_key_matches(s: HashSize, k: Zobrist, v: Value) {
        let mut vt = ValueTable::new(s);
        *vt.entries[k].get_mut() = Vault::close(k, v);
        assert_eq!(vt.load(k), Some(v));
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn vt_stores_value_if_slot_is_empty(s: HashSize, k: Zobrist, v: Value) {
        let mut vt = ValueTable::new(s);
        *vt.entries[k].get_mut() = zeroed();
        vt.store(k, v);
        assert_eq!(vt.load(k), Some(v));
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn vt_store_always_replaces_value_if_one_exists(
        s: HashSize,
        k: Zobrist,
        u: Value,
        l: Zobrist,
        v: Value,
    ) {
        let mut vt = ValueTable::new(s);
        *vt.entries[k].get_mut() = Vault::close(l, u);
        vt.store(k, v);
        assert_eq!(vt.load(k), Some(v));
    }
}
