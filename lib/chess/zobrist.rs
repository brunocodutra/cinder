use crate::chess::{Castles, File, Piece, PieceTo, Square};
use crate::simd::*;
use crate::util::{Key, Num};
use bytemuck::{Pod, Zeroable, zeroed};

/// A type representing a [`Position`]'s [zobrist hashes](`Zobrists`).
pub type Zobrist = Key;

#[derive(Debug, Clone, Copy, Zeroable, Pod)]
#[repr(C)]
pub struct ZobristNumbers {
    pieces: PieceTo<u64>,
    castles: [u64; 16],
    en_passant: [u64; 8],
    turn: u64,
}

/// Zobrist constants initialized using the [SplitMix64] PRNG.
///
/// [SplitMix64]: https://prng.di.unimi.it/splitmix64.c
const ZOBRIST: Aligned<ZobristNumbers> = const {
    let mut zobrist: Aligned<ZobristNumbers> = zeroed();
    let numbers = zobrist.cast_mut::<[u64; size_of::<ZobristNumbers>() / size_of::<u64>()]>();
    let mut state = 0xD3E3EBD8177E5203u64;

    let mut i = 0;
    while i < numbers.len() {
        state = state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        numbers[i] = z ^ (z >> 31);
        i += 1;
    }

    zobrist
};

const impl ZobristNumbers {
    #[inline(always)]
    pub fn psq(piece: Piece, sq: Square) -> Zobrist {
        Zobrist::new(ZOBRIST.pieces[piece][sq])
    }

    #[inline(always)]
    pub fn castling(castles: Castles) -> Zobrist {
        Zobrist::new(ZOBRIST.castles[castles])
    }

    #[inline(always)]
    pub fn en_passant(file: File) -> Zobrist {
        Zobrist::new(ZOBRIST.en_passant[file])
    }

    #[inline(always)]
    pub fn turn() -> Zobrist {
        Zobrist::new(ZOBRIST.turn)
    }
}
