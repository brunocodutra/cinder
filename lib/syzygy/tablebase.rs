use crate::chess::{Castles, Piece, Position};
use crate::syzygy::{Dtz, DtzTable, Material, NormalizedMaterial, TableDescriptor, Wdl, WdlTable};
use crate::util::{Int, Num};
use rustc_hash::FxBuildHasher;
use std::collections::{HashMap, hash_map::Entry};
use std::{ffi::OsStr, io, iter::repeat_n, path::Path, str::FromStr};

/// Syzygy tables are available for up to 7 pieces.
pub const MAX_PIECES: usize = 7;

/// A collection of tables.
#[derive(Debug, Default)]
pub struct Tablebase {
    max_pieces: usize,
    wdl: HashMap<NormalizedMaterial, WdlTable, FxBuildHasher>,
    dtz: HashMap<NormalizedMaterial, DtzTable, FxBuildHasher>,
}

/// WDL value corrected for zeroing moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DtzWdl {
    /// The best move is a zeroing capture or pawn move.
    Zeroing(Wdl),
    /// The best move may not be zeroing.
    MaybeNotZeroing(Wdl),
}

impl Tablebase {
    /// Load Syzygy table from a file.
    pub fn load(&mut self, file: &Path) -> io::Result<()> {
        let Some(stem) = file.file_stem().and_then(OsStr::to_str) else {
            return Err(io::ErrorKind::InvalidFilename.into());
        };

        let Some(ext) = file.extension().and_then(OsStr::to_str) else {
            return Err(io::ErrorKind::InvalidFilename.into());
        };

        let Ok(material) = Material::from_str(stem) else {
            return Err(io::ErrorKind::InvalidFilename.into());
        };

        let pieces = material.count();
        let material = material.normalize();

        if pieces > MAX_PIECES {
            return Err(io::ErrorKind::InvalidData.into());
        }

        if ext.eq_ignore_ascii_case(Wdl::EXTENSION) {
            if let Entry::Vacant(e) = self.wdl.entry(material) {
                e.insert(WdlTable::new(file, material)?);
            }
        } else if ext.eq_ignore_ascii_case(Dtz::EXTENSION) {
            if let Entry::Vacant(e) = self.dtz.entry(material) {
                e.insert(DtzTable::new(file, material)?);
            }
        } else {
            return Err(io::ErrorKind::Unsupported.into());
        }

        self.max_pieces = self.max_pieces.max(pieces);

        Ok(())
    }

    /// Returns the maximum number of pieces across all added tables.
    pub fn max_pieces(&self) -> usize {
        self.max_pieces
    }

    /// Probes the WDL tablebase for the true WDL of this position.
    pub fn probe_wdl(&self, pos: &Position) -> Option<Wdl> {
        if pos.castles() == Castles::none() {
            self.search_wdl(pos)
        } else {
            None
        }
    }

    /// Probes the DTZ tablebase for the true DTZ of this position.
    pub fn probe_dtz(&self, pos: &Position) -> Option<Dtz> {
        if pos.castles() == Castles::none() {
            self.search_dtz(pos)
        } else {
            None
        }
    }

    fn search_wdl(&self, pos: &Position) -> Option<Wdl> {
        let moves = pos.moves();

        let mut captures = 0;
        let mut best = Wdl::Loss;
        for m in moves.iter().filter(|m| m.is_capture()) {
            captures += 1;
            let mut next = *pos;
            next.play(*m);
            let value = -self.search_wdl(&next)?;
            if value > best {
                best = value;
                if value >= Wdl::Win {
                    return Some(Wdl::Win);
                }
            }
        }

        if captures == 0 || captures < moves.len() {
            Some(self.get_wdl(pos)?.max(best))
        } else {
            Some(best)
        }
    }

    fn search_dtz_wdl(&self, pos: &Position, material: Material) -> Option<DtzWdl> {
        let moves = pos.moves();

        let mut zeroing = 0;
        let mut best = Wdl::Loss;
        for m in moves.iter().filter(|m| pos.is_zeroing(**m)) {
            zeroing += 1;
            let mut next = *pos;
            next.play(*m);
            match -self.search_wdl(&next)? {
                Wdl::Win => return Some(DtzWdl::Zeroing(Wdl::Win)),
                value => best = best.max(value),
            }
        }

        let are_all_zeroing = zeroing > 0 && zeroing == moves.len();
        let value = if !are_all_zeroing {
            self.get_wdl_with_material(pos, material)?
        } else {
            best
        };

        if best < value {
            Some(DtzWdl::MaybeNotZeroing(value))
        } else if best > Wdl::Draw || are_all_zeroing {
            Some(DtzWdl::Zeroing(best))
        } else {
            Some(DtzWdl::MaybeNotZeroing(best))
        }
    }

    fn search_dtz(&self, pos: &Position) -> Option<Dtz> {
        let material: Material = Piece::iter()
            .flat_map(|p| repeat_n(p, pos.by_piece(p).count().cast()))
            .collect();

        use DtzWdl::*;
        let wdl = match self.search_dtz_wdl(pos, material)? {
            Zeroing(Wdl::Draw) | MaybeNotZeroing(Wdl::Draw) => return Some(Dtz::new(0)),
            Zeroing(wdl) => return Some(Dtz::from(wdl)),
            MaybeNotZeroing(wdl) => wdl,
        };

        let table = self.dtz.get(&material.normalize())?;
        if let Some(plies) = table.probe(pos, material, wdl) {
            return Some(Dtz::from(wdl).stretch(plies));
        }

        // DTZ tables store one side to move; search one ply otherwise.
        let mut best: Option<Dtz> = None;
        for m in pos.moves().iter().copied() {
            let is_zeroing = pos.is_zeroing(m);

            let mut next = *pos;
            next.play(m);

            let mut dtz = if is_zeroing {
                -Dtz::from(self.search_wdl(&next)?)
            } else {
                -self.search_dtz(&next)?
            };

            if dtz == Dtz::new(1) && next.is_checkmate() {
                best = Some(Dtz::new(1));
            }

            if !is_zeroing {
                dtz = dtz.stretch(1);
            }

            let keeps_wdl = match wdl {
                Wdl::Win | Wdl::CursedWin => dtz > 0,
                Wdl::Loss | Wdl::BlessedLoss => dtz < 0,
                Wdl::Draw => false,
            };

            if keeps_wdl {
                best = Some(best.map_or(dtz, |current| current.min(dtz)));
            }
        }

        best.or_else(|| Some(Dtz::new(-1)))
    }

    fn get_wdl(&self, pos: &Position) -> Option<Wdl> {
        if pos.occupied().count() == 2 {
            Some(Wdl::Draw)
        } else {
            let material: Material = Piece::iter()
                .flat_map(|p| repeat_n(p, pos.by_piece(p).count().cast()))
                .collect();

            self.get_wdl_with_material(pos, material)
        }
    }

    fn get_wdl_with_material(&self, pos: &Position, material: Material) -> Option<Wdl> {
        if pos.occupied().count() == 2 {
            Some(Wdl::Draw)
        } else {
            Some(self.wdl.get(&material.normalize())?.probe(pos, material))
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::syzygy::tests::{KNVK_RTBW, KNVKN_RTBZ};
    use std::{fs::File, io::Write};
    use tempfile::TempDir;
    use test_strategy::proptest;

    #[proptest(cases = 1)]
    #[cfg_attr(miri, ignore)]
    fn loads_wdl_table() {
        let tmp = TempDir::new()?;
        let file = tmp.path().join("KNvK.rtbw");
        File::create(&file)?.write_all(KNVK_RTBW)?;

        let mut tablebase = Tablebase::default();
        assert_eq!(tablebase.load(&file).map_err(|e| e.kind()), Ok(()));
        assert_eq!(tablebase.wdl.len(), 1);
        assert_eq!(tablebase.dtz.len(), 0);

        let material = Material::from_str("KNvK")?.normalize();
        assert!(tablebase.wdl.contains_key(&material));
    }

    #[proptest(cases = 1)]
    #[cfg_attr(miri, ignore)]
    fn loads_dtz_table() {
        let tmp = TempDir::new()?;
        let file = tmp.path().join("KNvKN.rtbz");
        File::create(&file)?.write_all(KNVKN_RTBZ)?;

        let mut tablebase = Tablebase::default();
        assert_eq!(tablebase.load(&file).map_err(|e| e.kind()), Ok(()));
        assert_eq!(tablebase.wdl.len(), 0);
        assert_eq!(tablebase.dtz.len(), 1);

        let material = Material::from_str("KNvKN")?.normalize();
        assert!(tablebase.dtz.contains_key(&material));
    }

    #[proptest(cases = 1)]
    #[cfg_attr(miri, ignore)]
    fn load_ignores_extension_casing() {
        let tmp = TempDir::new()?;

        let mut tablebase = Tablebase::default();

        let file = tmp.path().join("KNvK.RTBW");
        File::create(&file)?.write_all(KNVK_RTBW)?;
        assert_eq!(tablebase.load(&file).map_err(|e| e.kind()), Ok(()));

        let file = tmp.path().join("KNvKN.RTBZ");
        File::create(&file)?.write_all(KNVKN_RTBZ)?;
        assert_eq!(tablebase.load(&file).map_err(|e| e.kind()), Ok(()));

        assert_eq!(tablebase.wdl.len(), 1);
        assert_eq!(tablebase.dtz.len(), 1);
    }

    #[proptest(cases = 1)]
    #[cfg_attr(miri, ignore)]
    fn load_skips_repeated_table() {
        let tmp = TempDir::new()?;

        let mut tablebase = Tablebase::default();

        let file = tmp.path().join("KNvK.rtbw");
        File::create(&file)?.write_all(KNVK_RTBW)?;
        assert_eq!(tablebase.load(&file).map_err(|e| e.kind()), Ok(()));

        let file = tmp.path().join("KNvKN.rtbz");
        File::create(&file)?.write_all(KNVKN_RTBZ)?;
        assert_eq!(tablebase.load(&file).map_err(|e| e.kind()), Ok(()));

        let file = tmp.path().join("KvKN.rtbw");
        File::create(&file)?;
        assert_eq!(tablebase.load(&file).map_err(|e| e.kind()), Ok(()));

        let file = tmp.path().join("KNvNK.rtbz");
        File::create(&file)?;
        assert_eq!(tablebase.load(&file).map_err(|e| e.kind()), Ok(()));

        assert_eq!(tablebase.wdl.len(), 1);
        assert_eq!(tablebase.dtz.len(), 1);
    }

    #[proptest(cases = 1)]
    #[cfg_attr(miri, ignore)]
    fn loading_larger_table_increases_max_pieces() {
        let tmp = TempDir::new()?;
        let mut tablebase = Tablebase::default();

        let file = tmp.path().join("KNvK.rtbw");
        File::create(&file)?.write_all(KNVK_RTBW)?;

        tablebase.load(&file)?;
        assert_eq!(tablebase.max_pieces(), 3);

        let file = tmp.path().join("KNvKN.rtbz");
        File::create(&file)?.write_all(KNVKN_RTBZ)?;

        tablebase.load(&file)?;
        assert_eq!(tablebase.max_pieces, 4);

        assert_eq!(tablebase.wdl.len(), 1);
        assert_eq!(tablebase.dtz.len(), 1);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn loading_smaller_table_does_not_decrease_max_pieces() {
        let tmp = TempDir::new()?;
        let mut tablebase = Tablebase::default();

        let file = tmp.path().join("KNvKN.rtbz");
        File::create(&file)?.write_all(KNVKN_RTBZ)?;

        tablebase.load(&file)?;
        assert_eq!(tablebase.max_pieces, 4);

        let file = tmp.path().join("KNvK.rtbw");
        File::create(&file)?.write_all(KNVK_RTBW)?;

        tablebase.load(&file)?;
        assert_eq!(tablebase.max_pieces(), 4);

        assert_eq!(tablebase.wdl.len(), 1);
        assert_eq!(tablebase.dtz.len(), 1);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn loading_file_with_empty_stem_fails(#[strategy("[.][A-Za-z0-9_]{1,10}")] ext: String) {
        let tmp = TempDir::new()?;
        let file = tmp.path().join(ext);
        File::create(&file)?;

        let mut tablebase = Tablebase::default();

        assert_eq!(
            tablebase.load(&file).map_err(|e| e.kind()),
            Err(io::ErrorKind::InvalidFilename)
        );
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn loading_file_with_empty_extension_fails(#[strategy("[A-Za-z0-9_]{1,10}[.]?")] stem: String) {
        let tmp = TempDir::new()?;
        let file = tmp.path().join(stem);
        File::create(&file)?;

        let mut tablebase = Tablebase::default();

        assert_eq!(
            tablebase.load(&file).map_err(|e| e.kind()),
            Err(io::ErrorKind::InvalidFilename)
        );
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn loading_file_with_invalid_material_fails(
        #[filter(Material::from_str(&#stem).is_err())]
        #[strategy("[A-Za-z0-9_]{1,10}")]
        stem: String,
        #[strategy("(rtbw)|(rtbz)")] ext: String,
    ) {
        let tmp = TempDir::new()?;
        let file = tmp.path().join(format!("{stem}.{ext}"));
        File::create(&file)?;

        let mut tablebase = Tablebase::default();

        assert_eq!(
            tablebase.load(&file).map_err(|e| e.kind()),
            Err(io::ErrorKind::InvalidFilename)
        );
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn loading_file_with_too_many_pieces_fails(
        #[strategy("[PNBRQ]{6,}")] stem: String,
        #[strategy("(rtbw)|(rtbz)")] ext: String,
    ) {
        let tmp = TempDir::new()?;
        let file = tmp.path().join(format!("K{stem}vK.{ext}"));
        File::create(&file)?;

        let mut tablebase = Tablebase::default();

        assert_eq!(
            tablebase.load(&file).map_err(|e| e.kind()),
            Err(io::ErrorKind::InvalidData)
        );
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn loading_file_with_unsupported_extension_fails(
        #[strategy("[PNBRQ]{1,5}")] stem: String,
        #[filter(!#ext.to_lowercase().starts_with("rtb"))]
        #[strategy("[A-Za-z0-9_]{1,10}")]
        ext: String,
    ) {
        let tmp = TempDir::new()?;
        let file = tmp.path().join(format!("K{stem}vK.{ext}"));
        File::create(&file)?;

        let mut tablebase = Tablebase::default();

        assert_eq!(
            tablebase.load(&file).map_err(|e| e.kind()),
            Err(io::ErrorKind::Unsupported)
        );
    }
}
