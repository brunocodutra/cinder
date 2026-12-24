use crate::util::Assume;
use byteorder::{ByteOrder, LE};
use memmap2::{Mmap, MmapOptions};
use std::{io, path::Path, slice::SliceIndex};

#[derive(Debug)]
pub struct RandomAccessFile {
    mmap: Mmap,
}

impl RandomAccessFile {
    /// Opens a file for random read requests.
    pub fn new(path: &Path) -> io::Result<Self> {
        let mut open_options = std::fs::OpenOptions::new();

        #[cfg(windows)]
        let open_options = {
            use std::os::windows::fs::OpenOptionsExt;
            use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_RANDOM_ACCESS;
            open_options.custom_flags(FILE_FLAG_RANDOM_ACCESS)
        };

        let file = open_options.read(true).open(path)?;
        let mmap = unsafe { MmapOptions::new().map(&file)? };

        #[cfg(unix)]
        mmap.advise(memmap2::Advice::Random)?;

        Ok(RandomAccessFile { mmap })
    }

    /// Reads the range of bytes specified.
    #[inline(always)]
    pub fn read<I: SliceIndex<[u8]>>(&self, i: I) -> &I::Output {
        self.mmap.get(i).assume()
    }

    /// Reads a little-endian `u8` at the given offset.
    #[inline(always)]
    pub fn read_u8(&self, offset: usize) -> u8 {
        *self.read(offset)
    }

    /// Reads a little-endian `u16` at the given offset.
    #[inline(always)]
    pub fn read_u16(&self, offset: usize) -> u16 {
        LE::read_u16(self.read(offset..offset + 2))
    }

    /// Reads a little-endian `u32` at the given offset.
    #[inline(always)]
    pub fn read_u32(&self, offset: usize) -> u32 {
        LE::read_u32(self.read(offset..offset + 4))
    }
}
