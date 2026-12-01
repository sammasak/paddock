//! MoE expert offload, the storage side of a disk backing: an immutable
//! artifact of repacked expert records that a slot-cache miss reads from,
//! and the bounded staging pool those reads land in.
//!
//! The host-mapped backing needs none of this: its planes are device
//! addressable and the fill kernel reads them in place. A disk record is not
//! a device pointer, so a miss is a positioned read into a staging buffer
//! and then a copy into the slot. Both backings describe experts with the
//! same [`ExpertLayerLayout`]; an artifact whose layout differs from the
//! model's is refused at open. Opening, not writing, is the gate: nothing is
//! trusted from a file that has not passed [`DiskExpertStore::open`].
//!
//! One file per model, little-endian:
//!
//! - header: magic `PDXA`, format version, the caller's 32-byte identity
//!   (what the artifact was produced from), layer count, expert count, then
//!   per layer the three plane geometries (ggml type, dims, data and scale
//!   bytes per expert);
//! - a BLAKE3 digest of the header, so a flipped geometry field that leaves
//!   every size unchanged is still caught;
//! - a BLAKE3 digest per `(layer, expert)` record;
//! - the records, layer-major, from the first [`RECORD_ALIGN`] boundary
//!   after the digests. A record is one expert's six streams back to back in
//!   [`ExpertLayerLayout::strides`] order, zero-padded to a multiple of
//!   [`RECORD_ALIGN`], so a miss is one read and every read is aligned for
//!   unbuffered IO whatever alignment the device probe elects.
//!
//! Every offset is derived with checked arithmetic and the file length must
//! match the header exactly. A short read, a digest mismatch or a foreign
//! identity is an error, never a partly filled buffer handed on.

use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use paddock_models::ggml_type::GgmlType;
use paddock_models::mapped::MappedGguf;

use super::moe_cache::{ExpertLayerLayout, ExpertPlaneLayout};
use super::{GpuError, GpuExecutor, from_driver};
use crate::kv_tier::io::{AlignedBuf, Backend};

const MAGIC: [u8; 4] = *b"PDXA";
const VERSION: u32 = 1;
/// magic, version, identity, n_layers, n_expert.
const FIXED_HEADER: u64 = 4 + 4 + 32 + 4 + 4;
/// ty + three dims + data and scale bytes per expert, per plane.
const PLANE_HEADER: u64 = 4 + 3 * 8 + 8 + 8;
const DIGEST: u64 = 32;
/// Record alignment in the file: the largest alignment `kv_tier::io`'s
/// probe can elect, so a record read is aligned on every device.
const RECORD_ALIGN: u64 = crate::kv_tier::io::MAX_ALIGN;
/// Sanity ceilings for a header read from disk, far above any real model;
/// they keep a corrupt header from sizing a huge allocation.
const MAX_LAYERS: u32 = 4096;
const MAX_EXPERTS: u32 = 1 << 16;

pub(super) type Identity = [u8; 32];

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

fn overflow() -> io::Error {
    invalid("offset arithmetic overflows")
}

fn to_u64(v: usize) -> io::Result<u64> {
    u64::try_from(v).map_err(|_| overflow())
}

fn align_up(v: u64) -> io::Result<u64> {
    v.checked_next_multiple_of(RECORD_ALIGN)
        .ok_or_else(overflow)
}

/// Bytes of one record (one expert's six streams) of `l`, unpadded.
fn record_len(l: &ExpertLayerLayout) -> io::Result<u64> {
    l.strides()
        .into_iter()
        .try_fold(0u64, |a, b| a.checked_add(b))
        .ok_or_else(overflow)
}

/// Where the parts of an artifact with `n_layers` x `n_expert` records sit.
struct Frame {
    header_len: u64,
    digests_at: u64,
    records_at: u64,
}

impl Frame {
    fn new(n_layers: u32, n_expert: u32) -> io::Result<Self> {
        let (l, e) = (u64::from(n_layers), u64::from(n_expert));
        let header_len = l
            .checked_mul(3 * PLANE_HEADER)
            .and_then(|v| v.checked_add(FIXED_HEADER))
            .ok_or_else(overflow)?;
        let digests_at = header_len.checked_add(DIGEST).ok_or_else(overflow)?;
        let end = l
            .checked_mul(e)
            .and_then(|v| v.checked_mul(DIGEST))
            .and_then(|v| v.checked_add(digests_at))
            .ok_or_else(overflow)?;
        Ok(Self {
            header_len,
            digests_at,
            records_at: align_up(end)?,
        })
    }
}

/// One layer's records in the file.
#[derive(Clone, Copy)]
struct Span {
    first: u64,
    len: u64,
    stride: u64,
}

/// The spans of `layouts`' records from `at`, and where they end.
fn spans(
    layouts: &[ExpertLayerLayout],
    n_expert: u32,
    mut at: u64,
) -> io::Result<(Vec<Span>, u64)> {
    let mut out = Vec::with_capacity(layouts.len());
    for l in layouts {
        let len = record_len(l)?;
        let stride = align_up(len)?;
        out.push(Span {
            first: at,
            len,
            stride,
        });
        at = stride
            .checked_mul(u64::from(n_expert))
            .and_then(|v| v.checked_add(at))
            .ok_or_else(overflow)?;
    }
    Ok((out, at))
}

fn encode_plane(h: &mut Vec<u8>, p: &ExpertPlaneLayout) -> io::Result<()> {
    let (ty, dims, data, scales) = p.parts();
    h.extend_from_slice(&ty.raw().to_le_bytes());
    for v in dims.iter().chain([&data, &scales]) {
        h.extend_from_slice(&to_u64(*v)?.to_le_bytes());
    }
    Ok(())
}

/// Little-endian cursor over a header read from disk.
struct Fields<'a>(&'a [u8]);

impl Fields<'_> {
    fn take<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let (head, rest) = self
            .0
            .split_first_chunk::<N>()
            .ok_or_else(|| invalid("header truncated"))?;
        self.0 = rest;
        Ok(*head)
    }

    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take()?))
    }

    fn usize(&mut self) -> io::Result<usize> {
        usize::try_from(u64::from_le_bytes(self.take()?)).map_err(|_| overflow())
    }

    fn plane(&mut self) -> io::Result<ExpertPlaneLayout> {
        let ty = GgmlType::from_raw(self.u32()?);
        let dims = [self.usize()?, self.usize()?, self.usize()?];
        let total = |per: usize| per.checked_mul(dims[2]).ok_or_else(overflow);
        let (data, scales) = (total(self.usize()?)?, total(self.usize()?)?);
        ExpertPlaneLayout::new(&dims, ty, data, scales).map_err(|e| invalid(e.to_string()))
    }
}

/// Writes an artifact one layer, then one expert record, at a time, so
/// producing it never holds more than one record in host memory and never
/// needs every layout up front. The file appears under its final name only
/// after every record, the header and the digests are written and synced;
/// a writer dropped before [`ExpertArtifactWriter::finish`] removes its
/// temporary file.
pub(super) struct ExpertArtifactWriter {
    file: File,
    tmp: PathBuf,
    path: PathBuf,
    header: Vec<u8>,
    n_layers: u32,
    n_expert: u32,
    digests: Vec<u8>,
    /// The open layer's span, the records written into it and its end.
    layer: Option<(Span, u32, u64)>,
    layers_done: u32,
    next_at: u64,
    done: bool,
}

impl ExpertArtifactWriter {
    /// Start `path` for `n_layers` layers of `n_expert` experts. The
    /// temporary sibling `<path>.partial` is held under an exclusive lock: a
    /// second writer for the same artifact fails instead of interleaving,
    /// and one left unlocked by a writer that died is started over.
    pub(super) fn create(
        path: &Path,
        identity: &Identity,
        n_layers: usize,
        n_expert: usize,
    ) -> io::Result<Self> {
        let (Ok(nl), Ok(ne)) = (u32::try_from(n_layers), u32::try_from(n_expert)) else {
            return Err(overflow());
        };
        if nl == 0 || nl > MAX_LAYERS || ne == 0 || ne > MAX_EXPERTS {
            return Err(invalid(format!(
                "{n_layers} layers of {n_expert} experts is outside what a reader accepts"
            )));
        }
        let frame = Frame::new(nl, ne)?;
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(".partial");
        let tmp = PathBuf::from(tmp);
        let file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(&tmp)?;
        match file.try_lock() {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => {
                let busy = format!("{}: another writer holds it", tmp.display());
                return Err(io::Error::new(io::ErrorKind::AlreadyExists, busy));
            }
            Err(std::fs::TryLockError::Error(e)) => return Err(e),
        }
        // a writer that finished between the open and the lock has renamed
        // the file held here into place: never truncate a published artifact
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let (held, named) = (file.metadata()?, std::fs::metadata(&tmp)?);
            if (held.dev(), held.ino()) != (named.dev(), named.ino()) {
                let raced = format!("{}: another writer just published it", tmp.display());
                return Err(io::Error::new(io::ErrorKind::AlreadyExists, raced));
            }
        }
        // unlocked: left by a writer that died, so this one starts it over
        file.set_len(0)?;
        let mut header = Vec::with_capacity(frame.header_len as usize);
        header.extend_from_slice(&MAGIC);
        header.extend_from_slice(&VERSION.to_le_bytes());
        header.extend_from_slice(identity);
        header.extend_from_slice(&nl.to_le_bytes());
        header.extend_from_slice(&ne.to_le_bytes());
        let mut w = Self {
            file,
            tmp,
            path: path.to_path_buf(),
            header,
            next_at: frame.records_at,
            n_layers: nl,
            n_expert: ne,
            digests: Vec::with_capacity(n_layers * n_expert * DIGEST as usize),
            layer: None,
            layers_done: 0,
            done: false,
        };
        w.file.seek(SeekFrom::Start(w.next_at))?;
        Ok(w)
    }

    /// Open the next layer; the previous one must hold all its records.
    pub(super) fn begin_layer(&mut self, layout: &ExpertLayerLayout) -> io::Result<()> {
        if self.layer.is_some() {
            return Err(invalid("a layer was begun before the last one was full"));
        }
        if self.layers_done == self.n_layers {
            return Err(invalid("more layers than the artifact was created for"));
        }
        if to_u64(layout.n_expert())? != u64::from(self.n_expert) {
            return Err(invalid(format!(
                "a layer of {} experts in an artifact of {}",
                layout.n_expert(),
                self.n_expert
            )));
        }
        let (span, end) = spans(std::slice::from_ref(layout), self.n_expert, self.next_at)?;
        for p in layout.planes() {
            encode_plane(&mut self.header, p)?;
        }
        self.layer = Some((span[0], 0, end));
        Ok(())
    }

    /// Append the open layer's next record, in expert order.
    pub(super) fn push_expert(&mut self, record: &[u8]) -> io::Result<()> {
        let (span, written, end) = self
            .layer
            .as_mut()
            .ok_or_else(|| invalid("a record outside a layer"))?;
        if to_u64(record.len())? != span.len {
            return Err(invalid(format!(
                "a {} byte record where the layout says {}",
                record.len(),
                span.len
            )));
        }
        static ZEROS: [u8; RECORD_ALIGN as usize] = [0; RECORD_ALIGN as usize];
        self.file.write_all(record)?;
        self.file
            .write_all(&ZEROS[..(span.stride - span.len) as usize])?;
        self.digests
            .extend_from_slice(blake3::hash(record).as_bytes());
        *written += 1;
        if *written == self.n_expert {
            self.next_at = *end;
            self.layer = None;
            self.layers_done += 1;
        }
        Ok(())
    }

    /// Write the header and digests, sync, and publish under the final name.
    pub(super) fn finish(mut self) -> io::Result<()> {
        if self.layer.is_some() || self.layers_done != self.n_layers {
            return Err(invalid(format!(
                "finished after {} of {} layers",
                self.layers_done, self.n_layers
            )));
        }
        let digest = *blake3::hash(&self.header).as_bytes();
        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(&self.header)?;
        self.file.write_all(&digest)?;
        self.file.write_all(&self.digests)?;
        self.file.sync_all()?;
        std::fs::rename(&self.tmp, &self.path)?;
        self.done = true;
        Ok(())
    }
}

impl Drop for ExpertArtifactWriter {
    fn drop(&mut self) {
        if !self.done {
            let _ = std::fs::remove_file(&self.tmp);
        }
    }
}

/// Where a disk backing's misses read expert records from. Split from the
/// artifact the way `kv_tier::transport` splits `TierTransport` from its
/// fake, so the miss path is tested without a file.
pub(super) trait ExpertRecordSource: Send + Sync {
    /// The layouts the records follow, one per MoE layer.
    fn layouts(&self) -> &[ExpertLayerLayout];

    /// Bytes and address alignment of a staging buffer that takes any
    /// record of this source.
    fn staging(&self) -> (usize, usize);

    /// Read `expert` of `layer` into the front of `dst` and check it against
    /// its digest; the record's length on success. On an error the contents
    /// of `dst` are unspecified and must not be used.
    fn read_record(&self, layer: usize, expert: usize, dst: &mut [u8]) -> io::Result<usize>;

    /// `(hits, admits)` of a host tier in front of the records, if any.
    fn tier_counts(&self) -> Option<(u64, u64)> {
        None
    }
}

/// An opened, header-verified artifact. Records are read through
/// `kv_tier::io`: positioned, unbuffered where the device probe allows,
/// split across its queue depth.
pub(super) struct DiskExpertStore {
    io: Backend,
    path: PathBuf,
    layouts: Vec<ExpertLayerLayout>,
    spans: Vec<Span>,
    n_expert: usize,
    digests: Vec<u8>,
    staging_len: usize,
}

impl DiskExpertStore {
    /// Open `path` and check that it was produced from `identity`, that its
    /// header is intact and describes exactly `expected` (the model's
    /// layouts, layer by layer), and that the file is exactly as long as it
    /// says. Opening probes the artifact's device through `kv_tier::io`
    /// (once per volume per process), which writes a probe file beside it:
    /// the artifact lives where paddock wrote it. Reads then use a handle
    /// opened read-only now, so the file read is the file checked.
    pub(super) fn open(
        path: &Path,
        identity: &Identity,
        expected: &[ExpertLayerLayout],
    ) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let mut fixed = [0u8; FIXED_HEADER as usize];
        file.read_exact(&mut fixed)?;
        let mut f = Fields(&fixed);
        if f.take::<4>()? != MAGIC {
            return Err(invalid("not an expert artifact"));
        }
        let version = f.u32()?;
        if version != VERSION {
            return Err(invalid(format!(
                "format version {version}, this build reads {VERSION}"
            )));
        }
        if &f.take::<32>()? != identity {
            return Err(invalid(
                "produced from a different model or kernel pack; regenerate it",
            ));
        }
        let (n_layers, n_expert) = (f.u32()?, f.u32()?);
        if n_layers == 0 || n_layers > MAX_LAYERS || n_expert == 0 || n_expert > MAX_EXPERTS {
            return Err(invalid(format!(
                "implausible header ({n_layers} layers, {n_expert} experts)"
            )));
        }
        let frame = Frame::new(n_layers, n_expert)?;
        let mut rest = vec![0u8; (frame.digests_at - FIXED_HEADER) as usize];
        file.read_exact(&mut rest)?;
        let (planes, stored) = rest.split_at(rest.len() - DIGEST as usize);
        let mut h = blake3::Hasher::new();
        h.update(&fixed);
        h.update(planes);
        if h.finalize().as_bytes()[..] != *stored {
            return Err(invalid("header fails its digest"));
        }
        let mut f = Fields(planes);
        let mut layouts = Vec::with_capacity(n_layers as usize);
        for _ in 0..n_layers {
            let l = ExpertLayerLayout::new([f.plane()?, f.plane()?, f.plane()?])
                .map_err(|e| invalid(e.to_string()))?;
            if to_u64(l.n_expert())? != u64::from(n_expert) {
                return Err(invalid(format!(
                    "a layer holds {} experts, the header says {n_expert}",
                    l.n_expert()
                )));
            }
            layouts.push(l);
        }
        if layouts != expected {
            return Err(invalid(
                "plane geometry differs from the model's; regenerate it",
            ));
        }
        let (spans, end) = spans(&layouts, n_expert, frame.records_at)?;
        if file_len != end {
            return Err(invalid(format!(
                "{file_len} bytes on disk, the header describes {end}"
            )));
        }
        let mut digests = vec![0u8; n_layers as usize * n_expert as usize * DIGEST as usize];
        file.read_exact(&mut digests)?;
        let staging_len = spans.iter().map(|s| s.stride).max().unwrap_or(0);
        let io = Backend::open(path.parent().unwrap_or(Path::new(".")))?;
        io.open_input(path)?;
        let store = Self {
            io,
            path: path.to_path_buf(),
            layouts,
            spans,
            n_expert: n_expert as usize,
            digests,
            staging_len: usize::try_from(staging_len).map_err(|_| overflow())?,
        };
        // a miss's read, run once now: a file the backend cannot serve is
        // refused at startup rather than on every miss
        let (len, align) = store.staging();
        store.read_record(0, 0, AlignedBuf::new(len, align as u64).slice_mut())?;
        Ok(store)
    }
}

impl ExpertRecordSource for DiskExpertStore {
    fn layouts(&self) -> &[ExpertLayerLayout] {
        &self.layouts
    }

    fn staging(&self) -> (usize, usize) {
        let align = if self.io.unbuffered() {
            self.io.align() as usize
        } else {
            1
        };
        (self.staging_len, align)
    }

    fn read_record(&self, layer: usize, expert: usize, dst: &mut [u8]) -> io::Result<usize> {
        let span = *self
            .spans
            .get(layer)
            .ok_or_else(|| invalid(format!("no layer {layer}")))?;
        if expert >= self.n_expert {
            return Err(invalid(format!("expert {expert} of {}", self.n_expert)));
        }
        let (stride, len) = (span.stride as usize, span.len as usize);
        let (_, align) = self.staging();
        if dst.len() < stride || !(dst.as_ptr() as usize).is_multiple_of(align) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "a {} byte staging buffer for a {stride} byte read at alignment {align}",
                    dst.len()
                ),
            ));
        }
        let off = span.first + span.stride * to_u64(expert)?;
        self.io.read_at(&self.path, &mut dst[..stride], off)?;
        let at = (layer * self.n_expert + expert) * DIGEST as usize;
        if blake3::hash(&dst[..len]).as_bytes()[..] != self.digests[at..at + DIGEST as usize] {
            return Err(invalid(format!(
                "layer {layer} expert {expert} fails its digest"
            )));
        }
        Ok(len)
    }
}

/// One pool's free buffer indices, shared with its leases.
type FreeList = Arc<Mutex<Vec<usize>>>;

/// Proof of holding one staging buffer of one pool. Not `Clone`, and
/// dropping it gives the buffer back, so a buffer returns exactly once and
/// never leaks: drop the lease only after the copy out of it has completed.
#[derive(Debug)]
pub(super) struct StagingLease {
    idx: usize,
    free: FreeList,
}

impl Drop for StagingLease {
    fn drop(&mut self) {
        self.free.lock().expect("staging free list").push(self.idx);
    }
}

/// A fixed set of equally sized staging buffers, allocated up front. The pool
/// never grows: when every buffer is leased, `acquire` returns `None` and the
/// caller waits for an in-flight copy to complete and drop its lease.
pub(super) struct StagingPool<B> {
    bufs: Vec<B>,
    free: FreeList,
}

impl<B: AsRef<[u8]> + AsMut<[u8]>> StagingPool<B> {
    /// `count` buffers of `len` bytes each from `alloc`.
    pub(super) fn new(
        count: usize,
        len: usize,
        mut alloc: impl FnMut(usize) -> io::Result<B>,
    ) -> io::Result<Self> {
        if count == 0 || len == 0 {
            return Err(invalid(format!("{count} staging buffers of {len} bytes")));
        }
        let mut bufs = Vec::with_capacity(count);
        for _ in 0..count {
            let b = alloc(len)?;
            if b.as_ref().len() != len {
                return Err(invalid(format!(
                    "the staging allocator returned {} bytes for {len}",
                    b.as_ref().len()
                )));
            }
            bufs.push(b);
        }
        Ok(Self {
            bufs,
            free: Arc::new(Mutex::new((0..count).rev().collect())),
        })
    }

    pub(super) fn available(&self) -> usize {
        self.free.lock().expect("staging free list").len()
    }

    pub(super) fn acquire(&self) -> Option<StagingLease> {
        let idx = self.free.lock().expect("staging free list").pop()?;
        let free = Arc::clone(&self.free);
        Some(StagingLease { idx, free })
    }

    /// The buffer `lease` holds; a lease of another pool is a bug.
    fn index(&self, lease: &StagingLease) -> usize {
        assert!(
            Arc::ptr_eq(&lease.free, &self.free),
            "a staging lease of another pool"
        );
        lease.idx
    }

    pub(super) fn buf(&self, lease: &StagingLease) -> &[u8] {
        self.bufs[self.index(lease)].as_ref()
    }

    pub(super) fn buf_mut(&mut self, lease: &StagingLease) -> &mut [u8] {
        let i = self.index(lease);
        self.bufs[i].as_mut()
    }
}

/// What an artifact must have been produced from: the kernel pack (it owns
/// the repack format) and, per expert tensor, its name, type, shape, length,
/// a 4 KiB stripe of every expert and the tensor's last 4 KiB. A mismatch
/// check, not a proof: it refuses a different file of the same architecture
/// without hashing all of it at every start, but weights edited in place
/// past an expert's first 4 KiB need the artifact deleted by hand.
pub(super) fn expert_identity(
    map: &MappedGguf,
    names: &[String],
    pack_version: [u32; 3],
) -> Result<Identity, GpuError> {
    const STRIPE: usize = 4 << 10;
    let mut h = blake3::Hasher::new();
    h.update(b"paddock moe expert artifact v1");
    for v in pack_version {
        h.update(&v.to_le_bytes());
    }
    for name in names {
        let (info, bytes) = map.tensor_bytes(name)?;
        h.update(name.as_bytes());
        h.update(&info.ggml_type.raw().to_le_bytes());
        for d in &info.dims {
            h.update(&d.to_le_bytes());
        }
        h.update(&(bytes.len() as u64).to_le_bytes());
        let n = info.dims.get(2).map_or(1, |&n| n.max(1) as usize);
        for e in bytes.chunks(bytes.len().div_ceil(n).max(1)) {
            h.update(&e[..e.len().min(STRIPE)]);
        }
        h.update(&bytes[bytes.len().saturating_sub(STRIPE)..]);
    }
    Ok(*h.finalize().as_bytes())
}

impl GpuExecutor {
    /// Write the expert artifact for `names` (gate, up and down per MoE
    /// layer, in layer order) straight from the GGUF, before anything is
    /// pinned: one layer's planes are repacked in VRAM at a time and copied
    /// down one expert record at a time, so host memory holds one record
    /// whatever the model's size.
    pub fn write_expert_artifact(
        &self,
        map: &MappedGguf,
        names: &[String],
        path: &Path,
    ) -> Result<(), GpuError> {
        if names.is_empty() || !names.len().is_multiple_of(3) {
            return Err(GpuError::Unsupported(
                "expert artifact: want gate, up and down names per MoE layer".into(),
            ));
        }
        let n_expert = match map.tensor_bytes(&names[0])?.0.dims[..] {
            [_, _, n] => n,
            ref d => {
                let what = format!("{}: dims {d:?} are not [in, out, n_expert]", names[0]);
                return Err(GpuError::Unsupported(what));
            }
        };
        let id = expert_identity(map, names, self.pack_version())?;
        let mut w = ExpertArtifactWriter::create(path, &id, names.len() / 3, n_expert as usize)
            .map_err(GpuError::ExpertIo)?;
        let mut record = Vec::new();
        for layer in names.chunks(3) {
            let mut planes = Vec::with_capacity(3);
            for name in layer {
                planes.push(self.try_repack_kquant(map, name)?.ok_or_else(|| {
                    GpuError::Unsupported(format!(
                        "{name}: a disk artifact holds k-quant expert planes only"
                    ))
                })?);
            }
            let seat = |i: usize| {
                let p: &super::RepackedKQ = &planes[i];
                ExpertPlaneLayout::new(&p.dims, p.ty, p.data.len(), p.scales.len())
            };
            let layout = ExpertLayerLayout::new([seat(0)?, seat(1)?, seat(2)?])?;
            w.begin_layer(&layout).map_err(GpuError::ExpertIo)?;
            let per = layout.strides().map(|b| b as usize);
            record.resize(per.iter().sum(), 0);
            for e in 0..layout.n_expert() {
                let mut at = 0;
                for (k, s) in planes.iter().flat_map(|p| [&p.data, &p.scales]).enumerate() {
                    let n = per[k];
                    self.stream
                        .memcpy_dtoh(&s.slice(e * n..(e + 1) * n), &mut record[at..at + n])
                        .map_err(from_driver)?;
                    at += n;
                }
                self.stream.synchronize().map_err(from_driver)?;
                w.push_expert(&record).map_err(GpuError::ExpertIo)?;
            }
        }
        w.finish().map_err(GpuError::ExpertIo)
    }
}

/// Hot records in host memory in front of a source: a record read through
/// it is kept, up to `budget` bytes, and served from memory while held; the
/// least recently used goes first. A failed read is never kept, and a held
/// record passed its digest when it was read.
pub(super) struct HostTier {
    inner: Box<dyn ExpertRecordSource>,
    budget: usize,
    state: Mutex<TierState>,
}

#[derive(Default)]
struct TierState {
    /// `(layer, expert)` -> (the tick it was last read at, the record)
    held: std::collections::HashMap<(usize, usize), (u64, Vec<u8>)>,
    bytes: usize,
    tick: u64,
    hits: u64,
    admits: u64,
}

impl HostTier {
    pub(super) fn new(inner: Box<dyn ExpertRecordSource>, budget: usize) -> Self {
        Self {
            inner,
            budget,
            state: Mutex::default(),
        }
    }
}

impl ExpertRecordSource for HostTier {
    fn layouts(&self) -> &[ExpertLayerLayout] {
        self.inner.layouts()
    }

    fn staging(&self) -> (usize, usize) {
        self.inner.staging()
    }

    fn read_record(&self, layer: usize, expert: usize, dst: &mut [u8]) -> io::Result<usize> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.tick += 1;
        let tick = st.tick;
        if let Some((used, rec)) = st.held.get_mut(&(layer, expert)) {
            *used = tick;
            let too_small = || io::Error::new(io::ErrorKind::InvalidInput, "staging too small");
            let n = rec.len();
            dst.get_mut(..n).ok_or_else(too_small)?.copy_from_slice(rec);
            st.hits += 1;
            return Ok(n);
        }
        let n = self.inner.read_record(layer, expert, dst)?;
        if n <= self.budget {
            while st.bytes + n > self.budget {
                let oldest = st.held.iter().min_by_key(|(_, (used, _))| *used);
                let key = *oldest.expect("held bytes over budget").0;
                let (_, rec) = st.held.remove(&key).expect("just found");
                st.bytes -= rec.len();
            }
            st.held.insert((layer, expert), (tick, dst[..n].to_vec()));
            st.bytes += n;
            st.admits += 1;
        }
        Ok(n)
    }

    fn tier_counts(&self) -> Option<(u64, u64)> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        Some((st.hits, st.admits))
    }
}

/// A test double for [`ExpertRecordSource`]: records in memory, served
/// as the artifact serves them, with a one-shot fault per `(layer, expert)`
/// a test can arm.
#[cfg(test)]
pub(super) struct FakeRecordSource {
    layouts: Vec<ExpertLayerLayout>,
    n_expert: usize,
    records: Vec<Vec<u8>>,
    faults: Mutex<std::collections::HashMap<(usize, usize), Fault>>,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(super) enum Fault {
    /// Half the record arrives, then end of file.
    Short,
    /// The record arrives with a flipped byte and fails its digest.
    Corrupt,
}

#[cfg(test)]
impl FakeRecordSource {
    /// `records(layer, expert)` for every expert, each as long as its
    /// layer's layout says.
    pub(super) fn new(
        layouts: Vec<ExpertLayerLayout>,
        records: impl Fn(usize, usize) -> Vec<u8>,
    ) -> Self {
        let n_expert = layouts.first().map_or(0, |l| l.n_expert());
        let records = (0..layouts.len() * n_expert)
            .map(|i| records(i / n_expert, i % n_expert))
            .collect();
        Self {
            layouts,
            n_expert,
            records,
            faults: Mutex::default(),
        }
    }

    pub(super) fn fail_next(&self, layer: usize, expert: usize, fault: Fault) {
        let mut faults = self.faults.lock().expect("fault table");
        faults.insert((layer, expert), fault);
    }
}

#[cfg(test)]
impl ExpertRecordSource for FakeRecordSource {
    fn layouts(&self) -> &[ExpertLayerLayout] {
        &self.layouts
    }

    fn staging(&self) -> (usize, usize) {
        (self.records.iter().map(Vec::len).max().unwrap_or(0), 1)
    }

    fn read_record(&self, layer: usize, expert: usize, dst: &mut [u8]) -> io::Result<usize> {
        if layer >= self.layouts.len() || expert >= self.n_expert {
            return Err(invalid(format!("no layer {layer} expert {expert}")));
        }
        let src = &self.records[layer * self.n_expert + expert];
        let too_small = || io::Error::new(io::ErrorKind::InvalidInput, "staging too small");
        let dst = dst.get_mut(..src.len()).ok_or_else(too_small)?;
        dst.copy_from_slice(src);
        let fault = self
            .faults
            .lock()
            .expect("fault table")
            .remove(&(layer, expert));
        match fault {
            Some(Fault::Short) => {
                dst[src.len() / 2..].fill(0);
                let eof = io::Error::new(io::ErrorKind::UnexpectedEof, "injected short read");
                Err(eof)
            }
            Some(Fault::Corrupt) => {
                dst[0] ^= 1;
                Err(invalid(format!(
                    "layer {layer} expert {expert} fails its digest"
                )))
            }
            None => Ok(src.len()),
        }
    }
}

/// A source shared with the test that arms its faults.
#[cfg(test)]
impl<T: ExpertRecordSource> ExpertRecordSource for Arc<T> {
    fn layouts(&self) -> &[ExpertLayerLayout] {
        (**self).layouts()
    }

    fn staging(&self) -> (usize, usize) {
        (**self).staging()
    }

    fn read_record(&self, layer: usize, expert: usize, dst: &mut [u8]) -> io::Result<usize> {
        (**self).read_record(layer, expert, dst)
    }
}

/// `PADDOCK_STRICT_GATES` read as `tests/common`'s `strict()` reads it
/// (that module serves the integration tests; the lib's GPU gates cannot
/// reach it).
#[cfg(test)]
pub(super) fn strict_gates() -> bool {
    matches!(
        std::env::var("PADDOCK_STRICT_GATES").as_deref(),
        Ok("1" | "true" | "TRUE" | "yes")
    )
}

/// A GPU gate input that is missing: a `SKIP:` notice, or the failure under
/// strict gates, as `tests/common`'s `unavailable` does.
#[cfg(test)]
pub(super) fn gate_unavailable(what: &str) {
    assert!(
        !strict_gates(),
        "gate cannot run: {what}\n(PADDOCK_STRICT_GATES is set - a skipped gate counts as failed)"
    );
    eprintln!("SKIP: {what}");
}

#[cfg(test)]
mod tests {
    use super::*;

    const ID: Identity = [7u8; 32];
    const N: usize = 4;

    /// A fresh temp directory, removed on drop.
    struct Tmp(PathBuf);

    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn dir(name: &str) -> Tmp {
        let d = std::env::temp_dir().join(format!("pdk-xa-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).expect("temp dir");
        Tmp(d)
    }

    fn plane(rows: usize, data: usize, scales: usize, n: usize) -> ExpertPlaneLayout {
        let dims = [256, rows, n];
        ExpertPlaneLayout::new(&dims, GgmlType::Q4K, data * n, scales * n).expect("plane")
    }

    fn layer(rows: usize, n: usize) -> ExpertLayerLayout {
        let (d, s) = (8 * rows, 3 * rows / 2);
        let planes = [
            plane(rows, d, s, n),
            plane(rows, d, s, n),
            plane(rows / 2, d / 2, s / 2, n),
        ];
        ExpertLayerLayout::new(planes).expect("layer")
    }

    /// Two layers with different record sizes, so a per-layer offset bug
    /// shows up as a wrong record rather than a lucky one.
    fn layouts() -> Vec<ExpertLayerLayout> {
        vec![layer(8, N), layer(16, N)]
    }

    fn record(layer: usize, expert: usize) -> Vec<u8> {
        let len = record_len(&layouts()[layer]).expect("len") as usize;
        let salt = ((layer as u8) << 6) ^ ((expert as u8) << 3);
        (0..len).map(|i| (i as u8) ^ salt).collect()
    }

    fn write(path: &Path) {
        let mut w = ExpertArtifactWriter::create(path, &ID, 2, N).expect("create");
        for (l, layout) in layouts().iter().enumerate() {
            w.begin_layer(layout).expect("layer");
            for e in 0..N {
                w.push_expert(&record(l, e)).expect("push");
            }
        }
        w.finish().expect("finish");
    }

    fn staging(src: &dyn ExpertRecordSource) -> AlignedBuf {
        let (len, align) = src.staging();
        AlignedBuf::new(len, align as u64)
    }

    /// The error's kind and message, so a test names the check that fired.
    fn err<T>(r: io::Result<T>) -> String {
        let e = r.err().expect("expected an error");
        format!("{:?}: {e}", e.kind())
    }

    /// Read `expert` of `layer` through `src` and check it is the record.
    fn read_back(src: &dyn ExpertRecordSource, layer: usize, expert: usize) {
        let mut buf = vec![0u8; src.staging().0];
        let n = src.read_record(layer, expert, &mut buf).expect("read");
        assert_eq!(
            buf[..n],
            record(layer, expert)[..],
            "layer {layer} expert {expert}"
        );
    }

    #[test]
    fn the_host_tier_keeps_recent_records_within_its_budget() {
        let rec = record(0, 0).len();
        let fake = Arc::new(FakeRecordSource::new(layouts(), record));
        let tier = HostTier::new(Box::new(Arc::clone(&fake)), 2 * rec);
        read_back(&tier, 0, 0);
        read_back(&tier, 0, 1);
        // a held record is served without reading the source: its armed
        // fault stays pending
        fake.fail_next(0, 0, Fault::Corrupt);
        read_back(&tier, 0, 0);
        // a third record evicts the least recently read, (0, 1)
        read_back(&tier, 0, 2);
        fake.fail_next(0, 2, Fault::Corrupt);
        read_back(&tier, 0, 2);
        read_back(&tier, 0, 0);
        assert_eq!(tier.tier_counts(), Some((3, 3)), "(hits, admits)");
        // a failed read is an error and is not kept
        fake.fail_next(0, 1, Fault::Corrupt);
        let mut buf = vec![0u8; tier.staging().0];
        assert!(tier.read_record(0, 1, &mut buf).is_err());
        assert_eq!(tier.tier_counts(), Some((3, 3)));
        read_back(&tier, 0, 1);
        assert_eq!(tier.tier_counts(), Some((3, 4)));
        // a budget under one record keeps nothing
        let none = HostTier::new(Box::new(FakeRecordSource::new(layouts(), record)), rec - 1);
        read_back(&none, 0, 0);
        read_back(&none, 0, 0);
        assert_eq!(none.tier_counts(), Some((0, 0)));
    }

    #[test]
    fn artifact_and_fake_serve_the_same_records() {
        let d = dir("round");
        let path = d.0.join("experts.pdxa");
        write(&path);
        let disk = DiskExpertStore::open(&path, &ID, &layouts()).expect("open");
        let fake = FakeRecordSource::new(layouts(), record);
        for src in [&disk as &dyn ExpertRecordSource, &fake] {
            assert_eq!(src.layouts(), &layouts()[..]);
            let mut buf = staging(src);
            // reverse order: reads are positioned, not sequential
            for (l, e) in (0..2).flat_map(|l| (0..N).rev().map(move |e| (l, e))) {
                let n = src.read_record(l, e, buf.slice_mut()).expect("read");
                assert_eq!(buf.slice()[..n], record(l, e)[..], "layer {l} expert {e}");
            }
            assert!(err(src.read_record(0, N, buf.slice_mut())).starts_with("InvalidData"));
            assert!(err(src.read_record(2, 0, buf.slice_mut())).contains("no layer 2"));
            assert!(err(src.read_record(1, 0, &mut [0u8; 3])).starts_with("InvalidInput"));
        }
    }

    #[test]
    fn a_foreign_identity_or_a_flipped_header_is_refused() {
        let d = dir("header");
        let path = d.0.join("experts.pdxa");
        write(&path);
        let ls = layouts();
        let open = |p: &Path, id: &Identity, ls: &[ExpertLayerLayout]| {
            err(DiskExpertStore::open(p, id, ls))
        };
        assert!(open(&path, &[8u8; 32], &ls).contains("different model"));
        let swapped = [ls[1].clone(), ls[0].clone()];
        assert!(open(&path, &ID, &swapped).contains("differs from the model"));
        assert!(open(&path, &ID, &ls[..1]).contains("differs from the model"));

        let good = std::fs::read(&path).expect("read back");
        let probe = |bytes: &[u8]| {
            let p = d.0.join("probe.pdxa");
            std::fs::write(&p, bytes).expect("write probe");
            open(&p, &ID, &ls)
        };
        let hl = Frame::new(2, N as u32).expect("frame").header_len as usize;
        // `seal` recomputes the header digest, to reach the check behind it
        let edit = |edits: &[(usize, &[u8])], seal: bool| {
            let mut b = good.clone();
            for &(at, bytes) in edits {
                b[at..at + bytes.len()].copy_from_slice(bytes);
            }
            if seal {
                let digest = *blake3::hash(&b[..hl]).as_bytes();
                b[hl..hl + DIGEST as usize].copy_from_slice(&digest);
            }
            probe(&b)
        };
        // layer 0's plane `k` dims, and its expert count (dims[2]) in all three
        let dims = |k: usize| FIXED_HEADER as usize + 4 + k * PLANE_HEADER as usize;
        let five: &[u8] = &[5];
        let all_five = [
            (dims(0) + 16, five),
            (dims(1) + 16, five),
            (dims(2) + 16, five),
        ];
        for (edits, seal, want) in [
            (&[(0, &b"X"[..])][..], false, "not an expert artifact"),
            (&[(4, &[2][..])], false, "format version 2"),
            (&[(dims(0), &[1][..])], false, "header fails its digest"),
            (&[(dims(0), &[1][..])], true, "differs from the model"),
            (
                &all_five,
                true,
                "a layer holds 5 experts, the header says 4",
            ),
            (&[(dims(0) + 16, five)], true, "disagree"),
            (&[(40, &[0; 4][..])], true, "implausible header (0 layers"),
            (&[(44, &[0xff; 4][..])], true, "implausible header"),
            (&[(dims(0) + 24, &[0xff; 8][..])], true, "overflows"),
        ] {
            let got = edit(edits, seal);
            assert!(
                got.starts_with("InvalidData") && got.contains(want),
                "{want}: {got}"
            );
        }
        assert!(probe(&good[..good.len() - 1]).contains("bytes on disk"));
        assert!(probe(&[&good[..], &[0]].concat()).contains("bytes on disk"));
        assert!(probe(&good[..10]).starts_with("UnexpectedEof"));
    }

    #[test]
    fn a_short_read_or_a_bad_digest_is_an_error() {
        let d = dir("read");
        let path = d.0.join("experts.pdxa");
        write(&path);
        let at = Frame::new(2, N as u32).expect("frame").records_at;
        let span = spans(&layouts(), N as u32, at).expect("spans").0[0];
        let mut bytes = std::fs::read(&path).expect("read back");
        bytes[(span.first + 2 * span.stride + 5) as usize] ^= 1;
        std::fs::write(&path, &bytes).expect("rewrite");
        let s = DiskExpertStore::open(&path, &ID, &layouts()).expect("length unchanged");
        let mut buf = staging(&s);
        assert!(err(s.read_record(0, 2, buf.slice_mut())).contains("fails its digest"));
        let n = s
            .read_record(0, 1, buf.slice_mut())
            .expect("a neighbour reads");
        assert_eq!(buf.slice()[..n], record(0, 1)[..]);
        // the file loses its last byte after open: an error, never zeros
        // (end of file, or a refused unaligned retry under O_DIRECT)
        let f = OpenOptions::new().write(true).open(&path).expect("reopen");
        f.set_len(bytes.len() as u64 - 1).expect("truncate");
        assert!(s.read_record(1, N - 1, buf.slice_mut()).is_err());

        let (len, align) = s.staging();
        if align > 1 {
            let mut wide = AlignedBuf::new(len + align, align as u64);
            let off_by_one = &mut wide.slice_mut()[1..len + 1];
            assert!(err(s.read_record(0, 1, off_by_one)).contains("at alignment"));
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_read_only_or_removed_artifact_is_read_never_recreated() {
        use std::os::unix::fs::PermissionsExt;
        let d = dir("ro");
        let path = d.0.join("experts.pdxa");
        write(&path);
        // runs as an ordinary user: root would ignore the mode, not change the result
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o444)).expect("chmod");
        let s = DiskExpertStore::open(&path, &ID, &layouts()).expect("a read-only artifact opens");
        let mut buf = staging(&s);
        std::fs::remove_file(&path).expect("remove");
        for (l, e) in [(1, N - 1), (0, 2)] {
            let n = s
                .read_record(l, e, buf.slice_mut())
                .expect("served by the open handle");
            assert_eq!(buf.slice()[..n], record(l, e)[..]);
        }
        assert!(!path.exists(), "a read never recreates the path");
        assert!(err(DiskExpertStore::open(&path, &ID, &layouts())).starts_with("NotFound"));
    }

    #[test]
    fn the_writer_is_exclusive_ordered_and_leaves_nothing_behind() {
        let d = dir("writer");
        let (path, partial) = (d.0.join("x.pdxa"), d.0.join("x.pdxa.partial"));
        let ls = layouts();
        let mut w = ExpertArtifactWriter::create(&path, &ID, 2, N).expect("create");
        let again = err(ExpertArtifactWriter::create(&path, &ID, 2, N));
        assert!(again.contains("another writer holds it"), "{again}");
        assert!(err(w.push_expert(&record(0, 0))).contains("outside a layer"));
        w.begin_layer(&ls[0]).expect("layer 0");
        assert!(err(w.begin_layer(&ls[1])).contains("before the last one was full"));
        assert!(err(w.push_expert(&[0u8; 3])).contains("a 3 byte record"));
        w.push_expert(&record(0, 0)).expect("push");
        assert!(err(w.finish()).contains("after 0 of 2 layers"));
        assert!(!partial.exists() && !path.exists());

        // a writer that died left its partial file, unlocked
        std::fs::write(&partial, b"stale").expect("stale partial");
        let mut w = ExpertArtifactWriter::create(&path, &ID, 1, N).expect("starts it over");
        assert!(err(w.begin_layer(&layer(8, 2))).contains("a layer of 2 experts"));
        w.begin_layer(&ls[0]).expect("layer 0");
        for e in 0..N {
            w.push_expert(&record(0, e)).expect("push");
        }
        assert!(err(w.begin_layer(&ls[1])).contains("more layers than"));
        w.finish().expect("finish");
        assert!(path.exists() && !partial.exists());
        let s = DiskExpertStore::open(&path, &ID, &ls[..1]).expect("the restarted file opens");
        let mut buf = staging(&s);
        let n = s.read_record(0, N - 1, buf.slice_mut()).expect("read");
        assert_eq!(buf.slice()[..n], record(0, N - 1)[..]);
        let empty = err(ExpertArtifactWriter::create(&d.0.join("e"), &ID, 0, N));
        assert!(empty.contains("outside what a reader accepts"));
    }

    #[test]
    fn the_staging_pool_is_bounded() {
        let vecs = |len| Ok(vec![0u8; len]);
        let mut pool = StagingPool::new(2, 16, vecs).expect("pool");
        let (a, b) = (
            pool.acquire().expect("first"),
            pool.acquire().expect("second"),
        );
        assert!(pool.acquire().is_none());
        pool.buf_mut(&a).fill(1);
        pool.buf_mut(&b).fill(2);
        drop(a);
        assert_eq!(pool.available(), 1, "a dropped lease gives its buffer back");
        let c = pool.acquire().expect("a given-back buffer is reused");
        assert!(pool.buf(&c).iter().all(|&v| v == 1));
        drop((b, c));
        assert_eq!(pool.available(), 2);
        let other = StagingPool::new(1, 16, vecs).expect("other pool");
        let foreign = other.acquire().expect("lease");
        let caught =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pool.buf(&foreign).len()));
        assert!(caught.is_err(), "a lease of another pool is refused");

        assert!(StagingPool::new(0, 16, vecs).is_err());
        assert!(StagingPool::new(2, 0, vecs).is_err());
        assert!(StagingPool::new(2, 16, |len| Ok(vec![0u8; len - 1])).is_err());
        let mut calls = 0;
        let failing = StagingPool::<Vec<u8>>::new(3, 16, |_| {
            calls += 1;
            Err(io::Error::other("refused"))
        });
        assert!(failing.is_err());
        assert_eq!(calls, 1, "allocation stops at the first refusal");
    }

    /// The writer's GPU gate on a real MoE file: write every layer's experts
    /// from the GGUF, open the artifact against the layouts a fresh repack
    /// gives, read every record (each against its digest), and compare the
    /// first, middle and last expert of each layer with that repack; prints
    /// the times, peak RSS and the highest VRAM use it sampled. Opt in with
    /// `PADDOCK_HEAVY_TESTS` (else a skip, also under strict gates, as
    /// `tests/common`'s `heavy()`); needs `PADDOCK_PACK` and
    /// `QWEN36_MOE_UD_GGUF` (a k-quant MoE GGUF), missing ones fail under
    /// `PADDOCK_STRICT_GATES`. The artifact (about 19 GB on the 35B-A3B) goes
    /// to the temp dir: point `TMPDIR` at an NVMe directory, not a tmpfs.
    #[test]
    fn gpu_the_artifact_written_from_a_gguf_reads_back_as_its_repack() {
        if std::env::var_os("PADDOCK_HEAVY_TESTS").is_none() {
            eprintln!("SKIP: heavy gate (set PADDOCK_HEAVY_TESTS=1 to run it)");
            return;
        }
        let var = |k| std::env::var_os(k);
        let (Some(pack), Some(model)) = (var("PADDOCK_PACK"), var("QWEN36_MOE_UD_GGUF")) else {
            return gate_unavailable("PADDOCK_PACK and QWEN36_MOE_UD_GGUF");
        };
        let exec = match GpuExecutor::new(0, Path::new(&pack)) {
            Ok(exec) => exec,
            Err(e) => return gate_unavailable(&format!("no executor: {e}")),
        };
        // VRAM in use and anonymous RSS, sampled at points of the run (the
        // writer's own peaks fall between samples), and the peak RSS. VmHWM
        // counts the GGUF's mapped file pages; RssAnon is what backs the
        // "one record in host memory" claim.
        let status_kib = |key: &str| {
            let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
            let v = status.lines().find_map(|l| l.strip_prefix(key))?;
            v.trim().trim_end_matches("kB").trim().parse::<u64>().ok()
        };
        let (mut vram_max, mut anon_max) = (None::<u64>, None::<u64>);
        let mut sample = || {
            if let Ok((free, total)) = cudarc::driver::result::mem_get_info() {
                vram_max = vram_max.max(Some((total - free) as u64));
            }
            if let Some(k) = status_kib("RssAnon:") {
                anon_max = anon_max.max(Some(k << 10));
            }
        };
        sample();
        let map = MappedGguf::open(Path::new(&model)).expect("gguf");
        let blocks = (0..).take_while(|i| {
            map.tensor_info(&format!("blk.{i}.attn_norm.weight"))
                .is_some()
        });
        let names: Vec<String> = blocks
            .flat_map(|i| ["gate", "up", "down"].map(|p| format!("blk.{i}.ffn_{p}_exps.weight")))
            .filter(|n| map.tensor_info(n).is_some())
            .collect();
        assert!(
            !names.is_empty() && names.len().is_multiple_of(3),
            "{} expert tensors",
            names.len()
        );
        let d = dir("gate");
        let path = d.0.join("experts.pdxa");
        let t0 = std::time::Instant::now();
        exec.write_expert_artifact(&map, &names, &path)
            .expect("write");
        sample();
        let size = std::fs::metadata(&path).expect("written").len();
        eprintln!(
            "wrote {} layers, {:.2} GiB in {:.1} s",
            names.len() / 3,
            size as f64 / (1u64 << 30) as f64,
            t0.elapsed().as_secs_f64()
        );
        let (mut layouts, mut samples) = (Vec::new(), Vec::new());
        for (l, layer) in names.chunks(3).enumerate() {
            let repack = |n: &String| {
                exec.try_repack_kquant(&map, n)
                    .expect("repack")
                    .expect("k-quant")
            };
            let planes: Vec<_> = layer.iter().map(repack).collect();
            let seat = |p: &super::super::RepackedKQ| {
                ExpertPlaneLayout::new(&p.dims, p.ty, p.data.len(), p.scales.len()).expect("plane")
            };
            let layout =
                ExpertLayerLayout::new([seat(&planes[0]), seat(&planes[1]), seat(&planes[2])])
                    .expect("layer");
            let (n, per) = (layout.n_expert(), layout.strides().map(|b| b as usize));
            for e in [0, n / 2, n - 1] {
                let mut want = Vec::new();
                for (k, s) in planes.iter().flat_map(|p| [&p.data, &p.scales]).enumerate() {
                    let view = s.slice(e * per[k]..(e + 1) * per[k]);
                    want.extend(exec.stream.clone_dtoh(&view).expect("read back"));
                }
                samples.push((l, e, want));
            }
            layouts.push(layout);
            sample();
        }
        let id = expert_identity(&map, &names, exec.pack_version()).expect("identity");
        let s = DiskExpertStore::open(&path, &[0u8; 32], &layouts).err();
        assert!(s.is_some(), "a foreign identity is refused");
        let s = DiskExpertStore::open(&path, &id, &layouts).expect("opens against the model");
        let mut buf = staging(&s);
        let t0 = std::time::Instant::now();
        for (l, layout) in layouts.iter().enumerate() {
            for e in 0..layout.n_expert() {
                s.read_record(l, e, buf.slice_mut())
                    .expect("a record passes its digest");
            }
        }
        eprintln!("read every record in {:.1} s", t0.elapsed().as_secs_f64());
        sample();
        let gib = |b: Option<u64>| {
            b.map_or("not measured".into(), |b| {
                format!("{:.2} GiB", b as f64 / (1u64 << 30) as f64)
            })
        };
        eprintln!(
            "peak RSS {} (VmHWM), RssAnon at most {} and VRAM in use at most {} where sampled",
            gib(status_kib("VmHWM:").map(|k| k << 10)),
            gib(anon_max),
            gib(vram_max)
        );
        for (l, e, want) in &samples {
            let n = s.read_record(*l, *e, buf.slice_mut()).expect("read");
            assert!(
                buf.slice()[..n] == want[..],
                "layer {l} expert {e} differs from its repack"
            );
        }
    }
}
