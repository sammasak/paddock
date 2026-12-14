//! MoE expert offload, the disk backing's miss path: how a launch's routed
//! experts reach their VRAM slots when the planes live in an artifact on
//! disk (`expert_store.rs`) instead of device-mapped host memory.
//!
//! The host-mapped path resolves and fills on the device, inside the graphs
//! (`moe_cache.rs`). A disk read cannot run there, so this path resolves on
//! the host: the routed ids come down, a host LRU over the layer's slots
//! gives each distinct expert a slot, the misses are read into staging
//! buffers and copied into their slots in stream order, and the slot routing
//! goes back up. The LRU walk is the resolve kernel's (same victim choice),
//! so a launch that fits the slots sees the same hits and misses on both
//! backings.
//!
//! A launch whose distinct experts fit the slots (decode) runs the
//! token-batched pair once. A wider one (prefill) runs expert-major in waves
//! of at most `slots` experts: each touched expert is read at most once per
//! layer and launch, and the pair runs over the wave's pairs only.
//!
//! A slot whose fill did not complete is never consumed. A failed read or
//! enqueue invalidates every slot the launch assigned before the error
//! returns. A failed mark or wait breaks the backing for good: the device may
//! still be reading the staging buffers, so they are never handed out again.
//!
//! A staging buffer belongs to its `StagingLease` from the read until a
//! wait on the mark taken after its copies returns `Ok`. Dropping a lease
//! gives the buffer back to the pool, so the miss path holds every lease it
//! enqueued from in `in_flight` across the enqueue and that wait, and leases
//! whose copies have no mark to wait on are kept for the backing's life.
//!
//! The device is behind [`SlotCopier`] (enqueue a host-to-slot copy, mark the
//! copies so far, wait for a mark); the tests drive it with a recording
//! fake. A fill waits only for the copies whose staging buffers it needs,
//! and the routing goes up from pinned memory, so a wave's disk reads
//! overlap the kernels of the waves before it.

use std::collections::VecDeque;
use std::mem::ManuallyDrop;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use cudarc::driver::CudaSlice;
use paddock_models::ggml_type::GgmlType;
use paddock_models::mapped::MappedGguf;

use super::expert_store::{
    DiskExpertStore, ExpertRecordSource, HostTier, Identity, StagingLease, StagingPool,
    expert_identity,
};
use super::host_plane::PinnedBuf;
use super::moe_cache::{
    CacheCopier, ExpertCache, ExpertLayerLayout, ExpertPlaneLayout, MOE_CACHE_NONE,
};
use super::{GpuError, GpuExecutor};

/// The staging pool's ceiling, in records (about 128 MB pinned on the
/// 35B-A3B UD file). One wave's misses at most, so a wave's reads overlap
/// the previous wave's kernels.
const MAX_STAGING_RECORDS: usize = 64;

/// The device half of a fill: copies from host staging memory into one
/// layer's slot planes, on the stream the expert kernels run on.
pub(super) trait SlotCopier {
    /// A point in the copy order (a CUDA event on the device).
    type Mark;

    /// Enqueue a copy of `src` into stream `stream` (fill-descriptor order:
    /// gate data, gate scales, up data, up scales, down data, down scales)
    /// of `slot`.
    ///
    /// # Safety
    /// `src` must stay allocated and unmodified until a [`wait`] on a
    /// [`mark`] taken after this call returns `Ok`; the copy may still be
    /// reading it until then.
    ///
    /// [`wait`]: SlotCopier::wait
    /// [`mark`]: SlotCopier::mark
    unsafe fn enqueue(&mut self, stream: usize, slot: u32, src: &[u8]) -> Result<(), GpuError>;

    /// Mark every copy enqueued so far.
    fn mark(&mut self) -> Result<Self::Mark, GpuError>;

    /// Block until every copy enqueued before `mark` has completed.
    fn wait(&mut self, mark: &Self::Mark) -> Result<(), GpuError>;
}

/// Counters for a disk backing since load, summed over its layers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoeDiskStats {
    /// Rows resolved (routed `(token, expert)` pairs), as the host-mapped
    /// cache's `stats()` counts them.
    pub rows: u64,
    /// Experts read from the artifact.
    pub misses: u64,
    /// Record bytes those reads returned.
    pub bytes_read: u64,
    /// Times a fill found every staging buffer in flight and waited.
    pub staging_waits: u64,
    /// Launches planned, and the waves they were planned in.
    pub launches: u64,
    pub waves: u64,
    /// Of `misses`, records the host tier served from memory, and records it
    /// took in (`[moe_offload] host_ram_gb`).
    pub tier_hits: u64,
    pub tier_admits: u64,
}

/// Host-side LRU over one layer's slots: the state the resolve kernel keeps
/// in device memory on the host-mapped path, with its walk. The tick is a
/// `u32` that wraps as the kernel's does (`*tick + 1u`), and a victim is the
/// lowest `last_use` in plain unsigned order, first index on ties, as the
/// kernel compares them: after a wrap, slots used before it look newest.
/// The kernel tells a slot pinned by this tick by `last_use == tick`, which
/// at the wrap also skips unpinned slots (a `last_use` of `u32::MAX`, or of
/// 0 at tick 0) and can find no victim; the host keeps the tick's pinned
/// slots in `pinned`, so it always finds one while the experts fit.
struct SlotLru {
    slot_of: Vec<u32>,
    expert_in: Vec<u32>,
    last_use: Vec<u32>,
    tick: u32,
    pinned: Vec<bool>,
}

/// One miss: read `expert` into `slot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MissJob {
    slot: u32,
    expert: u32,
}

impl SlotLru {
    fn new(n_expert: usize, slots: usize) -> Self {
        Self {
            slot_of: vec![MOE_CACHE_NONE; n_expert],
            expert_in: vec![MOE_CACHE_NONE; slots],
            last_use: vec![0; slots],
            tick: 0,
            pinned: vec![false; slots],
        }
    }

    /// Resolve `rows` routed ids: each row's slot into `slot_rows`, each
    /// miss appended to `jobs`. The caller guarantees the rows' distinct
    /// experts fit the slots, so a tick never evicts an expert it reads; the
    /// slots in `jobs` hold nothing valid until their fill completes.
    fn resolve(&mut self, rows: &[u32], slot_rows: &mut [u32], jobs: &mut Vec<MissJob>) {
        self.tick = self.tick.wrapping_add(1);
        let t = self.tick;
        self.pinned.fill(false);
        for (r, &e) in rows.iter().enumerate() {
            let s = self.slot_of[e as usize];
            if s != MOE_CACHE_NONE {
                slot_rows[r] = s;
                self.last_use[s as usize] = t;
                self.pinned[s as usize] = true;
                continue;
            }
            let victim = (0..self.last_use.len())
                .filter(|&c| !self.pinned[c])
                .min_by_key(|&c| (self.last_use[c], c))
                .expect("fill keeps a tick's distinct experts within the slots");
            self.pinned[victim] = true;
            let old = self.expert_in[victim];
            if old != MOE_CACHE_NONE {
                self.slot_of[old as usize] = MOE_CACHE_NONE;
            }
            self.expert_in[victim] = e;
            self.slot_of[e as usize] = victim as u32;
            self.last_use[victim] = t;
            slot_rows[r] = victim as u32;
            jobs.push(MissJob {
                slot: victim as u32,
                expert: e,
            });
        }
    }

    /// Forget what `jobs` assigned: the slots read as empty and are taken
    /// first, the experts as absent.
    fn invalidate(&mut self, jobs: &[MissJob]) {
        for j in jobs {
            if self.expert_in[j.slot as usize] == j.expert {
                self.expert_in[j.slot as usize] = MOE_CACHE_NONE;
                self.slot_of[j.expert as usize] = MOE_CACHE_NONE;
                self.last_use[j.slot as usize] = 0;
            }
        }
    }
}

/// Assign a launch's distinct routed experts (`n_active` rows per token) to
/// waves of at most `slots` each, into `wave_of` (one entry per expert,
/// `MOE_CACHE_NONE` for an expert the launch does not route to), in id
/// order. Returns the wave count: 1 when every distinct expert fits the
/// slots at once. Waves set the order a token's experts are summed in, so
/// they depend on the routing alone, never on what the slots hold: the same
/// prompt gives the same logits whatever ran before it.
pub(super) fn plan_waves(
    ids: &[u32],
    n_active: usize,
    n_expert: usize,
    slots: usize,
    wave_of: &mut Vec<u32>,
) -> Result<usize, GpuError> {
    if n_active == 0 || slots < n_active || !ids.len().is_multiple_of(n_active) {
        return Err(GpuError::Driver(format!(
            "expert disk backing: {} routed rows at top-{n_active} over {slots} slots",
            ids.len()
        )));
    }
    if let Some(&e) = ids.iter().find(|&&e| e as usize >= n_expert) {
        return Err(GpuError::Driver(format!(
            "expert disk backing: routed expert {e} over {n_expert}"
        )));
    }
    let mut routed = vec![false; n_expert];
    for &e in ids {
        routed[e as usize] = true;
    }
    wave_of.clear();
    wave_of.resize(n_expert, MOE_CACHE_NONE);
    let mut n = 0;
    for (i, e) in (0..n_expert).filter(|&e| routed[e]).enumerate() {
        wave_of[e] = (i / slots) as u32;
        n = i / slots + 1;
    }
    Ok(n)
}

/// The disk backing of one model: its record source, the staging pool every
/// layer shares (layers run one at a time), and each MoE layer's slot LRU.
/// `M` is the device's copy mark.
///
/// Teardown: a staging buffer may be freed only once no copy can still read
/// it. Dropping the backing frees the pool only when no lease is in flight
/// or stranded; otherwise nothing here can wait for those copies, so the
/// buffers are leaked on purpose. An owner that wants them back calls
/// [`DiskExperts::settle`] before the drop; stranded buffers (copies with no
/// mark) are always leaked.
pub(super) struct DiskExperts<B, M> {
    /// Taken only by [`DiskExperts::into_source`].
    source: Option<Box<dyn ExpertRecordSource>>,
    /// Owns every staging buffer; dropped only by `Drop` below. Leases hold
    /// an index and the free list, no memory, so their drop order does not
    /// matter.
    pool: ManuallyDrop<StagingPool<B>>,
    lru: Vec<SlotLru>,
    /// Leases whose copies were enqueued and not yet waited for, oldest
    /// first, each batch behind the mark taken after its copies.
    in_flight: VecDeque<(M, Vec<StagingLease>)>,
    /// Leases of copies with no mark to wait on: never reused, and their
    /// buffers leaked when the backing is dropped.
    stranded: Vec<StagingLease>,
    jobs: Vec<MissJob>,
    broken: bool,
    stats: MoeDiskStats,
}

impl<B: AsRef<[u8]> + AsMut<[u8]>, M> DiskExperts<B, M> {
    /// `slots` per layer over every layer of `source`. The pool's buffers
    /// must each take any record of the source (its `staging()` length and
    /// alignment).
    pub(super) fn new(
        source: Box<dyn ExpertRecordSource>,
        pool: StagingPool<B>,
        slots: usize,
    ) -> Result<Self, GpuError> {
        let (len, align) = source.staging();
        let leases: Vec<_> = std::iter::from_fn(|| pool.acquire()).collect();
        if let Some(b) = leases
            .iter()
            .map(|l| pool.buf(l))
            .find(|b| b.len() < len || !(b.as_ptr() as usize).is_multiple_of(align.max(1)))
        {
            return Err(GpuError::Driver(format!(
                "expert disk backing: a {} byte staging buffer for {len} byte reads at alignment \
                 {align}",
                b.len()
            )));
        }
        drop(leases);
        let mut lru = Vec::new();
        for (l, layout) in source.layouts().iter().enumerate() {
            let record = layout.strides().iter().sum::<u64>();
            if slots == 0 || slots > layout.n_expert() || record > len as u64 {
                return Err(GpuError::Driver(format!(
                    "expert disk backing: layer {l}: {slots} slots over {} experts, \
                     {record} byte records in {len} byte staging",
                    layout.n_expert()
                )));
            }
            lru.push(SlotLru::new(layout.n_expert(), slots));
        }
        Ok(Self {
            source: Some(source),
            pool: ManuallyDrop::new(pool),
            lru,
            in_flight: VecDeque::new(),
            stranded: Vec::new(),
            jobs: Vec::new(),
            broken: false,
            stats: MoeDiskStats::default(),
        })
    }

    pub(super) fn stats(&self) -> MoeDiskStats {
        let tier = self.source.as_ref().and_then(|s| s.tier_counts());
        let (tier_hits, tier_admits) = tier.unwrap_or_default();
        MoeDiskStats {
            tier_hits,
            tier_admits,
            ..self.stats
        }
    }

    /// Resolve one launch's (or wave's) `rows` of layer `layer`, fill its
    /// misses through `dev`, and write each row's slot into `slot_rows`. On
    /// `Ok` the copies are enqueued in stream order ahead of whatever the
    /// caller launches next on that stream; on `Err` no slot this call
    /// assigned is left looking valid.
    pub(super) fn fill(
        &mut self,
        layer: usize,
        rows: &[u32],
        slot_rows: &mut [u32],
        dev: &mut impl SlotCopier<Mark = M>,
    ) -> Result<(), GpuError> {
        if self.broken {
            return Err(broken());
        }
        let Some(lru) = self
            .lru
            .get(layer)
            .filter(|_| slot_rows.len() == rows.len())
        else {
            return Err(GpuError::Driver(format!(
                "expert disk backing: layer {layer} of {}, {} rows into {} slots",
                self.lru.len(),
                rows.len(),
                slot_rows.len()
            )));
        };
        // resolve needs ids in range and the distinct ones within the slots
        let mut seen = vec![false; lru.slot_of.len()];
        let mut distinct = 0;
        for &e in rows {
            let Some(s) = seen.get_mut(e as usize) else {
                return Err(GpuError::Driver(format!(
                    "expert disk backing: routed expert {e} over {}",
                    lru.slot_of.len()
                )));
            };
            distinct += usize::from(!*s);
            *s = true;
        }
        if distinct > lru.expert_in.len() {
            return Err(GpuError::Driver(format!(
                "expert disk backing: {distinct} distinct experts over {} slots",
                lru.expert_in.len()
            )));
        }
        let mut jobs = std::mem::take(&mut self.jobs);
        jobs.clear();
        self.lru[layer].resolve(rows, slot_rows, &mut jobs);
        let r = self.fill_jobs(layer, &jobs, dev);
        match r {
            Ok(()) => self.stats.rows += rows.len() as u64,
            Err(_) => self.lru[layer].invalidate(&jobs),
        }
        self.jobs = jobs;
        r
    }

    fn fill_jobs(
        &mut self,
        layer: usize,
        jobs: &[MissJob],
        dev: &mut impl SlotCopier<Mark = M>,
    ) -> Result<(), GpuError> {
        let streams = held(&self.source).layouts()[layer]
            .strides()
            .map(|b| b as usize);
        let record = streams.iter().sum::<usize>();
        let mut todo = jobs;
        while !todo.is_empty() {
            // as many misses as there are free buffers; with none free, wait
            // for the oldest batch's copies only, so the reads overlap
            // whatever the stream still runs
            if self.pool.available() == 0 {
                self.stats.staging_waits += 1;
                self.drain_oldest(dev)?;
            }
            let n = todo.len().min(self.pool.available());
            if n == 0 {
                return Err(GpuError::Driver(
                    "expert disk backing: no staging buffer is free or in flight".into(),
                ));
            }
            let (batch, rest) = todo.split_at(n);
            todo = rest;
            let mut leases = Vec::with_capacity(n);
            for j in batch {
                let lease = self.pool.acquire().expect("counted free");
                let buf = self.pool.buf_mut(&lease);
                let read = held(&self.source).read_record(layer, j.expert as usize, buf);
                // a failed read returns the batch's leases: nothing was
                // enqueued from them
                leases.push(lease);
                let len = read.map_err(GpuError::ExpertIo)?;
                if len != record {
                    return Err(GpuError::Driver(format!(
                        "expert disk backing: layer {layer} expert {}: a {len} byte read for a \
                         {record} byte record",
                        j.expert
                    )));
                }
                self.stats.bytes_read += len as u64;
            }
            self.stats.misses += n as u64;
            let mut held = leases.into_iter();
            let mut sent = Vec::with_capacity(n);
            let mut failed = None;
            'batch: for j in batch {
                let lease = held.next().expect("one lease a miss");
                let buf = self.pool.buf(&lease);
                let mut off = 0;
                for (k, &len) in streams.iter().enumerate() {
                    // SAFETY: the lease joins `in_flight` behind a mark taken
                    // below, or `stranded` with the backing broken; it goes
                    // back to the pool only after a wait on its mark returned
                    // Ok, and the pool never hands out a leased buffer. The
                    // buffer is freed only by the pool's drop, which `Drop`
                    // skips while any lease is in flight or stranded.
                    let r = unsafe { dev.enqueue(k, j.slot, &buf[off..off + len]) };
                    if let Err(e) = r {
                        sent.push(lease);
                        failed = Some(e);
                        break 'batch;
                    }
                    off += len;
                }
                sent.push(lease);
            }
            // nothing was enqueued from the batch's later buffers
            drop(held);
            match dev.mark() {
                Ok(m) => self.in_flight.push_back((m, sent)),
                Err(e) => {
                    // copies the device may still run, with no way to wait
                    // for them
                    self.broken = true;
                    self.stranded.extend(sent);
                    return Err(failed.unwrap_or(e));
                }
            }
            if let Some(e) = failed {
                return Err(e);
            }
        }
        Ok(())
    }

    /// Wait for the copies of earlier fills and give their buffers back. A
    /// failed wait breaks the backing here rather than in whatever sync the
    /// caller would otherwise hit first.
    pub(super) fn settle(&mut self, dev: &mut impl SlotCopier<Mark = M>) -> Result<(), GpuError> {
        if self.broken {
            return Err(broken());
        }
        let Some((last, _)) = self.in_flight.back() else {
            return Ok(());
        };
        if let Err(e) = dev.wait(last) {
            // the device may still read these buffers: keep them leased
            self.broken = true;
            return Err(e);
        }
        self.in_flight.clear();
        Ok(())
    }

    /// The source back, for a re-seat: every outstanding copy is waited for
    /// first, so the staging pool is freed. A broken backing stays broken.
    pub(super) fn into_source(
        mut self,
        dev: &mut impl SlotCopier<Mark = M>,
    ) -> Result<Box<dyn ExpertRecordSource>, GpuError> {
        self.settle(dev)?;
        Ok(self.source.take().expect("held until into_source"))
    }

    /// Wait for the oldest batch's copies and give its buffers back.
    fn drain_oldest(&mut self, dev: &mut impl SlotCopier<Mark = M>) -> Result<(), GpuError> {
        let Some((mark, _)) = self.in_flight.front() else {
            return Ok(());
        };
        if let Err(e) = dev.wait(mark) {
            self.broken = true;
            return Err(e);
        }
        self.in_flight.pop_front();
        Ok(())
    }
}

/// The source of a backing that has not given it back.
fn held(s: &Option<Box<dyn ExpertRecordSource>>) -> &dyn ExpertRecordSource {
    s.as_deref().expect("held until into_source")
}

impl<B, M> Drop for DiskExperts<B, M> {
    fn drop(&mut self) {
        if self.in_flight.is_empty() && self.stranded.is_empty() {
            // SAFETY: the pool is dropped once, here, and never used after.
            unsafe { ManuallyDrop::drop(&mut self.pool) };
        }
        // else a copy may still read the buffers and nothing here can wait
        // for it: they are leaked (see the type's doc)
    }
}

/// Why a family refuses to serve with disk-backed experts. One sentence
/// each, naming the cause and the way out; returned at setup, never
/// discovered mid-request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MoeDiskRefusal {
    /// An expert seat is not a k-quant plane (the artifact holds only the
    /// k-quant repack).
    Quant(GgmlType),
    /// The budget buys fewer slots than one token routes to: there is no
    /// zero-copy fallback on disk.
    Slots { slots: usize, n_active: usize },
    /// A path that captures CUDA graphs or keeps several sequences in
    /// flight; the miss path syncs the host between kernels.
    Mode(&'static str),
    /// A forward ran before the slot caches were seated.
    NoCache,
    /// The host tier holds less than one expert record.
    TierSmall { bytes: u64, record: u64 },
    /// The host tier leaves less than [`TIER_MARGIN`] of the memory limit.
    TierLarge { bytes: u64, limit: u64 },
}

impl std::fmt::Display for MoeDiskRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Quant(ty) => write!(
                f,
                "disk-backed MoE experts need k-quant expert tensors; this file has {ty:?} \
                 experts - serve it host-mapped"
            ),
            Self::Slots { slots, n_active } => write!(
                f,
                "disk-backed MoE experts need a VRAM slot cache of at least {n_active} experts \
                 a layer (top-{n_active} routing); the budget buys {slots} - lower max_ctx or \
                 raise [moe_offload] vram_gb"
            ),
            Self::Mode(what) => write!(
                f,
                "disk-backed MoE experts serve one sequence on the eager path; {what} is not \
                 supported with them - serve this model host-mapped for it"
            ),
            Self::NoCache => write!(
                f,
                "disk-backed MoE experts need their slot caches seated before the first forward"
            ),
            Self::TierSmall { bytes, record } => write!(
                f,
                "disk-backed MoE experts: [moe_offload] host_ram_gb holds {bytes} bytes, less \
                 than one {record}-byte expert record - raise it, or drop it"
            ),
            Self::TierLarge { bytes, limit } => write!(
                f,
                "disk-backed MoE experts: [moe_offload] host_ram_gb asks for {bytes} bytes, and \
                 the memory limit here (the cgroup's memory.max, else MemTotal) is {limit} with \
                 {TIER_MARGIN} kept for the runner - lower it"
            ),
        }
    }
}

impl From<MoeDiskRefusal> for GpuError {
    fn from(r: MoeDiskRefusal) -> Self {
        GpuError::Unsupported(r.to_string())
    }
}

/// Slots per layer for a disk backing: as many as `budget` bytes buy at
/// `price` bytes a slot, at least `n_active` and at most `n_expert`.
pub(crate) fn disk_slots(
    budget: u64,
    price: u64,
    n_active: usize,
    n_expert: usize,
) -> Result<usize, MoeDiskRefusal> {
    let slots = (budget.checked_div(price).unwrap_or(0) as usize).min(n_expert);
    if slots < n_active.max(1) {
        return Err(MoeDiskRefusal::Slots { slots, n_active });
    }
    Ok(slots)
}

/// Host memory a tier leaves for the runner beside it: the disk lane's runner
/// peaked at 5.3 GiB VmHWM on the 35B, most of it reclaimable GGUF pages.
pub(crate) const TIER_MARGIN: u64 = 4 << 30;

/// The host tier's bytes for `[moe_offload] host_ram_gb`: none for none, a
/// refusal under one `record` or within [`TIER_MARGIN`] of the memory `limit`
/// (when known).
pub(crate) fn tier_bytes(
    bytes: u64,
    record: u64,
    limit: Option<u64>,
) -> Result<u64, MoeDiskRefusal> {
    match limit {
        _ if bytes == 0 => Ok(0),
        _ if bytes < record => Err(MoeDiskRefusal::TierSmall { bytes, record }),
        Some(limit) if bytes > limit.saturating_sub(TIER_MARGIN) => {
            Err(MoeDiskRefusal::TierLarge { bytes, limit })
        }
        _ => Ok(bytes),
    }
}

/// The memory this process may use and where that limit comes from: the
/// lowest numeric `memory.max` on its cgroup `path`, from its own cgroup up
/// through every parent (`"max"` is no limit; `read_max` reads one file),
/// capped by the machine's `total`.
fn cgroup_limit(
    path: &str,
    read_max: impl Fn(&str) -> Option<String>,
    total: Option<u64>,
) -> Option<(u64, String)> {
    let mut best = total.map(|t| (t, "MemTotal".to_string()));
    let mut p = path.trim_end_matches('/');
    while !p.is_empty() {
        if let Some(b) = read_max(p).and_then(|m| m.trim().parse::<u64>().ok()) {
            let lower = match &best {
                Some((x, _)) => b < *x,
                None => true,
            };
            if lower {
                best = Some((b, format!("{p}/memory.max")));
            }
        }
        p = &p[..p.rfind('/').unwrap_or(0)];
    }
    best
}

/// [`cgroup_limit`] for this process (cgroup v2: `/proc/self/cgroup`'s
/// `0::<path>` under /sys/fs/cgroup), with the limit's source.
pub(crate) fn host_memory_limit_from() -> Option<(u64, String)> {
    let cgroups = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    let path = cgroups
        .lines()
        .find_map(|l| l.strip_prefix("0::"))
        .unwrap_or("");
    cgroup_limit(
        path,
        |p| std::fs::read_to_string(format!("/sys/fs/cgroup{p}/memory.max")).ok(),
        mem_total(),
    )
}

/// [`host_memory_limit_from`] without the source.
fn host_memory_limit() -> Option<u64> {
    host_memory_limit_from().map(|(b, _)| b)
}

/// The machine's memory (`MemTotal`), where `/proc/meminfo` says it.
fn mem_total() -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib = info.lines().find_map(|l| l.strip_prefix("MemTotal:"))?;
    kib.trim()
        .trim_end_matches("kB")
        .trim()
        .parse::<u64>()
        .ok()
        .map(|k| k << 10)
}

/// One model's disk backing, shared by its MoE layers. Opened at load
/// against the model's layouts; the slot LRUs are seated with the caches.
pub struct MoeDiskBacking {
    layouts: Vec<ExpertLayerLayout>,
    /// `None` only if seating failed part-way; the model is then reloaded.
    state: Mutex<Option<Seat>>,
    scratch: Mutex<Scratch>,
    /// Set by the first `seat`.
    routing: OnceLock<Mutex<DiskRouting>>,
}

/// One launch's slot routing on the device, shared by every layer (they run
/// one at a time): each pair's slot, `MOE_CACHE_NONE` outside the wave, and
/// for a wave its pair and token lists with their counts, as the LIST pair
/// kernels take them.
pub(crate) struct DiskRouting {
    pub(crate) slots: CudaSlice<u32>,
    pub(crate) pairs: CudaSlice<u32>,
    pub(crate) n_pairs: CudaSlice<u32>,
    pub(crate) tokens: CudaSlice<u32>,
    pub(crate) n_tokens: CudaSlice<u32>,
}

impl DiskRouting {
    fn new(exec: &GpuExecutor, max_rows: usize, max_tokens: usize) -> Result<Self, GpuError> {
        Ok(Self {
            slots: exec.to_device_u32(&vec![MOE_CACHE_NONE; max_rows])?,
            pairs: exec.to_device_u32(&vec![0; max_rows])?,
            n_pairs: exec.to_device_u32(&[0])?,
            tokens: exec.to_device_u32(&vec![0; max_tokens])?,
            n_tokens: exec.to_device_u32(&[0])?,
        })
    }

    /// Upload one wave's routing from `sc` in stream order, through the
    /// executor's pinned small-upload ring.
    fn upload(&mut self, exec: &GpuExecutor, sc: &Scratch, single: bool) -> Result<(), GpuError> {
        exec.htod(&sc.routing, &mut self.slots)?;
        if single {
            return Ok(());
        }
        exec.htod(&sc.pairs, &mut self.pairs)?;
        exec.htod(&sc.tokens, &mut self.tokens)?;
        exec.htod(&[sc.pairs.len() as u32], &mut self.n_pairs)?;
        exec.htod(&[sc.tokens.len() as u32], &mut self.n_tokens)
    }
}

/// One planned launch, bound to the cache and layer it was planned for and
/// to the plan it came from: [`MoeDiskBacking::fill_wave`] takes it, so a
/// wave is filled into the cache and layer its routing was planned on.
pub(crate) struct LaunchPlan<'c> {
    cache: &'c ExpertCache,
    layer: usize,
    n_active: usize,
    n_waves: usize,
    generation: u64,
}

impl LaunchPlan<'_> {
    pub(crate) fn n_waves(&self) -> usize {
        self.n_waves
    }
}

impl MoeDiskBacking {
    /// Open the artifact at `path` and check it against `identity` and the
    /// model's per-layer `layouts`.
    pub(super) fn open(
        path: &Path,
        identity: &Identity,
        layouts: Vec<ExpertLayerLayout>,
    ) -> Result<Self, GpuError> {
        let store = DiskExpertStore::open(path, identity, &layouts).map_err(|e| {
            GpuError::Unsupported(format!("disk-backed MoE experts: {}: {e}", path.display()))
        })?;
        let record = store.staging().0 as u64;
        let host = tier_bytes(
            super::moe_offload().disk_host_bytes(),
            record,
            host_memory_limit(),
        )?;
        let source: Box<dyn ExpertRecordSource> = match host > 0 {
            true => Box::new(HostTier::new(Box::new(store), host as usize)),
            false => Box::new(store),
        };
        Ok(Self {
            layouts,
            state: Mutex::new(Some(Seat::Open(source))),
            scratch: Mutex::new(Scratch::default()),
            routing: OnceLock::new(),
        })
    }

    /// The backing for the routed experts `names` (gate, up and down per MoE
    /// layer, in layer order) of `map`: the artifact at `path`, written from
    /// the GGUF first when it is missing, then opened against the layouts the
    /// repack would give, read from the GGUF types and shapes alone.
    pub(crate) fn open_or_write(
        exec: &GpuExecutor,
        map: &MappedGguf,
        names: &[String],
        path: &Path,
    ) -> Result<Self, GpuError> {
        let mut layouts = Vec::with_capacity(names.len() / 3);
        for layer in names.chunks(3) {
            let mut planes = Vec::with_capacity(3);
            for name in layer {
                let info = map.tensor_info(name).ok_or_else(|| {
                    GpuError::Unsupported(format!("disk-backed MoE experts: no tensor {name}"))
                })?;
                let ty = info.ggml_type;
                if super::kq_params(ty).is_none() {
                    return Err(MoeDiskRefusal::Quant(ty).into());
                }
                let dims: Vec<usize> = info.dims.iter().map(|&d| d as usize).collect();
                let (data, scales) = super::kquant::kq_repacked_bytes(&dims, ty, name)?;
                planes.push(ExpertPlaneLayout::new(&dims, ty, data, scales)?);
            }
            let [g, u, d] = <[_; 3]>::try_from(planes).map_err(|_| {
                GpuError::Unsupported("disk-backed MoE experts: gate, up and down a layer".into())
            })?;
            layouts.push(ExpertLayerLayout::new([g, u, d])?);
        }
        if !path.exists() {
            tracing::info!(
                path = %path.display(),
                layers = layouts.len(),
                "disk-backed MoE experts: writing the expert artifact from the GGUF (once)"
            );
            exec.write_expert_artifact(map, names, path)?;
        }
        let identity = expert_identity(map, names, exec.pack_version())?;
        Self::open(path, &identity, layouts)
    }

    /// Bytes one slot costs in every layer together.
    pub(crate) fn slot_price(&self) -> u64 {
        let layer = |l: &ExpertLayerLayout| l.strides().iter().sum::<u64>();
        self.layouts.iter().map(layer).sum()
    }

    /// Seat `slots` per layer: the caches' LRUs, the pinned staging pool,
    /// and routing for launches of up to `max_tokens` tokens at
    /// top-`n_active`. Returns one slot cache per layer, in layer order; a
    /// re-seat starts from empty slots, and a broken backing stays broken.
    pub(crate) fn seat(
        &self,
        exec: &GpuExecutor,
        slots: usize,
        max_tokens: usize,
        n_active: usize,
    ) -> Result<Vec<ExpertCache>, GpuError> {
        // the prefill waves' pair kernels, checked here rather than mid-request
        if exec.kernels.kquant_moe_gate_up_list.is_none() {
            return Err(GpuError::MissingOp("kquant_moe_gate_up_list"));
        }
        if exec.kernels.kquant_moe_down_list.is_none() {
            return Err(GpuError::MissingOp("kquant_moe_down_list"));
        }
        let max_rows = max_tokens * n_active;
        match self.routing.get().map(lock) {
            Some(r) if r.slots.len() < max_rows || r.tokens.len() < max_tokens => {
                return Err(GpuError::Driver(format!(
                    "expert disk backing: seated for {} routed rows, asked for {max_rows}",
                    r.slots.len()
                )));
            }
            Some(_) => {}
            None => {
                let r = DiskRouting::new(exec, max_rows, max_tokens)?;
                let _ = self.routing.set(Mutex::new(r));
            }
        }
        let caches = (self.layouts.iter().enumerate())
            .map(|(i, l)| exec.new_expert_cache_for_disk(l, i, slots, max_rows))
            .collect::<Result<Vec<_>, _>>()?;
        let mut state = lock(&self.state);
        let source = match state.take() {
            Some(Seat::Open(s)) => s,
            Some(Seat::Seated(x)) => x.into_source(&mut EventWaiter)?,
            None => return Err(broken()),
        };
        let (len, _) = source.staging();
        let stream = exec.stream.clone();
        let records = slots.min(MAX_STAGING_RECORDS);
        let pool = StagingPool::new(records, len, |n| PinnedBuf::new(stream.clone(), n))
            .map_err(|e| GpuError::Driver(format!("expert staging: {e}")))?;
        let x = DiskExperts::new(source, pool, slots)?;
        *state = Some(Seat::Seated(Box::new(x)));
        Ok(caches)
    }

    /// Counters since load; zero before `seat`.
    pub(crate) fn stats(&self) -> MoeDiskStats {
        match &*lock(&self.state) {
            Some(Seat::Seated(x)) => x.stats(),
            _ => MoeDiskStats::default(),
        }
    }

    /// Plan one launch of `layer` on its `cache`: download its `rows` routed
    /// ids from `idx` (a host sync) and assign its experts to waves that fit
    /// the cache. Each wave is then served by [`fill_wave`] and the caller's
    /// expert kernels over the routing it returns.
    ///
    /// [`fill_wave`]: MoeDiskBacking::fill_wave
    pub(crate) fn plan<'c>(
        &self,
        exec: &GpuExecutor,
        cache: &'c ExpertCache,
        layer: usize,
        idx: &CudaSlice<u32>,
        rows: usize,
        n_active: usize,
    ) -> Result<LaunchPlan<'c>, GpuError> {
        if cache.disk_layer() != Some(layer) || layer >= self.layouts.len() {
            return Err(GpuError::Driver(format!(
                "expert disk backing: layer {layer} planned on the cache of {:?}",
                cache.disk_layer()
            )));
        }
        let mut state = lock(&self.state);
        let Some(Seat::Seated(x)) = &mut *state else {
            return Err(MoeDiskRefusal::NoCache.into());
        };
        x.settle(&mut CacheCopier { exec, cache })?;
        let ids = exec.to_host_u32_len(idx, rows)?;
        let mut sc = lock(&self.scratch);
        let n_waves = sc.plan(ids, n_active, cache.n_expert, cache.slots)?;
        x.stats.launches += 1;
        x.stats.waves += n_waves as u64;
        Ok(LaunchPlan {
            cache,
            layer,
            n_active,
            n_waves,
            generation: sc.generation,
        })
    }

    /// Fill wave `wave` of `plan` into its cache and upload its routing.
    pub(crate) fn fill_wave(
        &self,
        exec: &GpuExecutor,
        plan: &LaunchPlan<'_>,
        wave: usize,
    ) -> Result<std::sync::MutexGuard<'_, DiskRouting>, GpuError> {
        let dr = self.routing.get().ok_or(MoeDiskRefusal::NoCache)?;
        let mut state = lock(&self.state);
        let Some(Seat::Seated(x)) = &mut *state else {
            return Err(MoeDiskRefusal::NoCache.into());
        };
        let mut sc = lock(&self.scratch);
        let mut dev = CacheCopier {
            exec,
            cache: plan.cache,
        };
        let single = sc.fill_wave(x, &mut dev, plan, wave)?;
        let mut dr = lock(dr);
        dr.upload(exec, &sc, single)?;
        Ok(dr)
    }

    /// [`fill_wave`] for the sorted pair: fills the wave and uploads its
    /// `pd_moe_align` layout over the slots (see [`sorted_layout`]) into
    /// `srow`, `sslot` and `bexp`; returns its block count.
    ///
    /// [`fill_wave`]: MoeDiskBacking::fill_wave
    pub(crate) fn fill_wave_sorted(
        &self,
        exec: &GpuExecutor,
        plan: &LaunchPlan<'_>,
        wave: usize,
        (srow, sslot, bexp): (
            &mut CudaSlice<u32>,
            &mut CudaSlice<u32>,
            &mut CudaSlice<u32>,
        ),
    ) -> Result<usize, GpuError> {
        let mut state = lock(&self.state);
        let Some(Seat::Seated(x)) = &mut *state else {
            return Err(MoeDiskRefusal::NoCache.into());
        };
        let mut sc = lock(&self.scratch);
        let mut dev = CacheCopier {
            exec,
            cache: plan.cache,
        };
        sc.fill_wave(x, &mut dev, plan, wave)?;
        let Scratch {
            pairs,
            slots,
            sorted,
            ..
        } = &mut *sc;
        let blocks = sorted_layout(pairs, slots, plan.n_active, plan.cache.slots, sorted)?;
        exec.htod(&sorted.0, srow)?;
        exec.htod(&sorted.1, sslot)?;
        exec.htod(&sorted.2, bexp)?;
        Ok(blocks)
    }
}

/// Rows a block of the sorted MoE pair holds (`PD_MOE_BM` in the pack).
const PD_MOE_BM: usize = 32;

/// The layout `pd_moe_align` writes, for the pairs of one wave: `pairs`
/// (`token * n_active + k`, ascending) routed to `slots` (one each, under
/// `n_slots`) grouped by slot, in slot order, into blocks of `PD_MOE_BM`
/// rows. Into `out`: each row's token (`MOE_CACHE_NONE` pads a block), its
/// `k`, and each block's slot. Returns the block count. A row's output in
/// the sorted pair does not depend on the rows it shares a block with, so
/// only the grouping matters, not the order within a slot.
fn sorted_layout(
    pairs: &[u32],
    slots: &[u32],
    n_active: usize,
    n_slots: usize,
    out: &mut (Vec<u32>, Vec<u32>, Vec<u32>),
) -> Result<usize, GpuError> {
    let (srow, sslot, bexp) = out;
    let mut count = vec![0usize; n_slots];
    for &s in slots {
        *count.get_mut(s as usize).ok_or_else(|| {
            GpuError::Driver(format!("expert disk backing: slot {s} of {n_slots}"))
        })? += 1;
    }
    let mut first = vec![0usize; n_slots];
    let mut blocks = 0;
    bexp.clear();
    for (s, &c) in count.iter().enumerate() {
        first[s] = blocks * PD_MOE_BM;
        let nb = c.div_ceil(PD_MOE_BM);
        bexp.extend(std::iter::repeat_n(s as u32, nb));
        blocks += nb;
    }
    srow.clear();
    srow.resize(blocks * PD_MOE_BM, MOE_CACHE_NONE);
    sslot.clear();
    sslot.resize(blocks * PD_MOE_BM, 0);
    for (&p, &s) in pairs.iter().zip(slots) {
        let at = &mut first[s as usize];
        srow[*at] = p / n_active as u32;
        sslot[*at] = p % n_active as u32;
        *at += 1;
    }
    Ok(blocks)
}

/// Per-launch host scratch of a disk backing.
#[derive(Default)]
struct Scratch {
    /// Counts plans, so a fill refuses a plan that is not the last one.
    generation: u64,
    /// The launch's routed ids, one per `(token, expert)` pair.
    ids: Vec<u32>,
    /// Each expert's wave, and the wave count, from `plan_waves`.
    wave_of: Vec<u32>,
    n_waves: usize,
    /// One wave's routed ids and the slots they resolved to.
    rows: Vec<u32>,
    slots: Vec<u32>,
    /// The wave's routing over every pair, its pairs and its tokens.
    routing: Vec<u32>,
    pairs: Vec<u32>,
    tokens: Vec<u32>,
    /// The wave's sorted layout (`sorted_layout`): rows, `k`s, block slots.
    sorted: (Vec<u32>, Vec<u32>, Vec<u32>),
}

impl Scratch {
    /// Take a launch's routed `ids` and plan its waves; returns the count.
    fn plan(
        &mut self,
        ids: Vec<u32>,
        n_active: usize,
        n_expert: usize,
        slots: usize,
    ) -> Result<usize, GpuError> {
        self.generation += 1;
        self.n_waves = 0;
        self.ids = ids;
        self.n_waves = plan_waves(&self.ids, n_active, n_expert, slots, &mut self.wave_of)?;
        Ok(self.n_waves)
    }

    /// Fill wave `wave` of `plan` through `dev` and lay out its routing: the
    /// wave's pairs (every pair when the launch has one wave), their slots
    /// and tokens, and `routing` with every other pair absent. Returns
    /// whether the launch has one wave (no lists to upload).
    fn fill_wave<B: AsRef<[u8]> + AsMut<[u8]>, M>(
        &mut self,
        x: &mut DiskExperts<B, M>,
        dev: &mut impl SlotCopier<Mark = M>,
        plan: &LaunchPlan<'_>,
        wave: usize,
    ) -> Result<bool, GpuError> {
        self.fill_wave_at(x, dev, plan.layer, plan.n_active, plan.generation, wave)
    }

    fn fill_wave_at<B: AsRef<[u8]> + AsMut<[u8]>, M>(
        &mut self,
        x: &mut DiskExperts<B, M>,
        dev: &mut impl SlotCopier<Mark = M>,
        layer: usize,
        n_active: usize,
        generation: u64,
        wave: usize,
    ) -> Result<bool, GpuError> {
        if generation != self.generation || wave >= self.n_waves {
            return Err(GpuError::Driver(format!(
                "expert disk backing: wave {wave} of plan {generation} (the last of {} waves is \
                 plan {})",
                self.n_waves, self.generation
            )));
        }
        let w = wave as u32;
        self.pairs.clear();
        self.rows.clear();
        self.tokens.clear();
        for (p, &e) in self.ids.iter().enumerate() {
            if self.wave_of[e as usize] == w {
                self.pairs.push(p as u32);
                self.rows.push(e);
                let t = (p / n_active) as u32;
                if self.tokens.last() != Some(&t) {
                    self.tokens.push(t);
                }
            }
        }
        self.slots.clear();
        self.slots.resize(self.rows.len(), MOE_CACHE_NONE);
        x.fill(layer, &self.rows, &mut self.slots, dev)?;
        self.routing.clear();
        self.routing.resize(self.ids.len(), MOE_CACHE_NONE);
        for (&p, &s) in self.pairs.iter().zip(&self.slots) {
            self.routing[p as usize] = s;
        }
        Ok(self.n_waves == 1)
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl Drop for MoeDiskBacking {
    /// Settles the staging copies, so the pinned buffers are freed rather
    /// than leaked (see [`DiskExperts`]'s teardown).
    fn drop(&mut self) {
        if let Some(Seat::Seated(x)) = &mut *lock(&self.state) {
            let _ = x.settle(&mut EventWaiter);
        }
    }
}

/// A copier that only waits: settles a backing's copies by their events
/// alone, where no slot cache is at hand (a re-seat, the drop).
struct EventWaiter;

impl SlotCopier for EventWaiter {
    type Mark = cudarc::driver::CudaEvent;

    unsafe fn enqueue(&mut self, _: usize, _: u32, _: &[u8]) -> Result<(), GpuError> {
        Err(GpuError::Driver(
            "expert disk backing: a wait-only copier".into(),
        ))
    }

    fn mark(&mut self) -> Result<Self::Mark, GpuError> {
        Err(GpuError::Driver(
            "expert disk backing: a wait-only copier".into(),
        ))
    }

    fn wait(&mut self, mark: &Self::Mark) -> Result<(), GpuError> {
        mark.synchronize().map_err(super::error::from_driver)
    }
}

enum Seat {
    Open(Box<dyn ExpertRecordSource>),
    Seated(Box<DiskExperts<PinnedBuf, cudarc::driver::CudaEvent>>),
}

fn broken() -> GpuError {
    GpuError::Driver(
        "expert disk backing: an earlier slot copy failed to complete; reload the model".into(),
    )
}

#[cfg(test)]
mod tests {
    use paddock_models::ggml_type::GgmlType;
    use std::time::Duration;

    use std::sync::Arc;

    use super::super::expert_store::{FakeRecordSource, Fault, gate_unavailable};
    use super::super::moe_cache::ExpertPlaneLayout;
    use super::*;

    const N_EXPERT: usize = 8;

    fn layouts() -> Vec<ExpertLayerLayout> {
        let p = |rows, data, scales| {
            let n = N_EXPERT;
            ExpertPlaneLayout::new(&[256, rows, n], GgmlType::Q4K, data * n, scales * n)
                .expect("plane")
        };
        let layer = |d, s| {
            ExpertLayerLayout::new([p(8, d, s), p(8, d, s), p(4, d / 2, s / 2)]).expect("layer")
        };
        vec![layer(64, 12), layer(96, 16)]
    }

    fn record(layer: usize, expert: usize) -> Vec<u8> {
        let len = layouts()[layer].strides().iter().sum::<u64>() as usize;
        let salt = (layer as u8).wrapping_mul(101) ^ (expert as u8).wrapping_mul(17);
        (0..len)
            .map(|i| (i as u8).wrapping_mul(31) ^ salt)
            .collect()
    }

    fn experts(slots: usize, staging: usize) -> DiskExperts<Vec<u8>, usize> {
        experts_over(
            Arc::new(FakeRecordSource::new(layouts(), record)),
            slots,
            staging,
        )
    }

    fn experts_over(
        source: Arc<FakeRecordSource>,
        slots: usize,
        staging: usize,
    ) -> DiskExperts<Vec<u8>, usize> {
        let len = source.staging().0;
        let pool = StagingPool::new(staging, len, |n| Ok(vec![0u8; n])).expect("pool");
        DiskExperts::new(Box::new(source), pool, slots).expect("experts")
    }

    /// A device that applies each copy only at a `wait` on a later mark,
    /// reading the source then, as a DMA would: a staging buffer given back
    /// before its wait lands the wrong bytes in a slot. A mark is the count
    /// of copies enqueued before it.
    #[derive(Default)]
    struct FakeDevice {
        /// `[stream][slot]` contents.
        slots: Vec<Vec<Vec<u8>>>,
        /// `(copy number, stream, slot, source)` not yet applied.
        pending: Vec<(usize, usize, u32, *const u8, usize)>,
        copies: usize,
        fail_enqueue_at: Option<usize>,
        fail_wait: bool,
        fail_mark: bool,
    }

    impl FakeDevice {
        fn new(n_slots: usize) -> Self {
            Self {
                slots: vec![vec![Vec::new(); n_slots]; 6],
                ..Self::default()
            }
        }

        /// Apply every pending copy, as a stream sync would.
        fn flush(&mut self) {
            self.wait(&self.copies.clone()).expect("wait");
        }

        /// The six streams of `slot`, concatenated.
        fn slot(&self, slot: u32) -> Vec<u8> {
            (0..6)
                .flat_map(|k| self.slots[k][slot as usize].clone())
                .collect()
        }
    }

    impl SlotCopier for FakeDevice {
        type Mark = usize;

        unsafe fn enqueue(&mut self, stream: usize, slot: u32, src: &[u8]) -> Result<(), GpuError> {
            if self.fail_enqueue_at == Some(self.copies) {
                return Err(GpuError::Driver("injected enqueue failure".into()));
            }
            let copy = (self.copies, stream, slot, src.as_ptr(), src.len());
            self.pending.push(copy);
            self.copies += 1;
            Ok(())
        }

        fn mark(&mut self) -> Result<usize, GpuError> {
            if self.fail_mark {
                return Err(GpuError::Driver("injected mark failure".into()));
            }
            Ok(self.copies)
        }

        fn wait(&mut self, mark: &usize) -> Result<(), GpuError> {
            if self.fail_wait {
                return Err(GpuError::Driver("injected wait failure".into()));
            }
            let (done, left): (Vec<_>, Vec<_>) = std::mem::take(&mut self.pending)
                .into_iter()
                .partition(|c| c.0 < *mark);
            self.pending = left;
            for (_, k, slot, p, n) in done {
                // SAFETY: the SlotCopier contract keeps `p..p+n` alive and
                // unmodified until a wait on a later mark returns.
                let src = unsafe { std::slice::from_raw_parts(p, n) };
                self.slots[k][slot as usize] = src.to_vec();
            }
            Ok(())
        }
    }

    /// Fill `rows` and check every row's slot holds its expert's record once
    /// the copies land.
    fn fill_and_check(
        x: &mut DiskExperts<Vec<u8>, usize>,
        dev: &mut FakeDevice,
        layer: usize,
        rows: &[u32],
    ) -> Vec<u32> {
        let mut slot_rows = vec![MOE_CACHE_NONE; rows.len()];
        x.fill(layer, rows, &mut slot_rows, dev).expect("fill");
        dev.flush();
        for (&e, &s) in rows.iter().zip(&slot_rows) {
            assert_eq!(
                dev.slot(s),
                record(layer, e as usize),
                "expert {e} slot {s}"
            );
        }
        slot_rows
    }

    fn held(x: &DiskExperts<Vec<u8>, usize>) -> usize {
        x.in_flight.iter().map(|(_, l)| l.len()).sum()
    }

    fn all_empty(x: &DiskExperts<Vec<u8>, usize>) -> bool {
        let lru = &x.lru[0];
        lru.slot_of
            .iter()
            .chain(&lru.expert_in)
            .all(|&s| s == MOE_CACHE_NONE)
    }

    #[test]
    fn plan_waves_fits_each_wave_in_the_slots() {
        let mut w = Vec::new();
        // decode: one token, one wave; an expert not routed to has no wave
        assert_eq!(
            plan_waves(&[1, 2], 2, N_EXPERT, 4, &mut w).expect("plan"),
            1
        );
        assert_eq!(&w[..3], &[MOE_CACHE_NONE, 0, 0]);
        // six distinct experts over four slots: two waves, in id order
        let ids = [5, 1, 2, 3, 4, 0, 4, 5];
        assert_eq!(plan_waves(&ids, 2, N_EXPERT, 4, &mut w).expect("plan"), 2);
        assert_eq!(&w[..6], &[0, 0, 0, 0, 1, 1]);
        // repeated experts do not count twice
        let repeated = [1, 1, 1, 2, 2, 1];
        assert_eq!(
            plan_waves(&repeated, 2, N_EXPERT, 2, &mut w).expect("plan"),
            1
        );
        assert!(
            plan_waves(&[0, 8], 2, N_EXPERT, 4, &mut w).is_err(),
            "id range"
        );
        assert!(
            plan_waves(&[0, 1], 2, N_EXPERT, 1, &mut w).is_err(),
            "slots < top-k"
        );
        assert!(
            plan_waves(&[0, 1, 2], 2, N_EXPERT, 4, &mut w).is_err(),
            "ragged"
        );
    }

    #[test]
    fn the_lru_follows_the_resolve_kernel() {
        let mut lru = SlotLru::new(N_EXPERT, 3);
        let mut slots = [0u32; 4];
        let mut jobs = Vec::new();
        // empty slots are taken in index order; a duplicate row is one job
        lru.resolve(&[5, 6, 5, 7], &mut slots, &mut jobs);
        assert_eq!((slots, jobs.len()), ([0, 1, 0, 2], 3));
        // 6 is the least recently used once 5 and 7 are touched again
        jobs.clear();
        lru.resolve(&[5, 7], &mut slots[..2], &mut jobs);
        assert!(jobs.is_empty());
        lru.resolve(&[1], &mut slots[..1], &mut jobs);
        assert_eq!(jobs, vec![MissJob { slot: 1, expert: 1 }]);
        assert_eq!(lru.slot_of[6], MOE_CACHE_NONE);
        // invalidation empties exactly what the jobs assigned
        lru.invalidate(&jobs);
        assert_eq!(
            (lru.slot_of[1], lru.expert_in[1], lru.last_use[1]),
            (MOE_CACHE_NONE, MOE_CACHE_NONE, 0)
        );
        assert_eq!(lru.slot_of[5], 0);
    }

    #[test]
    fn fills_misses_and_serves_hits_from_the_slots() {
        let mut x = experts(4, 2);
        let mut dev = FakeDevice::new(4);
        fill_and_check(&mut x, &mut dev, 0, &[1, 2, 1, 3]);
        let copies = dev.copies;
        assert_eq!(copies, 3 * 6, "three distinct experts, six streams each");
        // all hits: nothing read, nothing copied
        fill_and_check(&mut x, &mut dev, 0, &[3, 2]);
        assert_eq!(dev.copies, copies);
        // layer 1 has its own slots and record size
        let mut dev1 = FakeDevice::new(4);
        fill_and_check(&mut x, &mut dev1, 1, &[1, 2]);
        let s = x.stats();
        assert_eq!((s.rows, s.misses), (8, 5));
        let len = |l: usize| record(l, 0).len() as u64;
        assert_eq!(s.bytes_read, 3 * len(0) + 2 * len(1));
    }

    #[test]
    fn a_lease_is_held_until_the_wait_on_its_copies() {
        // five misses through two buffers: two waits mid-fill, and the fake
        // applies copies at wait time, so a buffer given back before its
        // wait would land the wrong bytes in a slot
        let mut x = experts(6, 2);
        let mut dev = FakeDevice::new(6);
        fill_and_check(&mut x, &mut dev, 0, &[0, 1, 2, 3, 4]);
        assert_eq!(x.stats().staging_waits, 2);
        // the fifth miss's lease is still held: a fill does not wait for
        // copies it needs no buffer from
        assert_eq!((x.pool.available(), held(&x)), (1, 1));
        fill_and_check(&mut x, &mut dev, 0, &[4]);
        assert_eq!(x.pool.available(), 1);
        x.settle(&mut dev).expect("settle");
        assert_eq!((x.pool.available(), held(&x)), (2, 0));
    }

    #[test]
    fn only_the_oldest_batch_is_waited_for_and_given_back() {
        // one miss, then two: the second fill finds one buffer free, sends
        // a batch of one, then waits for the first fill's batch alone
        let mut x = experts(4, 2);
        let mut dev = FakeDevice::new(4);
        let mut one = [MOE_CACHE_NONE; 1];
        x.fill(0, &[5], &mut one, &mut dev).expect("fill");
        let mut two = [MOE_CACHE_NONE; 2];
        x.fill(0, &[6, 7], &mut two, &mut dev).expect("fill");
        assert_eq!(x.stats().staging_waits, 1);
        assert_eq!(dev.slot(one[0]), record(0, 5));
        assert_eq!(held(&x), 2, "the two later batches stay in flight");
        dev.flush();
        assert_eq!(dev.slot(two[0]), record(0, 6));
        assert_eq!(dev.slot(two[1]), record(0, 7));
    }

    #[test]
    fn a_failed_read_leaves_no_slot_looking_filled() {
        for fault in [Fault::Short, Fault::Corrupt] {
            let source = Arc::new(FakeRecordSource::new(layouts(), record));
            let mut x = experts_over(Arc::clone(&source), 4, 4);
            let mut dev = FakeDevice::new(4);
            fill_and_check(&mut x, &mut dev, 0, &[6]);
            x.settle(&mut dev).expect("settle");
            // 1 reads fine, 2 fails: the batch fails before anything is enqueued
            source.fail_next(0, 2, fault);
            let mut slot_rows = [MOE_CACHE_NONE; 3];
            assert!(
                x.fill(0, &[1, 2, 3], &mut slot_rows, &mut dev).is_err(),
                "{fault:?}"
            );
            assert_eq!(x.lru[0].slot_of[1..4], [MOE_CACHE_NONE; 3]);
            assert_eq!(
                (dev.copies, x.pool.available()),
                (6, 4),
                "nothing sent, nothing kept"
            );
            // the backing still serves: expert 1 is read again, not taken as a hit
            let misses = x.stats().misses;
            fill_and_check(&mut x, &mut dev, 0, &[1, 2, 6]);
            assert_eq!(x.stats().misses, misses + 2);
        }
    }

    #[test]
    fn a_failed_enqueue_invalidates_and_holds_the_buffer_until_a_wait() {
        let mut x = experts(4, 2);
        let mut dev = FakeDevice::new(4);
        dev.fail_enqueue_at = Some(8); // second expert, third stream
        let mut slot_rows = [MOE_CACHE_NONE; 2];
        assert!(x.fill(0, &[3, 4], &mut slot_rows, &mut dev).is_err());
        assert!(all_empty(&x));
        assert_eq!(x.pool.available(), 0, "both buffers wait for the device");
        dev.fail_enqueue_at = None;
        fill_and_check(&mut x, &mut dev, 0, &[3, 4]);
    }

    #[test]
    fn a_failed_mark_breaks_the_backing_and_strands_the_batch() {
        let mut x = experts(4, 2);
        let mut dev = FakeDevice::new(4);
        dev.fail_mark = true;
        let mut slot_rows = [MOE_CACHE_NONE; 2];
        assert!(x.fill(0, &[1, 2], &mut slot_rows, &mut dev).is_err());
        assert!(all_empty(&x));
        dev.fail_mark = false;
        assert!(x.fill(0, &[3], &mut slot_rows[..1], &mut dev).is_err());
        assert_eq!(
            (x.pool.available(), x.stranded.len()),
            (0, 2),
            "copies with no mark"
        );
    }

    #[test]
    fn a_failed_wait_breaks_the_backing_and_strands_its_buffers() {
        let mut x = experts(4, 2);
        let mut dev = FakeDevice::new(4);
        let mut slot_rows = [MOE_CACHE_NONE; 2];
        x.fill(0, &[1, 2], &mut slot_rows, &mut dev).expect("fill");
        dev.fail_wait = true;
        // the next fill must wait for the last one's copies first
        assert!(x.fill(0, &[3], &mut slot_rows[..1], &mut dev).is_err());
        assert_eq!(
            x.lru[0].slot_of[3], MOE_CACHE_NONE,
            "the failed fill's slot"
        );
        dev.fail_wait = false;
        assert!(x.fill(0, &[1], &mut slot_rows[..1], &mut dev).is_err());
        assert!(x.settle(&mut dev).is_err());
        assert_eq!(
            (x.pool.available(), held(&x)),
            (0, 2),
            "buffers the device may read"
        );
    }

    #[test]
    fn rejects_bad_requests_and_geometry() {
        let mut x = experts(4, 2);
        let mut dev = FakeDevice::new(4);
        let mut slot_rows = [MOE_CACHE_NONE; 2];
        assert!(
            x.fill(2, &[1, 2], &mut slot_rows, &mut dev).is_err(),
            "layer"
        );
        assert!(
            x.fill(0, &[1], &mut slot_rows, &mut dev).is_err(),
            "row count"
        );
        let mut five = [MOE_CACHE_NONE; 5];
        let too_many = x.fill(0, &[0, 1, 2, 3, 4], &mut five, &mut dev);
        assert!(too_many.is_err(), "more distinct experts than slots");
        assert!(
            x.fill(0, &[1, 8], &mut slot_rows, &mut dev).is_err(),
            "expert id"
        );
        let build = |slots, len| {
            let source = Box::new(FakeRecordSource::new(layouts(), record));
            let pool = StagingPool::new(1, len, |n| Ok(vec![0u8; n])).expect("pool");
            DiskExperts::<_, usize>::new(source, pool, slots).map(|_| ())
        };
        let big = record(1, 0).len();
        build(4, big).expect("fits");
        assert!(build(0, big).is_err(), "no slots");
        assert!(build(N_EXPERT + 1, big).is_err(), "slots over experts");
        assert!(build(4, big - 1).is_err(), "staging too small");
    }

    #[test]
    fn the_slot_budget_refuses_what_cannot_serve_a_token() {
        assert_eq!(disk_slots(10 << 20, 1 << 20, 8, 256), Ok(10));
        assert_eq!(
            disk_slots(1 << 30, 1 << 20, 8, 256),
            Ok(256),
            "capped at n_expert"
        );
        let r = disk_slots(4 << 20, 1 << 20, 8, 256);
        assert_eq!(
            r,
            Err(MoeDiskRefusal::Slots {
                slots: 4,
                n_active: 8
            })
        );
        assert!(disk_slots(1 << 30, 0, 8, 256).is_err(), "no price");
        assert_eq!(tier_bytes(0, 2 << 20, Some(32 << 30)), Ok(0), "no tier");
        assert_eq!(tier_bytes(16 << 30, 2 << 20, Some(32 << 30)), Ok(16 << 30));
        assert_eq!(tier_bytes(16 << 30, 2 << 20, None), Ok(16 << 30));
        let small = MoeDiskRefusal::TierSmall {
            bytes: 1 << 20,
            record: 2 << 20,
        };
        assert_eq!(tier_bytes(1 << 20, 2 << 20, Some(32 << 30)), Err(small));
        let large = MoeDiskRefusal::TierLarge {
            bytes: 29 << 30,
            limit: 32 << 30,
        };
        assert_eq!(tier_bytes(29 << 30, 2 << 20, Some(32 << 30)), Err(large));
        assert_eq!(tier_bytes(28 << 30, 2 << 20, Some(32 << 30)), Ok(28 << 30));
        // a cgroup cap under the machine's memory bounds the tier
        let scope = "/user.slice/user-1000.slice/run-x.scope";
        fn files<'a>(caps: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
            move |p| caps.iter().find(|c| c.0 == p).map(|c| c.1.to_string())
        }
        let unit = cgroup_limit(scope, files(&[(scope, "27917287424\n")]), Some(32 << 30));
        assert_eq!(unit, Some((26 << 30, format!("{scope}/memory.max"))));
        assert!(tier_bytes(23 << 30, 2 << 20, unit.map(|u| u.0)).is_err());
        // a parent slice's lower cap wins over the scope's
        let parent = cgroup_limit(
            scope,
            files(&[(scope, "max\n"), ("/user.slice", "21474836480\n")]),
            Some(32 << 30),
        );
        assert_eq!(parent, Some((20 << 30, "/user.slice/memory.max".into())));
        assert_eq!(
            cgroup_limit(scope, files(&[(scope, "max\n")]), Some(32 << 30)),
            Some((32 << 30, "MemTotal".into()))
        );
        assert_eq!(
            cgroup_limit("", files(&[]), Some(32 << 30)),
            Some((32 << 30, "MemTotal".into()))
        );
        assert_eq!(cgroup_limit(scope, files(&[(scope, "max")]), None), None);
        for r in [
            MoeDiskRefusal::Quant(GgmlType::Q8_0),
            MoeDiskRefusal::Slots {
                slots: 4,
                n_active: 8,
            },
            MoeDiskRefusal::Mode("CUDA graph capture"),
            MoeDiskRefusal::NoCache,
            MoeDiskRefusal::TierSmall {
                bytes: 1,
                record: 2,
            },
            MoeDiskRefusal::TierLarge { bytes: 2, limit: 1 },
        ] {
            let msg = GpuError::from(r).to_string();
            assert!(msg.starts_with("disk-backed MoE experts"), "{msg}");
        }
    }

    #[test]
    fn the_sorted_layout_groups_pairs_by_slot_in_whole_blocks() {
        let mut out = Default::default();
        // pairs 0..5 at top-2 (tokens 0, 0, 1, 1, 2) over slots 2, 0, 2, 2, 0
        let pairs = [0, 1, 2, 3, 4];
        let blocks = sorted_layout(&pairs, &[2, 0, 2, 2, 0], 2, 3, &mut out).expect("layout");
        let (srow, sslot, bexp) = &out;
        assert_eq!(
            (blocks, &bexp[..]),
            (2, &[0, 2][..]),
            "slot 1 holds no block"
        );
        let none = MOE_CACHE_NONE;
        assert_eq!(
            &srow[..3],
            &[0, 2, none],
            "slot 0: pairs 1 and 4, then padding"
        );
        assert_eq!(&sslot[..2], &[1, 0]);
        let b1 = PD_MOE_BM;
        assert_eq!(&srow[b1..b1 + 4], &[0, 1, 1, none], "slot 2: pairs 0, 2, 3");
        assert_eq!(&sslot[b1..b1 + 3], &[0, 0, 1]);
        assert!(
            sorted_layout(&[0], &[3], 2, 3, &mut out).is_err(),
            "a slot past the cache"
        );
    }

    /// A GPU gate's executor, or `None` after a `SKIP:` notice (a failure
    /// under strict gates).
    fn gate_executor() -> Option<GpuExecutor> {
        let Some(pack) = std::env::var_os("PADDOCK_PACK") else {
            gate_unavailable("PADDOCK_PACK is not set");
            return None;
        };
        match GpuExecutor::new(0, Path::new(&pack)) {
            Ok(exec) => Some(exec),
            Err(e) => {
                gate_unavailable(&format!("no executor: {e}"));
                None
            }
        }
    }

    /// Set by the test to let [`hold_stream`] return.
    static RELEASE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    /// Sets `RELEASE` when dropped: made before the hold is installed, so a
    /// panic anywhere after it releases the stream and the test fails rather
    /// than hangs in `PinnedBuf`'s drop (which syncs the stream).
    struct ReleaseOnDrop;

    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            RELEASE.store(true, std::sync::atomic::Ordering::Release);
        }
    }

    /// A host function on the stream: everything after it waits until
    /// `RELEASE` is set. It calls no CUDA API.
    unsafe extern "C" fn hold_stream(_: *mut std::ffi::c_void) {
        while !RELEASE.load(std::sync::atomic::Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// The `SlotCopier` contract on a real device. The stream is held so the
    /// copies are still pending at the mark; a real wait blocks until they
    /// ran (the hold is released meanwhile), and the source is rewritten only
    /// after it returns. A copier whose wait returned early would let the
    /// copies read the rewritten bytes, and the slot would not hold the
    /// record. Skips without `PADDOCK_PACK` and fails under strict.
    #[test]
    fn gpu_enqueue_reads_its_source_until_the_wait() {
        let Some(exec) = gate_executor() else {
            return;
        };
        let layout = &layouts()[1];
        let cache = exec
            .new_expert_cache_for_disk(layout, 1, 2, 8)
            .expect("cache");
        let rec = record(1, 5);
        let mut staging = PinnedBuf::new(exec.stream.clone(), rec.len()).expect("pinned");
        staging.as_mut().copy_from_slice(&rec);
        RELEASE.store(false, std::sync::atomic::Ordering::Release);
        // declared after `staging`, `cache` and `exec`, so it drops first
        let _release = ReleaseOnDrop;
        // SAFETY: `hold_stream` touches no CUDA API and returns once RELEASE
        // is set below; it takes no user data.
        let r = unsafe {
            cudarc::driver::sys::cuLaunchHostFunc(
                exec.stream.cu_stream(),
                Some(hold_stream),
                std::ptr::null_mut(),
            )
        };
        assert_eq!(
            r,
            cudarc::driver::sys::CUresult::CUDA_SUCCESS,
            "hold the stream"
        );
        let mut dev = CacheCopier {
            exec: &exec,
            cache: &cache,
        };
        let mut off = 0;
        for (k, n) in layout.strides().map(|b| b as usize).into_iter().enumerate() {
            // SAFETY: `staging` is neither freed nor written until the wait
            // below returns.
            unsafe { dev.enqueue(k, 1, &staging.as_ref()[off..off + n]) }.expect("enqueue");
            off += n;
        }
        let mark = dev.mark().expect("mark");
        assert!(
            !mark.is_complete(),
            "the copies are still pending behind the hold"
        );
        let release = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(200));
            RELEASE.store(true, std::sync::atomic::Ordering::Release);
        });
        dev.wait(&mark).expect("wait");
        staging.as_mut().fill(0xa5);
        release.join().expect("release thread");
        exec.stream.synchronize().expect("sync");
        let mut got = Vec::new();
        for (k, p) in [&cache.gate, &cache.up, &cache.down]
            .into_iter()
            .enumerate()
        {
            for (j, s) in [&p.data, &p.scales].into_iter().enumerate() {
                let n = layout.strides()[2 * k + j] as usize;
                got.extend(
                    exec.stream
                        .clone_dtoh(&s.slice(n..2 * n))
                        .expect("read back"),
                );
            }
        }
        assert_eq!(got, rec, "slot 1 holds the record as it was at enqueue");
        // SAFETY: refused before any copy is enqueued (no seventh stream).
        let bad = unsafe { dev.enqueue(6, 1, &staging.as_ref()[..1]) };
        assert!(bad.is_err(), "a seventh stream is refused");
    }

    #[test]
    fn waves_gather_their_pairs_and_scatter_their_slots() {
        let mut x = experts(2, 2);
        let mut dev = FakeDevice::new(2);
        let mut sc = Scratch::default();
        // three tokens at top-2 over four experts and two slots: two waves
        let ids = vec![0, 1, 2, 3, 1, 2];
        assert_eq!(sc.plan(ids.clone(), 2, N_EXPERT, 2).expect("plan"), 2);
        let (layer, generation, n_active) = (0, sc.generation, 2);
        for (wave, pairs, tokens) in [
            (0, vec![0, 1, 4], vec![0, 2]),
            (1, vec![2, 3, 5], vec![1, 2]),
        ] {
            let single = sc
                .fill_wave_at(&mut x, &mut dev, layer, n_active, generation, wave)
                .expect("fill");
            assert!(!single);
            assert_eq!((&sc.pairs, &sc.tokens), (&pairs, &tokens), "wave {wave}");
            dev.flush();
            for (p, &s) in sc.routing.iter().enumerate() {
                if pairs.contains(&(p as u32)) {
                    assert_eq!(dev.slot(s), record(0, ids[p] as usize), "pair {p}");
                } else {
                    assert_eq!(s, MOE_CACHE_NONE, "pair {p} is outside wave {wave}");
                }
            }
        }
        let stale = sc.fill_wave_at(&mut x, &mut dev, layer, n_active, generation - 1, 0);
        assert!(stale.is_err(), "a plan that is not the last one");
        let past = sc.fill_wave_at(&mut x, &mut dev, layer, n_active, generation, 2);
        assert!(past.is_err(), "a wave past the plan");
        // a wave holding more experts than the cache is refused, not filled
        sc.wave_of[3] = 0;
        let wide = sc.fill_wave_at(&mut x, &mut dev, layer, n_active, generation, 0);
        assert!(wide.is_err());
        // one wave: every row's slot, no lists
        sc.plan(vec![1, 2], 2, N_EXPERT, 2).expect("plan");
        let (layer, generation, n_active) = (0, sc.generation, 2);
        let single = sc.fill_wave_at(&mut x, &mut dev, layer, n_active, generation, 0);
        assert!(single.expect("fill"));
        dev.flush();
        assert_eq!(dev.slot(sc.slots[1]), record(0, 2));
    }

    #[test]
    fn the_tick_wraps_and_victims_keep_the_kernels_order() {
        let mut lru = SlotLru::new(N_EXPERT, 3);
        lru.tick = u32::MAX - 1;
        let (mut slots, mut jobs) = ([0u32; 3], Vec::new());
        lru.resolve(&[1, 2], &mut slots[..2], &mut jobs);
        assert_eq!((lru.tick, &slots[..2]), (u32::MAX, &[0, 1][..]));
        // tick 0: the empty slot (last_use 0) is still taken, where the
        // kernel's `last_use != tick` would find no victim
        lru.resolve(&[3], &mut slots[..1], &mut jobs);
        assert_eq!((lru.tick, slots[0]), (0, 2));
        // plain unsigned order, as the kernel compares: 3 (used at tick 0)
        // looks older than 1 and 2 (used at u32::MAX)
        lru.resolve(&[4], &mut slots[..1], &mut jobs);
        assert_eq!((slots[0], lru.slot_of[3]), (2, MOE_CACHE_NONE));
        // a tick's own experts are never its victims, across the wrap
        lru.resolve(&[1, 2, 5], &mut slots, &mut jobs);
        assert_eq!(slots, [0, 1, 2]);
    }

    #[test]
    fn a_failed_read_in_a_later_batch_invalidates_the_whole_launch() {
        let source = Arc::new(FakeRecordSource::new(layouts(), record));
        let mut x = experts_over(Arc::clone(&source), 4, 2);
        let mut dev = FakeDevice::new(4);
        // 1 and 2 go out as a batch; 3 fails after a wait for their copies
        source.fail_next(0, 3, Fault::Short);
        let mut slot_rows = [MOE_CACHE_NONE; 3];
        assert!(x.fill(0, &[1, 2, 3], &mut slot_rows, &mut dev).is_err());
        assert!(all_empty(&x), "the first batch's slots too");
        assert_eq!(x.pool.available() + held(&x), 2, "no lease lost");
        fill_and_check(&mut x, &mut dev, 0, &[1, 2, 3]);
    }

    /// A staging buffer that counts its drops.
    struct Counted(Vec<u8>, std::rc::Rc<std::cell::Cell<usize>>);

    impl AsRef<[u8]> for Counted {
        fn as_ref(&self) -> &[u8] {
            &self.0
        }
    }

    impl AsMut<[u8]> for Counted {
        fn as_mut(&mut self) -> &mut [u8] {
            &mut self.0
        }
    }

    impl Drop for Counted {
        fn drop(&mut self) {
            self.1.set(self.1.get() + 1);
        }
    }

    #[test]
    fn teardown_frees_staging_only_when_no_copy_can_read_it() {
        let run = |settle: bool, fail_mark: bool| {
            let freed = std::rc::Rc::new(std::cell::Cell::new(0));
            let source = FakeRecordSource::new(layouts(), record);
            let len = source.staging().0;
            let alloc = |n| Ok(Counted(vec![0u8; n], std::rc::Rc::clone(&freed)));
            let pool = StagingPool::new(2, len, alloc).expect("pool");
            let mut x = DiskExperts::new(Box::new(source), pool, 4).expect("experts");
            let mut dev = FakeDevice::new(4);
            dev.fail_mark = fail_mark;
            let mut slot_rows = [MOE_CACHE_NONE; 2];
            let filled = x.fill(0, &[1, 2], &mut slot_rows, &mut dev);
            assert_eq!(filled.is_ok(), !fail_mark);
            if settle {
                assert_eq!(x.settle(&mut dev).is_ok(), !fail_mark);
            }
            drop(x);
            freed.get()
        };
        assert_eq!(run(true, false), 2, "settled: every buffer freed");
        assert_eq!(run(false, false), 0, "a copy in flight: leaked, not freed");
        assert_eq!(run(true, true), 0, "stranded copies: leaked");
    }
}
