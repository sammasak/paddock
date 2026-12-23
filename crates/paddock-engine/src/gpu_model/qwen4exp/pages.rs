//! Flash-Next's live KV on a planned block pool.
//!
//! Every attention layer's K and V planes, and the QSA indexer's compressed
//! key plane beside them, are `[pool blocks, rows, width]` planes that one
//! set of block ids addresses: a 16-token page of slot `s` is pool block
//! `table[s][page]` in each of them (16 K/V rows, 16/cr = 4 index rows). The
//! walk's attention kernels read through the table (the paged twins of the
//! dense-strip kernels, bit-identical over the same keys - pack slots
//! 688-696 and the older twins), so nothing about a page's contents depends
//! on where it sits.
//!
//! The prefix cache lives on the same pool (the qwen35 / nemotron design):
//! the radix holds a sequence's pages by refcount, a resume adopts them
//! (`adopt`: no copy), and the recurrent-state checkpoints a resume restores
//! are pool pages too (`PagedRadix::set_state_paged`). The plan guarantees
//! full context for every slot plus the live turns' checkpoints, and buys
//! the rest of the checkpoints it wants while the grant affords them; pages
//! no live sequence holds are cache, taken back (`back`, via the radix's
//! `make_room`: dead KV, then the stalest checkpoint, then LRU KV) when a
//! live sequence needs them. An idle slot's pages go back to the pool
//! (`release`) - the radix keeps what it filed.
//!
//! Under `[kv_offload]` (`ram_gb` the budget) the K and V planes live in
//! page-locked host RAM the kernels address over PCIe ([`KvPlane::Host`]);
//! the index plane stays on the card. Same block ids, same addressing, same
//! kernels: QSA reads the top 2048 keys a layer, so a decode step moves
//! ~22 MB over the bus whatever the context, and the context is bounded by
//! RAM instead of VRAM. A prompt walk, whose rows re-read the same keys,
//! attends to a card-side copy of one slot's pages instead
//! (forward/kv_stage.rs). The plan then charges the card the index rows and
//! that copy, and checks the K/V bytes against the RAM budget.

use std::sync::Arc;

use cudarc::driver::CudaSlice;

use crate::gpu::{GpuExecutor, HostMappedBytes};
use crate::gpu_model::gpt_oss::GpuModelError;
use crate::kv_plan;
use crate::kv_pool::{BLOCK_TOKENS, BlockId, BlockTable, KvPool};
use crate::paged_radix::PagedRadix;
use paddock_models::qwen4exp::{Qwen4ExpBlock, Qwen4ExpConfig};

/// Graph pools and the allocations the plan does not see, beside the pool.
/// qwen35's measured residual (768 MiB, its `graph pools + headroom`); the
/// operator's `graph_scratch_mib` override applies here too. Everything
/// else this lane allocates is either in the ledger before the grant is read
/// (weights, per-slot state, walk scratch, the prefix side store) or sizes
/// itself from what is left afterwards (the MTP head, the expert slot cache).
const GRAPH_POOLS_HEADROOM_MIB: u64 = 768;

/// Pool rows a page holds in the QSA index plane: one compressed key per
/// `QSA_BLOCK` tokens.
pub(super) const IDX_ROWS_PER_PAGE: usize = BLOCK_TOKENS / crate::gpu::qsa::QSA_BLOCK;

/// Blocks a slot's table spans at this context.
pub(super) fn blocks_per_slot(max_tokens: usize) -> usize {
    max_tokens.div_ceil(BLOCK_TOKENS)
}

/// Recurrent-state checkpoints the plan wants per slot beyond the live
/// turns' (qwen35's six: two prompt cuts and a reply cut, two turns deep).
const CKPTS_PER_SLOT: u64 = 6;

/// What the plan decided for the pool.
pub(super) struct PoolPlan {
    /// blocks to allocate, the spare included
    pub(super) blocks: usize,
    /// the K and V planes go to host RAM (`[kv_offload]`)
    pub(super) host_kv: bool,
    /// (checkpoint index space, pages one checkpoint draws) - None with the
    /// prefix cache off
    pub(super) ckpt: Option<(u32, usize)>,
}

impl PoolPlan {
    pub(super) fn shape(&self) -> KvPoolShape {
        KvPoolShape {
            host_kv: self.host_kv,
            pool_blocks: self.blocks,
            ckpt_index: self.ckpt.map_or(0, |c| c.0),
        }
    }
}

/// Where a loaded model's K/V pool planes live and the pool its plan sized,
/// printed as one `kv planes: ...` line so a log can prove which mode ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvPoolShape {
    /// K and V in page-locked host RAM (`[kv_offload]`), else on the card
    pub host_kv: bool,
    /// blocks allocated, the spare included
    pub pool_blocks: usize,
    /// checkpoint index space, 0 with the prefix cache off
    pub ckpt_index: u32,
}

impl std::fmt::Display for KvPoolShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "kv planes: {} pool_blocks {} ckpt_index {}",
            if self.host_kv { "host" } else { "device" },
            self.pool_blocks,
            self.ckpt_index
        )
    }
}

/// One block across every attention layer: (its K and V bytes, the
/// checkpoint payload a page holds = K, V and index rows, what the card pays
/// a block = the payload, or the index rows alone with K/V in host RAM).
fn block_costs(
    n_attn: usize,
    kv_row_bytes: usize,
    idx_row_bytes: usize,
    host_kv: bool,
) -> (u64, u64, u64) {
    let kv_block_bytes = (n_attn * 2 * BLOCK_TOKENS * kv_row_bytes) as u64;
    let payload = kv_block_bytes + (n_attn * IDX_ROWS_PER_PAGE * idx_row_bytes) as u64;
    let card = if host_kv {
        payload - kv_block_bytes
    } else {
        payload
    };
    (kv_block_bytes, payload, card)
}

/// Host memory kept free beside the pinned experts and host K/V for what
/// cannot be reclaimed either: the CUDA context, the runner heap, pinned
/// staging (the 50b18c4 review put the edge near 2.5 GiB under 26G).
const HOST_KV_MARGIN: u64 = 3 << 30;

/// Refuse host K/V of `kv_bytes` when it, the `pinned` bytes already
/// page-locked (experts) and [`HOST_KV_MARGIN`] pass the memory `limit`
/// (the lowest cgroup `memory.max` up the process's path, else MemTotal;
/// `.1` names which): the alternative is an OOM kill during allocation with
/// no message.
fn host_ram_check(pinned: u64, kv_bytes: u64, limit: Option<(u64, String)>) -> Result<(), String> {
    let Some((limit, from)) = limit else {
        return Ok(());
    };
    let need = pinned + kv_bytes + HOST_KV_MARGIN;
    if need <= limit {
        return Ok(());
    }
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    Err(format!(
        "qwen4exp: K/V in host RAM would pin {:.2} GiB beside {:.2} GiB already page-locked \
         (experts) and a {:.2} GiB margin = {:.2} GiB, over this process's memory limit of \
         {:.2} GiB ({from}); lower [kv_offload] ram_gb or max_ctx, or raise MemoryMax",
        gib(kv_bytes),
        gib(pinned),
        gib(HOST_KV_MARGIN),
        gib(need),
        gib(limit),
    ))
}

/// Plan the pool against the grant: full context for every slot and, with
/// the prefix cache on (`ckpt`: one checkpoint's size, then the staging
/// plane's - `CkptGeometry::staging_f32`), the live turns'
/// checkpoint pages - refusing a config that cannot back those, with the
/// arithmetic - plus the checkpoints it wants beyond them while the grant
/// affords them, and one spare block. With `host_kv_budget` (`[kv_offload]
/// ram_gb`, bytes) K and V are charged to that budget instead of the grant:
/// the card pays the index rows only, and a pool whose K/V bytes pass the
/// budget is trimmed to it, down to full context and the live turns'
/// checkpoints - below that it refuses, with the arithmetic, as it does when
/// the pinned bytes pass the process's memory limit. `mtp_kv_bytes` is the
/// MTP head's dense K/V the runner allocates on the card after the pool,
/// `kv_stage_bytes` the card-side staging prompt walks read host K/V from
/// (forward/kv_stage.rs), allocated beside the pool.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_pool(
    e: &GpuExecutor,
    max_tokens: usize,
    slots: usize,
    n_attn: usize,
    kv_row_bytes: usize,
    idx_row_bytes: usize,
    ckpt: Option<(u64, u64)>,
    host_kv_budget: Option<u64>,
    mtp_kv_bytes: u64,
    kv_stage_bytes: u64,
) -> Result<PoolPlan, GpuModelError> {
    let bps = blocks_per_slot(max_tokens);
    let (kv_block_bytes, payload, block_bytes) = block_costs(
        n_attn,
        kv_row_bytes,
        idx_row_bytes,
        host_kv_budget.is_some(),
    );
    let graph_headroom =
        kv_plan::graph_scratch_override_mib().unwrap_or(GRAPH_POOLS_HEADROOM_MIB) << 20;
    let mut reserves = vec![
        kv_plan::Reserve::new("graph pools + headroom", graph_headroom),
        kv_plan::Reserve::new("the pool's spare block", block_bytes.max(1)),
    ];
    if mtp_kv_bytes > 0 {
        reserves.push(kv_plan::Reserve::new("the MTP head's K/V", mtp_kv_bytes));
    }
    if kv_stage_bytes > 0 {
        reserves.push(kv_plan::Reserve::new(
            "host K/V prefill staging",
            kv_stage_bytes,
        ));
    }
    let (mut ckpt_blocks, mut retention, mut ppc) = (0, 0, None);
    if let Some((cb, staging)) = ckpt {
        let p = cb.div_ceil(payload.max(1)) as usize;
        let (must, want) = crate::ckpt_pages::page_demand(slots, p, CKPTS_PER_SLOT);
        (ckpt_blocks, retention, ppc) = (must, want, Some(p));
        // a walk's in-walk cuts stage one GDN layer at a time before they
        // are filed into pages (`staged_blobs`)
        reserves.push(kv_plan::Reserve::new("checkpoint staging", staging));
    }
    let demand = kv_plan::Demand {
        family: "qwen4exp",
        max_ctx: max_tokens,
        slots,
        blocks_per_slot: bps,
        // a QSA-less pack with host K/V charges the card nothing a block;
        // the plan divides by it
        block_bytes: block_bytes.max(1),
        ckpt_blocks,
        retention_blocks: retention,
        reserves,
        // the tables are sized for full context and a slot keeps its pages
        // between requests - a pool short of that would queue invisibly
        when_short: kv_plan::WhenShort::Refuse,
        ..Default::default()
    };
    // a missing reading is an error, never permission
    let grant = e.vram_headroom().ok_or_else(|| {
        GpuModelError::Config(
            "qwen4exp: the driver did not report free VRAM, so the KV pool cannot be planned"
                .into(),
        )
    })?;
    let plan = demand
        .plan(grant)
        .map_err(|w| GpuModelError::WontFit(w.message))?;
    plan.report(&demand, grant);
    let mut pool_blocks = plan.pool_blocks;
    if let Some(budget) = host_kv_budget {
        let must = slots * bps + ckpt_blocks;
        pool_blocks = host_trim(pool_blocks, must, kv_block_bytes, budget).map_err(|need| {
            let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
            GpuModelError::WontFit(format!(
                "qwen4exp: K/V in host RAM needs {:.2} GiB for {max_tokens} tokens x {slots} \
                 slot(s) and the live turns' checkpoints ({must} blocks of {} KiB), but \
                 [kv_offload] ram_gb is {:.2} GiB; raise ram_gb or lower max_ctx",
                gib(need),
                kv_block_bytes >> 10,
                gib(budget),
            ))
        })?;
        let limit = crate::gpu::host_memory_limit_from();
        if let Some((b, from)) = &limit {
            tracing::info!(
                family = "qwen4exp",
                limit_gib = *b as f64 / (1u64 << 30) as f64,
                pinned_gib = crate::gpu::host_pinned_bytes() as f64 / (1u64 << 30) as f64,
                "host K/V checked against the memory limit from {from}"
            );
        }
        host_ram_check(
            crate::gpu::host_pinned_bytes(),
            (pool_blocks + 1) as u64 * kv_block_bytes,
            limit,
        )
        .map_err(GpuModelError::WontFit)?;
        tracing::info!(
            family = "qwen4exp",
            pool_blocks,
            host_kv_gib = ((pool_blocks + 1) as u64 * kv_block_bytes) as f64 / (1u64 << 30) as f64,
            budget_gib = budget as f64 / (1u64 << 30) as f64,
            "K/V pool planes in host RAM ([kv_offload]); the card holds the index rows"
        );
    }
    // The index space is bookkeeping, not memory: how many checkpoints exist
    // at once is whatever pages the live contexts leave free, so it allows as
    // many as the pool could ever hold (the qwen35 / nemotron sizing). It
    // used to be the plan's guaranteed + wanted count - 16 at two slots -
    // and that cap, not memory, is what bound: a 2 x 262K agentic soak stole
    // a checkpoint on every allocation with ~20K pool pages (68 checkpoints'
    // worth) free, and a conversation's newest turns lost the cut their next
    // turn resumes from (2026-09-30: 61 steals, 0 free indices each time).
    let ckpt = ppc.map(|p| ((pool_blocks / p).max(1) as u32, p));
    Ok(PoolPlan {
        blocks: pool_blocks + 1,
        host_kv: host_kv_budget.is_some(),
        ckpt,
    })
}

/// The pool's blocks under a host K/V budget: `planned` trimmed to what
/// `budget` holds at `kv_block_bytes` a block, the spare block (allocated
/// beside the pool) paid for too. `Err(bytes needed)` when that is below
/// `must` (full context and the live turns' checkpoints).
fn host_trim(planned: usize, must: usize, kv_block_bytes: u64, budget: u64) -> Result<usize, u64> {
    let fits = (budget / kv_block_bytes.max(1)).saturating_sub(1);
    if fits < must as u64 {
        return Err((must as u64 + 1) * kv_block_bytes);
    }
    Ok(planned.min(fits as usize))
}

/// The pool's bookkeeping and the table the walks read (`T`: its device copy;
/// the bookkeeping never touches it, so a CPU test passes `()`).
pub(super) struct KvPages<T = CudaSlice<u32>> {
    pool: KvPool,
    tables: Vec<BlockTable>,
    /// host mirror of `d_tab`, `[slots * bps]`. An entry a slot has not
    /// backed names the pool's spare block - a block no slot owns, allocated
    /// first and never freed. No kernel of this lane reads a table entry past
    /// the pages under a row's keys; the spare keeps every entry a real
    /// address anyway.
    host: Vec<BlockId>,
    /// the table every trunk attention launch reads, `[slots * bps]` u32.
    /// Address-stable for the whole serve: captured decode graphs bake the
    /// pointer and read the contents at replay, so a table that grew is
    /// uploaded before the walk or replay that needs it (`sync`).
    pub(super) d_tab: T,
    pub(super) bps: usize,
    dirty: bool,
    /// the entry an unbacked table slot names (see `host`)
    spare: BlockId,
    /// the prefix radix over this pool's pages, its checkpoints paged; None
    /// with the prefix cache off
    pub(super) radix: Option<PagedRadix>,
}

impl KvPages {
    pub(super) fn new(
        e: &GpuExecutor,
        slots: usize,
        max_tokens: usize,
        plan: &PoolPlan,
    ) -> Result<Self, GpuModelError> {
        KvPages::with_table(slots, max_tokens, plan, |host| Ok(e.to_device_u32(host)?))
    }

    /// Upload the table if a `back` grew it. Called by every walk's staging,
    /// after its `back`s and before the walk or replay reads the table.
    pub(super) fn sync(&mut self, e: &GpuExecutor) -> Result<(), GpuModelError> {
        if self.dirty {
            e.upload_u32(&self.host, &mut self.d_tab)?;
            self.dirty = false;
        }
        Ok(())
    }
}

impl<T> KvPages<T> {
    fn with_table(
        slots: usize,
        max_tokens: usize,
        plan: &PoolPlan,
        table: impl FnOnce(&[BlockId]) -> Result<T, GpuModelError>,
    ) -> Result<Self, GpuModelError> {
        let bps = blocks_per_slot(max_tokens);
        let mut pool = KvPool::with_blocks(plan.blocks as u32);
        let spare = pool.alloc().map_err(|_| GpuModelError::PoolExhausted)?;
        let host = vec![spare; slots * bps];
        let d_tab = table(&host)?;
        let radix = plan.ckpt.map(|(n, ppc)| {
            let mut r = PagedRadix::new();
            r.set_state_paged(n, ppc);
            r
        });
        Ok(Self {
            pool,
            tables: (0..slots).map(|_| BlockTable::new()).collect(),
            host,
            d_tab,
            bps,
            dirty: false,
            spare,
            radix,
        })
    }

    /// Back `slot`'s positions `[0, upto)`. Tables only grow: a slot's pages
    /// outlive its request (see the module note).
    pub(super) fn back(&mut self, slot: usize, upto: usize) -> Result<(), GpuModelError> {
        if upto == 0 {
            return Ok(());
        }
        if upto > self.bps * BLOCK_TOKENS {
            // past the table's stride it would back the next slot's entries
            return Err(GpuModelError::ContextExceeded {
                got: upto,
                max: self.bps * BLOCK_TOKENS,
            });
        }
        let had = self.tables[slot].blocks().len();
        loop {
            match self.tables[slot].ensure(upto - 1, &mut self.pool) {
                Ok(()) => break,
                // a dry pool: what the radix holds is cache - dead KV, then
                // the stalest checkpoint, then LRU KV (promised context
                // outranks cache; the plan backs full context, so this
                // always finds room)
                Err(_) => {
                    let want = self.pool.free_blocks() + 1;
                    let shed = self
                        .radix
                        .as_mut()
                        .is_some_and(|r| r.make_room(&mut self.pool, want, 0));
                    if !shed {
                        return Err(GpuModelError::PoolExhausted);
                    }
                }
            }
        }
        let now = self.tables[slot].blocks().len();
        if now > had {
            let base = slot * self.bps;
            self.host[base + had..base + now]
                .copy_from_slice(&self.tables[slot].blocks()[had..now]);
            self.dirty = true;
        }
        Ok(())
    }

    /// Point `slot`'s table at `shared` - a cached prefix's pages, retained,
    /// not copied - after releasing whatever it held.
    pub(super) fn adopt(&mut self, slot: usize, shared: &[BlockId]) {
        self.tables[slot].clear(&mut self.pool);
        self.tables[slot].share_prefix(shared, &mut self.pool);
        self.rewrite_row(slot);
    }

    /// Give `slot`'s pages back (the radix keeps the ones it filed).
    pub(super) fn release(&mut self, slot: usize) {
        if self.tables[slot].blocks().is_empty() {
            return;
        }
        self.tables[slot].clear(&mut self.pool);
        self.rewrite_row(slot);
    }

    /// `slot`'s mirror row from its table, the unbacked tail naming the spare.
    fn rewrite_row(&mut self, slot: usize) {
        let base = slot * self.bps;
        let row = &mut self.host[base..base + self.bps];
        let b = self.tables[slot].blocks();
        row[..b.len()].copy_from_slice(b);
        row[b.len()..].fill(self.spare);
        self.dirty = true;
    }

    /// The radix and the pool it retains from, together (every radix call
    /// that files, adopts, attaches or evicts takes the pool).
    pub(super) fn radix_pool(&mut self) -> Option<(&mut PagedRadix, &mut KvPool)> {
        let pool = &mut self.pool;
        self.radix.as_mut().map(|r| (r, pool))
    }

    /// `Generator::set_slot_background`: the class `slot`'s inserts carry.
    pub(super) fn set_slot_low(&mut self, slot: usize, low: bool) {
        if let Some(r) = self.radix.as_mut() {
            r.set_slot_low(slot, low);
        }
    }

    /// `Generator::anchor_at`: hold the user turn's prompt-end checkpoint.
    pub(super) fn anchor(&mut self, tokens: &[u32], upto: usize) {
        if let Some(at) = self
            .radix
            .as_mut()
            .and_then(|r| r.mark_anchor(tokens, upto))
        {
            tracing::debug!(
                "qwen4exp anchor: user-turn checkpoint at {at} (prompt {})",
                upto + 1
            );
        }
    }

    pub(super) fn free_blocks(&self) -> usize {
        self.pool.free_blocks()
    }

    /// `slot`'s pool blocks in page order - the pages its positions
    /// `[0, 16 * len)` live in.
    pub(super) fn blocks(&self, slot: usize) -> &[BlockId] {
        self.tables[slot].blocks()
    }
}

/// An identity table for a dense `[slots * bps * 16, width]` plane - the MTP
/// head's own KV, which the same paged kernels read: page `j` of slot `s` is
/// block `s * bps + j`, i.e. row `s * bps * 16 + pos`.
pub(super) fn identity_table(
    e: &GpuExecutor,
    slots: usize,
    bps: usize,
) -> Result<CudaSlice<u32>, GpuModelError> {
    let ids: Vec<u32> = (0..(slots * bps).max(1) as u32).collect();
    Ok(e.to_device_u32(&ids)?)
}

/// One K or V pool plane: in VRAM, or in host RAM the kernels address over
/// PCIe (`[kv_offload]`). Either way the kernels see the same `CudaSlice`.
pub(super) enum KvPlane {
    Dev(CudaSlice<u8>),
    Host(HostMappedBytes),
}

impl std::ops::Deref for KvPlane {
    type Target = CudaSlice<u8>;
    fn deref(&self) -> &CudaSlice<u8> {
        match self {
            Self::Dev(s) => s,
            Self::Host(h) => h,
        }
    }
}

impl std::ops::DerefMut for KvPlane {
    fn deref_mut(&mut self) -> &mut CudaSlice<u8> {
        match self {
            Self::Dev(s) => s,
            Self::Host(h) => h,
        }
    }
}

/// Every attention layer's pool planes on `pool_blocks` block ids: K and V
/// `[blocks, 16, kv_dim]` (zeroed, so the spare block and every unwritten row
/// are finite; in host RAM with `host`) and, with the indexer, the compressed
/// keys `[blocks, 4, 128]` (always on the card).
#[allow(clippy::type_complexity)]
pub(super) fn alloc_pool_planes(
    e: &Arc<GpuExecutor>,
    c: &Qwen4ExpConfig,
    pool_blocks: usize,
    kv_row_bytes: usize,
    qsa: bool,
    host: bool,
) -> Result<
    (
        Vec<Option<KvPlane>>,
        Vec<Option<KvPlane>>,
        Vec<Option<CudaSlice<half::bf16>>>,
    ),
    GpuModelError,
> {
    let kv_bytes = pool_blocks * BLOCK_TOKENS * kv_row_bytes;
    let idx_len = pool_blocks * IDX_ROWS_PER_PAGE * c.idx_head_dim;
    let plane = |what: &str| -> Result<KvPlane, GpuModelError> {
        Ok(if host {
            KvPlane::Host(e.host_mapped_zeroed(kv_bytes, what)?)
        } else {
            KvPlane::Dev(e.alloc_u8(kv_bytes)?)
        })
    };
    let (mut kk, mut kv, mut ix) = (Vec::new(), Vec::new(), Vec::new());
    for li in 0..c.n_layer {
        match c.blocks[li] {
            Qwen4ExpBlock::Gdn => {
                kk.push(None);
                kv.push(None);
                ix.push(None);
            }
            Qwen4ExpBlock::Attention => {
                kk.push(Some(plane("the qwen4exp K pool plane")?));
                kv.push(Some(plane("the qwen4exp V pool plane")?));
                ix.push(if qsa {
                    Some(e.stream_alloc_bf16(idx_len)?)
                } else {
                    None
                });
            }
        }
    }
    Ok((kk, kv, ix))
}

/// A checkpoint page's record over the pool planes, in layer order: each
/// attention layer's K page, V page and index rows (the planes one block id
/// addresses - every byte of a page a checkpoint draws).
pub(super) fn checkpoint_layout(
    e: &Arc<GpuExecutor>,
    kv_k: &[Option<KvPlane>],
    kv_v: &[Option<KvPlane>],
    idx_cache: &[Option<CudaSlice<half::bf16>>],
    kv_row_bytes: usize,
    idx_row_bytes: usize,
) -> crate::ckpt_pages::PageLayout {
    use cudarc::driver::DevicePtr;
    let page = (BLOCK_TOKENS * kv_row_bytes) as u64;
    let idx_page = (IDX_ROWS_PER_PAGE * idx_row_bytes) as u64;
    let mut planes = Vec::new();
    for li in 0..kv_k.len() {
        let (Some(k), Some(v)) = (kv_k[li].as_ref(), kv_v[li].as_ref()) else {
            continue;
        };
        let (kp, _g1) = k.device_ptr(&e.stream);
        let (vp, _g2) = v.device_ptr(&e.stream);
        planes.push((kp, page));
        planes.push((vp, page));
        if let Some(x) = idx_cache[li].as_ref() {
            let (xp, _g3) = x.device_ptr(&e.stream);
            planes.push((xp, idx_page));
        }
    }
    crate::ckpt_pages::PageLayout::new(planes)
}

#[cfg(test)]
mod tests {
    use super::{
        HOST_KV_MARGIN, KvPages, KvPoolShape, PoolPlan, block_costs, host_ram_check, host_trim,
    };

    #[test]
    fn host_kv_charges_the_card_the_index_rows_and_pages_the_full_payload() {
        // Qwen4 at KV8: 10 attention layers, 512-byte K/V rows, 256-byte
        // index rows - 160 KiB of K/V and 10 KiB of index a block
        let dev = block_costs(10, 512, 256, false);
        let host = block_costs(10, 512, 256, true);
        assert_eq!(dev, (160 << 10, 170 << 10, 170 << 10));
        assert_eq!(host, (160 << 10, 170 << 10, 10 << 10));
        // a checkpoint draws the same pages either way
        let ckpt: u64 = 63 << 20;
        assert_eq!(ckpt.div_ceil(dev.1), ckpt.div_ceil(host.1));
        // no indexer: the card pays nothing a block
        assert_eq!(block_costs(10, 512, 0, true).2, 0);
    }

    #[test]
    fn host_kv_past_the_memory_limit_refuses_with_the_numbers() {
        let gib = 1u64 << 30;
        let lim = |b: u64| Some((b, "/system.slice/paddock.service/memory.max".to_string()));
        assert_eq!(host_ram_check(20 * gib, 3 * gib, None), Ok(()));
        assert_eq!(
            host_ram_check(20 * gib, 3 * gib, lim(23 * gib + HOST_KV_MARGIN)),
            Ok(())
        );
        let e = host_ram_check(20 * gib, 3 * gib + 1, lim(23 * gib + HOST_KV_MARGIN))
            .expect_err("one byte over");
        assert!(e.contains("20.00 GiB already page-locked"), "{e}");
        assert!(
            e.contains("memory limit of 26.00 GiB (/system.slice/paddock.service/memory.max)"),
            "{e}"
        );
        // 262144 at ram_gb 4 (3.44 GiB pinned) under the service's 26G
        assert!(host_ram_check(20 * gib, (344 * gib) / 100, lim(26 * gib)).is_err());
    }

    #[test]
    fn the_shape_line_names_the_mode() {
        let s = KvPoolShape {
            host_kv: true,
            pool_blocks: 3204,
            ckpt_index: 8,
        };
        assert_eq!(
            s.to_string(),
            "kv planes: host pool_blocks 3204 ckpt_index 8"
        );
        let d = KvPoolShape {
            host_kv: false,
            ..s
        };
        assert!(d.to_string().starts_with("kv planes: device "));
    }

    #[test]
    fn a_host_budget_trims_retention_and_refuses_below_full_context() {
        // 1 MiB blocks, 100 must, 150 planned
        let b = 1 << 20;
        assert_eq!(host_trim(150, 100, b, 200 << 20), Ok(150));
        // 121 blocks of budget: 120 for the pool, one for the spare
        assert_eq!(host_trim(150, 100, b, 121 << 20), Ok(120));
        assert_eq!(host_trim(150, 100, b, 101 << 20), Ok(100));
        assert_eq!(host_trim(150, 100, b, 100 << 20), Err(101 << 20));
    }

    #[test]
    fn free_blocks_counts_the_pool_less_the_spare_and_what_slots_back() {
        let plan = PoolPlan {
            blocks: 9,
            host_kv: false,
            ckpt: None,
        };
        let mut pages = KvPages::with_table(2, 64, &plan, |_| Ok(())).unwrap();
        assert_eq!(pages.free_blocks(), 8, "the spare is never free");
        pages.back(0, 33).unwrap();
        assert_eq!(pages.free_blocks(), 5, "33 positions take 3 pages");
        pages.release(0);
        assert_eq!(pages.free_blocks(), 8);
    }
}
