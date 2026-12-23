//! A prompt walk over host-resident K/V (`[kv_offload]`) reads it from the
//! card. The attention kernels read each row's keys straight from page-locked
//! RAM over PCIe, and a prompt walk's rows re-read the same tokens many times
//! over: a 4096-row walk past the QSA line spent 332-664 ms a layer in QSA on
//! an RTX 3070, against 45-90 ms with K/V on the card. So once a layer's
//! appends have landed, the walk's slot's pages under its rows - positions
//! `[0, row0 + n)` - are gathered into one card-side plane per K and V (one
//! pass over the bus), and the layer's attention reads them there through a
//! table that names page `j` of every slot block `j`. Same bytes, same
//! kernels, same launch shapes: only the planes and the table the K/V reads
//! go through change. Decode, verify and wave walks keep reading RAM.
//! `PADDOCK_Q4X_NO_KV_STAGE=1` loads without it (A/B).

use cudarc::driver::{CudaSlice, DevicePtr};

use super::super::pages::KvPlane;
use super::{Phase, QSA_DENSE_EXACT, Qwen4ExpGpu};
use crate::gpu::GpuExecutor;
use crate::gpu_model::gpt_oss::GpuModelError;
use crate::kv_pool::BLOCK_TOKENS;

/// The card-side K/V of the prompt walk in flight, one layer at a time.
pub(super) struct KvStage {
    /// one slot's K and V pages at full context, `[bps, 16, kv row]` each
    k: CudaSlice<u8>,
    v: CudaSlice<u8>,
    /// `[slots * bps]`: entry `s * bps + j` names block `j`
    tab: CudaSlice<u32>,
    /// the staged slot's pool block ids, page order (`[bps]`)
    ids: CudaSlice<u32>,
    /// per layer, the gather's plane descriptor for its K and V pool planes
    /// (`{base, block stride, bytes, 0}`); None on GDN layers
    desc: Vec<Option<[CudaSlice<u64>; 2]>>,
    /// bytes of one plane's page
    page: usize,
    /// staging serves (`Qwen4ExpGpu::set_kv_stage`)
    on: bool,
    /// the slot the next walk stages (`arm`)
    armed: Option<usize>,
    /// pages the walk in flight stages, 0 when it reads RAM
    pages: usize,
    /// attention layers staged since load
    layers: u64,
}

impl KvStage {
    /// Whether a load stages: K/V in host RAM, the pack's block gather (the
    /// KV tier's), and not pinned off.
    pub(super) fn wanted(e: &GpuExecutor, host_kv: bool) -> bool {
        host_kv
            && e.has_kv_tier_xfer()
            && paddock_models::dev_var_os!("PADDOCK_Q4X_NO_KV_STAGE").is_none()
    }

    /// Card bytes staging costs: one slot's K and V at full context, the two
    /// tables and the descriptors (the KV plan reserves them).
    pub(super) fn bytes(slots: usize, bps: usize, kv_row_bytes: usize, n_attn: usize) -> u64 {
        let planes = 2 * bps * BLOCK_TOKENS * kv_row_bytes;
        let tables = (slots * bps + bps) * size_of::<u32>();
        (planes + tables + n_attn * 2 * 4 * size_of::<u64>()) as u64
    }

    pub(super) fn new(
        e: &GpuExecutor,
        kv_k: &[Option<KvPlane>],
        kv_v: &[Option<KvPlane>],
        slots: usize,
        bps: usize,
        kv_row_bytes: usize,
    ) -> Result<Self, GpuModelError> {
        let page = BLOCK_TOKENS * kv_row_bytes;
        let mut desc = Vec::with_capacity(kv_k.len());
        for (k, v) in kv_k.iter().zip(kv_v) {
            desc.push(match (k, v) {
                (Some(k), Some(v)) => Some([plane_desc(e, k, page)?, plane_desc(e, v, page)?]),
                _ => None,
            });
        }
        let identity: Vec<u32> = (0..slots * bps).map(|i| (i % bps) as u32).collect();
        Ok(Self {
            k: e.alloc_u8(bps * page)?,
            v: e.alloc_u8(bps * page)?,
            tab: e.to_device_u32(&identity)?,
            ids: e.alloc_u32(bps)?,
            desc,
            page,
            on: true,
            armed: None,
            pages: 0,
            layers: 0,
        })
    }

    /// Card bytes this load's staging holds ([`Self::bytes`] of its shape).
    pub(super) fn card_bytes(&self) -> u64 {
        let tables = (self.tab.len() + self.ids.len()) * size_of::<u32>();
        let descs = self.desc.iter().flatten().count() * 2 * 4 * size_of::<u64>();
        (self.k.len() + self.v.len() + tables + descs) as u64
    }

    /// The next walk is `slot`'s prompt walk (`walk_span_dev`).
    pub(super) fn arm(&mut self, slot: usize) {
        self.armed = Some(slot);
    }

    /// At a walk's start: an armed single-slot prompt walk stages when the
    /// pass over its slot's pages moves fewer tokens than its rows' direct
    /// reads would (each row reads up to `QSA_DENSE_EXACT` of them) - its
    /// slot's table row is copied for the gathers. Every other walk reads RAM.
    pub(super) fn begin(
        &mut self,
        e: &GpuExecutor,
        d_tab: &CudaSlice<u32>,
        bps: usize,
        phase: Phase,
        row0: usize,
        n: usize,
    ) -> Result<(), GpuModelError> {
        self.pages = 0;
        let Some(slot) = self.armed.take() else {
            return Ok(());
        };
        let seen = row0 + n;
        if !self.on || phase != Phase::Prefill || n * seen.min(QSA_DENSE_EXACT) <= seen {
            return Ok(());
        }
        let pages = seen.div_ceil(BLOCK_TOKENS);
        e.copy_region(d_tab, slot * bps, &mut self.ids, 0, pages)?;
        self.pages = pages;
        Ok(())
    }

    /// Layer `li`'s K and V pages under the walk's rows into the staging
    /// planes - after its appends - and what its attention then reads: (K,
    /// V, their table). None when the walk reads RAM.
    pub(super) fn layer(
        &mut self,
        e: &GpuExecutor,
        li: usize,
    ) -> Result<Option<(&CudaSlice<u8>, &CudaSlice<u8>, &CudaSlice<u32>)>, GpuModelError> {
        if self.pages == 0 {
            return Ok(None);
        }
        let Some([dk, dv]) = self.desc.get(li).and_then(Option::as_ref) else {
            return Ok(None);
        };
        let page = self.page as u64;
        e.kv_gather_blocks(dk, &self.ids, &mut self.k, page, page, 1, self.pages)?;
        e.kv_gather_blocks(dv, &self.ids, &mut self.v, page, page, 1, self.pages)?;
        self.layers += 1;
        Ok(Some((&self.k, &self.v, &self.tab)))
    }
}

/// The gather's descriptor for a pool plane: every block's whole page, to
/// record offset 0.
fn plane_desc(
    e: &GpuExecutor,
    plane: &CudaSlice<u8>,
    page: usize,
) -> Result<CudaSlice<u64>, GpuModelError> {
    let (base, _g) = plane.device_ptr(&e.stream);
    let mut d = e.alloc_u64(4)?;
    e.upload_u64(&[base, page as u64, page as u64, 0], &mut d)?;
    Ok(d)
}

impl Qwen4ExpGpu {
    /// Attention layers whose host K/V a prompt walk read from the card since
    /// load (the gates' proof that staging ran); 0 without staging.
    pub fn kv_stage_layers(&self) -> u64 {
        self.kv_stage.as_ref().map_or(0, |s| s.layers)
    }

    /// Stage host K/V for prompt walks, or read it from RAM (an A/B
    /// instrument). False when this load has no staging: K/V on the card, a
    /// pack without the block gather, or `PADDOCK_Q4X_NO_KV_STAGE=1`.
    pub fn set_kv_stage(&mut self, on: bool) -> bool {
        match self.kv_stage.as_mut() {
            Some(s) => {
                s.on = on;
                true
            }
            None => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::KvStage;

    /// The served 3070 shape: Qwen4 at KV8 (2 kv heads x 256 = 512-byte
    /// rows), max_ctx 131072 (8192 pages), one slot, 10 attention layers -
    /// 64 MiB a plane, 64 KiB of tables, 640 bytes of descriptors.
    #[test]
    fn staging_costs_one_slot_of_one_layer_at_full_context() {
        let bytes = KvStage::bytes(1, 131072 / 16, 512, 10);
        assert_eq!(bytes, (128 << 20) + (64 << 10) + 640);
    }
}
