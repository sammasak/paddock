//! The routed experts on a k-quant seat (`ExpertSeats::Kq`, the GGUF
//! lane): the pair, grouped, register-tiled and tensor-core arms of a walk,
//! and the expert-cache waves of a prefill wider than the cache.

use super::*;
use crate::gpu::{GpuError, RepackedKQ};

/// Counts how many distinct experts a routed launch actually touches, against
/// the `rows` windows the pair kernel will unpack.
///
/// Asked of the speculative verify batch specifically. `kq_moe_routed`'s
/// grouped arm is gated on `rows > n_expert` because at decode widths the
/// rows are assumed to spread thin over 512 experts - true when the rows are
/// unrelated, which is every ordinary decode. A depth-K verify batch is the
/// one decode shape where they are not unrelated: K+1 consecutive positions
/// of one sentence, and MoE routing is known to correlate between adjacent
/// tokens. If it correlates here, every duplicate is a weight window the pair
/// kernel unpacks twice and a fetch we already paid for.
///
/// Bucketed by width, because an aggregate over a serving run is worthless
/// here: a prefill launch carries n~128 rows and collides ~63% by chance
/// (1280 draws over 512 experts), so it swamps the decode launches that the
/// question is about AND it already takes the grouped arm. Only the 2..=8
/// bucket is the speculative verify.
///
/// Dev instrument (`PADDOCK_Q38FN_ROUTE_CENSUS=1`): it syncs the stream and
/// copies the index plane every launch, so a census run is not a timing run.
fn route_census(e: &GpuExecutor, sc: &Scratch, n: usize, k: usize) {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("PADDOCK_Q38FN_ROUTE_CENSUS").is_ok_and(|v| v == "1")) {
        return;
    }
    // batch 1 has nothing to share
    if n < 2 {
        return;
    }
    let rows = n * k;
    let Ok(idx) = e.to_host_u32(&sc.d_idx) else {
        return;
    };
    let Some(ids) = idx.get(..rows) else { return };
    let mut seen_all = ids.to_vec();
    seen_all.sort_unstable();
    let mut seen = seen_all.clone();
    seen.dedup();
    // the widest single expert in this launch: separates "a few hot experts"
    // from "uniformly a bit denser", which decides whether a compacted CSR
    // gets stragglers
    let mut hottest = 1usize;
    {
        let mut run = 1usize;
        let v = &seen_all;
        for i in 1..v.len() {
            if v[i] == v[i - 1] {
                run += 1;
                if run > hottest {
                    hottest = run;
                }
            } else {
                run = 1;
            }
        }
    }
    // 0: n 2..=8 (the speculative verify band), 1: 9..=32, 2: >32 (prefill)
    let b = if n <= 8 {
        0
    } else if n <= 32 {
        1
    } else {
        2
    };
    static LAUNCH: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    static ROWS: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    static UNIQ: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    static WIDTH: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    static HOT: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    static TOTAL: AtomicU64 = AtomicU64::new(0);
    LAUNCH[b].fetch_add(1, Relaxed);
    ROWS[b].fetch_add(rows as u64, Relaxed);
    UNIQ[b].fetch_add(seen.len() as u64, Relaxed);
    WIDTH[b].fetch_add(n as u64, Relaxed);
    HOT[b].fetch_add(hottest as u64, Relaxed);
    let t = TOTAL.fetch_add(1, Relaxed) + 1;
    if t.is_multiple_of(4800) {
        for (i, tag) in ["spec n2-8", "dec n9-32", "prefill  "].iter().enumerate() {
            let l = LAUNCH[i].load(Relaxed);
            if l == 0 {
                continue;
            }
            let (r, u) = (ROWS[i].load(Relaxed) as f64, UNIQ[i].load(Relaxed) as f64);
            eprintln!(
                "[route-census] {tag} launches {l:>7} mean_n {:>6.2} mean_rows {:>7.1} \
                 mean_uniq {:>7.1} re-unpacks {:>5.1}% hottest_expert {:.2} rows",
                WIDTH[i].load(Relaxed) as f64 / l as f64,
                r / l as f64,
                u / l as f64,
                100.0 * (1.0 - u / r),
                HOT[i].load(Relaxed) as f64 / l as f64,
            );
        }
    }
}

/// The arm a routed launch elects: off the expert-cache waves (the cached
/// lane within the slots, or zero-copy), or the waves on the LIST kernels,
/// or the waves on the grouped arms at group height `bm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaveArm {
    NoWaves,
    List,
    Grouped { bm: usize },
}

/// [`WaveArm`] from the launch's shape alone: `waves` is a cache whose
/// `max_rows` holds the rows on a pack with the wave kernels, `grp` the
/// grouped arms' switches and kernels. The one decision `kq_moe_routed` and
/// the parity probe share.
pub(super) fn wave_grp(
    n: usize,
    k: usize,
    n_expert: usize,
    slots: usize,
    waves: bool,
    grp: bool,
    inv: bool,
) -> WaveArm {
    let rows = n * k;
    if !waves || rows <= slots {
        WaveArm::NoWaves
    } else if grp && (inv || n >= super::super::WAVE_GRP_MIN_TOKENS) {
        WaveArm::Grouped {
            bm: match inv {
                true => GpuExecutor::KQ_MOE_TILE_BM,
                false => GpuExecutor::kq_moe_group_for(rows, n_expert),
            },
        }
    } else {
        WaveArm::List
    }
}

/// [`wave_grp`] for this launch on this executor and cache.
pub(super) fn wave_arm(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    cache: Option<&ExpertCache>,
    n: usize,
    inv: bool,
) -> WaveArm {
    let rows = n * c.n_active;
    let waves = cache.is_some_and(|cc| rows <= cc.max_rows) && e.has_moe_wave();
    let grp = super::super::moe_wave_grp_enabled()
        && super::super::moe_grp_enabled()
        && e.has_kquant_moe_grp()
        && e.has_moe_align_bm()
        && e.has_kquant_moe_down_grp()
        && e.has_moe_part_fold_wave();
    let slots = cache.map_or(0, |cc| cc.slots);
    wave_grp(n, c.n_active, c.n_expert, slots, waves, grp, inv)
}

pub(super) fn kq_moe_routed(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    gate: &KqSeat,
    up: &KqSeat,
    down: &KqSeat,
    cache: Option<&ExpertCache>,
    sc: &mut Scratch,
    n: usize,
    // a prompt walk (`DenseStage::inv`): the 16-row group at every width, so
    // the register-tiled pair (or the tensor-core pair on a non-i-quant seat)
    // serves every row - one kernel class whatever walks beside it, where the
    // group size by fill switched classes mid-band; the cached lane
    // (rows <= slots) keeps the pair kernels. Class, not bits: on the
    // expert-cache waves a token's k pairs are summed in wave order, and an
    // expert's wave is its rank among every expert the launch touches, so
    // the same rows alone or packed can differ in the last bits
    inv: bool,
) -> Result<(), GpuModelError> {
    let (h, k, ff) = (c.hidden, c.n_active, c.moe_ff);
    let rows = n * k;
    route_census(e, sc, n, k);
    // Expert-major prefill: more routed rows than slots, and the pack has
    // the wave kernels. Bytes moved are bounded by one pass over the experts
    // this launch touches (<= n_expert x slot bytes per layer), never by the
    // rows - a 256-token prompt on the 5060 Ti went from 46 s of zero-copy
    // reads to bulk fills once per expert. See `ExpertCache::n_waves`.
    if let Some(cc) = cache {
        match wave_arm(e, c, cache, n, inv) {
            WaveArm::NoWaves => {}
            WaveArm::List => return kq_moe_routed_waves(e, c, cc, sc, n, None),
            WaveArm::Grouped { bm } => return kq_moe_routed_waves(e, c, cc, sc, n, Some(bm)),
        }
    }
    let cache = cache.filter(|cc| rows <= cc.slots && rows <= cc.max_rows);
    if let Some(cc) = cache {
        e.moe_cache_resolve(cc, &sc.d_idx, rows)?;
        e.moe_cache_fill(cc, rows)?;
    }
    let (g, u, d) = match cache {
        Some(cc) => (&cc.gate, &cc.up, &cc.down),
        None => (gate.kq(), up.kq(), down.kq()),
    };
    // one place decides which formats carry a per-16 mu term (Q2_K included -
    // the pack refuses a Q2_K seat launched without its sums)
    let needs = crate::gpu::kq_needs_sums;
    // block input -> int8 per 32
    e.quantize_q8(&sc.d_bi, &mut sc.d_xq, &mut sc.d_xs, n * h)?;
    let ng = needs(g.ty) || needs(u.ty);
    if ng {
        e.q8_sums_strided(&sc.d_xq, &mut sc.d_ssums, h, n)?;
    }
    pm_lap(e, "x-quant");
    // GROUPED gate+up (slot 586) whenever a routing has rows to share. The
    // pair kernel unpacks a weight window per ROUTED ROW, and a prefill routes
    // rows/n_expert of them to each expert - 3.9 at a 200-token prompt, so it
    // unpacked every expert 3.9 times over and MoE owned 57-62% of the walk
    // (ncu: SM 52% of peak, DRAM 23% - unpack-bound, not bandwidth-bound).
    // The grouped form pays the unpack once per (expert group, out row) and
    // is bit-identical to the pair kernel, so this needs no class gate: at
    // rows <= n_expert (every decode width here) the group holds one row and
    // the two kernels do exactly the same work, so the pair kernel keeps the
    // narrow band where its grid is the simpler one.
    // ...and at decode widths too when the rows are correlated, which is what
    // a speculative verify batch is: K+1 consecutive positions of one
    // sentence. The `rows > n_expert` bound above reads as "only a prefill can
    // share", and that is true of unrelated rows - at top-10 of 512, four
    // independent rows collide 2.5% of the time. Measured in serving on this
    // family (route_census, 23040 launches, syn_128x128_c1, 2026-09-19): the
    // n 2..=8 band runs 35.5 rows to 26.3 distinct experts, i.e. 26.0% of the
    // windows the pair kernel unpacks are re-unpacks - 10x chance - and the
    // hottest expert in a launch takes 2.89 of the 3.55 rows. The dedup grows
    // with width (n 9..=32: 181.4 rows to 52.2 uniq, 71.2%), which is the
    // interesting part, because expert fetch is the only term that scales
    // with speculative depth and is the whole reason `spec_depth_cap` is
    // pinned at 3 while the row budget asks for 7.
    let grp = (cache.is_none()
        && (rows > c.n_expert || inv || super::super::moe_grp_decode_on())
        && super::super::moe_grp_enabled()
        && e.has_kquant_moe_grp()
        && e.has_moe_align_bm())
    .then(|| match inv {
        true => GpuExecutor::KQ_MOE_TILE_BM,
        false => GpuExecutor::kq_moe_group_for(rows, c.n_expert),
    });
    if let Some(bm) = grp {
        return kq_moe_grouped(e, c, g, u, d, sc, n, bm, ng, Fold::At);
    }
    let idx: &CudaSlice<u32> = match cache {
        Some(cc) => cc.idx_slot(),
        None => &sc.d_idx,
    };
    e.kquant_moe_gate_up(
        g,
        u,
        idx,
        &sc.d_xq,
        &sc.d_xs,
        ng.then_some(&sc.d_ssums),
        &mut sc.d_act,
        k,
        n,
    )?;
    pm_lap(e, "gate_up");
    e.quantize_q8(&sc.d_act, &mut sc.d_fq, &mut sc.d_fs, rows * ff)?;
    if needs(d.ty) {
        e.q8_sums_strided(&sc.d_fq, &mut sc.d_ssums, ff, rows)?;
    }
    pm_lap(e, "act-quant");
    kq_moe_down_pairs(e, d, cache, sc, k, n, n >= down_cols_min_rows())?;
    pm_lap(e, "down");
    Ok(())
}

/// The routed down over the pair-major activations (`d_fq`, `d_fs`) into
/// `d_mix`, through `cache`'s slot routing when it holds the walk: the
/// column-tiled kernel when `cols`, else the plain one.
fn kq_moe_down_pairs(
    e: &GpuExecutor,
    d: &RepackedKQ,
    cache: Option<&ExpertCache>,
    sc: &mut Scratch,
    k: usize,
    n: usize,
    cols: bool,
) -> Result<(), GpuModelError> {
    let nd = crate::gpu::kq_needs_sums(d.ty);
    let idx: &CudaSlice<u32> = match cache {
        Some(cc) => cc.idx_slot(),
        None => &sc.d_idx,
    };
    // Column-tiled down (slot 587) on the same prefill shapes the grouped
    // gate+up takes: the plain kernel's block computes one output float and
    // spends its life on dependent weight loads (ncu: SM 32%, DRAM 21%, and
    // 1.25 windows per lane to hide them with). Bit-identical, so the choice
    // is only about keeping the die full - which is why it is the prefill
    // widths that take it.
    if cols && e.has_kquant_moe_down_cols() {
        e.kquant_moe_down_cols(
            d,
            idx,
            &sc.d_topw,
            &sc.d_fq,
            &sc.d_fs,
            nd.then_some(&sc.d_ssums),
            &mut sc.d_mix,
            k,
            n,
            4,
        )?;
    } else {
        e.kquant_moe_down(
            d,
            idx,
            &sc.d_topw,
            &sc.d_fq,
            &sc.d_fs,
            nd.then_some(&sc.d_ssums),
            &mut sc.d_mix,
            k,
            n,
        )?;
    }
    Ok(())
}

/// Which routing [`kq_moe_grouped`] reads and how its down partials reach
/// `d_mix`.
#[derive(Clone, Copy)]
enum Fold<'a> {
    /// The uncached lane: the walk's routing (`d_idx`) over the seat's
    /// `n_expert` experts, every token's slots folded into `d_mix` (written).
    At,
    /// One wave of [`kq_moe_routed_waves`]: the wave's slot routing (absent
    /// pairs `MOE_CACHE_NONE`) over the cache's
    /// `slots` experts, the wave's slots ACCUMULATED into `d_mix` over its
    /// token list.
    Wave(&'a ExpertCache),
}

impl Fold<'_> {
    #[allow(clippy::too_many_arguments)]
    fn chunk(
        self,
        e: &GpuExecutor,
        part: &CudaSlice<f32>,
        mix: &mut CudaSlice<f32>,
        h: usize,
        o0: usize,
        ocols: usize,
        k: usize,
        n: usize,
    ) -> Result<(), GpuError> {
        match self {
            Fold::At => e.moe_part_fold_at(part, mix, h, o0, ocols, k, n),
            Fold::Wave(cc) => {
                let (_, _, rows, n_rows) = cc.wave_lists();
                e.moe_part_fold_wave(
                    part,
                    cc.idx_wave(),
                    rows,
                    n_rows,
                    mix,
                    h,
                    o0,
                    ocols,
                    k,
                    cc.slots,
                    n,
                )
            }
        }
    }
}

/// The grouped arms of a routed launch at group height `bm`, from the block
/// input's int8 rows (`d_xq`, `d_xs`, and `d_ssums` when `ng`) to `d_mix`:
/// the tensor-core gate/up where the pair takes it, else the register-tiled
/// or grouped pair; then the expert-major tensor-core down (uncached lane
/// only), else the tiled or grouped down, its partials folded per `fold`.
/// One body for the uncached lane and the expert-cache waves, so per (pair,
/// column) a wave runs the uncached lane's kernels over the same expert
/// bytes, a flat-32 down excepted (`down_e` below).
#[allow(clippy::too_many_arguments)]
fn kq_moe_grouped(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    g: &RepackedKQ,
    u: &RepackedKQ,
    d: &RepackedKQ,
    sc: &mut Scratch,
    n: usize,
    bm: usize,
    ng: bool,
    fold: Fold<'_>,
) -> Result<(), GpuModelError> {
    let (h, k, ff) = (c.hidden, c.n_active, c.moe_ff);
    let rows = n * k;
    let (idx, n_expert): (&CudaSlice<u32>, usize) = match fold {
        Fold::At => (&sc.d_idx, c.n_expert),
        Fold::Wave(cc) => (cc.idx_wave(), cc.slots),
    };
    // the phase clock splits the uncached lane only: a wave walk stays one
    // MoE lap
    let lap = move |tag: &'static str| {
        if matches!(fold, Fold::At) {
            pm_lap(e, tag);
        }
    };
    // TENSOR-CORE gate/up at the same prefill widths (slot 601's fused tail):
    // the int8 mma pair reads each expert's weights over 32-row sorted tiles
    // and quantizes its SwiGLU output in its own epilogue, so the float
    // intermediate and the separate quantize pass disappear; the sorted rows
    // are moved to the pair-major layout the grouped down (below, unchanged)
    // reads. The shape the kernel serves: one dtype for gate and up, a
    // super-block-aligned in_dim, a 32-aligned ff, no i-quant (no mma lane).
    // Measured on Flash-Next UD-Q4_K_XL (2026-09-14): gate/up owned 757 ms of
    // a 1656 ms 1024-token prefill on the register-tiled pair.
    let mma = super::super::moe_mma_enabled()
        && g.ty == u.ty
        && !crate::gpu::kq_is_iq(g.ty)
        && h.is_multiple_of(256)
        && ff.is_multiple_of(32)
        && e.has_kquant_moe_mma()
        && e.has_moe_q8_rows_unsort()
        && e.kernels().is_ok_and(|kt| kt.moe_align.is_some());
    // EXPERT-MAJOR tensor-core down (slot 603) behind the tensor-core gate/up:
    // one block per (64-row output strip, expert) walks all of the expert's
    // pairs straight off the gate/up's sorted rows, so the unsort to
    // pair-major, the separate sums pass and the bm = 16 CSR the tiled down
    // walks all drop out. Needs one scale per 32 weights (the flat 32-weight
    // downs) and whole 128-weight stages. bench/fnmoe_prefill_gb10_bench.cu:
    // the tiled down's time a layer was ~60% dp4a dot structure, not weight
    // bytes. Not on a wave: the wave parity gate's file carries no flat-32
    // down, so the waves keep the tiled or grouped down that gate measures.
    let down_e = matches!(fold, Fold::At)
        && mma
        && crate::gpu::kq_flat32(d.ty)
        && ff.is_multiple_of(128)
        && super::super::moe_down_mma_enabled()
        && e.has_kquant_moe_down_mma_e();
    let blocks = grp_align_blocks(rows, n_expert, bm);
    if blocks * bm > sc.d_msrow.len() || blocks > sc.d_mbexp.len() {
        return Err(GpuModelError::Unsupported(format!(
            "moe_align_bm: {rows} pairs over {n_expert} experts at group {bm} need {} sorted \
             entries and {blocks} blocks; the scratch holds {} and {}",
            blocks * bm,
            sc.d_msrow.len(),
            sc.d_mbexp.len()
        )));
    }
    if !down_e {
        e.moe_align_bm(
            idx,
            &mut sc.d_msrow,
            &mut sc.d_msslot,
            &mut sc.d_mbexp,
            n,
            k,
            n_expert,
            bm,
            blocks,
        )?;
    }
    if mma {
        let mb = grp_align_blocks(rows, n_expert, 32);
        if mb * 32 > sc.d_srow32.len() || mb * 32 > sc.d_sslot32.len() || mb > sc.d_bexp32.len() {
            return Err(GpuModelError::Unsupported(format!(
                "moe_align: {rows} pairs over {n_expert} experts need {} sorted entries and \
                 {mb} blocks; the scratch holds {} and {}",
                mb * 32,
                sc.d_srow32.len().min(sc.d_sslot32.len()),
                sc.d_bexp32.len()
            )));
        }
        e.moe_align(
            idx,
            &mut sc.d_srow32,
            &mut sc.d_sslot32,
            &mut sc.d_bexp32,
            n,
            k,
            n_expert,
            mb,
        )?;
        e.kquant_moe_gate_up_mma(
            g,
            u,
            &sc.d_srow32,
            &sc.d_bexp32,
            &sc.d_xq,
            &sc.d_xs,
            ng.then_some(&sc.d_ssums),
            &mut sc.d_sfq,
            &mut sc.d_sfs,
            mb,
        )?;
        if !down_e {
            e.moe_q8_rows_unsort(
                &sc.d_sfq,
                &sc.d_sfs,
                &sc.d_srow32,
                &sc.d_sslot32,
                &sc.d_bexp32,
                &mut sc.d_fq,
                &mut sc.d_fs,
                ff,
                k,
                mb,
            )?;
        }
    } else if bm == GpuExecutor::KQ_MOE_TILE_BM
        && h.is_multiple_of(128)
        && super::super::moe_tile_enabled()
        && e.has_kquant_moe_gate_up_tile()
    {
        // REGISTER-TILED pair (slot 592) when the CSR group is its own
        // tile height and K divides its slice: it stages both operands per
        // BK and reads the group's activations once per column TILE, where
        // the grouped pair kernel reads them once per column - 47 GB a
        // layer at a 2114-row wave, which is what that kernel waits on.
        e.kquant_moe_gate_up_tile(
            g,
            u,
            &sc.d_msrow,
            &sc.d_msslot,
            &sc.d_mbexp,
            &sc.d_xq,
            &sc.d_xs,
            ng.then_some(&sc.d_ssums),
            &mut sc.d_act,
            k,
            n,
            blocks,
        )?;
    } else {
        e.kquant_moe_gate_up_grp(
            g,
            u,
            &sc.d_msrow,
            &sc.d_msslot,
            &sc.d_mbexp,
            &sc.d_xq,
            &sc.d_xs,
            ng.then_some(&sc.d_ssums),
            &mut sc.d_act,
            k,
            n,
            blocks,
            bm,
        )?;
    }
    lap("gate_up");
    if !mma {
        // a wave's absent pairs leave stale act rows; the down skips them
        e.quantize_q8(&sc.d_act, &mut sc.d_fq, &mut sc.d_fs, rows * ff)?;
    }
    let nd = crate::gpu::kq_needs_sums(d.ty);
    if nd && !down_e {
        e.q8_sums_strided(&sc.d_fq, &mut sc.d_ssums, ff, rows)?;
    }
    lap("act-quant");
    if down_e {
        // The partials plane is sized for the widest walk at MOE_DOWN_CHUNK
        // columns ([max_tokens x n_active x 256]); a narrower walk spends the
        // same bytes on wider chunks, in whole 64-row strips. Narrow launches
        // cost this kernel more than they cost the tile: a hot expert's CTA
        // walks all of its pairs, and every 256-column launch waits on it with
        // only 4 of its strips running (bench/fnmoe_prefill_gb10_bench.cu at a
        // skewed routing, 1024 tokens: 6.5 ms a layer at 256 columns, 5.3 at
        // 1280, 5.2 at 2560 - bit-identical). The per-expert span pass reruns
        // a chunk (one 256-thread block).
        let mb = grp_align_blocks(rows, n_expert, 32);
        let chunk = (sc.d_dpart.len() / rows / 64 * 64).clamp(64, h);
        let mut o0 = 0;
        while o0 < h {
            let ocols = (h - o0).min(chunk);
            e.kquant_moe_down_mma_e(
                d,
                &sc.d_srow32,
                &sc.d_sslot32,
                &sc.d_bexp32,
                &sc.d_topw,
                &sc.d_sfq,
                &sc.d_sfs,
                &mut sc.d_emap,
                &mut sc.d_dpart,
                o0,
                ocols,
                k,
                n,
                n_expert,
                mb,
            )?;
            fold.chunk(e, &sc.d_dpart, &mut sc.d_mix, h, o0, ocols, k, n)?;
            o0 += ocols;
        }
    } else if e.has_kquant_moe_down_grp() {
        // Expert-grouped down over the CSR the gate_up half already built:
        // the ungrouped kernels unpack a weight row per (routed pair, column),
        // which is 42% of a wave walk (17.2 ms a layer at 2114 rows). One
        // column chunk at a time, each chunk's partials folded in slot order
        // before the next - a grouped block holds different tokens, so the
        // slot sum cannot happen inside it.
        let tile = bm == GpuExecutor::KQ_MOE_TILE_BM
            && ff.is_multiple_of(128)
            && super::super::moe_tile_enabled()
            && e.has_kquant_moe_down_tile();
        let mut o0 = 0;
        while o0 < h {
            let ocols = (h - o0).min(MOE_DOWN_CHUNK);
            if tile {
                e.kquant_moe_down_tile(
                    d,
                    &sc.d_msrow,
                    &sc.d_msslot,
                    &sc.d_mbexp,
                    &sc.d_topw,
                    &sc.d_fq,
                    &sc.d_fs,
                    nd.then_some(&sc.d_ssums),
                    &mut sc.d_dpart,
                    o0,
                    ocols,
                    k,
                    n,
                    blocks,
                )?;
            } else {
                e.kquant_moe_down_grp(
                    d,
                    &sc.d_msrow,
                    &sc.d_msslot,
                    &sc.d_mbexp,
                    &sc.d_topw,
                    &sc.d_fq,
                    &sc.d_fs,
                    nd.then_some(&sc.d_ssums),
                    &mut sc.d_dpart,
                    o0,
                    ocols,
                    k,
                    n,
                    blocks,
                    bm,
                )?;
            }
            fold.chunk(e, &sc.d_dpart, &mut sc.d_mix, h, o0, ocols, k, n)?;
            o0 += ocols;
        }
    } else if let Fold::At = fold {
        // a pack without the grouped down (slots 589/590)
        kq_moe_down_pairs(e, d, None, sc, k, n, true)?;
    } else {
        return Err(GpuModelError::Unsupported(
            "moe wave: the grouped arms need the grouped down (slots 589/590)".into(),
        ));
    }
    lap("down");
    Ok(())
}

/// The routed pair served expert-major through the slot cache (the prefill
/// class of `kq_moe_routed`): plan the waves once, then per wave resolve +
/// fill its experts, mask + compact its pairs, and run the LIST pair kernels
/// over exactly those pairs - gate_up striding the pair list, down striding
/// the token list and accumulating into a zeroed `d_mix`. A row's k pairs
/// are summed in wave order instead of pair order, the same f32
/// reassociation class the sorted MoE path carries; every (token, column)
/// has one writer per wave and the waves run in sequence, so the result is
/// deterministic for a given launch. It is not batch-invariant: an expert's
/// wave is its rank among the experts the whole launch touches
/// (`pd_moe_wave_plan_kernel`), so other prompts in the batch move a
/// token's pairs between waves and change their summation order. Waves are
/// a fixed count so the launch sequence is capture-stable; an empty wave
/// resolves nothing, its lists are empty and its LIST launches return at the
/// count. From `WAVE_GRP_MIN_TOKENS` tokens, and on every prompt walk
/// (`inv`), a wave runs its grouped arms instead ([`kq_moe_grouped`] at
/// `grp`, elected by [`wave_grp`]).
fn kq_moe_routed_waves(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    cc: &ExpertCache,
    sc: &mut Scratch,
    n: usize,
    // the grouped arms' group height, `None` for the LIST kernels (`wave_grp`)
    grp: Option<usize>,
) -> Result<(), GpuModelError> {
    let (h, k, ff) = (c.hidden, c.n_active, c.moe_ff);
    let rows = n * k;
    let needs = crate::gpu::kq_needs_sums;
    let (g, u, d) = (&cc.gate, &cc.up, &cc.down);
    e.moe_wave_plan(cc, &sc.d_idx, rows)?;
    // block input -> int8 per 32, once for every wave
    e.quantize_q8(&sc.d_bi, &mut sc.d_xq, &mut sc.d_xs, n * h)?;
    let ng = needs(g.ty) || needs(u.ty);
    let nd = needs(d.ty);
    e.zero_region(&mut sc.d_mix, 0, n * h)?;
    for w in 0..cc.n_waves {
        // gate/up's activation sums share `d_ssums` with down's, which the
        // previous wave overwrote when the down needs sums
        if ng && (w == 0 || nd) {
            e.q8_sums_strided(&sc.d_xq, &mut sc.d_ssums, h, n)?;
        }
        e.moe_wave_resolve(cc, w)?;
        e.moe_cache_fill(cc, cc.slots)?;
        e.moe_wave_mask(cc, &sc.d_idx, rows, k, w)?;
        if let Some(bm) = grp {
            kq_moe_grouped(e, c, g, u, d, sc, n, bm, ng, Fold::Wave(cc))?;
            continue;
        }
        let idx = cc.idx_wave();
        let (pairs, n_pairs, rws, n_rws) = cc.wave_lists();
        e.kquant_moe_gate_up_list(
            g,
            u,
            idx,
            &sc.d_xq,
            &sc.d_xs,
            ng.then_some(&sc.d_ssums),
            &mut sc.d_act,
            k,
            n,
            pairs,
            n_pairs,
        )?;
        // the act rows of absent pairs hold stale values; down skips them
        e.quantize_q8(&sc.d_act, &mut sc.d_fq, &mut sc.d_fs, rows * ff)?;
        if nd {
            e.q8_sums_strided(&sc.d_fq, &mut sc.d_ssums, ff, rows)?;
        }
        e.kquant_moe_down_list(
            d,
            idx,
            &sc.d_topw,
            &sc.d_fq,
            &sc.d_fs,
            nd.then_some(&sc.d_ssums),
            &mut sc.d_mix,
            k,
            n,
            rws,
            n_rws,
        )?;
    }
    Ok(())
}
