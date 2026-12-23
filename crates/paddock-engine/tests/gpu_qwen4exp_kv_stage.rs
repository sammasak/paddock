//! Prompt walks over host K/V (`[kv_offload]`) attend to a card-side copy of
//! each layer's pages (forward/kv_stage.rs): the same bytes through the same
//! kernels, so a prompt walked with the copy and walked straight off RAM
//! must give the same logits bit for bit - and so must the decode ticks
//! after it, which read the K/V either walk appended. The prompt is 5000
//! tokens in 2048-row walks: one dense walk inside the window, one crossing
//! the QSA line (its first rows re-attend on the dense kernel), one past it.
//! A packed wave (`PrefillRuns`) does not stage, and a load with
//! `PADDOCK_Q4X_NO_KV_STAGE=1` has no staging and gives the RAM walk's bits.
//! A resumed prompt (the prefix cache's reuse) stages its tail walk over the
//! reused pages and gives the RAM resume's bits.
//! Own binary: host K/V is a load-time switch (`PADDOCK_KV_TIER_RAM_GB`).
//! Heavy: `QWEN38FN_GGUF=<first shard>`; `QWEN38FN_MOE_DEVICE=1` on a
//! unified-memory box.

mod common;

use paddock_engine::generator::Generator;
use paddock_engine::gpu_model::qwen4exp::Qwen4ExpGpu;
use paddock_models::mapped::MappedGguf;
use paddock_models::qwen4exp::Qwen4ExpBlock;
use paddock_tokenizer::GgufTokenizer;

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold(0usize, |b, (i, &x)| if x > v[b] { i } else { b })
}

/// The two tests load the model and set load-time variables: one at a time.
static HEAVY: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The prompt's logits and four greedy decode ticks' in `slot`.
fn walk(m: &mut Qwen4ExpGpu, slot: usize, p: &[u32]) -> Vec<Vec<f32>> {
    let mut out = vec![m.prefill_slot(slot, p).expect("prefill")];
    for _ in 0..4 {
        let t = argmax(out.last().expect("a row")) as u32;
        let l = m.decode_step_batch(&[(slot, t)]).expect("decode");
        out.push(l.into_iter().next().expect("one row"));
    }
    out
}

#[test]
fn gguf_staged_host_kv_walks_match_the_ram_walks_bit_for_bit() {
    if !common::heavy() {
        return;
    }
    let _one = HEAVY.lock().unwrap_or_else(|e| e.into_inner());
    let Some(path) = common::model("QWEN38FN_GGUF", &[]) else {
        common::missing("QWEN38FN_GGUF");
        return;
    };
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    if std::env::var_os("QWEN38FN_MOE_DEVICE").is_none() {
        unsafe { std::env::set_var("PADDOCK_MOE_HOST", "1") };
    }
    // SAFETY: before the load, the only reader of either variable; the
    // prefix cache off so every prefill walks the whole prompt
    unsafe {
        if std::env::var_os("PADDOCK_KV_TIER_RAM_GB").is_none() {
            std::env::set_var("PADDOCK_KV_TIER_RAM_GB", "1");
        }
        std::env::set_var("PADDOCK_NO_PREFIX_CACHE", "1");
    }
    let map = MappedGguf::open(&path).expect("open gguf");
    let tok = GgufTokenizer::from_gguf(map.gguf()).expect("tokenizer");
    drop(map);
    let mut m = Qwen4ExpGpu::load_gguf_with_slots(&exec, &path, 8192, 2).expect("load gguf");
    unsafe { std::env::remove_var("PADDOCK_NO_PREFIX_CACHE") };
    let shape = m.kv_pool_shape();
    eprintln!("{shape}");
    if !shape.host_kv {
        common::missing("K/V did not load into host RAM ([kv_offload])");
        return;
    }
    if !m.set_kv_stage(true) {
        common::missing(
            "no K/V staging on this load (a pack without kv_gather_blocks, or \
             PADDOCK_Q4X_NO_KV_STAGE set)",
        );
        return;
    }
    let headroom = exec.vram_headroom().unwrap_or(0);
    let budget = headroom.saturating_sub(512 << 20);
    m.enable_moe_cache(budget).expect("cache");
    m.cap_walk_rows(2048).expect("cap");
    let n_attn = m
        .config()
        .blocks
        .iter()
        .filter(|b| matches!(b, Qwen4ExpBlock::Attention))
        .count() as u64;
    let base = tok
        .encode(
            "The tide tables list every port's high and low water, the moon's phase, \
             the pilot on call and the hour the harbour gates close for the night. ",
        )
        .expect("enc");
    let p: Vec<u32> = base.iter().copied().cycle().take(5000).collect();

    let s0 = m.kv_stage_layers();
    let staged = walk(&mut m, 1, &p);
    let s1 = m.kv_stage_layers();
    assert!(m.set_kv_stage(false));
    let ram = walk(&mut m, 0, &p);
    let s2 = m.kv_stage_layers();
    assert!(m.set_kv_stage(true));
    let staged0 = walk(&mut m, 0, &p);
    let s3 = m.kv_stage_layers();
    eprintln!(
        "KV STAGE: layers staged {} / {} / {} (3 walks x {n_attn} attention layers each \
         staged run); prompt logits bit-equal {} (slot 1) {} (slot 0), argmax {} / {}",
        s1 - s0,
        s2 - s1,
        s3 - s2,
        same_bits(&staged[0], &ram[0]),
        same_bits(&staged0[0], &ram[0]),
        argmax(&staged[0]),
        argmax(&ram[0])
    );
    assert_eq!(
        s1 - s0,
        3 * n_attn,
        "the staged prompt did not stage every layer of its walks"
    );
    assert_eq!(s2, s1, "the RAM walk staged");
    assert_eq!(
        s3 - s2,
        3 * n_attn,
        "the second staged prompt did not stage"
    );
    // the prompt across slots (their pages differ, the bytes do not); the
    // decode ticks in one slot (a tick's path depends on its slot set)
    assert!(
        staged[0].iter().all(|v| v.is_finite()),
        "staged prompt logits not finite"
    );
    assert!(
        same_bits(&staged[0], &ram[0]),
        "the staged prompt in slot 1 differs from the RAM walk in slot 0"
    );
    for (i, (a, b)) in staged0.iter().zip(&ram).enumerate() {
        assert!(
            same_bits(a, b),
            "row {i} (0 = the prompt, then decode ticks): staged vs RAM in slot 0 differ"
        );
    }
    let ticks = staged[1..]
        .iter()
        .zip(&ram[1..])
        .filter(|(a, b)| same_bits(a, b))
        .count();
    eprintln!("KV STAGE: slot 1's decode ticks bit-equal to slot 0's: {ticks}/4");

    // the scheduler's packed wave reads RAM, staging on or not
    let s4 = m.kv_stage_layers();
    let short = p[..900].to_vec();
    m.prefill_slots(&[(0, short.clone()), (1, short)])
        .expect("runs walk");
    assert_eq!(m.kv_stage_layers(), s4, "a PrefillRuns walk staged");

    // the kill switch is a dev switch, inert under `hardened`
    if cfg!(feature = "hardened") {
        return;
    }
    drop(m);
    // SAFETY: as above, around the load that reads them
    unsafe {
        std::env::set_var("PADDOCK_Q4X_NO_KV_STAGE", "1");
        std::env::set_var("PADDOCK_NO_PREFIX_CACHE", "1");
    }
    let mut m = Qwen4ExpGpu::load_gguf_with_slots(&exec, &path, 8192, 2).expect("load gguf");
    unsafe {
        std::env::remove_var("PADDOCK_Q4X_NO_KV_STAGE");
        std::env::remove_var("PADDOCK_NO_PREFIX_CACHE");
    }
    assert!(
        m.kv_pool_shape().host_kv,
        "the kill-switch load left host RAM"
    );
    assert!(
        !m.set_kv_stage(true),
        "PADDOCK_Q4X_NO_KV_STAGE=1 at load left staging on"
    );
    // the first load's budget, so the same slot count and the same waves
    let free = exec.vram_headroom().unwrap_or(0).saturating_sub(512 << 20);
    if free < budget {
        common::missing("the kill-switch load has less headroom than the staged one");
        return;
    }
    m.enable_moe_cache(budget).expect("cache");
    m.cap_walk_rows(2048).expect("cap");
    let off = walk(&mut m, 0, &p);
    assert_eq!(m.kv_stage_layers(), 0, "the kill-switch load staged");
    for (i, (a, b)) in off.iter().zip(&ram).enumerate() {
        assert!(
            same_bits(a, b),
            "row {i} (0 = the prompt, then decode ticks): the kill-switch load vs the RAM \
             walk in slot 0 differ"
        );
    }
}

#[test]
fn gguf_staged_walk_after_a_resume_matches_the_ram_resume() {
    if !common::heavy() {
        return;
    }
    let _one = HEAVY.lock().unwrap_or_else(|e| e.into_inner());
    let Some(path) = common::model("QWEN38FN_GGUF", &[]) else {
        common::missing("QWEN38FN_GGUF");
        return;
    };
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    if std::env::var_os("QWEN38FN_MOE_DEVICE").is_none() {
        unsafe { std::env::set_var("PADDOCK_MOE_HOST", "1") };
    }
    // SAFETY: before the loads, under `HEAVY`; the prefix cache stays on
    unsafe {
        if std::env::var_os("PADDOCK_KV_TIER_RAM_GB").is_none() {
            std::env::set_var("PADDOCK_KV_TIER_RAM_GB", "1");
        }
    }
    let map = MappedGguf::open(&path).expect("open gguf");
    let tok = GgufTokenizer::from_gguf(map.gguf()).expect("tokenizer");
    drop(map);
    let base = tok
        .encode(
            "The tide tables list every port's high and low water, the moon's phase, \
             the pilot on call and the hour the harbour gates close for the night. ",
        )
        .expect("enc");
    let p: Vec<u32> = base.iter().copied().cycle().take(5000).collect();
    let msg = tok
        .encode("Now name the port whose gates close first and the hour they close.")
        .expect("enc");

    // one conversation on a fresh load: the prompt and a 40-token greedy
    // reply in slot 0 (its decode closes pages, so the reply checkpoint
    // rolls), then prompt + reply + message in slot 0, resumed from the
    // cache. Returns (resume point, (layers its tail walk staged, attention
    // layers), its logits).
    let mut budget = None;
    let mut turn2 = |stage: bool| -> Option<(usize, (u64, u64), Vec<f32>)> {
        let mut m = Qwen4ExpGpu::load_gguf_with_slots(&exec, &path, 8192, 2).expect("load gguf");
        if !m.kv_pool_shape().host_kv {
            common::missing("K/V did not load into host RAM ([kv_offload])");
            return None;
        }
        if !m.set_kv_stage(stage) {
            common::missing("no K/V staging on this load");
            return None;
        }
        let free = exec.vram_headroom().unwrap_or(0).saturating_sub(512 << 20);
        // both loads on the first one's budget: the same waves and slots
        let b = *budget.get_or_insert(free);
        if free < b {
            common::missing("the second load has less headroom than the first");
            return None;
        }
        m.enable_moe_cache(b).expect("cache");
        m.cap_walk_rows(2048).expect("cap");
        let l = m.prefill_slot(0, &p).expect("prefill");
        let mut reply = vec![argmax(&l) as u32];
        for _ in 1..40 {
            let d = m
                .decode_step_batch(&[(0, *reply.last().expect("a token"))])
                .expect("decode");
            reply.push(argmax(&d[0]) as u32);
        }
        let mut next = p.clone();
        next.extend(&reply);
        next.extend(&msg);
        m.take_prefill_reused(0);
        let s0 = m.kv_stage_layers();
        let l2 = m.prefill_slot(0, &next).expect("prefill turn 2");
        let n_attn = m
            .config()
            .blocks
            .iter()
            .filter(|b| matches!(b, Qwen4ExpBlock::Attention))
            .count() as u64;
        Some((
            m.take_prefill_reused(0),
            (m.kv_stage_layers() - s0, n_attn),
            l2,
        ))
    };
    let Some((at_staged, (staged, n_attn), l_staged)) = turn2(true) else {
        return;
    };
    let Some((at_ram, (ram, _), l_ram)) = turn2(false) else {
        return;
    };
    eprintln!(
        "KV STAGE RESUME: staged resume at {at_staged} ({staged} layers staged), RAM \
         resume at {at_ram} ({ram}); logits bit-equal {}",
        same_bits(&l_staged, &l_ram)
    );
    assert!(
        at_staged > p.len(),
        "the resume did not reach into the reply ({at_staged})"
    );
    assert_eq!(at_ram, at_staged, "the two resume points differ");
    // the tail is one walk (under 2048 rows) over the reused pages
    assert_eq!(
        staged, n_attn,
        "the resumed tail walk did not stage every layer"
    );
    assert_eq!(ram, 0, "the RAM resume staged");
    assert!(
        l_staged.iter().all(|v| v.is_finite()),
        "staged resume logits not finite"
    );
    assert!(
        same_bits(&l_staged, &l_ram),
        "the staged walk after a resume differs from the RAM resume"
    );
}
