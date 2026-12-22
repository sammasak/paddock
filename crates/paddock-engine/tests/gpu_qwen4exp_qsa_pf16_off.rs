//! The rows below the QSA line with the f16 prefill kernel pinned off
//! (`PADDOCK_Q38FN_ATTN_PF16=0`, read once a process - hence its own
//! binary). A prompt walk that crosses the line skips QSA for its rows below
//! it and re-attends them on the f16 prefill kernel (`dense_below_qsa`);
//! with that kernel off they must take QSA like every other row, not keep
//! what `d_attn` held. Judged at the first attention layer, where both walks
//! read the same inputs: every row inside the window against the pinned
//! dense walk, the bound of gpu_qwen4exp_qsa.rs's inside-the-window gate.
//! Heavy: `QWEN38FN_GGUF=<first shard>`; `QWEN38FN_MOE_DEVICE=1` on a
//! unified-memory box.

mod common;

use paddock_engine::gpu_model::qwen4exp::{QsaMode, Qwen4ExpGpu};
use paddock_models::mapped::MappedGguf;
use paddock_models::qwen4exp::Qwen4ExpBlock;
use paddock_tokenizer::GgufTokenizer;

fn rel(x: &[f32], y: &[f32]) -> f32 {
    let num: f64 = x.iter().zip(y).map(|(p, q)| ((p - q) as f64).powi(2)).sum();
    let den: f64 = y.iter().map(|p| (*p as f64).powi(2)).sum();
    (num.sqrt() / den.sqrt().max(1e-12)) as f32
}

#[test]
fn gguf_rows_below_the_qsa_line_attend_without_the_f16_prefill() {
    if !common::heavy() {
        return;
    }
    let Some(path) = common::model("QWEN38FN_GGUF", &[]) else {
        common::missing("QWEN38FN_GGUF");
        return;
    };
    // SAFETY: before the first load, the only reader of either variable
    unsafe { std::env::set_var("PADDOCK_Q38FN_ATTN_PF16", "0") };
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    if std::env::var_os("QWEN38FN_MOE_DEVICE").is_none() {
        unsafe { std::env::set_var("PADDOCK_MOE_HOST", "1") };
    }
    let map = MappedGguf::open(&path).expect("open gguf");
    let tok = GgufTokenizer::from_gguf(map.gguf()).expect("tokenizer");
    drop(map);
    unsafe { std::env::set_var("PADDOCK_NO_PREFIX_CACHE", "1") };
    let mut m = Qwen4ExpGpu::load_gguf_with_slots(&exec, &path, 4096, 2).expect("load gguf");
    unsafe { std::env::remove_var("PADDOCK_NO_PREFIX_CACHE") };
    let headroom = exec.vram_headroom().unwrap_or(0);
    m.enable_moe_cache(headroom.saturating_sub(512 << 20))
        .expect("cache");
    let li = m
        .config()
        .blocks
        .iter()
        .position(|b| matches!(b, Qwen4ExpBlock::Attention))
        .expect("an attention layer");
    let h = m.config().hidden;
    let base = tok
        .encode(
            "A lighthouse keeper logs the passing ships each night: the hour, the \
             heading, the flag, the weather and anything unusual about the lights. ",
        )
        .expect("enc");
    // one walk whose last row sees 2600 tokens: QSA serves it, and its rows
    // up to 2050 sit below the line
    let n = 2600;
    let p: Vec<u32> = base.iter().copied().cycle().take(n).collect();
    let tmp = std::env::temp_dir().join(format!("paddock-qsa-pf16-off-{}", std::process::id()));
    let mut walk = |slot: usize, mode: QsaMode, sub: &str| -> Option<Vec<f32>> {
        if !m.set_qsa_mode(mode) {
            return None;
        }
        let d = tmp.join(sub);
        std::fs::create_dir_all(&d).expect("tmp");
        unsafe {
            std::env::set_var("PADDOCK_Q38FN_DUMP", &d);
            std::env::set_var("PADDOCK_Q38FN_DUMP_N", n.to_string());
            std::env::set_var("PADDOCK_Q38FN_DUMP_TAGS", "mix_out");
            std::env::set_var("PADDOCK_Q38FN_DUMP_LAYERS", li.to_string());
        }
        m.prefill_slot(slot, &p).expect("prefill");
        for v in [
            "PADDOCK_Q38FN_DUMP",
            "PADDOCK_Q38FN_DUMP_N",
            "PADDOCK_Q38FN_DUMP_TAGS",
            "PADDOCK_Q38FN_DUMP_LAYERS",
        ] {
            unsafe { std::env::remove_var(v) };
        }
        let raw = std::fs::read(d.join(format!("L{li}.mix_out.bin"))).expect("layer dump");
        Some(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
        )
    };
    // dense first: the QSA walk then meets d_attn and the selection planes
    // holding another walk's rows
    let (Some(dense), Some(sparse)) = (
        walk(0, QsaMode::Dense, "dense"),
        walk(1, QsaMode::Auto, "auto"),
    ) else {
        common::missing("pack has no QSA kernels (rebuild packs/cuda)");
        return;
    };
    let _ = std::fs::remove_dir_all(&tmp);
    // every row that sees at most 2051 tokens: QSA selects every block there
    let inside = 2051;
    let rows = |v: &[f32], a: usize, b: usize| v[a * h..b * h].to_vec();
    let worst = (0..inside)
        .step_by(64)
        .map(|a| {
            let b = (a + 64).min(inside);
            rel(&rows(&sparse, a, b), &rows(&dense, a, b))
        })
        .fold(0.0f32, f32::max);
    let all = rel(&rows(&sparse, 0, inside), &rows(&dense, 0, inside));
    eprintln!(
        "BELOW (PF16 off): layer {li} attention output, rows 0..{inside}, QSA walk vs dense: \
         rel {all:.2e}, worst 64-row band {worst:.2e}"
    );
    assert!(
        worst < 1e-2,
        "rows below the QSA line moved at layer {li}: worst band rel {worst}"
    );
}
