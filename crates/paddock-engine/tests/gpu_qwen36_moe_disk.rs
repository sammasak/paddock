//! `[moe_offload]` on disk against host-mapped on the 35B-A3B UD file. The
//! engine arms one offload value per process, so each arm runs in a child of
//! this test binary and writes its results; the parent compares them.
//!
//! Bit for bit (prefill logits and 16 greedy tokens) where both arms run the
//! same kernel class: 1 and 2 tokens (8 and 16 routed rows, within the 16
//! slots: the token-batched pair over the slot planes on both) and 37 and
//! 200 tokens (the sorted pair on both; on disk wave by wave, folded by the
//! same slot combine). Decode steps route 8 rows, the token-batched class on
//! both. At 9 tokens (72 rows: more experts than slots, under the sorted
//! boundary) host-mapped reads the host planes in place while disk runs the
//! LIST pair in waves, summing a token's experts in another order: that class
//! is not bit-identical to host-mapped. Its prefill argmax must match and
//! every logit stay within `LIST_TOL` of host-mapped; its greedy output is
//! not compared (measured on the 35B UD-Q4_K_XL, 1 Dec: max |logit
//! difference| 0.354, the same argmax, the greedy text diverging from step
//! 1). Every prompt must give the same bits on two disk runs.
//!
//! The artifact is written to the temp dir on the first run (about 19 GB:
//! point TMPDIR at NVMe) and reused after; delete
//! `$TMPDIR/pdk-qwen36-moe-disk-gate.experts` to rewrite it.
mod common;

use std::process::Command;

use paddock_engine::gpu::{MoeOffloadCfg, OffloadBacking, set_moe_offload};
use paddock_engine::gpu_model::qwen35::GpuQwen35;
use paddock_models::mapped::MappedGguf;

const ARM: &str = "PADDOCK_MOE_DISK_GATE_ARM";
const SLOTS: usize = 16;
/// Largest logit difference allowed where the arms sum experts in another
/// order (the 9-token prompt): a stated bound over the measured 0.354.
const LIST_TOL: f32 = 0.5;

fn artifact() -> std::path::PathBuf {
    std::env::temp_dir().join("pdk-qwen36-moe-disk-gate.experts")
}

fn logits_file(arm: &str, prompt: usize) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("pdk-moe-disk-gate-{arm}-{prompt}.f32"))
}

/// `(tokens, bit-exact against host-mapped)`.
fn prompts() -> Vec<(Vec<u32>, bool)> {
    let ids = |n: u32| (0..n).map(|i| (i * 7919 + 13) % 150_000 + 100).collect();
    vec![
        (vec![760], true),
        (vec![760, 6511], true),
        (ids(9), false),
        (ids(37), true),
        (ids(200), true),
    ]
}

/// One arm: run as a child of `disk_serves_like_host_mapped`, never alone.
#[test]
#[ignore = "a child process of disk_serves_like_host_mapped"]
fn moe_disk_gate_arm() {
    let Ok(arm) = std::env::var(ARM) else {
        return;
    };
    let path = common::model("QWEN36_MOE_UD_GGUF", common::QWEN36_35B_A3B_UD_Q4).expect("model");
    let exec = common::gpu_arc().expect("gpu");
    let backing = match arm.starts_with("disk") {
        true => OffloadBacking::Disk {
            vram_bytes: None,
            artifact: artifact(),
        },
        false => OffloadBacking::HostMapped { vram_bytes: None },
    };
    set_moe_offload(MoeOffloadCfg {
        backing,
        ..MoeOffloadCfg::default()
    });
    let map = MappedGguf::open(&path).expect("open gguf");
    let mut m = GpuQwen35::load(exec, &map, 1024).expect("load");
    let slots = m.enable_moe_cache(u64::MAX).expect("seat expert cache");
    assert_eq!(slots, SLOTS, "{arm}: slots per layer");
    for (i, (p, _)) in prompts().iter().enumerate() {
        let before = m.moe_disk_stats();
        m.reset();
        let logits = m
            .prefill(p)
            .unwrap_or_else(|e| panic!("{arm} prompt {i} ({} tokens): prefill: {e:?}", p.len()));
        if let (Some(b), Some(a)) = (before, m.moe_disk_stats()) {
            assert!(
                a.misses > b.misses || i > 0,
                "the first prefill reads the artifact"
            );
            if p.len() >= 37 {
                let (launches, waves) = (a.launches - b.launches, a.waves - b.waves);
                assert!(waves > launches, "{} tokens planned in waves", p.len());
            }
        }
        let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(logits_file(&arm, i), &bytes).expect("write logits");
        let argmax = (0..logits.len())
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .unwrap_or(0);
        m.reset();
        let tokens = m
            .generate_greedy(p, 16, None)
            .unwrap_or_else(|e| panic!("{arm} prompt {i}: generate: {e:?}"));
        println!(
            "\nRESULT {i} {} {argmax} {tokens:?}",
            blake3::hash(&bytes).to_hex()
        );
    }
}

/// Run `arm` in a child of this binary; its `RESULT` lines, in order.
fn run_arm(test: &str, arm: &str, n: usize) -> Vec<String> {
    let exe = std::env::current_exe().expect("test binary");
    let out = Command::new(exe)
        .args(["--exact", test, "--ignored", "--nocapture"])
        .args(["--test-threads", "1"])
        .env(ARM, arm)
        .env("PADDOCK_MOE_CACHE_SLOTS", SLOTS.to_string())
        // the serial prefill chunk (no gate prompt is longer)
        .env("PADDOCK_CHUNK_TICK_ROWS", CHUNK.to_string())
        .output()
        .expect("run arm");
    eprint!("{}", String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "{arm} arm failed");
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let results: Vec<String> = stdout
        .lines()
        // libtest prints the test's name without a newline before its output,
        // so a result line may follow it on the same line
        .filter_map(|l| l.find("RESULT ").map(|at| l[at + 7..].to_owned()))
        .collect();
    assert_eq!(results.len(), n, "{arm} arm results");
    results
}

fn logits(arm: &str, prompt: usize) -> Vec<f32> {
    let bytes = std::fs::read(logits_file(arm, prompt)).expect("read logits");
    let words = bytes.as_chunks::<4>().0.iter();
    words.map(|w| f32::from_le_bytes(*w)).collect()
}

#[test]
fn disk_serves_like_host_mapped() {
    if !common::heavy() {
        return;
    }
    // the parent never opens the device: the arms each need the whole card
    let (Some(_), Some(_)) = (
        common::model("QWEN36_MOE_UD_GGUF", common::QWEN36_35B_A3B_UD_Q4),
        common::pack(),
    ) else {
        return;
    };
    let host = run_arm("moe_disk_gate_arm", "host", prompts().len());
    let disk = run_arm("moe_disk_gate_arm", "disk", prompts().len());
    let again = run_arm("moe_disk_gate_arm", "disk-again", prompts().len());
    for (i, (_, exact)) in prompts().into_iter().enumerate() {
        let (h, d) = (&host[i], &disk[i]);
        assert_eq!(d, &again[i], "prompt {i}: two disk runs, the same bits");
        if exact {
            assert_eq!(
                h, d,
                "prompt {i}: prefill logits and greedy tokens bit for bit"
            );
            continue;
        }
        // the LIST class: the same argmax (a result is `i digest argmax
        // tokens`) and logits within the bound
        let argmax = |r: &str| r.split(' ').nth(2).map(str::to_owned);
        assert_eq!(argmax(h), argmax(d), "prompt {i}: prefill argmax");
        let (hl, dl) = (logits("host", i), logits("disk", i));
        // zip would stop at the shorter vector and the max would skip a NaN
        assert!(
            !hl.is_empty() && hl.len() == dl.len(),
            "prompt {i}: logit lengths {} and {}",
            hl.len(),
            dl.len()
        );
        assert!(
            hl.iter().chain(&dl).all(|v| v.is_finite()),
            "prompt {i}: a logit is not finite"
        );
        let worst = hl
            .iter()
            .zip(&dl)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(worst <= LIST_TOL, "prompt {i}: {worst} over {LIST_TOL}");
    }
    for i in 0..prompts().len() {
        for arm in ["host", "disk", "disk-again"] {
            let _ = std::fs::remove_file(logits_file(arm, i));
        }
    }
}

/// Rows of a serial prefill chunk in the long-context check: within what a
/// direct prefill is gated at here, so the reference takes no other path.
const CHUNK: usize = 200;

/// The long-context arm: disk-backed at max_ctx 32768 (its slots seated
/// beside one chunk's scratch) prefilling `CHUNK` + 100 tokens, or the
/// host-mapped reference at max_ctx 1024 prefilling the first chunk and
/// stepping the rest. Run as a child of `disk_serves_at_the_long_context`.
#[test]
#[ignore = "a child process of disk_serves_at_the_long_context"]
fn moe_disk_long_arm() {
    let Ok(arm) = std::env::var(ARM) else {
        return;
    };
    let path = common::model("QWEN36_MOE_UD_GGUF", common::QWEN36_35B_A3B_UD_Q4).expect("model");
    let exec = common::gpu_arc().expect("gpu");
    let (backing, max_ctx) = match arm.as_str() {
        "disk" => (
            OffloadBacking::Disk {
                vram_bytes: None,
                artifact: artifact(),
            },
            32768,
        ),
        _ => (OffloadBacking::HostMapped { vram_bytes: None }, 1024),
    };
    set_moe_offload(MoeOffloadCfg {
        backing,
        ..MoeOffloadCfg::default()
    });
    let map = MappedGguf::open(&path).expect("open gguf");
    let mut m = GpuQwen35::load(exec, &map, max_ctx).expect("load");
    let slots = m.enable_moe_cache(u64::MAX).expect("seat expert cache");
    assert_eq!(slots, SLOTS, "{arm}: slots per layer");
    let ids: Vec<u32> = (0..CHUNK as u32 + 100)
        .map(|i| (i * 7919 + 13) % 150_000 + 100)
        .collect();
    let logits = if arm == "disk" {
        m.prefill(&ids).expect("prefill")
    } else {
        let mut l = m.prefill(&ids[..CHUNK]).expect("prefill");
        for &t in &ids[CHUNK..] {
            l = m.forward_one(t).expect("step");
        }
        l
    };
    assert!(logits.iter().all(|v| v.is_finite()), "{arm}: finite logits");
    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    println!("\nRESULT {}", blake3::hash(&bytes).to_hex());
}

/// The disk backing starts at a long context and prefills a prompt longer
/// than one chunk as the reference does: the same logits, bit for bit.
#[test]
fn disk_serves_at_the_long_context() {
    if !common::heavy() {
        return;
    }
    let (Some(_), Some(_)) = (
        common::model("QWEN36_MOE_UD_GGUF", common::QWEN36_35B_A3B_UD_Q4),
        common::pack(),
    ) else {
        return;
    };
    let host = run_arm("moe_disk_long_arm", "host", 1);
    let disk = run_arm("moe_disk_long_arm", "disk", 1);
    assert_eq!(host, disk, "a prompt over one chunk: the same logits");
}
