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
//! 1). Every prompt must give the same bits on two disk runs, and on a
//! disk run with the host tier, which must serve records from the second
//! prompt on.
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
            // "disk-tier": a 2 GiB host tier, a tenth of the 20 GB artifact,
            // so the gate's prompts evict as well as hit
            host_bytes: (arm == "disk-tier").then_some(2 << 30),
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
            if arm == "disk-tier" && i > 0 {
                assert!(
                    a.tier_hits > b.tier_hits,
                    "prompt {i}: the host tier serves"
                );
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

/// Run `arm` in a child of this binary, at a prefill `chunk` when given (the
/// shipped one otherwise); its `RESULT` lines, in order.
fn run_arm(test: &str, arm: &str, n: usize, chunk: Option<usize>) -> Vec<String> {
    let exe = std::env::current_exe().expect("test binary");
    let mut cmd = Command::new(exe);
    cmd.args(["--exact", test, "--ignored", "--nocapture"])
        .args(["--test-threads", "1"])
        .env(ARM, arm)
        .env("PADDOCK_MOE_CACHE_SLOTS", SLOTS.to_string());
    if let Some(c) = chunk {
        cmd.env("PADDOCK_CHUNK_TICK_ROWS", c.to_string());
    }
    let out = cmd.output().expect("run arm");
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
    let host = run_arm("moe_disk_gate_arm", "host", prompts().len(), None);
    let disk = run_arm("moe_disk_gate_arm", "disk", prompts().len(), None);
    let again = run_arm("moe_disk_gate_arm", "disk-again", prompts().len(), None);
    let tier = run_arm("moe_disk_gate_arm", "disk-tier", prompts().len(), None);
    for (i, (_, exact)) in prompts().into_iter().enumerate() {
        let (h, d) = (&host[i], &disk[i]);
        assert_eq!(d, &again[i], "prompt {i}: two disk runs, the same bits");
        assert_eq!(d, &tier[i], "prompt {i}: the host tier, the same bits");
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
        for arm in ["host", "disk", "disk-again", "disk-tier"] {
            let _ = std::fs::remove_file(logits_file(arm, i));
        }
    }
}

/// Prefill rows a pass in the compared long-context arms (set through
/// PADDOCK_CHUNK_TICK_ROWS): the host-mapped reference prefills one chunk
/// directly, and a direct serial prefill of 512 rows fails on an 8 GB card.
const CHUNK: usize = 128;

/// The long-context arm. "host": the host-mapped reference at max_ctx 1024,
/// prefilling the first `CHUNK` of 300 tokens and stepping the rest. "disk":
/// disk-backed at max_ctx 32768 (its slots seated beside one chunk's
/// scratch) prefilling the 300 tokens. "disk-long": the same at the shipped
/// chunk with 612 tokens. "host-512": the host-mapped serial lane prefilling
/// 512 tokens directly, twice. Run as a child of `disk_serves_at_the_long_context`.
#[test]
#[ignore = "a child process of disk_serves_at_the_long_context"]
fn moe_disk_long_arm() {
    let Ok(arm) = std::env::var(ARM) else {
        return;
    };
    let path = common::model("QWEN36_MOE_UD_GGUF", common::QWEN36_35B_A3B_UD_Q4).expect("model");
    let exec = common::gpu_arc().expect("gpu");
    let (backing, max_ctx) = match arm.starts_with("disk") {
        true => (
            OffloadBacking::Disk {
                vram_bytes: None,
                artifact: artifact(),
                host_bytes: None,
            },
            32768,
        ),
        false => (OffloadBacking::HostMapped { vram_bytes: None }, 1024),
    };
    set_moe_offload(MoeOffloadCfg {
        backing,
        ..MoeOffloadCfg::default()
    });
    let map = MappedGguf::open(&path).expect("open gguf");
    let mut m = GpuQwen35::load(exec, &map, max_ctx).expect("load");
    let slots = m.enable_moe_cache(u64::MAX).expect("seat expert cache");
    assert_eq!(slots, SLOTS, "{arm}: slots per layer");
    let n = match arm.as_str() {
        "disk-long" => 612,
        "host-512" => 512,
        _ => 300,
    };
    let ids: Vec<u32> = (0..n).map(|i| (i * 7919 + 13) % 150_000 + 100).collect();
    let logits = if arm == "host" {
        let mut l = m.prefill(&ids[..CHUNK]).expect("prefill");
        for &t in &ids[CHUNK..] {
            l = m.forward_one(t).expect("step");
        }
        l
    } else {
        m.prefill(&ids).expect("prefill")
    };
    assert!(logits.iter().all(|v| v.is_finite()), "{arm}: finite logits");
    if arm == "host-512" {
        // the first pass runs eagerly (its capture cannot grow the K-split
        // scratch); the second replays the graph captured then
        m.reset();
        let again = m.prefill(&ids).expect("prefill again");
        let bits = |l: &[f32]| l.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&logits),
            bits(&again),
            "eager and graph, the same logits"
        );
    }
    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    println!("\nRESULT {}", blake3::hash(&bytes).to_hex());
}

/// The disk backing starts at a long context and prefills a prompt longer
/// than one chunk as the reference does (the same logits, bit for bit), and
/// a 612-token prompt at the shipped chunk completes the same way twice; the
/// host-mapped serial lane prefills 512 rows directly, eagerly then from a graph.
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
    let long = |arm, chunk| run_arm("moe_disk_long_arm", arm, 1, chunk);
    let (host, disk) = (long("host", Some(CHUNK)), long("disk", Some(CHUNK)));
    assert_eq!(host, disk, "a prompt over one chunk: the same logits");
    let (first, again) = (long("disk-long", None), long("disk-long", None));
    assert_eq!(
        first, again,
        "612 tokens at the shipped chunk: the same logits"
    );
    // a 512-row direct prefill on the host-mapped serial lane (asserted in the child)
    long("host-512", None);
}
