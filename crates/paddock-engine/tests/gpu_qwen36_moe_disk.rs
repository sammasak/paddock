//! `[moe_offload]` on disk against host-mapped on the 35B-A3B UD file. The
//! engine arms one offload value per process, so each arm runs in a child of
//! this test binary and prints its results; the parent compares them. For
//! each prompt: the prefill logits (as a digest) and 16 greedy tokens must be
//! the same bit for bit. The prompts sit where both arms run the same kernel
//! class: 2 tokens (16 routed rows, within the 16 slots: the token-batched
//! pair over the slot planes on both) and 37 and 600 tokens (the sorted pair
//! on both; on disk wave by wave, folded by the same slot combine). Decode
//! steps route 8 rows, the token-batched class on both.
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
const SLOTS: &str = "16";

fn artifact() -> std::path::PathBuf {
    std::env::temp_dir().join("pdk-qwen36-moe-disk-gate.experts")
}

fn prompts() -> Vec<Vec<u32>> {
    let ids = |n: u32| (0..n).map(|i| (i * 7919 + 13) % 150_000 + 100).collect();
    vec![vec![760, 6511], ids(37), ids(600)]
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
    let backing = match arm.as_str() {
        "disk" => OffloadBacking::Disk {
            vram_bytes: None,
            artifact: artifact(),
        },
        _ => OffloadBacking::HostMapped { vram_bytes: None },
    };
    set_moe_offload(MoeOffloadCfg { backing });
    let map = MappedGguf::open(&path).expect("open gguf");
    let mut m = GpuQwen35::load(exec, &map, 1024).expect("load");
    let slots = m.enable_moe_cache(u64::MAX).expect("seat expert cache");
    eprintln!("{arm}: {slots} slots/layer");
    for (i, p) in prompts().iter().enumerate() {
        m.reset();
        let logits = m.prefill(p).expect("prefill");
        let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        let argmax = (0..logits.len())
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .unwrap_or(0);
        m.reset();
        let tokens = m.generate_greedy(p, 16, None).expect("generate");
        println!(
            "RESULT {i} {} {argmax} {tokens:?}",
            blake3::hash(&bytes).to_hex()
        );
    }
    if let Some(s) = m.moe_disk_stats() {
        eprintln!("{arm}: {s:?}");
    }
}

/// Run `arm` in a child of this binary; its `RESULT` lines, in order.
fn run_arm(arm: &str) -> Vec<String> {
    let exe = std::env::current_exe().expect("test binary");
    let out = Command::new(exe)
        .args(["--exact", "moe_disk_gate_arm", "--ignored", "--nocapture"])
        .args(["--test-threads", "1"])
        .env(ARM, arm)
        .env("PADDOCK_MOE_CACHE_SLOTS", SLOTS)
        .output()
        .expect("run arm");
    eprint!("{}", String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "{arm} arm failed");
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    stdout
        .lines()
        .filter_map(|l| l.strip_prefix("RESULT ").map(str::to_owned))
        .collect()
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
    let host = run_arm("host");
    let disk = run_arm("disk");
    assert_eq!(host.len(), prompts().len(), "host arm results: {host:?}");
    for (h, d) in host.iter().zip(&disk) {
        eprintln!("host {h}\ndisk {d}");
        assert_eq!(
            h, d,
            "prefill logits and greedy tokens must match bit for bit"
        );
    }
    assert_eq!(disk.len(), host.len());
}
