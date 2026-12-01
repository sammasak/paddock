//! Where one MoE layer's routed experts live, as one value per layer.
//!
//! A layer's gate, up and down expert planes and its slot cache must agree:
//! a slot cache only fronts a layer whose three planes are all host-mapped,
//! and the fused gate/up launch reads both planes in one residency.
//! [`RoutedExperts`] makes the disagreeing combinations unrepresentable
//! instead of checking them at each launch.

use super::{ExpertCache, HostMappedKq, MoeDiskBacking, RepackedKQ, RepackedQ8};

/// One routed-expert plane in VRAM.
pub enum ExpertPlane {
    Q8(RepackedQ8),
    Kq(RepackedKQ),
}

/// The gate and up planes in VRAM: one residency, as the fused gate/up
/// launch reads them.
pub enum ExpertPair {
    Q8 { gate: RepackedQ8, up: RepackedQ8 },
    Kq { gate: RepackedKQ, up: RepackedKQ },
}

/// One MoE layer's routed experts.
// one per layer, built once at load and matched on every forward: boxing the
// larger arm would cost a hop on the hot path to save nothing that matters
#[allow(clippy::large_enum_variant)]
pub enum RoutedExperts {
    /// Every plane in VRAM; no slot cache.
    Resident {
        gate_up: ExpertPair,
        down: ExpertPlane,
    },
    /// Every plane k-quant in device-mapped host memory (`[moe_offload]`),
    /// read over PCIe, with the VRAM slot cache in front once
    /// `enable_moe_cache` seats it.
    HostMapped {
        gate: HostMappedKq,
        up: HostMappedKq,
        down: HostMappedKq,
        cache: Option<ExpertCache>,
    },
    /// `[moe_offload]` on a layer whose down plane is not k-quant: gate and up
    /// host-mapped, down in VRAM, read zero-copy with no slot cache.
    HostMappedPair {
        gate: HostMappedKq,
        up: HostMappedKq,
        down: ExpertPlane,
    },
    /// `[moe_offload]` on a layer whose gate and up planes are not both
    /// k-quant: down host-mapped, gate and up in VRAM, no slot cache.
    HostMappedDown {
        gate_up: ExpertPair,
        down: HostMappedKq,
    },
    /// Every plane k-quant in the model's expert artifact on disk (`backing`,
    /// shared by the layers), MoE layer `layer` of it; served only through
    /// the VRAM slot cache, which the launch fills from the host, so a
    /// forward before the cache is seated is refused.
    Disk {
        backing: std::sync::Arc<MoeDiskBacking>,
        layer: usize,
        cache: Option<ExpertCache>,
    },
}

/// A view of one expert plane whatever memory it is in; every launch reads a
/// k-quant plane through the same `RepackedKQ`.
#[derive(Clone, Copy)]
pub enum ExpertSeat<'a> {
    Q8(&'a RepackedQ8),
    Kq(&'a RepackedKQ),
    HostMapped(&'a HostMappedKq),
    /// A disk-backed plane: no bytes of its own; the launch reads the slot
    /// cache's planes.
    Absent,
}

impl<'a> ExpertSeat<'a> {
    pub fn q8(self) -> Option<&'a RepackedQ8> {
        match self {
            ExpertSeat::Q8(w) => Some(w),
            ExpertSeat::Kq(_) | ExpertSeat::HostMapped(_) | ExpertSeat::Absent => None,
        }
    }

    pub fn kq(self) -> Option<&'a RepackedKQ> {
        match self {
            ExpertSeat::Q8(_) | ExpertSeat::Absent => None,
            ExpertSeat::Kq(w) => Some(w),
            ExpertSeat::HostMapped(w) => Some(w),
        }
    }
}

impl ExpertPlane {
    fn seat(&self) -> ExpertSeat<'_> {
        match self {
            ExpertPlane::Q8(w) => ExpertSeat::Q8(w),
            ExpertPlane::Kq(w) => ExpertSeat::Kq(w),
        }
    }
}

impl ExpertPair {
    fn gate(&self) -> ExpertSeat<'_> {
        match self {
            ExpertPair::Q8 { gate, .. } => ExpertSeat::Q8(gate),
            ExpertPair::Kq { gate, .. } => ExpertSeat::Kq(gate),
        }
    }

    fn up(&self) -> ExpertSeat<'_> {
        match self {
            ExpertPair::Q8 { up, .. } => ExpertSeat::Q8(up),
            ExpertPair::Kq { up, .. } => ExpertSeat::Kq(up),
        }
    }
}

impl RoutedExperts {
    pub fn gate(&self) -> ExpertSeat<'_> {
        match self {
            RoutedExperts::Resident { gate_up, .. }
            | RoutedExperts::HostMappedDown { gate_up, .. } => gate_up.gate(),
            RoutedExperts::HostMapped { gate, .. } | RoutedExperts::HostMappedPair { gate, .. } => {
                ExpertSeat::HostMapped(gate)
            }
            RoutedExperts::Disk { .. } => ExpertSeat::Absent,
        }
    }

    pub fn up(&self) -> ExpertSeat<'_> {
        match self {
            RoutedExperts::Resident { gate_up, .. }
            | RoutedExperts::HostMappedDown { gate_up, .. } => gate_up.up(),
            RoutedExperts::HostMapped { up, .. } | RoutedExperts::HostMappedPair { up, .. } => {
                ExpertSeat::HostMapped(up)
            }
            RoutedExperts::Disk { .. } => ExpertSeat::Absent,
        }
    }

    pub fn down(&self) -> ExpertSeat<'_> {
        match self {
            RoutedExperts::Resident { down, .. } | RoutedExperts::HostMappedPair { down, .. } => {
                down.seat()
            }
            RoutedExperts::HostMapped { down, .. } | RoutedExperts::HostMappedDown { down, .. } => {
                ExpertSeat::HostMapped(down)
            }
            RoutedExperts::Disk { .. } => ExpertSeat::Absent,
        }
    }

    /// The disk backing, this layer's index in it and its slot cache once
    /// seated; `None` on every other backing.
    pub fn disk(&self) -> Option<(&MoeDiskBacking, usize, Option<&ExpertCache>)> {
        match self {
            RoutedExperts::Disk {
                backing,
                layer,
                cache,
            } => Some((backing, *layer, cache.as_ref())),
            _ => None,
        }
    }

    /// The seated host-mapped slot cache, if any (the device resolves and
    /// fills it; a disk-backed cache is reached through [`Self::disk`]).
    pub fn cache(&self) -> Option<&ExpertCache> {
        match self {
            RoutedExperts::HostMapped { cache, .. } => cache.as_ref(),
            _ => None,
        }
    }

    /// Drop the slot cache (a failed batch attempt releases what it seated).
    pub fn drop_cache(&mut self) {
        if let RoutedExperts::HostMapped { cache, .. } | RoutedExperts::Disk { cache, .. } = self {
            *cache = None;
        }
    }
}
