//! Proof-Carrying Kernel Genome (PCKG) contract bridging Block-Graph IR with Myelin 0-ULP synthesizers and Hive.
const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const Phase = enum(u8) { decode, prefill, fused_epilogue, exactfold_gemv };

pub const ShapeKey = struct {
    phase: Phase,
    m: u32,
    n: u32,
    k: u32,
    graph_digest: [32]u8,
};

pub const Genome = struct {
    shape: ShapeKey,
    tile_m: u16,
    tile_n: u16,
    tile_k: u16,
    simdgroups: u8,
    source_sha256: [32]u8,
    oracle_us: f64,
    candidate_us: f64,
    max_abs_diff: f64,
    bit_mismatches: u64,

    pub fn speedup(g: Genome) f64 {
        if (g.candidate_us <= 0.0) return 0.0;
        return g.oracle_us / g.candidate_us;
    }

    /// Strict Myelin promotion gate: 0 bit mismatches, 0.0 max_abs_diff, and >= 2% real wall-time speedup.
    pub fn admit(g: Genome) bool {
        return g.bit_mismatches == 0 and g.max_abs_diff == 0.0 and g.speedup() >= 1.02;
    }

    pub fn fingerprint(g: Genome) [32]u8 {
        var h = Sha256.init(.{});
        h.update("TF-PCKG-V1");
        h.update(&.{@backingInt(g.shape.phase)});
        h.update(std.mem.asBytes(&g.shape.m));
        h.update(std.mem.asBytes(&g.shape.n));
        h.update(std.mem.asBytes(&g.shape.k));
        h.update(&g.shape.graph_digest);
        h.update(&g.source_sha256);
        return h.finalResult();
    }
};

test "Myelin PCKG contract: admits 0-ULP faster genome and rejects 1-ULP or slower candidate" {
    const base: Genome = .{
        .shape = .{ .phase = .exactfold_gemv, .m = 1, .n = 8192, .k = 4096, .graph_digest = @splat(0x33) },
        .tile_m = 1,
        .tile_n = 4,
        .tile_k = 128,
        .simdgroups = 4,
        .source_sha256 = @splat(0x77),
        .oracle_us = 123.0,
        .candidate_us = 96.0,
        .max_abs_diff = 0.0,
        .bit_mismatches = 0,
    };
    try std.testing.expect(base.admit());
    try std.testing.expect(base.speedup() > 1.25);

    var lossy = base;
    lossy.bit_mismatches = 1;
    try std.testing.expect(!lossy.admit());

    var slower = base;
    slower.candidate_us = 122.0; // < 1.02x threshold
    try std.testing.expect(!slower.admit());
}
