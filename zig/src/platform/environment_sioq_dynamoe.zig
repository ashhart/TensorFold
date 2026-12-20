//! Strict default-off registry rules for SiOQ-DynaMoE and optional SIQKVMN1 KV channel-mean centering.

const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_SIOQ_DYNAMOE_MODE", .scope = .common, .kind = .word, .words = &.{ "off", "0", "static", "pinned", "adaptive" }, .blank_default = false, .forms = "off, 0, static, pinned, or adaptive (default off)" },
    .{ .name = "TF_SIOQ_DYNAMOE_HOT_GIB", .scope = .common, .kind = .u32, .min = 0, .max = 512, .blank_default = false, .forms = "whole GiB from 0 to 512 for the DynaMoE hot pool (default 0)" },
    .{ .name = "TF_SIOQ_DYNAMOE_HOT_SPLIT", .scope = .common, .kind = .word, .words = &.{ "auto", "triple", "hybrid21", "down" }, .blank_default = false, .forms = "auto, triple, hybrid21, or down (default auto)" },
    .{ .name = "TF_SIOQ_DYNAMOE_SLOTS", .scope = .common, .kind = .u32, .min = 0, .max = 65535, .blank_default = false, .forms = "whole hot-pool slot count from 0 to 65535 (default 0)" },
    .{ .name = "TF_SIOQ_DYNAMOE_STAGING", .scope = .common, .kind = .u32, .min = 0, .max = 4096, .blank_default = false, .forms = "whole staging slot count from 0 to 4096 (default 0)" },
    .{ .name = "TF_SIOQ_DYNAMOE_PIN_PCT", .scope = .common, .kind = .u32, .min = 0, .max = 100, .blank_default = false, .forms = "whole percentage from 0 to 100 of active hot slots pinned (default 70)" },
    .{ .name = "TF_SIOQ_DYNAMOE_LRU_STEPS", .scope = .common, .kind = .positive_real, .blank_default = false, .forms = "a positive finite step-clock decay tau in steps (default 256.0)" },
    .{ .name = "TF_SIOQ_DYNAMOE_LRU_SEC", .scope = .common, .kind = .real, .max = 86400, .blank_default = false, .forms = "a finite wall-clock decay tau in seconds from 0 to 86400 (default 180.0)" },
    .{ .name = "TF_SIOQ_DYNAMOE_STALE_STEPS", .scope = .common, .kind = .u64, .blank_default = false, .forms = "whole idle step count before staleness eviction (default 512)" },
    .{ .name = "TF_SIOQ_DYNAMOE_STALE_SEC", .scope = .common, .kind = .real, .max = 86400, .blank_default = false, .forms = "a finite idle wall-clock threshold in seconds from 0 to 86400 (default 300.0)" },
    .{ .name = "TF_SIOQ_DYNAMOE_STEP_CLOCK_ONLY", .scope = .common, .kind = .flag, .blank_default = false, .forms = "0 or 1 (1 ignores wall-clock time for deterministic eviction; default 0)" },
    .{ .name = "TF_SIOQ_DYNAMOE_PROFILE", .scope = .common, .kind = .path, .blank_default = false, .forms = "a file path without control characters to a SIQPROF2 prototype bank" },
    .{ .name = "TF_SIOQ_DYNAMOE_COMMIT", .scope = .common, .kind = .word, .words = &.{ "async", "prefill_sync" }, .blank_default = false, .forms = "async or prefill_sync (default async)" },
    .{ .name = "TF_SIOQ_DYNAMOE_FREEZE", .scope = .common, .kind = .flag, .blank_default = false, .forms = "0 or 1 (1 freezes hot-pool residency updates; default 0)" },
    .{ .name = "TF_SIOQ_DYNAMOE_STATS", .scope = .common, .kind = .flag, .blank_default = false, .forms = "0 or 1 (1 enables DynaMoE residency statistics; default 0)" },
    .{ .name = "TF_SIOQ_DYNAMOE_LANE_LEASE", .scope = .common, .kind = .flag, .blank_default = false, .forms = "0 or 1 (1 protects active leased slots from eviction; default 0)" },
    .{ .name = "TF_SIOQ_DYNAMOE_LEASE_HORIZON", .scope = .common, .kind = .u32, .min = 0, .max = 65535, .blank_default = false, .forms = "whole lease horizon in steps from 0 to 65535 (default 64)" },
    .{ .name = "TF_SIOQ_KV_MEAN", .scope = .common, .kind = .flag, .blank_default = false, .forms = "0 or 1 (1 enables optional SIQKVMN1 KV channel-mean centering; default 0)" },
};

pub fn validCases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_SIOQ_DYNAMOE_MODE", .raw = "off", .n = 0 },
            .{ .name = "TF_SIOQ_DYNAMOE_MODE", .raw = "0", .n = 1 },
            .{ .name = "TF_SIOQ_DYNAMOE_MODE", .raw = "static", .n = 2 },
            .{ .name = "TF_SIOQ_DYNAMOE_MODE", .raw = "pinned", .n = 3 },
            .{ .name = "TF_SIOQ_DYNAMOE_MODE", .raw = "adaptive", .n = 4 },
            .{ .name = "TF_SIOQ_DYNAMOE_HOT_GIB", .raw = "0", .n = 0 },
            .{ .name = "TF_SIOQ_DYNAMOE_HOT_GIB", .raw = "64", .n = 64 },
            .{ .name = "TF_SIOQ_DYNAMOE_HOT_SPLIT", .raw = "auto", .n = 0 },
            .{ .name = "TF_SIOQ_DYNAMOE_HOT_SPLIT", .raw = "triple", .n = 1 },
            .{ .name = "TF_SIOQ_DYNAMOE_HOT_SPLIT", .raw = "hybrid21", .n = 2 },
            .{ .name = "TF_SIOQ_DYNAMOE_HOT_SPLIT", .raw = "down", .n = 3 },
            .{ .name = "TF_SIOQ_DYNAMOE_SLOTS", .raw = "0", .n = 0 },
            .{ .name = "TF_SIOQ_DYNAMOE_SLOTS", .raw = "128", .n = 128 },
            .{ .name = "TF_SIOQ_DYNAMOE_STAGING", .raw = "0", .n = 0 },
            .{ .name = "TF_SIOQ_DYNAMOE_STAGING", .raw = "32", .n = 32 },
            .{ .name = "TF_SIOQ_DYNAMOE_PIN_PCT", .raw = "0", .n = 0 },
            .{ .name = "TF_SIOQ_DYNAMOE_PIN_PCT", .raw = "70", .n = 70 },
            .{ .name = "TF_SIOQ_DYNAMOE_PIN_PCT", .raw = "100", .n = 100 },
            .{ .name = "TF_SIOQ_DYNAMOE_LRU_STEPS", .raw = "256.0", .n = @bitCast(@as(f64, 256.0)) },
            .{ .name = "TF_SIOQ_DYNAMOE_LRU_SEC", .raw = "180.0", .n = @bitCast(@as(f64, 180.0)) },
            .{ .name = "TF_SIOQ_DYNAMOE_STALE_STEPS", .raw = "512", .n = 512 },
            .{ .name = "TF_SIOQ_DYNAMOE_STALE_SEC", .raw = "300.0", .n = @bitCast(@as(f64, 300.0)) },
            .{ .name = "TF_SIOQ_DYNAMOE_STEP_CLOCK_ONLY", .raw = "0", .n = 0 },
            .{ .name = "TF_SIOQ_DYNAMOE_STEP_CLOCK_ONLY", .raw = "1", .n = 1 },
            .{ .name = "TF_SIOQ_DYNAMOE_PROFILE", .raw = "warm.siqprof2", .n = 0 },
            .{ .name = "TF_SIOQ_DYNAMOE_COMMIT", .raw = "async", .n = 0 },
            .{ .name = "TF_SIOQ_DYNAMOE_COMMIT", .raw = "prefill_sync", .n = 1 },
            .{ .name = "TF_SIOQ_DYNAMOE_FREEZE", .raw = "0", .n = 0 },
            .{ .name = "TF_SIOQ_DYNAMOE_FREEZE", .raw = "1", .n = 1 },
            .{ .name = "TF_SIOQ_DYNAMOE_STATS", .raw = "0", .n = 0 },
            .{ .name = "TF_SIOQ_DYNAMOE_STATS", .raw = "1", .n = 1 },
            .{ .name = "TF_SIOQ_DYNAMOE_LANE_LEASE", .raw = "0", .n = 0 },
            .{ .name = "TF_SIOQ_DYNAMOE_LANE_LEASE", .raw = "1", .n = 1 },
            .{ .name = "TF_SIOQ_DYNAMOE_LEASE_HORIZON", .raw = "0", .n = 0 },
            .{ .name = "TF_SIOQ_DYNAMOE_LEASE_HORIZON", .raw = "64", .n = 64 },
            .{ .name = "TF_SIOQ_KV_MEAN", .raw = "0", .n = 0 },
            .{ .name = "TF_SIOQ_KV_MEAN", .raw = "1", .n = 1 },
        };
    };
}
