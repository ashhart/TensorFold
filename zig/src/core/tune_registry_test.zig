//! Host tests for the exact-knob registry's guards and evidence, and for the recipe fingerprint.

const std = @import("std");
const sys = @import("sys");
const tune_catalog = sys.tune_catalog;
const registry = @import("tune_registry.zig");
const fingerprint = @import("tune_fingerprint.zig");
const profile = @import("profile");
const forced = @import("forced_path_switches");

const qwen_cuda: registry.Target = .{ .backend = .cuda, .sm = 120, .model_type = "qwen3_5" };

fn hasCandidate(list: []const registry.Candidate, name: []const u8, value: []const u8) bool {
    for (list) |c| if (std.mem.eql(u8, c.name, name) and std.mem.eql(u8, c.value, value)) return true;
    return false;
}

test "tune registry: no order-affecting or reviewed non-identical knob is ever offered or accepted" {
    const targets = [_]registry.Target{
        qwen_cuda,
        .{ .backend = .metal, .model_type = "qwen3_5" },
        .{ .backend = .hip, .model_type = "glm5_next" },
        .{ .backend = .cuda, .sm = 121, .model_type = "glm5_next" },
        .{ .backend = .cuda, .sm = 100, .model_type = "qwen4_exp" },
    };
    for (targets) |t| {
        const list = try registry.candidates(std.testing.allocator, t);
        defer std.testing.allocator.free(list);
        for (list) |c| {
            const k = tune_catalog.find(c.name).?;
            try std.testing.expectEqual(tune_catalog.ExactnessClass.order_preserving, k.exactness);
            try std.testing.expect(registry.reviewedIdentical(c.name));
            try registry.checkOverride(c.name, c.value, t);
        }
    }
    for (tune_catalog.knobs) |k| if (k.exactness == .order_affecting) {
        try std.testing.expectEqual(registry.Exclusion.order_affecting, registry.exactness(k).?);
        try std.testing.expectError(error.NotExact, registry.checkOverride(k.name, k.candidates[0], qwen_cuda));
    };
    // the catalog calls the eviction policy order-preserving; the reviewed table calls it experimental
    const evict = tune_catalog.find("TF_CACHE_EVICT").?;
    try std.testing.expectEqual(registry.Exclusion.reviewed_not_identical, registry.exactness(evict).?);
    try std.testing.expectError(error.NotExact, registry.checkOverride("TF_CACHE_EVICT", "decayed_resume", qwen_cuda));
}

test "tune registry: every exact knob's reviewed row, when present, is class identical" {
    var reviewed: usize = 0;
    for (tune_catalog.knobs) |k| {
        if (registry.exactness(k) != null) continue;
        for (profile.entries) |e| if (std.mem.eql(u8, e.name(), k.name)) {
            reviewed += 1;
            try std.testing.expectEqual(profile.Class.identical, e.class);
        };
    }
    try std.testing.expect(reviewed > 0);
}

test "tune registry: catalog families agree with the reviewed table's families on the knob's backend" {
    for (tune_catalog.knobs) |k| {
        const families = k.families orelse continue;
        if (registry.exactness(k) != null or k.backend == .all) continue;
        const backend = registry.Backend.parse(k.backend.label()).?;
        for (profile.entries) |e| if (std.mem.eql(u8, e.name(), k.name)) {
            for (families) |f| try std.testing.expect(e.applies(f, backend.label()));
        };
    }
}

test "tune registry: defaults and candidates agree with the forced-path evidence, which never expects a difference" {
    var matched: usize = 0;
    for (tune_catalog.knobs) |k| {
        if (registry.exactness(k) != null) continue;
        for (forced.switches) |s| {
            if (!std.mem.eql(u8, s.name, k.name)) continue;
            matched += 1;
            if (k.default) |d| try std.testing.expectEqualStrings(s.default.?, d);
            for (s.alternatives) |alt| {
                const v = alt.value orelse continue;
                if (tune_catalog.isCandidate(k, v)) try std.testing.expectEqual(forced.Expect.equal, alt.expect);
            }
        }
    }
    try std.testing.expect(matched >= 10);
}

test "tune registry: backend, family and compute-capability guards keep knobs off hardware they do not run on" {
    const pdl = tune_catalog.find("TF_QWEN_PDL").?;
    try std.testing.expect(registry.exclusion(pdl, qwen_cuda) == null);
    try std.testing.expectEqual(registry.Exclusion.compute_capability, registry.exclusion(pdl, .{ .backend = .cuda, .sm = 89, .model_type = "qwen3_5" }).?);
    try std.testing.expectEqual(registry.Exclusion.compute_capability, registry.exclusion(pdl, .{ .backend = .cuda, .sm = 0, .model_type = "qwen3_5" }).?);
    try std.testing.expectEqual(registry.Exclusion.family, registry.exclusion(pdl, .{ .backend = .cuda, .sm = 120, .model_type = "gemma4" }).?);
    try std.testing.expectEqual(registry.Exclusion.backend, registry.exclusion(pdl, .{ .backend = .metal, .model_type = "qwen3_5" }).?);
    // a reviewed row's families guard a knob the catalog leaves unscoped
    const glm_pdl = tune_catalog.find("TF_GLM_PDL").?;
    try std.testing.expect(registry.exclusion(glm_pdl, .{ .backend = .cuda, .sm = 121, .model_type = "glm5_next" }) == null);
    try std.testing.expectEqual(registry.Exclusion.family, registry.exclusion(glm_pdl, qwen_cuda).?);
    try std.testing.expectError(error.GuardRefused, registry.checkOverride("TF_GLM_PDL", "0", qwen_cuda));
    // a process-wide knob applies on every backend
    const metal = try registry.candidates(std.testing.allocator, .{ .backend = .metal, .model_type = "qwen4" });
    defer std.testing.allocator.free(metal);
    try std.testing.expect(hasCandidate(metal, "TF_METAL4", "1"));
    try std.testing.expect(hasCandidate(metal, "TF_LOAD_PREFETCH", "4"));
    try std.testing.expect(!hasCandidate(metal, "TF_QWEN_PDL", "1"));
}

test "tune registry: the unset-equivalent default is never a trial and an all-default knob is dropped" {
    const list = try registry.candidates(std.testing.allocator, qwen_cuda);
    defer std.testing.allocator.free(list);
    try std.testing.expect(hasCandidate(list, "TF_QWEN_DECODE_W2", "1"));
    try std.testing.expect(!hasCandidate(list, "TF_QWEN_DECODE_W2", "0"));
    try std.testing.expect(hasCandidate(list, "TF_NVFP4_DECODE_WARPS", "1"));
    try std.testing.expect(!hasCandidate(list, "TF_NVFP4_DECODE_WARPS", "4"));
    try std.testing.expect(!hasCandidate(list, "TF_CUDA_SCHED", "auto"));
    // the family chooses PDL's default, so both ends are measured
    try std.testing.expect(hasCandidate(list, "TF_QWEN_PDL", "0") and hasCandidate(list, "TF_QWEN_PDL", "1"));
    const knobs = try registry.eligibleKnobs(std.testing.allocator, qwen_cuda);
    defer registry.freeKnobs(std.testing.allocator, knobs);
    var total: usize = 0;
    for (knobs) |k| {
        try std.testing.expect(k.candidates.len > 0);
        for (k.candidates) |c| try std.testing.expect(registry.measurable(k, c));
        total += k.candidates.len;
    }
    try std.testing.expectEqual(list.len, total);
}

test "tune registry: unknown knobs, unknown values and malformed values are refused by name" {
    try std.testing.expectError(error.UnknownKnob, registry.checkOverride("TF_NOT_A_KNOB", "1", qwen_cuda));
    try std.testing.expectError(error.InvalidCandidateValue, registry.checkOverride("TF_QWEN_DECODE_W2", "2", qwen_cuda));
    try std.testing.expectError(error.InvalidCandidateValue, registry.checkOverrideShape("TF_CUDA_SCHED", "busy"));
    try registry.checkOverrideShape("TF_QWEN_DECODE_W2", "1");
    try std.testing.expectEqual(registry.Backend.metal, registry.Backend.parse("mlx").?);
    try std.testing.expectEqual(registry.Backend.hip, registry.Backend.parse("rocm").?);
    try std.testing.expect(registry.Backend.parse("vulkan") == null);
}

pub const sample_fp: fingerprint.Fingerprint = .{
    .backend = "cuda",
    .device = "NVIDIA GeForce RTX 5090",
    .arch = "sm_120",
    .memory_tier_gib = 32,
    .driver = "580.95.05",
    .engine = "1.4.0",
    .model_type = "qwen3_5",
    .model_format = "modelopt",
    .model_id = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
};

test "tune fingerprint: the id is stable, covers every field and a mismatch names device, engine or model" {
    const id = fingerprint.id(sample_fp);
    try std.testing.expectEqualStrings(&id, &fingerprint.id(sample_fp));
    try fingerprint.validate(sample_fp);
    try std.testing.expect(fingerprint.mismatch(sample_fp, sample_fp) == null);
    const Case = struct { fp: fingerprint.Fingerprint, part: fingerprint.Part };
    var cases = [_]Case{
        .{ .fp = sample_fp, .part = .device },
        .{ .fp = sample_fp, .part = .device },
        .{ .fp = sample_fp, .part = .device },
        .{ .fp = sample_fp, .part = .device },
        .{ .fp = sample_fp, .part = .device },
        .{ .fp = sample_fp, .part = .engine },
        .{ .fp = sample_fp, .part = .model },
        .{ .fp = sample_fp, .part = .model },
        .{ .fp = sample_fp, .part = .model },
    };
    cases[0].fp.backend = "hip";
    cases[1].fp.device = "NVIDIA GeForce RTX 4090";
    cases[2].fp.arch = "sm_89";
    cases[3].fp.memory_tier_gib = 16;
    cases[4].fp.driver = "580.95.06";
    cases[5].fp.engine = "1.4.1";
    cases[6].fp.model_type = "qwen3_5_moe";
    cases[7].fp.model_format = "nvfp4";
    cases[8].fp.model_id = "1123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    for (cases) |c| {
        try std.testing.expectEqual(c.part, fingerprint.mismatch(sample_fp, c.fp).?);
        try std.testing.expect(!std.mem.eql(u8, &id, &fingerprint.id(c.fp)));
    }
    // a boundary moved between fields changes the id: lengths are hashed with the bytes
    var shifted = sample_fp;
    shifted.device = "NVIDIA GeForce RTX 509";
    shifted.arch = "0sm_120";
    try std.testing.expect(!std.mem.eql(u8, &id, &fingerprint.id(shifted)));
}

test "tune fingerprint: empty, control-character and oversized fields are refused; memory tiers are powers of two" {
    var fp = sample_fp;
    fp.driver = "";
    try std.testing.expectError(error.InvalidFingerprint, fingerprint.validate(fp));
    fp.driver = "580\n95";
    try std.testing.expectError(error.InvalidFingerprint, fingerprint.validate(fp));
    const long: [fingerprint.max_field_len + 1]u8 = @splat('x');
    fp.driver = &long;
    try std.testing.expectError(error.InvalidFingerprint, fingerprint.validate(fp));
    const gib: u64 = 1 << 30;
    try std.testing.expectEqual(@as(u32, 0), fingerprint.memoryTier(0));
    try std.testing.expectEqual(@as(u32, 1), fingerprint.memoryTier(gib));
    try std.testing.expectEqual(@as(u32, 16), fingerprint.memoryTier(24 * gib));
    try std.testing.expectEqual(@as(u32, 32), fingerprint.memoryTier(32 * gib - (1 << 20)));
    try std.testing.expectEqual(@as(u32, 64), fingerprint.memoryTier(96 * gib));
    try std.testing.expectEqual(@as(u32, 128), fingerprint.memoryTier(128 * gib));
}

test "tune fingerprint: a checkpoint's identity follows every file it holds, its format the config" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen3_5\",\"quantization_config\":{\"quant_method\":\"modelopt\"}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001.safetensors", .data = "abcd" });
    try tmp.dir.writeFile(io, .{ .sub_path = "README.md", .data = "notes" });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const first = try fingerprint.modelIdentity(a, io, dir);
    defer a.free(first.format);
    try std.testing.expectEqualStrings("modelopt", first.format);
    const same = try fingerprint.modelIdentity(a, io, dir);
    defer a.free(same.format);
    try std.testing.expectEqualStrings(&first.id, &same.id);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001.safetensors", .data = "abcde" });
    const grown = try fingerprint.modelIdentity(a, io, dir);
    defer a.free(grown.format);
    try std.testing.expect(!std.mem.eql(u8, &first.id, &grown.id));
    const bf16 = try fingerprint.formatOf(a, "{\"torch_dtype\":\"bfloat16\"}");
    defer a.free(bf16);
    try std.testing.expectEqualStrings("bfloat16", bf16);
    const unknown = try fingerprint.formatOf(a, "not json");
    defer a.free(unknown);
    try std.testing.expectEqualStrings("unknown", unknown);
    const copy = try fingerprint.dupe(a, sample_fp);
    defer fingerprint.free(a, copy);
    try std.testing.expect(fingerprint.mismatch(copy, sample_fp) == null);
}
