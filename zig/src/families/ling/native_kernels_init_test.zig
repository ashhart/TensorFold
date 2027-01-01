//! Counting-fake host ownership tests for Bf16NaxPipes.load and initKernels partial-failure cleanup.
const std = @import("std");
const fake = @import("metal");
const init_mod = @import("native_kernels_init.zig");
const exl3_mod = @import("native_exl3.zig");
const fitq2_exec = @import("native_fitq2_exec.zig");

const FakeWindow = struct {
    scores: fake.Pipeline,
    weights: fake.Pipeline,
    sums: fake.Pipeline,

    pub fn deinit(w: *FakeWindow) void {
        inline for (.{ "scores", "weights", "sums" }) |f| @field(w, f).deinit();
    }
};

const FakeKernels = struct {
    rows_bf16: [4]fake.Pipeline,
    rows_f32: [4]fake.Pipeline,
    interleave: fake.Pipeline,
    rms_norm: fake.Pipeline,
    add2: fake.Pipeline,
    embed: fake.Pipeline,
    argmax: fake.Pipeline,
    kda: fake.Pipeline,
    kda_prefill_prep: fake.Pipeline,
    kda_prefill_scan: fake.Pipeline,
    kda_prefill_onorm: fake.Pipeline,
    kda_vsplit2_scan: fake.Pipeline,
    kda_dec_onorm: fake.Pipeline,
    bikda: fake.Pipeline,
    llada3_shortlist: fake.Pipeline,
    mla_cache: fake.Pipeline,
    mla_qlat: fake.Pipeline,
    mla_attend: fake.Pipeline,
    mla_merge: fake.Pipeline,
    mla_uv: fake.Pipeline,
    mla_rope_cache: fake.Pipeline,
    mla_rope_q: fake.Pipeline,
    mla_gate_expand: fake.Pipeline,
    ling_route: fake.Pipeline,
    swiglu: fake.Pipeline,
    mask_vocab: fake.Pipeline,
    fp8_dequant: fake.Pipeline,
    bf16_moe_gu: fake.Pipeline,
    bf16_moe_down_combine: fake.Pipeline,
    csa_update_keys: fake.Pipeline,
    csa_rope_q: fake.Pipeline,
    csa_score: fake.Pipeline,
    csa_topk: fake.Pipeline,
    mla_sparse_attend: fake.Pipeline,
    csa_window: FakeWindow,
    fp8_moe_gu: fake.Pipeline,
    fp8_moe_down: fake.Pipeline,
    fp8_moe_down_f32: fake.Pipeline,
    fp8_ep_merge: fake.Pipeline,
    fp8_moe_plan: fake.Pipeline,
    fp8_moe_reduce: fake.Pipeline,
    fp8_moe_reduce_f32: fake.Pipeline,
    fp8_moe_gu_nax: ?fake.Pipeline = null,
    fp8_moe_down_nax: ?fake.Pipeline = null,
    fp8_moe_gu_nax41: ?fake.Pipeline = null,
    fp8_moe_down_nax41: ?fake.Pipeline = null,
    add_rms_norm: fake.Pipeline,
    bf16_gemv: [5]fake.Pipeline,
    bf16_ksplit: [5]fake.Pipeline,
    bf16_gemv_f32: [5]fake.Pipeline,
    bf16_ksplit_f32: [5]fake.Pipeline,
    bf16_nax: ?init_mod.Bf16NaxPipes = null,
    bf16_moe_gu_nax: ?fake.Pipeline = null,
    bf16_moe_down_nax: ?fake.Pipeline = null,
    mla_qlat_nax: ?fake.Pipeline = null,
    sample_full: ?fake.Pipeline = null,
    exl3: exl3_mod.Pipes,
    fitq2: fitq2_exec.Pipes,
};

fn expectClean() !void {
    const t = std.testing;
    try t.expectEqual(@as(usize, 0), fake.live_pools);
    try t.expectEqual(@as(usize, 0), fake.live_libs);
    try t.expectEqual(@as(usize, 0), fake.live_pipes);
    try t.expectEqual(@as(usize, 0), fake.double_frees);
}

test "Bf16NaxPipes.load releases all previously loaded pipelines on every failure point" {
    const t = std.testing;
    fake.reset(false);
    try t.expect(init_mod.Bf16NaxPipes.load(.{}, true) == null);
    try expectClean();

    fake.reset(true);
    try t.expect(init_mod.Bf16NaxPipes.load(.{}, false) == null);
    try expectClean();

    fake.reset(true);
    fake.fail_lib_at = 0;
    try t.expect(init_mod.Bf16NaxPipes.load(.{}, true) == null);
    try expectClean();

    for (0..4) |k| {
        fake.reset(true);
        fake.fail_opt_at = k;
        try t.expect(init_mod.Bf16NaxPipes.load(.{}, true) == null);
        try expectClean();
    }

    fake.reset(true);
    var pipes = init_mod.Bf16NaxPipes.load(.{}, true).?;
    try t.expectEqual(@as(usize, 4), fake.live_pipes);
    pipes.deinit();
    try expectClean();
}

test "initKernels releases all previously loaded pipelines on every library or pipeline failure" {
    const t = std.testing;
    for ([_]bool{ false, true }) |metal4| {
        fake.reset(metal4);
        var full = try init_mod.initKernels(FakeKernels, t.allocator, .{}, metal4);
        const total_pipes = fake.pipe_calls;
        const mandatory_libs: usize = 13;
        try t.expect(total_pipes > 0);
        try t.expectEqual(@as(usize, 0), fake.live_libs);
        try t.expectEqual(@as(usize, 0), fake.live_pools);
        init_mod.deinitKernels(&full);
        try expectClean();

        for (0..mandatory_libs) |lib_fail| {
            fake.reset(metal4);
            fake.fail_lib_at = lib_fail;
            try t.expectError(error.LibraryFailed, init_mod.initKernels(FakeKernels, t.allocator, .{}, metal4));
            try expectClean();
        }

        for (0..total_pipes) |pipe_fail| {
            fake.reset(metal4);
            fake.fail_pipe_at = pipe_fail;
            try t.expectError(error.PipelineFailed, init_mod.initKernels(FakeKernels, t.allocator, .{}, metal4));
            try expectClean();
        }
    }
}

const nax41_env = "TF_METAL_FP8_NAX41";

/// Sets or clears TF_METAL_FP8_NAX41 in this process for the next load.
pub fn setNax41(raw: ?[:0]const u8) !void {
    const env = @import("sys").env;
    const rc = if (raw) |v| env.setenv(nax41_env, v.ptr, 1) else env.unsetenv(nax41_env);
    try std.testing.expectEqual(@as(c_int, 0), rc);
}

/// Malformed TF_METAL_FP8_NAX41 texts refused before loading (Windows _putenv_s deletes empty vars).
pub const nax41_refused = if (@import("builtin").os.tag == .windows)
    [_][:0]const u8{ " ", "true", "on", "2", " 1", "01" }
else
    [_][:0]const u8{ "", " ", "true", "on", "2", " 1", "01" };

test "TF_METAL_FP8_NAX41: Ling FP8 MoE loads its nax41 pipelines only when it is exactly 1" {
    const t = std.testing;
    defer setNax41(null) catch {};
    for ([_]?[:0]const u8{ null, "0", "1" }) |raw| for ([_]bool{ false, true }) |metal4| {
        try setNax41(raw);
        fake.reset(true);
        var k = try init_mod.initKernels(FakeKernels, t.allocator, .{}, metal4);
        const want41 = metal4 and raw != null and raw.?[0] == '1';
        try t.expectEqual(metal4, k.fp8_moe_gu_nax != null and k.fp8_moe_down_nax != null);
        try t.expectEqual(want41, k.fp8_moe_gu_nax41 != null);
        try t.expectEqual(want41, k.fp8_moe_down_nax41 != null);
        init_mod.deinitKernels(&k);
        try expectClean();
    };
    for (nax41_refused) |bad| {
        try setNax41(bad);
        fake.reset(true);
        try t.expectError(error.InvalidEnvironment, init_mod.initKernels(FakeKernels, t.allocator, .{}, true));
        try t.expectEqual(@as(usize, 0), fake.lib_calls);
        try expectClean();
    }
}
