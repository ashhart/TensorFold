//! Stable ownership for the CUDA projection cases collected by the complete contract runner.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const tiles = @import("contract_projection_tiles.zig");
const probes = @import("contract_weight_only.zig");
const fast = @import("contract_weight_only_fast.zig");
const hc = @import("contract_hc_activation.zig");
const pointwise = @import("contract_hc_pointwise.zig");
const gdn = @import("contract_qwen4_gdn.zig");
const ple = @import("contract_qwen4_ple.zig");
const dense = @import("contract_qwen4_dense.zig");
const hcn_k256 = @import("contract_qwen4_hcn.zig");
const m1_opt = @import("contract_qwen4_m1_opt.zig");
const utq_cuda = @import("contract_utq_cuda.zig");
const wide_opt = @import("contract_qwen4_wide_opt.zig");
const qsa_norm = @import("contract_qwen4_qsa_norm.zig");
const qsa_scores = @import("contract_qwen4_qsa_scores.zig");
const qsa_scores_paged = @import("contract_qwen4_qsa_scores_paged.zig");
const qsa_select = @import("contract_qwen4_qsa_select.zig");
const qsa_reuse = @import("contract_qwen4_qsa_reuse.zig");
const qsa_attn = @import("contract_qwen4_qsa_attn.zig");
pub const Suite = struct {
    pub fn create(a: std.mem.Allocator, gpu: check.Gpu, stream: cuda.Stream, out: *std.ArrayList(core.contract.gates.Kernel)) !*Suite {
        const self = try a.create(Suite);
        errdefer a.destroy(self);
        try self.open(a, gpu, stream, out);
        return self;
    }
    kernels: probes.Kernels,
    tile_cases: [tiles.count]tiles.Case = undefined,
    cases: [probes.count]probes.Case = undefined,
    hc_kernels: hc.Kernels,
    save_cases: [2]gdn.SaveCase = undefined,
    hc_cases: [hc.count]hc.Case = undefined,
    pointwise_kernels: pointwise.Kernels,
    pointwise_cases: [pointwise.count]pointwise.Case = undefined,
    greedy: cuda.Module,
    argmax_cases: [fast.argmax_count]fast.ArgmaxCase = undefined,
    tiles: @import("contract_qwen4_projection_tiles.zig").Set = .{},
    stream: cuda.Stream,
    exlr8_suite: ?*@import("contract_qwen4_exlr8.zig").Suite = null,
    moe_suite: ?*@import("contract_qwen4_moe.zig").Suite = null,
    gdn_suite: ?*gdn.Suite = null,
    ple_suite: ?*ple.Suite = null,
    dense_suite: ?*dense.Suite = null,
    hcn_suite: ?*hcn_k256.Suite = null,
    m1_opt_suite: ?*m1_opt.Suite = null,
    utq_suite: ?*utq_cuda.Suite = null,
    wide_opt_suite: ?*wide_opt.Suite = null,
    qsa_norm_suite: ?*qsa_norm.Suite = null,
    qsa_scores_suite: ?*qsa_scores.Suite = null,
    qsa_scores_paged_suite: ?*qsa_scores_paged.Suite = null,
    qsa_select_suite: ?*qsa_select.Suite = null,
    qsa_reuse_suite: ?*qsa_reuse.Suite = null,
    qsa_attn_suite: ?*qsa_attn.Suite = null,
    pub fn open(self: *Suite, a: std.mem.Allocator, gpu: check.Gpu, stream: cuda.Stream, out: *std.ArrayList(core.contract.gates.Kernel)) !void {
        const exlr8 = try @import("contract_qwen4_exlr8.zig").Suite.create(a, gpu, stream, out);
        errdefer exlr8.destroy(a);
        const moe = try @import("contract_qwen4_moe.zig").Suite.create(a, gpu, stream, out);
        errdefer moe.destroy(a);
        const native = try gdn.Suite.create(a, gpu, stream, out);
        errdefer native.destroy(a);
        const lexical = try ple.Suite.create(a, gpu, stream, out);
        errdefer lexical.destroy(a);
        const activation = try dense.Suite.create(a, gpu, stream, out);
        errdefer activation.destroy(a);
        const frontend = try qsa_norm.Suite.create(a, gpu, stream, out);
        errdefer frontend.destroy(a);
        const scores = try qsa_scores.Suite.create(a, gpu, stream, out);
        errdefer scores.destroy(a);
        const paged_scores = try qsa_scores_paged.Suite.create(a, gpu, stream, out);
        errdefer paged_scores.destroy(a);
        const selection = try qsa_select.Suite.create(a, gpu, stream, out);
        errdefer selection.destroy(a);
        const reuse = try qsa_reuse.Suite.create(a, gpu, stream, out);
        errdefer reuse.destroy(a);
        const attention = try qsa_attn.Suite.create(a, gpu, stream, out);
        errdefer attention.destroy(a);
        try self.openImages(a, gpu, stream, cuda.kernels.qwen4_projection, cuda.kernels.qwen4_hc, out);
        self.exlr8_suite = exlr8;
        self.moe_suite = moe;
        self.gdn_suite = native;
        self.ple_suite = lexical;
        self.dense_suite = activation;
        self.qsa_norm_suite = frontend;
        self.qsa_scores_suite = scores;
        self.qsa_scores_paged_suite = paged_scores;
        self.qsa_select_suite = selection;
        self.qsa_reuse_suite = reuse;
        self.qsa_attn_suite = attention;
    }
    pub fn openImages(self: *Suite, a: std.mem.Allocator, gpu: check.Gpu, stream: cuda.Stream, projection: []const u8, activation: []const u8, out: *std.ArrayList(core.contract.gates.Kernel)) !void {
        var weights = try probes.Kernels.loadWithOptions(gpu.d, projection, true, .{
            .fast = true,
            .fused_argmax = true,
        });
        errdefer weights.close(stream) catch {};
        var gates = try hc.Kernels.load(gpu.d, activation, true);
        errdefer gates.close(stream) catch {};
        var points = try pointwise.Kernels.load(gpu.d, activation, true);
        errdefer points.close(stream) catch {};
        var greedy = try cuda.Module.load(gpu.d, cuda.kernels.torch_argmax);
        errdefer greedy.unload();
        self.* = .{
            .kernels = weights,
            .hc_kernels = gates,
            .pointwise_kernels = points,
            .stream = stream,
            .greedy = greedy,
        };
        try tiles.collect(a, gpu, stream, &self.kernels, &self.tile_cases, out);
        try probes.collect(a, gpu, stream, &self.kernels, &self.cases, out);
        errdefer self.tiles.deinit();
        try self.tiles.collect(a, gpu, stream, &self.kernels, out);
        const pick = try self.greedy.function("tf_argmax_rows_i32_kernel");
        try fast.collect(a, gpu, stream, &self.kernels, pick, &self.argmax_cases, out);
        try hc.collect(a, gpu, stream, &self.hc_kernels, &self.hc_cases, out);
        try pointwise.collect(a, gpu, stream, &self.pointwise_kernels, &self.pointwise_cases, out);
        const save = try self.hc_kernels.module.function("tf_qwen4_gdn_save_conv");
        for (&self.save_cases, [_]@import("qwen4").family.gdn_contract.Control{ .production, .tail }) |*case, control| {
            case.* = .{ .a = a, .rig = .{ .gpu = gpu, .s = stream }, .backend = .{ .function = save }, .part = .conv, .control = control };
            try out.append(a, case.kernel());
        }
        self.hcn_suite = try hcn_k256.Suite.create(a, gpu, stream, &self.kernels, &self.hc_kernels, out);
        self.m1_opt_suite = try m1_opt.Suite.create(a, gpu, stream, &self.hc_kernels.module, &self.pointwise_kernels, pick, out);
        self.utq_suite = try utq_cuda.Suite.create(a, gpu, stream, out);
        self.wide_opt_suite = try wide_opt.Suite.create(a, gpu, stream, &self.hc_kernels.module, &self.pointwise_kernels, out);
    }
    /// A failed drain retains the heap owner, cases and module until device teardown.
    pub fn destroy(self: *Suite, a: std.mem.Allocator) void {
        self.stream.synchronize() catch return;
        for (&self.save_cases) |*case| case.deinit();
        if (self.wide_opt_suite) |ws| ws.destroy(a);
        if (self.utq_suite) |us| us.destroy(a);
        if (self.m1_opt_suite) |m1s| m1s.destroy(a);
        if (self.hcn_suite) |hcn| hcn.destroy(a);
        if (self.exlr8_suite) |s| s.destroy(a);
        if (self.moe_suite) |moe| moe.destroy(a);
        if (self.gdn_suite) |native| native.destroy(a);
        if (self.ple_suite) |lexical| lexical.destroy(a);
        if (self.dense_suite) |activation| activation.destroy(a);
        if (self.qsa_norm_suite) |frontend| frontend.destroy(a);
        if (self.qsa_scores_suite) |scores| scores.destroy(a);
        if (self.qsa_scores_paged_suite) |scores| scores.destroy(a);
        if (self.qsa_select_suite) |selection| selection.destroy(a);
        if (self.qsa_reuse_suite) |reuse| reuse.destroy(a);
        if (self.qsa_attn_suite) |attention| attention.destroy(a);
        for (&self.tile_cases) |*case| case.deinit();
        for (&self.cases) |*case| case.deinit();
        for (&self.hc_cases) |*case| case.deinit();
        for (&self.pointwise_cases) |*case| case.deinit();
        for (&self.argmax_cases) |*case| case.deinit();
        self.tiles.deinit();
        self.greedy.unload();
        self.pointwise_kernels.close(self.stream) catch return;
        self.hc_kernels.close(self.stream) catch return;
        self.kernels.close(self.stream) catch return;
        a.destroy(self);
    }
};

/// Exercise the EXL3 FP16 projection and FP32 expert combine through the common gates and live launch checks.
pub fn exl3(gpu: check.Gpu) !void {
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var kernels: std.ArrayList(core.contract.gates.Kernel) = .empty;
    defer kernels.deinit(gpu.gpa);
    const suite = try Suite.create(gpu.gpa, gpu, stream, &kernels);
    defer suite.destroy(gpu.gpa);
    const opts = try @import("contract_shard.zig").parse(gpu.gpa, &.{ "weight-only f16", "mix_exl3", "qwen4_projection tf_qwen4_projection" });
    defer opts.deinit(gpu.gpa);
    var start: i96 = undefined;
    var listed: usize = 0;
    const tally = try @import("contract_after.zig").gates(gpu, &kernels, opts, &start, &listed);
    try check.expect(listed == 10, "Qwen4 EXL3 expected two kernels and eight controls, registered {d}", .{listed});
    try @import("contract_finish.zig").run(gpu, opts, tally, listed, start);
}
