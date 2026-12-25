//! Unit tests for `tensorfold exl3 quant|inspect` argument parsing, skip filters, and aux file promotion.
const std = @import("std");
const core = @import("core");
const st = core.safetensors;
const format = core.exl3_format;
const eq = @import("exl3_quant.zig");
const exec = @import("exl3_quant_exec.zig");

const gate_up_info: eq.StackedExpertInfo = .{ .base = "layers.0.mlp.experts", .proj = "gate_up_proj", .split_gate_up = true };
const gate_up_slices = [_][]const u8{
    "layers.0.mlp.experts.0.gate_proj", "layers.0.mlp.experts.0.up_proj",
    "layers.0.mlp.experts.1.gate_proj", "layers.0.mlp.experts.1.up_proj",
};
const SliceHessians = [gate_up_slices.len]?f32;

/// First weight and first Hessian entry the mock engine received for a slice; `h` is null without a Hessian.
const Used = struct { w: f32 = 0.0, h: ?f32 = null };

const MockEq = struct {
    pub const params = struct {
        pub const Width = struct { halves: u16 };
        pub const Options = struct {
            width: Width,
            codebook: format.Codebook,
            seed: u64,
            out_scales: bool,
            refit_svh: bool,
            damp: f64,
            workspace_mib: u32,
            fast_sram: bool,
            refine_pass: bool,
            suh_alpha: f32,
            per_group_g: bool,
            intra_tile_weights: bool,
            block_actorder: bool,
        };
    };

    pub const Layer = struct {
        buf: []u8,
        used: Used = .{},
        stats: struct { snr_db: f64 = 25.0, data_free: bool = false } = .{},

        pub fn deinit(self: *Layer, a: std.mem.Allocator) void {
            a.free(self.buf);
        }
    };

    pub const Prepared = struct {
        buf: []u8,
        h: ?f32 = null,

        pub fn deinit(self: *Prepared, a: std.mem.Allocator) void {
            a.free(self.buf);
        }
    };

    pub const Quantizer = struct {
        prepared: usize = 0,
        own_batches: usize = 0,

        pub fn quantizeLayerWithDeqF32(
            _: *Quantizer,
            a: std.mem.Allocator,
            w: []const f32,
            _: usize,
            _: usize,
            h32: ?[]const f32,
            _: params.Options,
            _: ?[]f32,
        ) !Layer {
            return .{ .buf = try a.alloc(u8, 4), .used = .{ .w = w[0], .h = if (h32) |h| h[0] else null } };
        }
    };

    pub const safetensors_writer = struct {
        pub const ShardWriter = struct {
            added: usize = 0,
            used: [gate_up_slices.len]?Used = @splat(null),

            pub fn addQuantizedLayer(self: *ShardWriter, prefix: []const u8, layer: anytype, _: ?[]const f16) !void {
                for (gate_up_slices, &self.used) |name, *slot| {
                    if (std.mem.eql(u8, name, prefix)) slot.* = layer.used;
                }
                self.added += 1;
            }
        };
    };

    pub const metal_prepared = struct {
        pub fn prepareHessian(
            q: *Quantizer,
            a: std.mem.Allocator,
            _: ?[]const f64,
            h32: ?[]const f32,
            _: usize,
            _: []const f32,
            _: usize,
            _: params.Options,
        ) !Prepared {
            q.prepared += 1;
            return .{ .buf = try a.alloc(u8, 4), .h = if (h32) |h| h[0] else null };
        }
    };

    pub const metal_batch = struct {
        fn makeLayers(a: std.mem.Allocator, w_views: []const []const f32, prep: ?*const Prepared, hs: ?[]const []const f32) ![]Layer {
            const layers = try a.alloc(Layer, w_views.len);
            var built: usize = 0;
            errdefer {
                for (layers[0..built]) |*l| l.deinit(a);
                a.free(layers);
            }
            for (w_views, 0..) |w, i| {
                const h: ?f32 = if (prep) |p| p.h else if (hs) |own| own[i][0] else null;
                layers[i] = .{ .buf = try a.alloc(u8, 4), .used = .{ .w = w[0], .h = h } };
                built += 1;
            }
            return layers;
        }

        pub fn quantizeBatchWithPrepared(
            _: *Quantizer,
            a: std.mem.Allocator,
            prep: *const Prepared,
            w_views: []const []const f32,
            _: usize,
            _: params.Options,
            _: ?[]const ?[]f32,
        ) ![]Layer {
            return makeLayers(a, w_views, prep, null);
        }

        pub fn quantizeBatchWithHessians(
            q: *Quantizer,
            a: std.mem.Allocator,
            w_views: []const []const f32,
            hs: ?[]const []const f32,
            _: usize,
            _: usize,
            _: params.Options,
            _: ?[]const ?[]f32,
        ) ![]Layer {
            q.own_batches += 1;
            return makeLayers(a, w_views, null, hs);
        }
    };
};

fn runStackedAllocSweep(info: eq.StackedExpertInfo, t: st.Tensor, hess_dir: ?[]const u8, want_layers: usize) !void {
    const io = std.testing.io;
    var fail_index: usize = 0;
    while (fail_index < 512) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_index });
        var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
        defer out.deinit();
        var quantizer: MockEq.Quantizer = .{};
        var writer: MockEq.safetensors_writer.ShardWriter = .{};
        var q_count: usize = 0;
        var snr_sum: f64 = 0.0;
        const opts: eq.Options = .{ .batch_experts = 2 };
        if (exec.quantizeStackedExperts(MockEq, failing.allocator(), io, &out.writer, &quantizer, &writer, info, t, 8, hess_dir, opts, &q_count, &snr_sum)) |_| {
            try std.testing.expectEqual(want_layers, q_count);
            try std.testing.expectEqual(want_layers, writer.added);
            try std.testing.expect(fail_index > 0);
            return;
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
        }
    }
    return error.TestUnexpectedResult;
}

test "parseArgs validates exl3 quant, expert-bits, and inspect subcommands" {
    const q = eq.parseArgs(&.{ "quant", "m", "--out", "/tmp/o", "--bits", "3.5", "--expert-bits", "2.5", "--max-experts", "2", "--codebook", "mul1", "--fast", "--no-refit" }) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(eq.Mode.quant, q.mode);
    try std.testing.expectEqual(@as(u16, 7), q.halves);
    try std.testing.expectEqual(@as(?u16, 5), q.expert_halves);
    try std.testing.expectEqual(@as(?usize, 2), q.max_experts);
    try std.testing.expectEqual(format.Codebook.mul1, q.codebook);
    try std.testing.expect(q.fast_sram and !q.refit_svh);
    try std.testing.expect(eq.parseArgs(&.{ "quant", "m", "--out", "d", "--bits", "4", "--expert-bits", "2.5", "--codebook", "mcg" }) == null);
    const ins = eq.parseArgs(&.{ "inspect", "some-dir" }) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(eq.Mode.inspect, ins.mode);
}

test "parseArgs supports v3 algorithmic and batch flags" {
    const q = eq.parseArgs(&.{
        "quant",         "m",                    "--out",            "/tmp/o",          "--bits", "4", "--suh-alpha", "0.125", "--refine-pass",
        "--per-group-g", "--intra-tile-weights", "--block-actorder", "--batch-experts", "16",
    }) orelse return error.TestUnexpectedResult;
    try std.testing.expectApproxEqAbs(@as(f32, 0.125), q.suh_alpha, 1e-6);
    try std.testing.expect(q.refine_pass and q.per_group_g and q.intra_tile_weights and q.block_actorder);
    try std.testing.expectEqual(@as(usize, 16), q.batch_experts);
    try std.testing.expect(eq.parseArgs(&.{ "quant", "m", "--out", "/tmp/o", "--suh-alpha", "0.9" }) == null);
    try std.testing.expect(eq.parseArgs(&.{ "quant", "m", "--out", "/tmp/o", "--batch-experts", "0" }) == null);
}

test "Qwen4 skip filters, min_dim=64, and stacked 3D MoE expert detection" {
    const t2d: st.Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ 128, 128, 1, 1, 1 }, .bytes = &.{} };
    const t_small: st.Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ 32, 128, 1, 1, 1 }, .bytes = &.{} };
    try std.testing.expect(eq.shouldQuantize("model.layers.0.mlp.gate_proj.weight", t2d));
    try std.testing.expect(eq.shouldQuantize("model.layers.0.linear_attn.in_proj_z.weight", t2d));
    try std.testing.expect(!eq.shouldQuantize("model.layers.0.self_attn.q_proj.weight", t_small));
    for ([_][]const u8{
        "model.layers.0.mlp.gate.weight",
        "model.layers.0.mlp.shared_expert_gate.weight",
        "model.layers.0.hyper_connection.weight",
        "model.layers.0.block_inject_weight.weight",
        "model.layers.0.input_mix_weight.weight",
        "model.layers.0.linear_attn.in_proj_a.weight",
        "model.layers.0.linear_attn.in_proj_b.weight",
        "model.layers.0.indexer.wq.weight",
        "model.ngram_embedding.weight",
        "output.weight",
    }) |skipped| try std.testing.expect(!eq.shouldQuantize(skipped, t2d));

    const t3d_gu: st.Tensor = .{ .dtype = .bf16, .rank = 3, .shape = .{ 4, 256, 128, 1, 1 }, .bytes = &.{} };
    const gu = eq.parseStackedExpert("model.layers.0.mlp.experts.gate_up_proj", t3d_gu) orelse return error.TestUnexpectedResult;
    try std.testing.expect(gu.split_gate_up);
    try std.testing.expectEqualStrings("model.layers.0.mlp.experts", gu.base);

    const t3d_dn: st.Tensor = .{ .dtype = .bf16, .rank = 3, .shape = .{ 4, 128, 128, 1, 1 }, .bytes = &.{} };
    const dn = eq.parseStackedExpert("model.layers.0.mlp.experts.down_proj.weight", t3d_dn) orelse return error.TestUnexpectedResult;
    try std.testing.expect(!dn.split_gate_up);
    try std.testing.expectEqualStrings("down_proj", dn.proj);
}

test "copyAuxFiles promotes missing tokenizer-compat files to root without clobbering root files" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(base);
    const src = try std.fs.path.join(a, &.{ base, "src" });
    defer a.free(src);
    const compat = try std.fs.path.join(a, &.{ src, "tokenizer-compat" });
    defer a.free(compat);
    const out = try std.fs.path.join(a, &.{ base, "out" });
    defer a.free(out);
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, compat);
    try cwd.createDirPath(io, out);
    const io_h = struct {
        fn put(alloc: std.mem.Allocator, io_in: std.Io, dir: []const u8, name: []const u8, body: []const u8) !void {
            const p = try std.fs.path.join(alloc, &.{ dir, name });
            defer alloc.free(p);
            try std.Io.Dir.cwd().writeFile(io_in, .{ .sub_path = p, .data = body });
        }
        fn get(alloc: std.mem.Allocator, io_in: std.Io, dir: []const u8, name: []const u8) ![]u8 {
            const p = try std.fs.path.join(alloc, &.{ dir, name });
            defer alloc.free(p);
            return std.Io.Dir.cwd().readFileAlloc(io_in, p, alloc, .limited(1024));
        }
    };
    try io_h.put(a, io, src, "tokenizer_config.json", "root-cfg");
    try io_h.put(a, io, compat, "tokenizer_config.json", "compat-cfg");
    try io_h.put(a, io, compat, "tokenizer.json", "compat-tok");
    try io_h.put(a, io, compat, "chat_template.jinja", "compat-tpl");
    eq.copyAuxFiles(a, io, src, out);

    const got_cfg = try io_h.get(a, io, out, "tokenizer_config.json");
    defer a.free(got_cfg);
    const got_tok = try io_h.get(a, io, out, "tokenizer.json");
    defer a.free(got_tok);
    const got_tpl = try io_h.get(a, io, out, "chat_template.jinja");
    defer a.free(got_tpl);
    const out_compat = try std.fs.path.join(a, &.{ out, "tokenizer-compat" });
    defer a.free(out_compat);
    const got_sub = try io_h.get(a, io, out_compat, "tokenizer_config.json");
    defer a.free(got_sub);
    try std.testing.expectEqualStrings("root-cfg", got_cfg);
    try std.testing.expectEqualStrings("compat-tok", got_tok);
    try std.testing.expectEqualStrings("compat-tpl", got_tpl);
    try std.testing.expectEqualStrings("compat-cfg", got_sub);
}

test "quantizeStackedExperts split gate/up batch arm cleans up cleanly on every allocation failure" {
    const bytes: [2 * 4 * 2 * 2]u8 = @splat(0);
    const t: st.Tensor = .{ .dtype = .bf16, .rank = 3, .shape = .{ 2, 4, 2, 1, 1 }, .bytes = &bytes };
    const info: eq.StackedExpertInfo = .{ .base = "layers.0.mlp.experts", .proj = "gate_up_proj", .split_gate_up = true };
    try runStackedAllocSweep(info, t, null, 4);
}

test "quantizeStackedExperts non-split batch arm cleans up cleanly on every allocation failure" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const bytes: [2 * 2 * 2 * 2]u8 = @splat(0);
    const t: st.Tensor = .{ .dtype = .bf16, .rank = 3, .shape = .{ 2, 2, 2, 1, 1 }, .bytes = &bytes };
    const info: eq.StackedExpertInfo = .{ .base = "layers.0.mlp.experts", .proj = "down_proj", .split_gate_up = false };
    try runStackedAllocSweep(info, t, null, 2);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    var raw: [20 + 16]u8 = undefined;
    @memcpy(raw[0..8], "TFEXL3H1");
    std.mem.writeInt(u32, raw[8..12], 2, .little);
    std.mem.writeInt(u64, raw[12..20], 4, .little);
    for ([4]f32{ 1.0, 0.0, 0.0, 1.0 }, 0..) |v, i| std.mem.writeInt(u32, raw[20 + i * 4 ..][0..4], @bitCast(v), .little);
    for ([2][]const u8{ "layers.0.mlp.experts.0.down_proj.h.bin", "layers.0.mlp.experts.1.down_proj.h.bin" }) |name| {
        const p = try std.fs.path.join(a, &.{ dir, name });
        defer a.free(p);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = p, .data = &raw });
    }
    try runStackedAllocSweep(info, t, dir, 2);
}

/// Writes the 2x2 Hessian diag(v, v) that `name` loads from `dir`.
fn putHessian(dir: []const u8, name: []const u8, v: f32) !void {
    const a = std.testing.allocator;
    var raw: [20 + 16]u8 = undefined;
    @memcpy(raw[0..8], "TFEXL3H1");
    std.mem.writeInt(u32, raw[8..12], 2, .little);
    std.mem.writeInt(u64, raw[12..20], 4, .little);
    for ([4]f32{ v, 0.0, 0.0, v }, 0..) |x, i| std.mem.writeInt(u32, raw[20 + i * 4 ..][0..4], @bitCast(x), .little);
    const path = try std.fmt.allocPrint(a, "{s}/{s}.h.bin", .{ dir, name });
    defer a.free(path);
    try std.Io.Dir.cwd().writeFile(std.testing.io, .{ .sub_path = path, .data = &raw });
}

const GateUpRun = struct { h: SliceHessians = @splat(null), prepared: usize, own_batches: usize };

/// Quantizes a two-expert gate/up stack whose slice `i` holds `i + 1`, with `stack` and `own` Hessian files.
fn runGateUp(batch: usize, stack: ?f32, own: SliceHessians) !GateUpRun {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    if (stack) |v| try putHessian(dir, "layers.0.mlp.experts.gate_up_proj", v);
    for (gate_up_slices, own) |name, h| if (h) |v| try putHessian(dir, name, v);

    var weights: [16]f32 = undefined;
    for (&weights, 0..) |*w, i| w.* = @floatFromInt(i / 4 + 1);
    const t: st.Tensor = .{ .dtype = .f32, .rank = 3, .shape = .{ 2, 4, 2, 1, 1 }, .bytes = std.mem.sliceAsBytes(&weights) };
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    var quantizer: MockEq.Quantizer = .{};
    var writer: MockEq.safetensors_writer.ShardWriter = .{};
    var q_count: usize = 0;
    var snr_sum: f64 = 0.0;
    const opts: eq.Options = .{ .batch_experts = batch };
    try exec.quantizeStackedExperts(MockEq, a, io, &out.writer, &quantizer, &writer, gate_up_info, t, 8, dir, opts, &q_count, &snr_sum);

    try std.testing.expectEqual(gate_up_slices.len, q_count);
    var got: GateUpRun = .{ .prepared = quantizer.prepared, .own_batches = quantizer.own_batches };
    for (writer.used, &got.h, 1..) |slot, *h, weight| {
        const used = slot orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(@as(f32, @floatFromInt(weight)), used.w);
        h.* = used.h;
    }
    return got;
}

fn expectSliceHessians(want: SliceHessians, got: SliceHessians) !void {
    for (want, got) |w, g| try std.testing.expectEqual(w, g);
}

test "quantizeStackedExperts gives every gate/up slice its own Hessian when files differ or are missing" {
    for ([_]SliceHessians{
        .{ 1.0, 1.0, 2.0, 3.0 },
        .{ 1.0, 1.0, 2.0, null },
        .{ 1.0, null, null, null },
        .{ null, 1.0, 1.0, 1.0 },
    }) |own| {
        for ([_]usize{ 1, 2, 4 }) |batch| {
            const got = try runGateUp(batch, null, own);
            try expectSliceHessians(own, got.h);
            try std.testing.expectEqual(@as(usize, 0), got.prepared);
        }
    }
    const batched = try runGateUp(2, null, .{ 1.0, 1.0, 2.0, 3.0 });
    try std.testing.expectEqual(@as(usize, 2), batched.own_batches);
}

test "quantizeStackedExperts still prepares one Hessian for a gate_up_proj file, matching slices or a data-free batch" {
    const same: SliceHessians = .{ 1.0, 1.0, 1.0, 1.0 };
    const none: SliceHessians = .{ null, null, null, null };
    for ([_]usize{ 1, 2, 4 }) |batch| {
        const stack = try runGateUp(batch, 5.0, .{ 1.0, 1.0, 2.0, 3.0 });
        try expectSliceHessians(.{ 5.0, 5.0, 5.0, 5.0 }, stack.h);
        try std.testing.expectEqual(@as(usize, 1), stack.prepared);
        const matching = try runGateUp(batch, null, same);
        try expectSliceHessians(same, matching.h);
        try std.testing.expectEqual(@as(usize, 1), matching.prepared);
        const data_free = try runGateUp(batch, null, none);
        try expectSliceHessians(none, data_free.h);
        try std.testing.expectEqual(@as(usize, if (batch > 1) 1 else 0), data_free.prepared);
    }
}

test "quantizeStackedExperts gate/up Hessian lookup cleans up cleanly on every allocation failure" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir);
    const bytes: [2 * 4 * 2 * 2]u8 = @splat(0);
    const t: st.Tensor = .{ .dtype = .bf16, .rank = 3, .shape = .{ 2, 4, 2, 1, 1 }, .bytes = &bytes };
    for ([_]SliceHessians{ .{ 1.0, 1.0, 2.0, null }, .{ 1.0, 1.0, 1.0, 1.0 } }) |own| {
        for (gate_up_slices, own) |name, h| if (h) |v| try putHessian(dir, name, v);
        try runStackedAllocSweep(gate_up_info, t, dir, 4);
    }
}
