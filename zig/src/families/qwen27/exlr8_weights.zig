//! The release's selected matrices, raw norms, vocabulary and BF16 MTP head, placed without re-quantization.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const schema = @import("qwen_exlr8").plan;
pub const Reader = @import("qwen_exlr8").Reader(core.exlr8);
const wts = @import("gpu_weights.zig");
const projection = @import("projection.zig");
const xp = core.exlr8_projection;
const B = struct {
    w: *wts.Weights,
    device: mtl.Device,
    reader: *Reader,
    why: schema.Problem = .{},
    fn upload(b: *B, bytes: []const u8) !mtl.Buffer {
        const buf = try b.device.buffer(@max(bytes.len, 4), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        errdefer buf.deinit();
        @memcpy(buf.slice(u8, bytes.len), bytes);
        try b.w.owned.append(b.w.allocator, buf);
        return buf;
    }
    fn tensor(b: *B, name: []const u8) !wts.Tensor {
        const t = try b.reader.tensor(try b.reader.entry(name, &b.why));
        return .{ .buffer = try b.upload(t.bytes), .offset = 0, .bytes = t.bytes.len, .dtype = t.dtype, .rank = t.rank, .shape = t.shape };
    }
    fn matrix(b: *B, name: []const u8) !projection.Linear {
        const ent = try b.reader.entry(name, &b.why);
        const n: u32 = @intCast(ent.shape[0]);
        const k: u32 = @intCast(ent.shape[1]);
        if (!ent.matrix()) {
            const t = try b.tensor(name);
            return .{ .words = .{ .buffer = t.buffer }, .pairs = .{ .buffer = t.buffer }, .n = n, .k = k, .tile = 32, .slices = 1, .exlr8 = .{ .bf16 = .{ .buf = t.buffer, .n = n, .k = k } } };
        }
        var p = core.exlr8.pack.Pack.init(b.w.allocator);
        defer p.deinit();
        const packed_linear = try p.linear(try b.reader.matrix(ent, &b.why), .{ 0, n }, .{ 0, k });
        if (packed_linear == .rows) {
            const groups = try core.exlr8.job.denseGroups(b.w.allocator, p.dense_jobs.items);
            defer b.w.allocator.free(groups);
            const tables: core.exlr8_dense_gpu.Tables = .{ .weights = try b.upload(p.bytes.items), .jobs = try b.upload(std.mem.sliceAsBytes(p.dense_jobs.items)), .groups = try b.upload(std.mem.sliceAsBytes(groups)), .count = groups.len };
            return .{ .words = .{ .buffer = tables.weights }, .pairs = .{ .buffer = tables.weights }, .n = n, .k = k, .tile = 32, .slices = 1, .exlr8 = .{ .rows = .{ .tables = tables, .n = n, .k = k } } };
        }
        const t = packed_linear.trellis;
        const tables: xp.Tables = .{ .weights = try b.upload(p.bytes.items), .bases = try b.upload(std.mem.sliceAsBytes(p.bases.items)), .halves = try b.upload(std.mem.sliceAsBytes(p.halves.items)), .signs = try b.upload(std.mem.sliceAsBytes(p.signs.items)), .jobs = try b.upload(std.mem.sliceAsBytes(p.jobs.items)), .count = t.jobs.hi - t.jobs.lo, .jobs_off = t.jobs.lo * @sizeOf(core.exlr8.job.Job), .blocks = k / 128, .sets = 0 };
        return .{ .words = .{ .buffer = tables.weights }, .pairs = .{ .buffer = tables.halves }, .n = n, .k = k, .tile = 32, .slices = 1, .exlr8 = .{ .trellis = .{ .layout = t, .tables = tables } } };
    }
    fn named(b: *B, prefix: []const u8, suffix: []const u8, comptime T: type) !T {
        const name = try std.mem.concat(b.w.allocator, u8, &.{ prefix, suffix });
        defer b.w.allocator.free(name);
        return if (T == projection.Linear) b.matrix(name) else b.tensor(name);
    }
    fn fused(b: *B, prefix: []const u8, names: []const []const u8) !projection.Linear {
        const runs = try b.w.allocator.alloc(projection.Run, names.len);
        errdefer b.w.allocator.free(runs);
        var n: u32 = 0;
        for (names, runs) |name, *r| {
            r.* = .{ .linear = try b.named(prefix, name, projection.Linear), .first = n };
            n += r.linear.n;
        }
        try b.w.runs.append(b.w.allocator, runs);
        var result = runs[0].linear;
        result.exlr8 = null;
        result.n = n;
        result.runs = runs;
        return result;
    }
    fn layer(b: *B, prefix: []const u8, attention: bool) !wts.Layer {
        return .{ .norm = try b.named(prefix, "input_layernorm.weight", wts.Tensor), .post_norm = try b.named(prefix, "post_attention_layernorm.weight", wts.Tensor), .gu = try b.fused(prefix, &.{ "mlp.gate_proj.weight", "mlp.up_proj.weight" }), .down = try b.named(prefix, "mlp.down_proj.weight", projection.Linear), .mixer = if (attention) .{ .attention = .{ .q = try b.named(prefix, "self_attn.q_proj.weight", projection.Linear), .kv = try b.fused(prefix, &.{ "self_attn.k_proj.weight", "self_attn.v_proj.weight" }), .out = try b.named(prefix, "self_attn.o_proj.weight", projection.Linear), .q_norm = try b.named(prefix, "self_attn.q_norm.weight", wts.Tensor), .k_norm = try b.named(prefix, "self_attn.k_norm.weight", wts.Tensor) } } else .{ .linear = .{ .qkv = try b.named(prefix, "linear_attn.in_proj_qkv.weight", projection.Linear), .zba = try b.fused(prefix, &.{ "linear_attn.in_proj_z.weight", "linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight" }), .out = try b.named(prefix, "linear_attn.out_proj.weight", projection.Linear), .conv = try b.named(prefix, "linear_attn.conv1d.weight", wts.Tensor), .a_log = try b.named(prefix, "linear_attn.A_log", wts.Tensor), .dt = try b.named(prefix, "linear_attn.dt_bias", wts.Tensor), .norm = try b.named(prefix, "linear_attn.norm.weight", wts.Tensor) } } };
    }
};
pub fn load(a: std.mem.Allocator, device: mtl.Device, reader: *Reader) !wts.Weights {
    var w: wts.Weights = .{ .allocator = a, .layers = try a.alloc(wts.Layer, reader.plan.dims.layers), .embed = undefined, .norm = undefined, .head = undefined, .exlr8 = true };
    errdefer w.deinit();
    var b: B = .{ .w = &w, .device = device, .reader = reader };
    for (w.layers, 0..) |*l, id| {
        var buf: [64]u8 = undefined;
        l.* = try b.layer(try std.fmt.bufPrint(&buf, "model.layers.{d}.", .{id}), (id + 1) % 4 == 0);
    }
    w.embed_bf16 = try b.tensor("model.embed_tokens.weight");
    w.embed = .{ .weight = w.embed_bf16.?, .scales = w.embed_bf16.?, .biases = w.embed_bf16.?, .bits = 16, .group = 0 };
    w.norm = try b.tensor("model.norm.weight");
    w.head = try b.matrix("lm_head.weight");
    if (!reader.plan.dims.text_only) w.mtp = .{ .norm_embed = try b.tensor("mtp.pre_fc_norm_embedding.weight"), .norm_hidden = try b.tensor("mtp.pre_fc_norm_hidden.weight"), .fc = try b.matrix("mtp.fc.weight"), .layer = try b.layer("mtp.layers.0.", true), .norm = try b.tensor("mtp.norm.weight") };
    return w;
}

/// The top-level shards a load maps: none for a release, whose files the reader keeps under dense/.
pub fn shardFiles(a: std.mem.Allocator, io: std.Io, dir: []const u8, release: bool) ![][:0]u8 {
    return if (release) try a.alloc([:0]u8, 0) else core.checkpoint_host.shardFiles(a, io, dir);
}

pub const releases = @import("qwen_exlr8").shapes;
pub fn admit(c: @import("config.zig").Config, ranks: u32) !void {
    return admitRelease(c, ranks, releases.qwen27);
}

/// The release's text geometry: query heads carry the output gate, linear heads 128 wide with 16 key heads.
pub fn admitRelease(c: @import("config.zig").Config, ranks: u32, d: schema.Dims) !void {
    if (ranks != 1) return error.QwenExlr8TensorParallel;
    if (c.looped or c.hidden != d.hidden or c.intermediate != d.intermediate or c.layers != d.layers or c.vocab != 248320 or c.heads != d.q / 512 or c.kv_heads != 4 or c.head_dim != 256 or c.k_heads != (d.qkv - d.z) / 256 or c.v_heads != d.linear_heads or c.dk != 128 or c.dv != 128 or c.conv_kernel != 4) return error.QwenExlr8Geometry;
    for (0..d.layers) |id| if ((c.kind(id) == .attention) != ((id + 1) % 4 == 0)) return error.QwenExlr8LayerPattern;
}

pub fn scaffold(a: std.mem.Allocator, c: @import("config.zig").Config) !@import("widths.zig").Widths {
    return @import("widths.zig").Widths.uniformAll(a, c.layers);
}
