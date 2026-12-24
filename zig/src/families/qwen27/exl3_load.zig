//! Checkpoint inspection and weight loading for Qwen3.5 EXL3 models split out of exl3.zig.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const cp = core.checkpoint_metal;
const proj = core.exl3_projection;
const format = core.exl3_format;
const markers = core.exl3_load.markers;
const cfg = @import("config.zig");
const wts = @import("gpu_weights.zig");
const projection = @import("projection.zig");
const exl3 = @import("exl3.zig");
const moe_load = @import("exl3_moe_load.zig");
const Bf16Mat = exl3.Bf16Mat;
const Exl3Mat = exl3.Exl3Mat;
const Exl3Run = exl3.Exl3Run;
const ownBuffer = exl3.ownBuffer;

/// Prefixes kept resident when loading a Qwen3.5 EXL3 checkpoint (omits vision tower and MTP).
pub const prefixes = [_][]const u8{
    "model.language_model.",
    "language_model.",
    "model.layers.",
    "model.embed_tokens.",
    "model.norm.",
    "lm_head.",
};

/// Deferred tensors stay in shard files until loadWeights packs them into owned layouts without RAM duplication.
pub fn deferred(name: []const u8, size: usize) bool {
    return std.mem.indexOf(u8, name, ".mlp.experts.") != null or
        std.mem.indexOf(u8, name, ".mlp.shared_expert.") != null or
        wts.repacked(name, size);
}

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fff_ffff) > 0x7f80_0000) return @truncate((u >> 16) | 0x0040);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn checked(t: cp.Tensor, dtype: cp.DType, shape: []const usize) !cp.Tensor {
    if (t.dtype != dtype or t.rank != shape.len or !std.mem.eql(usize, t.shape[0..t.rank], shape)) return error.BadNativeTensor;
    return t;
}

fn checkedConv(t: cp.Tensor, n: usize, kernel: usize) !cp.Tensor {
    if (t.dtype != .bf16) return error.BadNativeTensor;
    const ok = (t.rank == 2 and t.shape[0] == n and t.shape[1] == kernel) or
        (t.rank == 3 and t.shape[0] == n and ((t.shape[1] == kernel and t.shape[2] == 1) or (t.shape[1] == 1 and t.shape[2] == kernel)));
    if (!ok) return error.BadNativeTensor;
    var out = t;
    out.rank = 3;
    out.shape = .{ n, kernel, 1, 1, 1 };
    return out;
}

fn decayLog(t: cp.Tensor, n: usize) !cp.Tensor {
    return checked(t, if (t.dtype == .f32) .f32 else .bf16, &.{n});
}

fn scalarBf16(a: std.mem.Allocator, device: mtl.Device, owned: *std.ArrayList(mtl.Buffer), t: cp.Tensor, n: usize) !cp.Tensor {
    if (t.rank != 1 or t.shape[0] != n) return error.BadNativeTensor;
    if (t.dtype == .bf16) return t;
    if (t.dtype != .f32 and t.dtype != .f16) return error.BadNativeTensor;
    const buf = try device.buffer(n * 2, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    try ownBuffer(a, owned, buf);
    const dst = buf.slice(u16, n);
    if (t.dtype == .f32) {
        for (t.host(f32)[0..n], dst) |v, *d| d.* = f32ToBf16(v);
    } else {
        for (t.host(f16)[0..n], dst) |v, *d| d.* = f32ToBf16(@floatCast(v));
    }
    return .{ .buffer = buf, .offset = 0, .bytes = n * 2, .dtype = .bf16, .shape = .{ n, 1, 1, 1, 1 }, .rank = 1 };
}

pub const TensorMeta = struct {
    dtype: cp.DType,
    shape: [core.safetensors.max_rank]usize,
    rank: usize,
    bytes: usize,
};

pub fn inspectMeta(ck: *const cp.Checkpoint, name: []const u8) !TensorMeta {
    if (ck.deferred.get(name)) |d| return .{ .dtype = d.dtype, .shape = d.shape, .rank = d.rank, .bytes = d.bytes };
    if (ck.tensors.get(name)) |t| return .{ .dtype = t.dtype, .shape = t.shape, .rank = t.rank, .bytes = t.bytes };
    return error.MissingTensor;
}

pub fn readBytesAny(ck: *const cp.Checkpoint, name: []const u8, dest: []u8) !void {
    if (ck.deferred.contains(name)) return ck.read(name, 0, dest);
    const t = try ck.get(name);
    if (dest.len != t.bytes) return error.ShortRead;
    @memcpy(dest, t.buffer.contents()[t.offset..][0..t.bytes]);
}

pub fn codebookOf(ta: std.mem.Allocator, ck: *const cp.Checkpoint, module: []const u8) !format.Codebook {
    var book: format.Codebook = .inst3;
    var seen = false;
    for (markers) |m| {
        const name = try std.mem.concat(ta, u8, &.{ module, ".", m.name });
        if (!ck.has(name)) continue;
        if (seen) return error.BadNativeTensor;
        const meta = try inspectMeta(ck, name);
        if (meta.dtype != .i32 or meta.bytes != 4) return error.BadNativeTensor;
        var raw: [4]u8 = undefined;
        try readBytesAny(ck, name, &raw);
        const val = std.mem.readInt(u32, &raw, .little);
        if (val != m.value) return error.BadNativeTensor;
        book = switch (m.codebook) {
            .inst3 => .inst3,
            .mcg => .mcg,
            .mul1 => .mul1,
        };
        seen = true;
    }
    return book;
}

pub fn loadBf16Mat(a: std.mem.Allocator, device: mtl.Device, ck: *const cp.Checkpoint, stage: *cp.Stage, owned: *std.ArrayList(mtl.Buffer), module: []const u8, n: usize, k: usize) !Bf16Mat {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ta = arena.allocator();
    const wname = try std.mem.concat(ta, u8, &.{ module, ".weight" });
    const resident = ck.tensors.contains(wname);
    var t: cp.Tensor = undefined;
    if (resident) {
        t = try ck.get(wname);
    } else {
        try stage.reserve(ck, &.{wname});
        t = try stage.read(ck, wname);
    }
    defer if (!resident) stage.reset();
    if (t.rank != 2 or t.shape[0] != n or t.shape[1] != k) return error.BadNativeTensor;
    if (t.dtype == .bf16 and resident and (t.offset & 15) == 0) {
        return .{ .weight = t.buffer, .offset = t.offset, .n = @intCast(n), .k = @intCast(k) };
    }
    const count = try std.math.mul(usize, n, k);
    const bytes = try std.math.mul(usize, count, 2);
    const buf = try device.buffer(bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    try ownBuffer(a, owned, buf);
    const dst = buf.slice(u16, count);
    switch (t.dtype) {
        .bf16 => @memcpy(dst, t.host(u16)[0..count]),
        .f16 => for (t.host(f16)[0..count], dst) |v, *d| {
            d.* = f32ToBf16(@floatCast(v));
        },
        .f32 => for (t.host(f32)[0..count], dst) |v, *d| {
            d.* = f32ToBf16(v);
        },
        else => return error.BadNativeTensor,
    }
    return .{ .weight = buf, .offset = 0, .n = @intCast(n), .k = @intCast(k) };
}

fn loadMat(a: std.mem.Allocator, device: mtl.Device, ck: *const cp.Checkpoint, stage: *cp.Stage, owned: *std.ArrayList(mtl.Buffer), module: []const u8, n: usize, k: usize) !Exl3Mat {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ta = arena.allocator();
    const tname = try std.mem.concat(ta, u8, &.{ module, ".trellis" });
    if (ck.has(tname)) {
        const trellis = try ck.get(tname);
        if (trellis.dtype != .i16 or trellis.rank != 3 or trellis.shape[0] != k / 16 or trellis.shape[1] != n / 16 or trellis.shape[2] == 0 or trellis.shape[2] % 8 != 0)
            return error.BadNativeTensor;
        const halves: u16 = @intCast(trellis.shape[2] / 8);
        const suh_name = try std.mem.concat(ta, u8, &.{ module, ".suh" });
        const su_packed = !ck.has(suh_name);
        const su = if (su_packed) try ck.get(try std.mem.concat(ta, u8, &.{ module, ".su" })) else try ck.get(suh_name);
        const sv = if (su_packed) try ck.get(try std.mem.concat(ta, u8, &.{ module, ".sv" })) else try ck.get(try std.mem.concat(ta, u8, &.{ module, ".svh" }));
        const codebook = try codebookOf(ta, ck, module);
        const mat: proj.Matrix = .{
            .trellis = .{ .buffer = trellis.buffer, .offset = trellis.offset },
            .suh = .{ .buffer = su.buffer, .offset = su.offset },
            .svh = .{ .buffer = sv.buffer, .offset = sv.offset },
            .k = k,
            .n = n,
            .width = .{ .halves = halves },
            .codebook = codebook,
            .suh_format = if (su_packed) .packed_signs else .f16,
            .svh_format = if (su_packed) .packed_signs else .f16,
        };
        try mat.validate();
        return .{ .exl3 = .{ .mat = mat } };
    }
    return .{ .bf16 = try loadBf16Mat(a, device, ck, stage, owned, module, n, k) };
}

const Part = struct { name: []const u8, n: usize };

fn readTensorAny(ck: *const cp.Checkpoint, stage: *cp.Stage, name: []const u8) !cp.Tensor {
    if (ck.tensors.contains(name)) return ck.get(name);
    return stage.read(ck, name);
}

fn loadLinear(a: std.mem.Allocator, device: mtl.Device, ck: *const cp.Checkpoint, stage: *cp.Stage, owned: *std.ArrayList(mtl.Buffer), exl3_runs: *std.ArrayList([]Exl3Run), parts: []const Part, k: usize) !projection.Linear {
    if (parts.len == 0) return error.BadProjectionShape;
    {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const ta = arena.allocator();
        const first_scales = try std.mem.concat(ta, u8, &.{ parts[0].name, ".scales" });
        if (ck.has(first_scales)) {
            if (parts.len > 3) return error.BadProjectionShape;
            var to_stage: [9][]const u8 = undefined;
            var n_stage: usize = 0;
            var names: [9][]const u8 = undefined;
            for (parts, 0..) |p, i| {
                for ([_][]const u8{ ".weight", ".scales", ".biases" }, 0..) |sfx, j| {
                    const nm = try std.mem.concat(ta, u8, &.{ p.name, sfx });
                    names[i * 3 + j] = nm;
                    if (!ck.tensors.contains(nm)) {
                        to_stage[n_stage] = nm;
                        n_stage += 1;
                    }
                }
            }
            if (n_stage > 0) try stage.reserve(ck, to_stage[0..n_stage]);
            defer if (n_stage > 0) stage.reset();
            var triples: [3]projection.Triple = undefined;
            for (parts, 0..) |p, i| {
                const wt = try readTensorAny(ck, stage, names[i * 3]);
                const sc = try readTensorAny(ck, stage, names[i * 3 + 1]);
                const bi = try readTensorAny(ck, stage, names[i * 3 + 2]);
                if (wt.rank != 2 or wt.dtype != .u32 or wt.shape[0] != p.n or wt.shape[1] == 0) return error.BadNativeTensor;
                if (sc.rank != 2 or sc.dtype != .bf16 or sc.shape[0] != p.n or sc.shape[1] == 0) return error.BadNativeTensor;
                if (bi.rank != 2 or bi.dtype != .bf16 or bi.shape[0] != p.n or bi.shape[1] != sc.shape[1]) return error.BadNativeTensor;
                if ((wt.shape[1] * 32) % k != 0 or k % sc.shape[1] != 0) return error.BadAffineMetadata;
                const bits: u8 = @intCast((wt.shape[1] * 32) / k);
                const group: u32 = @intCast(k / sc.shape[1]);
                triples[i] = .{ .weight = wt, .scales = sc, .biases = bi, .bits = bits, .group = group, .gn = p.n };
            }
            return projection.prepare(device, a, owned, triples[0..parts.len], 32);
        }
    }
    const runs = try a.alloc(Exl3Run, parts.len);
    errdefer a.free(runs);
    var first: u32 = 0;
    for (parts, runs) |p, *r| {
        r.* = .{ .mat = try loadMat(a, device, ck, stage, owned, p.name, p.n, k), .first = first };
        first += @intCast(p.n);
    }
    try exl3_runs.append(a, runs);
    const dummy = projection.Ref{ .buffer = owned.items[0] };
    return .{
        .words = dummy,
        .pairs = dummy,
        .n = first,
        .k = @intCast(k),
        .tile = 32,
        .slices = 1,
        .bits = 4,
        .group = 64,
        .exl3 = .{ .runs = runs, .n = first, .k = @intCast(k) },
    };
}

fn namespace(a: std.mem.Allocator, ck: *const cp.Checkpoint) !struct { text: []const u8, head: []const u8 } {
    const text: []const u8 = if (ck.has("model.language_model.embed_tokens.weight"))
        "model.language_model."
    else if (ck.has("language_model.model.embed_tokens.weight"))
        "language_model.model."
    else if (ck.has("model.embed_tokens.weight"))
        "model."
    else
        return error.MissingTextNamespace;
    const head = if (ck.has("lm_head.trellis") or ck.has("lm_head.weight") or ck.has("lm_head.scales"))
        "lm_head"
    else
        try std.fmt.allocPrint(a, "{s}lm_head", .{text});
    return .{ .text = text, .head = head };
}

/// Loads a Qwen3.5 dense or MoE EXL3 checkpoint (EXL3/BF16/affine backbone + EXL3 MoE experts).
pub fn loadWeights(a: std.mem.Allocator, device: mtl.Device, ck: *const cp.Checkpoint, s: *const cfg.Shard) !wts.Weights {
    if (s.ranks != 1) return error.UnqualifiedQwenFormat;
    const c = s.local;
    const ns = try namespace(a, ck);
    defer if (!std.mem.eql(u8, ns.head, "lm_head")) a.free(ns.head);
    var owned: std.ArrayList(mtl.Buffer) = .empty;
    errdefer {
        for (owned.items) |b| b.deinit();
        owned.deinit(a);
    }
    var exl3_runs: std.ArrayList([]Exl3Run) = .empty;
    errdefer {
        for (exl3_runs.items) |r| a.free(r);
        exl3_runs.deinit(a);
    }
    var stage: cp.Stage = .{ .device = device };
    defer stage.deinit();

    const embed_name = try std.mem.concat(a, u8, &.{ ns.text, "embed_tokens.weight" });
    defer a.free(embed_name);
    const embed_raw = try ck.get(embed_name);
    if (embed_raw.rank != 2 or embed_raw.shape[0] != c.vocab or embed_raw.shape[1] != c.hidden) return error.BadNativeTensor;
    const embed_bf16 = if (embed_raw.dtype == .bf16) embed_raw else blk: {
        const n = try std.math.mul(usize, c.vocab, c.hidden);
        const buf = try device.buffer(try std.math.mul(usize, n, 2), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        try ownBuffer(a, &owned, buf);
        const dst = buf.slice(u16, n);
        switch (embed_raw.dtype) {
            .f16 => for (embed_raw.host(f16)[0..n], dst) |v, *d| {
                d.* = f32ToBf16(@floatCast(v));
            },
            .f32 => for (embed_raw.host(f32)[0..n], dst) |v, *d| {
                d.* = f32ToBf16(v);
            },
            else => return error.BadNativeTensor,
        }
        break :blk cp.Tensor{ .buffer = buf, .offset = 0, .bytes = n * 2, .dtype = .bf16, .shape = .{ c.vocab, c.hidden, 1, 1, 1 }, .rank = 2 };
    };
    if (owned.items.len == 0) {
        const sentinel = try device.buffer(64, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        try ownBuffer(a, &owned, sentinel);
    }

    const layers = try a.alloc(wts.Layer, c.layers);
    errdefer a.free(layers);
    var total_moe_slab_bytes: usize = 0;
    var first_nax_cb: u8 = 0;
    for (layers, 0..) |*l, i| {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const ta = arena.allocator();
        const lp = try std.fmt.allocPrint(ta, "{s}layers.{d}.", .{ ns.text, i });
        const cat = struct {
            fn f(alloc: std.mem.Allocator, p: []const u8, sub: []const u8) ![]const u8 {
                return std.mem.concat(alloc, u8, &.{ p, sub });
            }
        }.f;
        const mixer: @FieldType(wts.Layer, "mixer") = switch (c.kind(i)) {
            .linear => .{ .linear = .{
                .qkv = try loadLinear(a, device, ck, &stage, &owned, &exl3_runs, &.{.{ .name = try cat(ta, lp, "linear_attn.in_proj_qkv"), .n = c.gdnQkvDim() }}, c.hidden),
                .zba = try loadLinear(a, device, ck, &stage, &owned, &exl3_runs, &.{
                    .{ .name = try cat(ta, lp, "linear_attn.in_proj_z"), .n = c.gdnValueDim() },
                    .{ .name = try cat(ta, lp, "linear_attn.in_proj_b"), .n = c.v_heads },
                    .{ .name = try cat(ta, lp, "linear_attn.in_proj_a"), .n = c.v_heads },
                }, c.hidden),
                .out = try loadLinear(a, device, ck, &stage, &owned, &exl3_runs, &.{.{ .name = try cat(ta, lp, "linear_attn.out_proj"), .n = c.hidden }}, c.gdnValueDim()),
                .conv = try checkedConv(try ck.get(try cat(ta, lp, "linear_attn.conv1d.weight")), c.gdnQkvDim(), c.conv_kernel),
                .a_log = try decayLog(try ck.get(try cat(ta, lp, "linear_attn.A_log")), c.v_heads),
                .dt = try scalarBf16(a, device, &owned, try ck.get(try cat(ta, lp, "linear_attn.dt_bias")), c.v_heads),
                .norm = try scalarBf16(a, device, &owned, try ck.get(try cat(ta, lp, "linear_attn.norm.weight")), c.dv),
            } },
            .attention => .{ .attention = .{
                .q = try loadLinear(a, device, ck, &stage, &owned, &exl3_runs, &.{.{ .name = try cat(ta, lp, "self_attn.q_proj"), .n = c.qDim() }}, c.hidden),
                .kv = try loadLinear(a, device, ck, &stage, &owned, &exl3_runs, &.{
                    .{ .name = try cat(ta, lp, "self_attn.k_proj"), .n = c.kvDim() },
                    .{ .name = try cat(ta, lp, "self_attn.v_proj"), .n = c.kvDim() },
                }, c.hidden),
                .out = try loadLinear(a, device, ck, &stage, &owned, &exl3_runs, &.{.{ .name = try cat(ta, lp, "self_attn.o_proj"), .n = c.hidden }}, c.heads * c.head_dim),
                .q_norm = try scalarBf16(a, device, &owned, try ck.get(try cat(ta, lp, "self_attn.q_norm.weight")), c.head_dim),
                .k_norm = try scalarBf16(a, device, &owned, try ck.get(try cat(ta, lp, "self_attn.k_norm.weight")), c.head_dim),
            } },
        };
        if (c.moe()) {
            const emo = try moe_load.loadExl3MoeLayer(a, device, ck, &stage, &owned, lp, c);
            total_moe_slab_bytes += emo.slab.length();
            if (i == 0) first_nax_cb = emo.nax_cb;
            const dummy_ref = projection.Ref{ .buffer = owned.items[0] };
            const dummy_lin = projection.Linear{ .words = dummy_ref, .pairs = dummy_ref, .n = 0, .k = 0, .tile = 32, .slices = 1, .bits = 16, .group = 0 };
            const gu = if (emo.shared_affine) try loadLinear(a, device, ck, &stage, &owned, &exl3_runs, &.{
                .{ .name = try cat(ta, lp, "mlp.shared_expert.gate_proj"), .n = c.intermediate },
                .{ .name = try cat(ta, lp, "mlp.shared_expert.up_proj"), .n = c.intermediate },
            }, c.hidden) else dummy_lin;
            const down = if (emo.shared_affine) try loadLinear(a, device, ck, &stage, &owned, &exl3_runs, &.{
                .{ .name = try cat(ta, lp, "mlp.shared_expert.down_proj"), .n = c.hidden },
            }, c.intermediate) else dummy_lin;
            l.* = .{
                .norm = try scalarBf16(a, device, &owned, try ck.get(try cat(ta, lp, "input_layernorm.weight")), c.hidden),
                .post_norm = try scalarBf16(a, device, &owned, try ck.get(try cat(ta, lp, "post_attention_layernorm.weight")), c.hidden),
                .gu = gu,
                .down = down,
                .exl3_moe = emo,
                .mixer = mixer,
            };
        } else {
            l.* = .{
                .norm = try scalarBf16(a, device, &owned, try ck.get(try cat(ta, lp, "input_layernorm.weight")), c.hidden),
                .post_norm = try scalarBf16(a, device, &owned, try ck.get(try cat(ta, lp, "post_attention_layernorm.weight")), c.hidden),
                .gu = try loadLinear(a, device, ck, &stage, &owned, &exl3_runs, &.{
                    .{ .name = try cat(ta, lp, "mlp.gate_proj"), .n = c.intermediate },
                    .{ .name = try cat(ta, lp, "mlp.up_proj"), .n = c.intermediate },
                }, c.hidden),
                .down = try loadLinear(a, device, ck, &stage, &owned, &exl3_runs, &.{.{ .name = try cat(ta, lp, "mlp.down_proj"), .n = c.hidden }}, c.intermediate),
                .mixer = mixer,
            };
        }
    }
    if (c.moe()) {
        std.log.info("qwen27: loaded {d} EXL3 MoE layers ({d} experts/layer, {d} MiB slabs, nax_cb={d})", .{
            c.layers, c.experts, total_moe_slab_bytes >> 20, first_nax_cb,
        });
    }
    const norm_name = try std.mem.concat(a, u8, &.{ ns.text, "norm.weight" });
    defer a.free(norm_name);
    const norm = try scalarBf16(a, device, &owned, try ck.get(norm_name), c.hidden);
    const head = try loadLinear(a, device, ck, &stage, &owned, &exl3_runs, &.{.{ .name = ns.head, .n = c.vocab }}, c.hidden);
    const dummy_embed: projection.Triple = .{ .weight = embed_bf16, .scales = embed_bf16, .biases = embed_bf16, .bits = 4, .group = 64 };
    return .{
        .allocator = a,
        .layers = layers,
        .embed = dummy_embed,
        .embed_bf16 = embed_bf16,
        .norm = norm,
        .head = head,
        .owned = owned,
        .exl3_runs = exl3_runs,
    };
}
