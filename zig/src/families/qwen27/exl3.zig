//! Native Metal EXL3 weight loading and projection dispatch for Qwen3.5 dense checkpoints.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const cp = core.checkpoint_metal;
const proj = core.exl3_projection;
const nax_mod = core.exl3_nax;
const format = core.exl3_format;
const markers = core.exl3_load.markers;
const profile = core.gpu_profile;
const cfg = @import("config.zig");
const wts = @import("gpu_weights.zig");
const projection = @import("projection.zig");

pub const Bf16Mat = projection.Exl3Bf16Mat;
pub const NaxRepack = projection.Exl3NaxRepack;
pub const Exl3Entry = projection.Exl3Entry;
pub const Exl3Mat = projection.Exl3Mat;
pub const Exl3Run = projection.Exl3Run;
pub const Exl3Linear = projection.Exl3Linear;

const Bf16Args = extern struct {
    k: u32,
    n: u32,
    rows: u32,
    x_stride: u32,
    y_stride: u32,
    y_col: u32,
};

const bf16_proj_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct Bf16Args {
    \\    uint k;
    \\    uint n;
    \\    uint rows;
    \\    uint x_stride;
    \\    uint y_stride;
    \\    uint y_col;
    \\};
    \\kernel void q27_exl3_bf16_proj(
    \\    device const bfloat* x [[buffer(0)]],
    \\    device const bfloat* w [[buffer(1)]],
    \\    device bfloat* y [[buffer(2)]],
    \\    constant Bf16Args& a [[buffer(3)]],
    \\    uint2 gid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    uint col = gid.x;
    \\    uint row = gid.y;
    \\    if (col >= a.n || row >= a.rows) return;
    \\    device const bfloat* xp = x + (ulong)row * a.x_stride;
    \\    device const bfloat* wp = w + (ulong)col * a.k;
    \\    float acc = 0.0f;
    \\    for (uint i = lane; i < a.k; i += 32) {
    \\        acc = fma(float(xp[i]), float(wp[i]), acc);
    \\    }
    \\    acc = simd_sum(acc);
    \\    if (lane == 0) {
    \\        y[(ulong)row * a.y_stride + a.y_col + col] = bfloat(acc);
    \\    }
    \\}
;

/// 64 MiB shared scratch holds 64 lm_head rows or 1000+ MLP rows without overflowing.
const scratch_bytes: usize = 64 << 20;

pub const Gpu = struct {
    pipes: proj.Pipelines,
    nax: ?nax_mod.Pipelines,
    bf16_proj: mtl.Pipeline,
    scratch: mtl.Buffer,

    pub fn init(device: mtl.Device) !Gpu {
        var pipes = try proj.Pipelines.load(device);
        errdefer pipes.deinit();
        pipes.gpu_cores = if (device.tensorUnits()) 80 else 32;
        var nax: ?nax_mod.Pipelines = if (device.tensorUnits()) nax_mod.Pipelines.load(device) catch null else null;
        errdefer if (nax) |*p| p.deinit();
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, bf16_proj_source, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const bf16_proj = try mtl.Pipeline.init(device, lib, "q27_exl3_bf16_proj", false);
        errdefer bf16_proj.deinit();
        const scratch = try device.buffer(scratch_bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        return .{ .pipes = pipes, .nax = nax, .bf16_proj = bf16_proj, .scratch = scratch };
    }

    pub fn deinit(g: *Gpu) void {
        g.scratch.deinit();
        g.bf16_proj.deinit();
        if (g.nax) |*p| p.deinit();
        g.pipes.deinit();
    }

    pub fn appendBuffers(g: *const Gpu, a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer)) !void {
        try list.appendSlice(a, &.{ g.pipes.lut, g.scratch });
    }

    /// Repacks EXL3 trellis matrices into K-contiguous Metal 4 NAX slabs once at load time.
    pub fn repackWeights(g: *const Gpu, a: std.mem.Allocator, device: mtl.Device, w: *wts.Weights) !void {
        const np = if (g.nax) |*p| p else return;
        const slab_cap: usize = 1 << 30;
        const Item = struct { entry: *Exl3Entry, kind: nax_mod.FastKind, bytes: usize };
        var items: std.ArrayList(Item) = .empty;
        defer items.deinit(a);
        for (w.exl3_runs.items) |runs| {
            for (runs) |*run| switch (run.mat) {
                .exl3 => |*em| {
                    const m = em.mat;
                    if (m.k % 128 != 0 or m.n % 32 != 0) continue;
                    const kind = nax_mod.FastKind.from(m.codebook, m.width.halves) orelse continue;
                    const bytes = (m.k / 16) * (m.n / 16) * @as(usize, m.width.halves) * 16;
                    try items.append(a, .{ .entry = em, .kind = kind, .bytes = bytes });
                },
                .bf16 => {},
            };
        }
        if (items.items.len == 0) return;
        var idx: usize = 0;
        var slabs: usize = 0;
        while (idx < items.items.len) {
            var end = idx;
            var total: usize = 0;
            while (end < items.items.len) : (end += 1) {
                const off = std.mem.alignForward(usize, total, 256);
                if (end > idx and off + items.items[end].bytes > slab_cap) break;
                total = off + items.items[end].bytes;
            }
            const buf = try device.buffer(total, mtl.ResourceOptions.private | mtl.ResourceOptions.untracked);
            try ownBuffer(a, &w.owned, buf);
            slabs += 1;
            var cursor: usize = 0;
            for (items.items[idx..end]) |it| {
                const off = std.mem.alignForward(usize, cursor, 256);
                it.entry.nax = .{ .kind = it.kind, .buf = buf, .offset = off };
                cursor = off + it.bytes;
            }
            idx = end;
        }
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const q = try device.queue();
        defer q.deinit();
        const cb = q.commandBuffer();
        const enc = cb.compute(.concurrent);
        for (items.items) |it| {
            const nr = it.entry.nax.?;
            try np.encodeRepack(enc, it.entry.mat, nr.buf, nr.offset);
        }
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.status() != .completed) return error.MetalRepackFailed;
        std.log.info("qwen27: repacked {d} EXL3 matrices into {d} Metal 4 NAX slabs", .{ items.items.len, slabs });
    }

    pub fn encode(g: *const Gpu, profiler: ?*profile.Trace, e: mtl.ComputeEncoder, lin: Exl3Linear, x: projection.Ref, y: projection.Ref, rows: u32) !void {
        if (lin.runs.len == 0 or rows == 0) return error.BadCoreProjectionRows;
        var span = profile.begin(profiler, e, .dense);
        const first_bits: u8 = switch (lin.runs[0].mat) {
            .exl3 => |em| @intCast(em.mat.width.halves / 2),
            .bf16 => 16,
        };
        span.shape = .{ .n = lin.n, .k = lin.k, .sk = 1, .bits = first_bits };
        errdefer span.cancel();
        const enc = span.encoder;
        for (lin.runs) |run| {
            switch (run.mat) {
                .exl3 => |em| {
                    const mat = em.mat;
                    const per_row = mat.k * 2 + mat.n * 4 + 16;
                    const max_r: u32 = @intCast(@max(@as(usize, 1), g.scratch.length() / per_row));
                    var done: u32 = 0;
                    while (done < rows) {
                        const take = @min(rows - done, max_r);
                        const xv = proj.View{ .buffer = x.buffer, .offset = x.offset + @as(usize, done) * lin.k * 2 };
                        const yv = proj.View{ .buffer = y.buffer, .offset = y.offset + (@as(usize, done) * lin.n + run.first) * 2 };
                        const sv = proj.View{ .buffer = g.scratch, .offset = 0 };
                        const r = proj.Rows{ .count = take, .x_stride = lin.k, .y_stride = lin.n, .output = .bf16 };
                        if (g.nax) |*np| if (em.nax) |nr| {
                            try np.encode(&g.pipes, enc, mat, nr.kind, nr.buf, nr.offset, xv, yv, sv, r);
                            done += take;
                            continue;
                        };
                        try proj.encode(&g.pipes, enc, mat, xv, yv, sv, r);
                        done += take;
                    }
                },
                .bf16 => |mat| {
                    enc.setPipeline(g.bf16_proj);
                    enc.setBuffer(x.buffer, x.offset, 0);
                    enc.setBuffer(mat.weight, mat.offset, 1);
                    enc.setBuffer(y.buffer, y.offset, 2);
                    enc.setValue(Bf16Args{
                        .k = mat.k,
                        .n = mat.n,
                        .rows = rows,
                        .x_stride = lin.k,
                        .y_stride = lin.n,
                        .y_col = run.first,
                    }, 3);
                    enc.dispatchGroups(.{ .width = mat.n, .height = rows }, .{ .width = 32 });
                },
            }
        }
        try span.end();
    }
};

/// Prefixes kept resident when loading a Qwen3.5 EXL3 checkpoint (omits vision tower and MTP).
pub const prefixes = [_][]const u8{
    "model.language_model.",
    "language_model.",
    "model.layers.",
    "model.embed_tokens.",
    "model.norm.",
    "lm_head.",
};

/// Only tiny FP16/BF16 projections converted at load are deferred; EXL3 tensors stay zero-copy resident.
pub fn deferred(name: []const u8, _: usize) bool {
    return std.mem.endsWith(u8, name, ".linear_attn.in_proj_a.weight") or
        std.mem.endsWith(u8, name, ".linear_attn.in_proj_b.weight");
}

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fff_ffff) > 0x7f80_0000) return @truncate((u >> 16) | 0x0040);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn ownBuffer(a: std.mem.Allocator, owned: *std.ArrayList(mtl.Buffer), b: mtl.Buffer) !void {
    owned.append(a, b) catch |err| {
        b.deinit();
        return err;
    };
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

fn codebookOf(ta: std.mem.Allocator, ck: *const cp.Checkpoint, module: []const u8) !format.Codebook {
    var book: format.Codebook = .inst3;
    var seen = false;
    for (markers) |m| {
        const name = try std.mem.concat(ta, u8, &.{ module, ".", m.name });
        if (!ck.has(name)) continue;
        if (seen) return error.BadNativeTensor;
        const t = try ck.get(name);
        if (t.dtype != .i32 or t.bytes != 4) return error.BadNativeTensor;
        const val = std.mem.readInt(u32, t.buffer.contents()[t.offset..][0..4], .little);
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

fn loadMat(a: std.mem.Allocator, device: mtl.Device, ck: *const cp.Checkpoint, stage: *cp.Stage, owned: *std.ArrayList(mtl.Buffer), module: []const u8, n: usize, k: usize) !Exl3Mat {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ta = arena.allocator();
    const trellis_name = try std.mem.concat(ta, u8, &.{ module, ".trellis" });
    if (ck.has(trellis_name)) {
        const trellis = try ck.get(trellis_name);
        if (trellis.dtype != .i16 or trellis.rank != 3 or trellis.shape[0] != k / 16 or trellis.shape[1] != n / 16 or trellis.shape[2] % 8 != 0)
            return error.BadNativeTensor;
        const halves: u8 = std.math.cast(u8, trellis.shape[2] / 8) orelse return error.BadNativeTensor;
        const codebook = try codebookOf(ta, ck, module);
        if (halves % 2 == 1 and codebook == .mcg) return error.UnsupportedExl3Width; // mcg half steps are qualified on DeepSeek-V4.1 only
        const suh_name = try std.mem.concat(ta, u8, &.{ module, ".suh" });
        const su_packed = !ck.has(suh_name);
        const su_t = try ck.get(if (su_packed) try std.mem.concat(ta, u8, &.{ module, ".su" }) else suh_name);
        const sv_t = try ck.get(try std.mem.concat(ta, u8, &.{ module, if (su_packed) ".sv" else ".svh" }));
        if (su_packed) {
            _ = try checked(su_t, .i16, &.{k / 16});
            _ = try checked(sv_t, .i16, &.{n / 16});
        } else {
            _ = try checked(su_t, .f16, &.{k});
            _ = try checked(sv_t, .f16, &.{n});
        }
        const bias_name = try std.mem.concat(ta, u8, &.{ module, ".bias" });
        const bias: ?proj.View = if (ck.has(bias_name)) blk: {
            const bt = try checked(try ck.get(bias_name), .f16, &.{n});
            break :blk .{ .buffer = bt.buffer, .offset = bt.offset };
        } else null;
        const mat = proj.Matrix{
            .trellis = .{ .buffer = trellis.buffer, .offset = trellis.offset },
            .suh = .{ .buffer = su_t.buffer, .offset = su_t.offset },
            .svh = .{ .buffer = sv_t.buffer, .offset = sv_t.offset },
            .bias = bias,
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
    if (t.dtype == .bf16 and resident) {
        return .{ .bf16 = .{ .weight = t.buffer, .offset = t.offset, .n = @intCast(n), .k = @intCast(k) } };
    }
    const count = n * k;
    const buf = try device.buffer(count * 2, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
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
    return .{ .bf16 = .{ .weight = buf, .offset = 0, .n = @intCast(n), .k = @intCast(k) } };
}

const Part = struct { name: []const u8, n: usize };

fn loadLinear(a: std.mem.Allocator, device: mtl.Device, ck: *const cp.Checkpoint, stage: *cp.Stage, owned: *std.ArrayList(mtl.Buffer), exl3_runs: *std.ArrayList([]Exl3Run), parts: []const Part, k: usize) !projection.Linear {
    if (parts.len == 0) return error.BadProjectionShape;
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

fn namespace(ck: *const cp.Checkpoint) !struct { text: []const u8, head: []const u8 } {
    const text: []const u8 = if (ck.has("model.language_model.embed_tokens.weight"))
        "model.language_model."
    else if (ck.has("language_model.model.embed_tokens.weight"))
        "language_model.model."
    else if (ck.has("model.embed_tokens.weight"))
        "model."
    else
        return error.MissingTextNamespace;
    const head = if (ck.has("lm_head.trellis") or ck.has("lm_head.weight"))
        "lm_head"
    else
        try std.fmt.allocPrint(ck.allocator, "{s}lm_head", .{text});
    return .{ .text = text, .head = head };
}

pub fn loadWeights(a: std.mem.Allocator, device: mtl.Device, ck: *const cp.Checkpoint, s: *const cfg.Shard) !wts.Weights {
    if (s.ranks != 1 or s.local.moe()) return error.UnqualifiedQwenFormat;
    const c = s.local;
    const ns = try namespace(ck);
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
    const layers = try a.alloc(wts.Layer, c.layers);
    errdefer a.free(layers);
    try ownBuffer(a, &owned, try device.buffer(16, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked));
    var stage = cp.Stage{ .device = device };
    defer stage.deinit();
    const embed_name = try std.mem.concat(a, u8, &.{ ns.text, "embed_tokens.weight" });
    defer a.free(embed_name);
    const embed_bf16 = try checked(try ck.get(embed_name), .bf16, &.{ c.vocab, c.hidden });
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
