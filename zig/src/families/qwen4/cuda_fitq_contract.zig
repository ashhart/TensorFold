//! FITQ records required by the Qwen4 graph, validated before CUDA allocation.
const std = @import("std");
const core = @import("core");
const fq = core.checkpoint.fitq_model.format;
const schema = @import("weights.zig");
const cfg = @import("config.zig");
const st = core.safetensors;

pub const Record = fq.Record;
pub const Projection = struct {
    first: *const Record,
    second: ?*const Record = null,

    pub fn n(p: Projection) usize {
        return p.first.shape[0] + if (p.second) |r| r.shape[0] else @as(usize, 0);
    }
    pub fn raw(p: Projection) usize {
        return rawBytes(p.first).len + if (p.second) |r| rawBytes(r).len else @as(usize, 0);
    }
};
pub const Expert = struct { gu: Projection, down: Projection };
pub const Inventory = struct { dense: []const Projection, layers: []const []const Expert, stats: schema.Stats };

fn lookup(index: fq.Index, name: []const u8) !?*const Record {
    var why: fq.Why = .{};
    return index.lookup(name, &why);
}

pub fn coded(r: *const Record) bool {
    return r.kind == .@"packed" or r.kind == .plain8;
}
pub fn rawBytes(r: *const Record) []const u8 {
    return if (r.kind == .plain8) r.parts.u8 else r.parts.streams;
}
pub fn matrix(index: fq.Index, r: *const Record, n: usize, k: usize) !void {
    if (index.isFitq2() or r.isFitq2()) return error.UnsupportedFitqVersion;
    if (!coded(r)) return error.UnsupportedFitqKind;
    if (r.rank != 2 or r.shape[0] != n or r.shape[1] != k) return error.FitqShape;
    if (n == 0 or n > std.math.maxInt(i32) - 127 or k == 0 or k > 32768 or n % 16 != 0 or k % 16 != 0)
        return error.FitqShape;
    const ri = r.rot_in;
    const ro = r.rot_out;
    if (ri == 0 or ri > 8192 or !std.math.isPowerOfTwo(ri) or k % ri != 0 or
        ro == 0 or ro > 128 or !std.math.isPowerOfTwo(ro) or n % ro != 0) return error.FitqShape;
    const words: usize = if (r.kind == .plain8)
        64
    else if (r.isFitq2()) blk: {
        if (!r.input_major) return error.UnsupportedFitqCode;
        break :blk (r.code2 orelse return error.UnsupportedFitqCode).spec().W;
    } else 4 * (r.code orelse return error.UnsupportedFitqCode).spec().half_bits;
    const srow_bytes: usize = if (r.s_row_f32) n * 4 else n * 2;
    if (rawBytes(r).len != n / 16 * (k / 16) * words * 4 or r.parts.s_row.len != srow_bytes)
        return error.FitqMissingPart;
    if (ro > 1 and r.parts.out_signs.len != (n + 31) / 32 * 4) return error.FitqMissingPart;
    if (ri > 1) {
        const sr = (try lookup(index, r.sign_in orelse return error.FitqMissingPart)) orelse
            return error.FitqMissingPart;
        if (sr.kind != .signs or sr.n != k or sr.block != ri or sr.parts.bits.len != (k + 31) / 32 * 4)
            return error.FitqMissingPart;
    } else if (r.sign_in != null) return error.FitqShape;
}

pub fn projection(index: fq.Index, name: []const u8, n: usize, k: usize) !*const Record {
    const r = (try lookup(index, name)) orelse return error.MissingTensor;
    try matrix(index, r, n, k);
    return r;
}

pub fn rows(r: *const Record) !void {
    if (r.isFitq2()) return error.UnsupportedFitqVersion;
    if (r.rank != 2) return error.FitqShape;
    if (r.kind == .int8row or r.kind == .packedrow) return;
    if (coded(r) and r.rot_in == 1 and r.rot_out == 1) return;
    return error.UnsupportedFitqKind;
}

fn sameSign(a: ?[]const u8, b: ?[]const u8) bool {
    if (a) |x| return if (b) |y| std.mem.eql(u8, x, y) else false;
    return b == null;
}

pub fn fuse(index: fq.Index, gate: *const Record, up: *const Record, width: usize, dims: usize) !Projection {
    try matrix(index, gate, width, dims);
    try matrix(index, up, width, dims);
    if (width % 128 != 0 or gate.kind != up.kind or gate.code != up.code or gate.code2 != up.code2 or
        gate.isFitq2() != up.isFitq2() or gate.s_row_f32 != up.s_row_f32 or gate.input_major != up.input_major or
        gate.unit != up.unit or gate.rot_in != up.rot_in or gate.rot_out != up.rot_out or !sameSign(gate.sign_in, up.sign_in))
        return error.FitqIncompatibleGateUp;
    return .{ .first = gate, .second = up };
}

fn expertRecord(index: fq.Index, buf: []u8, pre: []const u8, layer: usize, id: usize, part: []const u8, alias: []const u8) !?*const Record {
    // Writers use both `experts.<id>.<stem>.weight` (HF spelling) and `experts.<id>.<stem>`
    // (the fused FITQ spelling); accept either but refuse two different matching records.
    var found: ?*const Record = null;
    for ([_][]const u8{ part, alias }) |stem| {
        for ([_][]const u8{ ".weight", "" }) |suffix| {
            const full = try std.fmt.bufPrint(buf, "{s}layers.{d}.mlp.experts.{d}.{s}{s}", .{ pre, layer, id, stem, suffix });
            if (try lookup(index, full)) |r| {
                if (found) |f| if (f != r) return error.FitqAmbiguousExpert;
                found = r;
            }
        }
    }
    return found;
}

pub fn expert(index: fq.Index, pre: []const u8, layer: usize, id: usize, width: usize, dims: usize) !Expert {
    var buf: [320]u8 = undefined;
    const gu = try expertRecord(index, &buf, pre, layer, id, "gate_up_proj", "gate_up");
    const gate = try expertRecord(index, &buf, pre, layer, id, "gate_proj", "gate");
    const up = try expertRecord(index, &buf, pre, layer, id, "up_proj", "up");
    const down = (try expertRecord(index, &buf, pre, layer, id, "down_proj", "down")) orelse return error.MissingTensor;
    try matrix(index, down, dims, width);
    if (gu) |r| {
        if (gate != null or up != null) return error.FitqAmbiguousExpert;
        try matrix(index, r, 2 * width, dims);
        return .{ .gu = .{ .first = r }, .down = .{ .first = down } };
    }
    return .{ .gu = try fuse(index, gate orelse return error.MissingTensor, up orelse return error.MissingTensor, width, dims), .down = .{ .first = down } };
}

pub fn inventory(a: std.mem.Allocator, index: fq.Index, c: *const cfg.Config, ns: schema.Namespace, header: st.Header, p: *cfg.Problem) !Inventory {
    if (c.quant.mode != .bf16 and c.quant.mode != .fitq2) return p.reject("FITQ records require the original unquantized config");
    if (c.experts > 0) {
        try @import("moe_quant.zig").geometry(c);
        if (c.intermediate % 128 != 0) return error.FitqShape;
    }
    var sink: Sink = .{ .a = a, .index = index, .header = header, .p = p, .tied = c.tie_embeddings };
    defer sink.used.deinit(a);
    errdefer sink.dense.deinit(a);
    var ple: schema.PackedPle = .bf16;
    for (header.keys(), header.values()) |name, e| {
        if (std.mem.indexOf(u8, name, ".ngram_embedding.shard_") != null and e.dtype == .f8_e4m3) ple = .scaled_fp8;
    }
    sink.stats.packed_ple = ple;
    try schema.walkPacked(c, ns, ple, &sink, p);
    const layers = try a.alloc([]const Expert, if (c.experts > 0) c.layers else 0);
    var loaded: usize = 0;
    errdefer {
        for (layers[0..loaded]) |l| a.free(l);
        a.free(layers);
    }
    for (layers, 0..) |*l, i| {
        const list = try a.alloc(Expert, c.experts);
        l.* = list;
        loaded += 1;
        var gu_first: ?*const Record = null;
        var dn_first: ?*const Record = null;
        for (list, 0..) |*e, id| {
            e.* = try expert(index, ns.prefix(), i, id, c.intermediate, c.hidden);
            const gu = e.gu.first;
            const dn = e.down.first;
            if (gu_first) |f| {
                if (gu.rot_in != f.rot_in or !sameSign(gu.sign_in, f.sign_in)) return error.FitqExpertRotation;
                if (dn.rot_in != dn_first.?.rot_in) return error.FitqExpertRotation;
            } else {
                gu_first = gu;
                dn_first = dn;
            }
            try sink.mark(gu);
            if (e.gu.second) |r| try sink.mark(r);
            try sink.mark(dn);
        }
    }
    for (index.records) |*r| {
        if (r.kind == .signs or sink.used.contains(r.name) or unread(c, ns, r.name)) continue;
        return p.reject(r.name);
    }
    for (index.skipped) |r| if (!unread(c, ns, r.name)) return p.reject(r.name);
    return .{ .dense = try sink.dense.toOwnedSlice(a), .layers = layers, .stats = sink.stats };
}

pub fn freeInventory(a: std.mem.Allocator, inv: Inventory) void {
    a.free(inv.dense);
    for (inv.layers) |l| a.free(l);
    a.free(inv.layers);
}

fn unread(c: *const cfg.Config, ns: schema.Namespace, name: []const u8) bool {
    return (c.mtp_layers > 0 and std.mem.startsWith(u8, name, "mtp.")) or
        (c.vision and ns == .conditional and std.mem.startsWith(u8, name, "model.visual."));
}

const Sink = struct {
    a: std.mem.Allocator,
    index: fq.Index,
    header: st.Header,
    p: *cfg.Problem,
    tied: bool,
    used: std.StringHashMapUnmanaged(void) = .empty,
    dense: std.ArrayList(Projection) = .empty,
    stats: schema.Stats = .{},

    fn mark(s: *Sink, r: *const Record) !void {
        if ((try s.used.getOrPut(s.a, r.name)).found_existing) return error.FitqDuplicateProjection;
        s.stats.tensors += 1;
    }
    pub fn take(s: *Sink, name: []const u8, want: schema.Want) !void {
        var buf: [320]u8 = undefined;
        const is_matrix = want.role == .matrix or want.role == .embedding;
        const full = if (is_matrix) try std.fmt.bufPrint(&buf, "{s}.weight", .{name}) else name;
        const r = (lookup(s.index, full) catch return s.p.reject(full)) orelse return s.p.reject(full);
        if (r.kind == .exact) {
            try schema.headers(name, want, s.header, s.p);
        } else if (want.role == .embedding or want.role == .bf16_table) {
            try rows(r);
            if (r.shape[0] != want.shape.dims[0] or r.shape[1] != want.shape.dims[1]) return error.FitqShape;
            if (s.tied and want.role == .embedding) return s.p.reject("FITQ tied embeddings require exact records");
        } else if (want.role == .matrix) {
            try matrix(s.index, r, want.shape.dims[0], want.shape.dims[1]);
            try s.dense.append(s.a, .{ .first = r });
        } else return error.UnsupportedFitqKind;
        if (is_matrix) s.stats.matrices += 1;
        try s.mark(r);
    }
};

test "Qwen4 CUDA FITQ 1.0 contract refuses FITQ 2.0 plain8 and packed records" {
    var ck = try core.checkpoint.fitq_model.open(std.testing.allocator, std.testing.io, "zig/tests/fixtures/fitq2_golden/mixed16");
    defer ck.close();
    const index = ck.fitq orelse return error.TestUnexpectedResult;
    const p8 = index.find("m.plain8") orelse return error.TestUnexpectedResult;
    const fq4 = index.find("m.fq4") orelse return error.TestUnexpectedResult;
    try std.testing.expectError(error.UnsupportedFitqVersion, matrix(index, p8, 16, 16));
    try std.testing.expectError(error.UnsupportedFitqVersion, matrix(index, fq4, 32, 32));
    try std.testing.expectError(error.UnsupportedFitqVersion, rows(p8));
    try std.testing.expectError(error.UnsupportedFitqVersion, rows(fq4));
}
