//! Qwen4 FITQ 1.0 tensor validation against Metal 3.2 file-tile, rotation and alignment rules.
const std = @import("std");
const core = @import("core");
const fitq_plan = @import("fitq_plan");
const fq = core.checkpoint.fitq_model.format;
const schema = @import("weights.zig");
const cfg = @import("config.zig");
const st = core.safetensors;

pub const Record = fq.Record;
pub const Plan = fitq_plan.Plan;
pub const alignment: u64 = fitq_plan.alignment;

pub const Projection = struct {
    first: *const Record,
    second: ?*const Record = null,
    sign_in: []const u8 = &.{},
    plan: Plan,

    pub fn n(p: Projection) usize {
        return p.first.shape[0] + if (p.second) |r| r.shape[0] else @as(usize, 0);
    }

    pub fn k(p: Projection) usize {
        return p.first.shape[1];
    }

    pub fn rawLen(p: Projection) !u64 {
        return add(rawBytes(p.first).len, if (p.second) |r| rawBytes(r).len else 0);
    }
};

pub const Expert = struct { gu: Projection, down: Projection };

pub const LayerExperts = struct {
    layer: usize,
    experts: []const Expert,
    gu_plan: Plan,
    down_plan: Plan,
};

pub const DenseEntry = struct {
    name: []const u8,
    layer: ?usize,
    projection: Projection,
};

pub const RowTableEntry = struct {
    name: []const u8,
    layer: ?usize,
    role: schema.Role,
    record: *const Record,
    decoded_bytes: u64,
    stored_bytes: u64,
};

pub const Inventory = struct {
    dense: []const DenseEntry,
    layers: []const LayerExperts,
    row_tables: []const RowTableEntry,
    exact_bytes: u64,
    stats: schema.Stats,
};

pub fn add(a: u64, b: u64) !u64 {
    return std.math.add(u64, a, b) catch error.Overflow;
}

pub fn mul(a: u64, b: u64) !u64 {
    return std.math.mul(u64, a, b) catch error.Overflow;
}

pub fn alignUp(n: u64) !u64 {
    return (try add(n, alignment - 1)) & ~(alignment - 1);
}

pub fn coded(r: *const Record) bool {
    return r.kind == .@"packed" or r.kind == .plain8;
}

pub fn rawBytes(r: *const Record) []const u8 {
    return if (r.kind == .plain8) r.parts.u8 else r.parts.streams;
}

fn lookup(index: fq.Index, name: []const u8) !?*const Record {
    var why: fq.Why = .{};
    return index.lookup(name, &why);
}

fn sameSign(a: ?[]const u8, b: ?[]const u8) bool {
    if (a) |x| return if (b) |y| std.mem.eql(u8, x, y) else false;
    return b == null;
}

fn checkScales(raw: []const u8, count: usize) !void {
    if (raw.len != try mul(count, 2)) return error.BadPartSize;
    for (0..count) |i| {
        const h = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
        if (h & 0x7FFF == 0 or h & 0x7C00 == 0x7C00) return error.BadScale;
    }
}

fn exactExpectedBytes(r: *const Record) !u64 {
    const dt = r.dtype orelse return error.BadPartSize;
    var total: u64 = dt.size();
    for (r.shape[0..r.rank]) |d| total = try mul(total, d);
    return total;
}

/// Extracts the decoder layer index from a canonical Qwen4 tensor name, or null for model-level weights.
pub fn layerOf(ns: schema.Namespace, name: []const u8) ?usize {
    const pre = ns.prefix();
    if (!std.mem.startsWith(u8, name, pre)) return null;
    const tail = name[pre.len..];
    if (!std.mem.startsWith(u8, tail, "layers.")) return null;
    const rest = tail["layers.".len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    if (dot == 0) return null;
    return std.fmt.parseInt(usize, rest[0..dot], 10) catch null;
}

/// Resolves and checks a matrix's input sign bits against Metal 3.2 rotation and length rules.
pub fn resolveSignIn(index: fq.Index, r: *const Record, k: usize) ![]const u8 {
    if (r.rot_in == 1) {
        if (r.sign_in != null) return error.BadSigns;
        return &.{};
    }
    const name = r.sign_in orelse return error.BadSigns;
    const sr = (try lookup(index, name)) orelse return error.BadSigns;
    if (sr.kind != .signs or sr.n != k or sr.block != r.rot_in) return error.BadSigns;
    if (sr.parts.bits.len != fitq_plan.signBytes(k)) return error.BadSigns;
    return sr.parts.bits;
}

/// Validates a single 2D FITQ matrix against Qwen4 dimensions and Metal 3.2 `fitq_plan.record`.
pub fn matrix(index: fq.Index, r: *const Record, n: usize, k: usize) !Projection {
    if (index.isFitq2() or r.isFitq2()) return error.UnsupportedFitqVersion;
    if (!coded(r)) return error.UnsupportedKind;
    if (r.rank != 2 or r.shape[0] != n or r.shape[1] != k) return error.BadShape;
    const si = try resolveSignIn(index, r, k);
    const plan = try fitq_plan.record(r, si, 1);
    return .{ .first = r, .sign_in = si, .plan = plan };
}

/// Validates split gate/up projections and derives their fused `[2*width, dims]` Metal plan.
pub fn fuse(index: fq.Index, gate: *const Record, up: *const Record, width: usize, dims: usize) !Projection {
    const g = try matrix(index, gate, width, dims);
    _ = try matrix(index, up, width, dims);
    if (gate.kind != up.kind or gate.code != up.code or gate.unit != up.unit or
        gate.rot_in != up.rot_in or gate.rot_out != up.rot_out or !sameSign(gate.sign_in, up.sign_in))
        return error.FitqIncompatibleGateUp;
    const fused_n = std.math.mul(usize, width, 2) catch return error.Overflow;
    const n32 = std.math.cast(u32, fused_n) orelse return error.BadShape;
    if (!fitq_plan.rotation(gate.rot_out, fused_n)) return error.BadRotation;
    var args = g.plan.args;
    args.n = n32;
    return .{ .first = gate, .second = up, .sign_in = g.sign_in, .plan = .{ .args = args, .layout = try fitq_plan.storage(args) } };
}

/// Validates a row-addressable embedding or PLE lookup table stored in FITQ 1.0 format.
pub fn rows(r: *const Record) !void {
    if (r.isFitq2()) return error.UnsupportedFitqVersion;
    if (r.rank != 2 or r.shape[0] == 0 or r.shape[1] == 0) return error.BadShape;
    if (r.kind == .int8row) {
        if (r.parts.u8.len != try mul(r.shape[0], r.shape[1])) return error.BadPartSize;
        try checkScales(r.parts.scale, r.shape[0]);
        return;
    }
    if (r.kind == .packedrow) {
        const cd = r.code orelse return error.BadCode;
        if (r.shape[1] % 32 != 0) return error.BadShape;
        const unit: f32 = @floatCast(r.unit);
        if (!(unit > 0) or !std.math.isFinite(unit) or @as(f64, unit) != r.unit) return error.BadUnit;
        const row_bytes = try mul(fq.codes.rowWords(cd, r.shape[1]), 4);
        if (r.parts.streams.len != try mul(r.shape[0], row_bytes)) return error.BadPartSize;
        try checkScales(r.parts.scale, r.shape[0]);
        return;
    }
    if (coded(r) and r.rot_in == 1 and r.rot_out == 1) {
        _ = try fitq_plan.record(r, &.{}, 1);
        return;
    }
    return error.UnsupportedKind;
}

fn rowStoredBytes(r: *const Record) !u64 {
    return switch (r.kind) {
        .int8row => add(r.parts.u8.len, r.parts.scale.len),
        .packedrow => add(r.parts.streams.len, r.parts.scale.len),
        .@"packed" => add(r.parts.streams.len, r.parts.s_row.len),
        .plain8 => add(r.parts.u8.len, r.parts.s_row.len),
        else => error.UnsupportedKind,
    };
}

fn expertRecord(index: fq.Index, buf: []u8, pre: []const u8, layer: usize, id: usize, part: []const u8, alias: []const u8) !?*const Record {
    const full = try std.fmt.bufPrint(buf, "{s}layers.{d}.mlp.experts.{d}.{s}.weight", .{ pre, layer, id, part });
    const a = try lookup(index, full);
    const short = try std.fmt.bufPrint(buf, "{s}layers.{d}.mlp.experts.{d}.{s}.weight", .{ pre, layer, id, alias });
    const b = try lookup(index, short);
    if (a != null and b != null) return error.FitqAmbiguousExpert;
    return a orelse b;
}

/// Validates one routed expert's gate/up (fused or split) and down matrices for Metal 3.2 dispatch.
pub fn expert(index: fq.Index, pre: []const u8, layer: usize, id: usize, width: usize, dims: usize) !Expert {
    var buf: [320]u8 = undefined;
    const gu = try expertRecord(index, &buf, pre, layer, id, "gate_up_proj", "gate_up");
    const gate = try expertRecord(index, &buf, pre, layer, id, "gate_proj", "gate");
    const up = try expertRecord(index, &buf, pre, layer, id, "up_proj", "up");
    const down = (try expertRecord(index, &buf, pre, layer, id, "down_proj", "down")) orelse return error.MissingTensor;
    const down_proj = try matrix(index, down, dims, width);
    if (gu) |r| {
        if (gate != null or up != null) return error.FitqAmbiguousExpert;
        const fused_n = std.math.mul(usize, width, 2) catch return error.Overflow;
        return .{ .gu = try matrix(index, r, fused_n, dims), .down = down_proj };
    }
    const gate_rec = gate orelse return error.MissingTensor;
    const up_rec = up orelse return error.MissingTensor;
    return .{ .gu = try fuse(index, gate_rec, up_rec, width, dims), .down = down_proj };
}

/// Validates that all experts in one MoE bank share Metal 3.2 geometry, code, unit and rotations.
pub fn batchExperts(list: []const Expert, comptime is_gu: bool) !Plan {
    if (list.len == 0) return error.BadShape;
    const first = if (is_gu) list[0].gu.plan else list[0].down.plan;
    for (list[1..]) |e| {
        const cur = if (is_gu) e.gu.plan else e.down.plan;
        if (cur.args.rot_in != first.args.rot_in or cur.args.rot_out != first.args.rot_out)
            return error.FitqExpertRotation;
        if (!fitq_plan.sameExpert(first, cur)) return error.MixedExperts;
    }
    var args = first.args;
    args.experts = std.math.cast(u32, list.len) orelse return error.BadShape;
    return .{ .args = args, .layout = try fitq_plan.storage(args) };
}

/// Validates every Qwen4 dense, GDN, indexed-attention, MoE, shared-expert and PLE record in `index`.
pub fn inventory(a: std.mem.Allocator, index: fq.Index, c: *const cfg.Config, ns: schema.Namespace, header: st.Header, p: *cfg.Problem) !Inventory {
    if (index.isFitq2()) return error.UnsupportedFitqVersion;
    if (c.quant.mode != .bf16) return p.reject("FITQ records require the original unquantized config");
    if (c.experts > 0) {
        if (c.top_k == 0 or c.top_k > c.experts) return error.Qwen4RouterGeometry;
        if (c.intermediate < 16 or c.intermediate % 16 != 0) return error.BadShape;
    }
    var sink: Sink = .{ .a = a, .index = index, .header = header, .ns = ns, .p = p, .tied = c.tie_embeddings };
    defer sink.used.deinit(a);
    errdefer sink.dense.deinit(a);
    errdefer sink.row_tables.deinit(a);
    var ple: schema.PackedPle = .bf16;
    for (header.keys(), header.values()) |name, e| {
        if (std.mem.indexOf(u8, name, ".ngram_embedding.shard_") != null and e.dtype == .f8_e4m3) ple = .scaled_fp8;
    }
    sink.stats.packed_ple = ple;
    try schema.walkPacked(c, ns, ple, &sink, p);
    const layers = try a.alloc(LayerExperts, if (c.experts > 0) c.layers else 0);
    var loaded: usize = 0;
    errdefer {
        for (layers[0..loaded]) |l| a.free(l.experts);
        a.free(layers);
    }
    for (layers, 0..) |*l, i| {
        const list = try a.alloc(Expert, c.experts);
        errdefer a.free(list);
        for (list, 0..) |*e, id| {
            e.* = try expert(index, ns.prefix(), i, id, c.intermediate, c.hidden);
            try sink.mark(e.gu.first);
            if (e.gu.second) |r| try sink.mark(r);
            try sink.mark(e.down.first);
        }
        const gu_plan = try batchExperts(list, true);
        const down_plan = try batchExperts(list, false);
        l.* = .{ .layer = i, .experts = list, .gu_plan = gu_plan, .down_plan = down_plan };
        loaded += 1;
    }
    for (index.records) |*r| {
        if (r.kind == .signs or sink.used.contains(r.name) or unread(c, ns, r.name)) continue;
        return p.reject(r.name);
    }
    for (index.skipped) |r| if (!unread(c, ns, r.name)) return p.reject(r.name);
    const dense_slice = try sink.dense.toOwnedSlice(a);
    errdefer a.free(dense_slice);
    const row_slice = try sink.row_tables.toOwnedSlice(a);
    return .{
        .dense = dense_slice,
        .layers = layers,
        .row_tables = row_slice,
        .exact_bytes = sink.exact_bytes,
        .stats = sink.stats,
    };
}

pub fn freeInventory(a: std.mem.Allocator, inv: Inventory) void {
    a.free(inv.dense);
    for (inv.layers) |l| a.free(l.experts);
    a.free(inv.layers);
    a.free(inv.row_tables);
}

fn unread(c: *const cfg.Config, ns: schema.Namespace, name: []const u8) bool {
    return (c.mtp_layers > 0 and std.mem.startsWith(u8, name, "mtp.")) or
        (c.vision and ns == .conditional and std.mem.startsWith(u8, name, "model.visual."));
}

const Sink = struct {
    a: std.mem.Allocator,
    index: fq.Index,
    header: st.Header,
    ns: schema.Namespace,
    p: *cfg.Problem,
    tied: bool,
    used: std.StringHashMapUnmanaged(void) = .empty,
    dense: std.ArrayList(DenseEntry) = .empty,
    row_tables: std.ArrayList(RowTableEntry) = .empty,
    exact_bytes: u64 = 0,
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
            const expected = try exactExpectedBytes(r);
            if (r.parts.data.len != expected) return error.BadPartSize;
            s.exact_bytes = try add(s.exact_bytes, try alignUp(expected));
        } else if (want.role == .embedding or want.role == .bf16_table) {
            try rows(r);
            if (r.shape[0] != want.shape.dims[0] or r.shape[1] != want.shape.dims[1]) return error.BadShape;
            if (s.tied and want.role == .embedding and std.mem.endsWith(u8, name, "embed_tokens"))
                return s.p.reject("FITQ tied embeddings require exact records");
            const decoded = try alignUp(try mul(try mul(r.shape[0], r.shape[1]), 2));
            try s.row_tables.append(s.a, .{
                .name = r.name,
                .layer = layerOf(s.ns, r.name),
                .role = want.role,
                .record = r,
                .decoded_bytes = decoded,
                .stored_bytes = try rowStoredBytes(r),
            });
        } else if (want.role == .matrix) {
            const proj = try matrix(s.index, r, want.shape.dims[0], want.shape.dims[1]);
            try s.dense.append(s.a, .{ .name = r.name, .layer = layerOf(s.ns, r.name), .projection = proj });
        } else return error.UnsupportedKind;
        if (is_matrix) s.stats.matrices += 1;
        try s.mark(r);
    }
};

test "Qwen4 Metal FITQ 1.0 contract refuses FITQ 2.0 plain8 and packed records" {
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
