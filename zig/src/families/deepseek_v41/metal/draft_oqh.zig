const std = @import("std");
const host = @import("dsv41");
const Info = host.pack.Info;
const t = std.testing;

pub fn checkPack(a: std.mem.Allocator, io: std.Io, dir: []const u8, binding: anytype, pack: *host.pack.Pack) !void {
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const cfg = if (binding) |bound| try bound.readConfig(a) else try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20));
    defer a.free(cfg);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, cfg, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadDraftShape;
    const report = try validate(pack, parsed.value.object);
    if (report.bytes > 8 * 1024 * 1024 * 1024) return error.BadDraftShape;
    std.log.info("oQh DSpark opt-in: {d} bytes validated", .{report.bytes});
}

test "oQh packed draft rejects mixed dimensions and byte lies" {
    var w: Info = .{ .file = 0, .start = 0, .rank = 2, .shape = @splat(0), .dtype = .u32, .nbytes = 64 };
    w.shape[0] = 2;
    w.shape[1] = 8;
    var sc = w;
    sc.dtype = .u8;
    sc.shape[1] = 1;
    sc.nbytes = 2;
    try t.expectEqual(66, try pairBytes(w, sc, 0, 2, 32, 8));
    try t.expectError(error.BadDraftShape, pairBytes(w, sc, 0, 2, 32, 4));
    try t.expectError(error.BadDraftShape, pairBytes(w, sc, 0, 2, 31, 8));
    sc.nbytes = 1;
    try t.expectError(error.BadDraftShape, pairBytes(w, sc, 0, 2, 32, 8));
    sc.nbytes = 2;
    sc.dtype = .bf16;
    try t.expectError(error.BadDraftShape, pairBytes(w, sc, 0, 2, 32, 8));
    w.rank = 3;
    w.shape[0] = 2;
    w.shape[1] = 2;
    w.shape[2] = 4;
    sc = w;
    sc.dtype = .u8;
    sc.shape[2] = 1;
    sc.nbytes = 4;
    try t.expectEqual(68, try pairBytes(w, sc, 2, 2, 32, 4));
    try t.expectError(error.BadDraftShape, pairBytes(w, sc, 1, 2, 32, 4));
    w.shape[0] = std.math.maxInt(usize);
    sc.shape[0] = w.shape[0];
    try t.expectError(error.Overflow, pairBytes(w, sc, w.shape[0], 2, 32, 4));
}

pub fn pairBytes(w: Info, s: Info, experts: usize, n: usize, k: usize, bits: u8) !u64 {
    if (k == 0 or k % 32 != 0) return error.BadDraftShape;
    if (w.nbytes == 0 or s.nbytes == 0) return error.BadDraftShape;
    if (bits != 8 and bits != 4) return error.BadDraftShape;
    if (bits == 8) {
        if (experts != 0) return error.BadDraftShape;
        if (!w.is(.u32, &.{ n, k / 4 }) or !s.is(.u8, &.{ n, k / 32 })) return error.BadDraftShape;
    } else {
        if (experts == 0) return error.BadDraftShape;
        if (!w.is(.u32, &.{ experts, n, k / 8 }) or !s.is(.u8, &.{ experts, n, k / 32 })) return error.BadDraftShape;
    }
    const rows = try std.math.mul(u64, @max(experts, 1), n);
    const blocks = try std.math.mul(u64, rows, k / 32);
    if (s.nbytes != blocks) return error.BadDraftShape;
    const wbytes = try std.math.mul(u64, blocks, if (bits == 8) @as(u64, 32) else 16);
    if (w.nbytes != wbytes) return error.BadDraftShape;
    return try std.math.add(u64, w.nbytes, s.nbytes);
}

const Spec = struct { suffix: []const u8, n: usize, k: usize, experts: usize = 0 };
const matrices = [_]Spec{
    .{ .suffix = "attn.wq_a", .n = 1280, .k = 5120 },                      .{ .suffix = "attn.wq_b", .n = 32768, .k = 1280 },
    .{ .suffix = "attn.wkv", .n = 512, .k = 5120 },                        .{ .suffix = "attn.wo_b", .n = 5120, .k = 8192 },
    .{ .suffix = "ffn.shared_experts.w1", .n = 2304, .k = 5120 },          .{ .suffix = "ffn.shared_experts.w2", .n = 5120, .k = 2304 },
    .{ .suffix = "ffn.shared_experts.w3", .n = 2304, .k = 5120 },          .{ .suffix = "ffn.experts.w1", .n = 2304, .k = 5120, .experts = 128 },
    .{ .suffix = "ffn.experts.w2", .n = 5120, .k = 2304, .experts = 128 }, .{ .suffix = "ffn.experts.w3", .n = 2304, .k = 5120, .experts = 128 },
    .{ .suffix = "main_proj", .n = 5120, .k = 15360 },
};
const Map = std.json.ObjectMap;
fn field(map: Map, key: []const u8) !Map {
    const obj = map.get(key) orelse return error.MissingDraftField;
    if (obj != .object) return error.BadDraftField;
    return obj.object;
}
fn integer(map: Map, key: []const u8, want: i64) !void {
    const val = map.get(key) orelse return error.MissingDraftField;
    if (val != .integer or val.integer != want) return error.BadDraftField;
}
const Report = struct { bytes: u64 = 0, mx8: usize = 0, mx4: usize = 0, plain: usize = 0 };
pub fn validate(pack: *const host.pack.Pack, top: Map) !Report {
    const cfg = try field(top, "omlx_deepseek_v41");
    try integer(cfg, "version", 1);
    try integer(cfg, "excluded_draft_tensors", 0);
    const preserve = cfg.get("preserve_mtp") orelse return error.MissingDraftField;
    if (preserve != .bool or !preserve.bool) return error.NoDraft;
    const modules = try field(cfg, "quantized_modules");
    var count: usize = 0;
    for (modules.keys()) |key| {
        if (std.mem.startsWith(u8, key, "language_model.mtp.")) count += 1;
    }
    if (count != 31) return error.BadDraftCount;
    count = 0;
    for (pack.names.keys()) |key| {
        if (std.mem.startsWith(u8, key, "language_model.mtp.")) count += 1;
    }
    if (count != 112) return error.BadDraftCount;
    var result: Report = .{};
    for (0..3) |i| {
        var buf: [160]u8 = undefined;
        var keybuf: [192]u8 = undefined;
        for (matrices) |spec| {
            if (i != 0 and std.mem.eql(u8, spec.suffix, "main_proj")) continue;
            const prefix = try std.fmt.bufPrint(&buf, "language_model.mtp.{d}.{s}", .{ i, spec.suffix });
            const entry = try field(modules, prefix);
            const bits: u8 = if (spec.experts == 0) 8 else 4;
            try integer(entry, "bits", bits);
            const mode = entry.get("mode") orelse return error.BadDraftField;
            if (entry.count() != 2 or mode != .string or !std.mem.eql(u8, mode.string, if (bits == 8) "mxfp8" else "mxfp4")) return error.BadDraftField;
            const w = try pack.need(try std.fmt.bufPrint(&keybuf, "{s}.weight", .{prefix}));
            const sc = try pack.need(try std.fmt.bufPrint(&keybuf, "{s}.scales", .{prefix}));
            result.bytes = try std.math.add(u64, result.bytes, try pairBytes(w, sc, spec.experts, spec.n, spec.k, bits));
            if (bits == 8) result.mx8 += 1 else result.mx4 += 1;
        }
        const native = struct { suffix: []const u8, dtype: host.pack.DType, dims: []const usize, stage: ?usize = null };
        for ([_]native{
            .{ .suffix = "attn.attn_sink", .dtype = .f32, .dims = &.{64} },
            .{ .suffix = "attn.kv_norm.weight", .dtype = .bf16, .dims = &.{512} },
            .{ .suffix = "attn.q_norm.weight", .dtype = .bf16, .dims = &.{1280} },
            .{ .suffix = "attn.wo_a.weight", .dtype = .bf16, .dims = &.{ 8192, 4096 } },
            .{ .suffix = "attn_norm.weight", .dtype = .bf16, .dims = &.{5120} },
            .{ .suffix = "ffn.gate.bias", .dtype = .f32, .dims = &.{128} },
            .{ .suffix = "ffn.gate.bias_vl", .dtype = .f32, .dims = &.{128} },
            .{ .suffix = "ffn.gate.weight", .dtype = .bf16, .dims = &.{ 128, 5120 } },
            .{ .suffix = "ffn_norm.weight", .dtype = .bf16, .dims = &.{5120} },
            .{ .suffix = "hc_attn_base", .dtype = .f32, .dims = &.{24} },
            .{ .suffix = "hc_attn_fn", .dtype = .f32, .dims = &.{ 24, 20480 } },
            .{ .suffix = "hc_attn_scale", .dtype = .f32, .dims = &.{3} },
            .{ .suffix = "hc_ffn_base", .dtype = .f32, .dims = &.{24} },
            .{ .suffix = "hc_ffn_fn", .dtype = .f32, .dims = &.{ 24, 20480 } },
            .{ .suffix = "hc_ffn_scale", .dtype = .f32, .dims = &.{3} },
            .{ .suffix = "main_norm.weight", .dtype = .bf16, .dims = &.{5120}, .stage = 0 },
            .{ .suffix = "confidence_head.proj.weight", .dtype = .bf16, .dims = &.{ 1, 5376 }, .stage = 2 },
            .{ .suffix = "markov_head.embed.weight", .dtype = .bf16, .dims = &.{ 129280, 256 }, .stage = 2 },
            .{ .suffix = "markov_head.head.weight", .dtype = .bf16, .dims = &.{ 129280, 256 }, .stage = 2 },
            .{ .suffix = "norm.weight", .dtype = .bf16, .dims = &.{5120}, .stage = 2 },
        }) |part| {
            if (part.stage != null and part.stage.? != i) continue;
            const info = try pack.need(try std.fmt.bufPrint(&buf, "language_model.mtp.{d}.{s}", .{ i, part.suffix }));
            if (!info.is(part.dtype, part.dims)) return error.BadDraftShape;
            result.bytes = try std.math.add(u64, result.bytes, info.nbytes);
            result.plain += 1;
        }
    }
    return result;
}
const Range = struct { offset: u64, len: u64 };
pub fn expertRange(bytes: u64, id: u32) !Range {
    if (id >= 128 or bytes == 0 or bytes % 128 != 0) return error.BadDraftShape;
    const len = bytes / 128;
    return .{ .offset = try std.math.mul(u64, id, len), .len = len };
}

pub fn expertRows(pack: *const host.pack.Pack, io: std.Io, stage: u32, proj: u32, id: u32, first: u32, w: []u8, s: []u8) !void {
    if (stage >= 3 or proj < 1 or proj > 3) return error.BadDraftShape;
    const spec = matrices[7 + proj - 1];
    var buf: [160]u8 = undefined;
    const wi = try pack.need(try std.fmt.bufPrint(&buf, "language_model.mtp.{d}.{s}.weight", .{ stage, spec.suffix }));
    const si = try pack.need(try std.fmt.bufPrint(&buf, "language_model.mtp.{d}.{s}.scales", .{ stage, spec.suffix }));
    _ = try pairBytes(wi, si, 128, spec.n, spec.k, 4);
    const rows = w.len / (spec.k / 2);
    if (rows == 0 or first >= spec.n or rows > spec.n - first or w.len != rows * (spec.k / 2) or s.len != rows * (spec.k / 32)) return error.BadDraftShape;
    const codes = try expertRange(wi.nbytes, id);
    const scales = try expertRange(si.nbytes, id);
    try pack.read(io, wi, .{ .offset = codes.offset + first * (spec.k / 2), .len = w.len }, w);
    try pack.read(io, si, .{ .offset = scales.offset + first * (spec.k / 32), .len = s.len }, s);
}
const weights = @import("weights.zig");
const mtl = @import("metal");
const Config = host.config.Config;
const Stage = struct { dense: [7]weights.Fp8Place, oa: weights.Place, stack: [3]weights.Fp8Place };
fn queue(l: *weights.Loader, stage: u32, spec: Spec) !weights.Fp8Place {
    var buf: [144]u8 = undefined;
    const w = try l.pack.need(try std.fmt.bufPrint(&buf, "language_model.mtp.{d}.{s}.weight", .{ stage, spec.suffix }));
    const sc = try l.pack.need(try std.fmt.bufPrint(&buf, "language_model.mtp.{d}.{s}.scales", .{ stage, spec.suffix }));
    _ = try pairBytes(w, sc, spec.experts, spec.n, spec.k, if (spec.experts > 0) 4 else 8);
    return .{ .w = try l.add(w, .raw, 16), .s = try l.add(sc, .raw, 8), .n = @intCast(spec.n), .k = @intCast(spec.k) };
}
pub fn mainPlace(l: *weights.Loader) !weights.Fp8Place {
    return queue(l, 0, matrices[10]);
}
pub fn planStage(l: *weights.Loader, c: *const Config, stage: u32, off: *[24]weights.Place) !Stage {
    if (stage >= 3 or c.mtp_layers != 3 or c.dspark_experts != 128 or c.dspark_topk != 3 or c.hidden != 5120 or c.expert_width != 2304 or l.map != null) return error.BadDraftShape;
    var b: [64]u8 = undefined;
    const prefix = try std.fmt.bufPrint(&b, "language_model.mtp.{d}", .{stage});
    const natives = try host.names.blockNatives(c, c.layers + stage);
    for (natives.items(), 0..) |spec, i| off[i] = try l.native(prefix, spec);
    var p: Stage = undefined;
    for (&p.dense, 0..) |*dst, i| dst.* = try queue(l, stage, matrices[i]);
    for (&p.stack, 0..) |*dst, i| dst.* = try queue(l, stage, matrices[7 + i]);
    const oa = try l.pack.need(try std.fmt.bufPrint(&b, "language_model.mtp.{d}.attn.wo_a.weight", .{stage}));
    if (!oa.is(.bf16, &.{ 8192, 4096 })) return error.BadDraftShape;
    p.oa = try l.add(oa, .raw, 16);
    return p;
}
fn bind(a: mtl.Buffer, v: weights.Fp8Place) weights.Fp8 {
    var f = weights.fix(a, v);
    f.mxfp8 = true;
    return f;
}
pub fn loadStage(w: *weights.Layer, l: *weights.Loader, io: std.Io, device: mtl.Device, c: *const Config, id: u32, off: *[24]weights.Place) !void {
    const p = try planStage(l, c, id - c.layers, off);
    const Ptr = @import("experts.zig").ExpertPtrs;
    const a = try device.buffer(l.size, mtl.ResourceOptions.shared_untracked);
    errdefer a.deinit();
    try l.fill(io, a.contents()[0..l.size]);
    const table = try device.buffer(128 * @sizeOf(Ptr), mtl.ResourceOptions.shared_untracked);
    errdefer table.deinit();
    for (table.slice(Ptr, 128), 0..) |*entry, i| {
        var addr: [6]u64 = undefined;
        for ([_]usize{ 0, 2, 1 }, 0..) |j, b| {
            const f = p.stack[j];
            const elems = @as(u64, f.n) * f.k;
            addr[2 * b] = a.gpuAddress() + f.w.off + i * (elems / 2);
            addr[2 * b + 1] = a.gpuAddress() + f.s.off + i * (elems / 32);
        }
        entry.* = .{ .w1p = addr[0], .w1s = addr[1], .w3p = addr[2], .w3s = addr[3], .w2p = addr[4], .w2s = addr[5] };
    }
    w.arena = a;
    w.table = table;
    w.setBacking(a, l);
    w.wq_a = bind(a, p.dense[0]);
    w.wq_b = bind(a, p.dense[1]);
    w.wkv = bind(a, p.dense[2]);
    w.wo_b = bind(a, p.dense[3]);
    for (&w.shared, p.dense[4..]) |*dst, v| dst.* = bind(a, v);
    w.wo_a_bf16 = p.oa.ref(a);
    w.wo_a = .{ .w = p.oa.ref(a), .s = .{ .buf = a }, .k = 4096, .n = 8192 };
    w.ix_wq_b = null;
    w.ix_wk = null;
    w.ix_wp = null;
    w.comp_norm = null;
    w.ix_k_norm = null;
    w.comp_wkv = null;
    w.comp_wgate = null;
    w.engram = null;
}
