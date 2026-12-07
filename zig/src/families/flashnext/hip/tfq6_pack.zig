//! Single-device HIP loader and admission helper for split Qwen4 TFQ v6 (`.tffp6`) MoE sidecar shards.
const std = @import("std");
const core = @import("core");
const hip = @import("hip");
const config = @import("../config.zig");
const index = @import("../index.zig");
const model = @import("model.zig");

/// Single-device TFQ6 gate and MTP root selection shared by `engine.zig`.
pub fn openCheck(io: std.Io, dir: []const u8, world: usize, act: model.Kind, mtp_layers: usize, quant_format: config.QuantFormat, map: std.json.ObjectMap) !struct { has_tfq6: bool, mtp_root: ?[]const u8 } {
    const has_tfq6 = try marked(io, dir);
    if (has_tfq6 and (world > 1 or quant_format != .mlx)) return error.UnsupportedFormat;
    if ((has_tfq6 or quant_format == .modelopt_nvfp4) and act != .bf16) return error.UnsupportedActivation;
    if (has_tfq6) {
        if (mtp_layers > 0) std.log.warn("Flash Next HIP: TFQ6 checkpoint skips MTP drafting", .{});
        return .{ .has_tfq6 = true, .mtp_root = null };
    }
    return .{ .has_tfq6 = false, .mtp_root = index.optionalMtpRoot(map, mtp_layers, quant_format) };
}

const Allocator = std.mem.Allocator;
const quant = core.quant;
const tfq6 = core.tfq6_format;
const layout = core.tfq6_moe_layout;
const Tensor = core.checkpoint.Tensor;

fn isShardName(name: []const u8) bool {
    if (!std.mem.startsWith(u8, name, "moe_L") or !std.mem.endsWith(u8, name, ".tffp6")) return false;
    const digits = name["moe_L".len .. name.len - ".tffp6".len];
    if (digits.len == 0) return false;
    for (digits) |ch| if (!std.ascii.isDigit(ch)) return false;
    return true;
}

/// Returns true when `dir` contains any regular (or symlinked-to-regular) `moe_L<digits>.tffp6` sidecar file.
pub fn marked(io: std.Io, dir: []const u8) !bool {
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var it = d.iterate();
    while (try it.next(io)) |entry| {
        if (!isShardName(entry.name)) continue;
        if (entry.kind == .file) return true;
        if (entry.kind == .sym_link or entry.kind == .unknown) {
            const st = try d.statFile(io, entry.name, .{});
            if (st.kind == .file) return true;
        }
    }
    return false;
}

fn shardName(buf: []u8, layer: usize) ![]const u8 {
    return std.fmt.bufPrint(buf, "moe_L{d:0>2}.tffp6", .{layer});
}

fn checkGeometry(c: *const config.Config) !void {
    if (c.experts == 0 or c.hidden == 0 or c.expert_width == 0) return error.InvalidTfq6Geometry;
    if (c.hidden % 128 != 0 or c.expert_width % 128 != 0 or c.shared_width != c.expert_width)
        return error.InvalidTfq6Geometry;
    const e = std.math.cast(u32, c.experts) orelse return error.InvalidTfq6Geometry;
    _ = std.math.add(u32, e, 1) catch return error.InvalidTfq6Geometry;
    _ = std.math.cast(u32, c.hidden) orelse return error.InvalidTfq6Geometry;
    _ = std.math.cast(u32, c.expert_width) orelse return error.InvalidTfq6Geometry;
    _ = std.math.cast(u32, c.shared_width) orelse return error.InvalidTfq6Geometry;
}

fn rangeFits(off: u64, size: u64, limit: u64) bool {
    const end = std.math.add(u64, off, size) catch return false;
    return end <= limit;
}

fn openRegular(io: std.Io, path: []const u8) !std.Io.File {
    const st = try std.Io.Dir.cwd().statFile(io, path, .{});
    if (st.kind != .file) return error.InvalidTfq6Shard;
    return std.Io.Dir.cwd().openFile(io, path, .{});
}

fn inspect(io: std.Io, file: std.Io.File, experts: usize) !usize {
    const stat = try file.stat(io);
    const len = std.math.cast(usize, stat.size) orelse return error.InvalidTfq6Shard;
    const total_experts = std.math.add(u64, experts, 1) catch return error.InvalidTfq6Geometry;
    const tensors = std.math.mul(u64, total_experts, 3) catch return error.InvalidTfq6Geometry;
    const meta_bytes = std.math.mul(u64, tensors, @sizeOf(tfq6.Tfp6TensorMeta)) catch return error.InvalidTfq6Shard;
    const minimum = std.math.add(u64, @sizeOf(tfq6.Tfp6Header), meta_bytes) catch return error.InvalidTfq6Shard;
    if (stat.kind != .file or len < minimum or len % tfq6.align_16k != 0) return error.InvalidTfq6Shard;
    var header: [@sizeOf(tfq6.Tfp6Header)]u8 = undefined;
    if (try file.readPositionalAll(io, &header, 0) != header.len) return error.InvalidTfq6Shard;
    const h = std.mem.bytesToValue(tfq6.Tfp6Header, &header);
    if (h.magic != tfq6.magic_tfp6 or h.version != tfq6.format_version or h.num_tensors != tensors)
        return error.InvalidTfq6Shard;
    if ((h.flags & ~tfq6.valid_hdr_flags) != 0) return error.InvalidTfq6Shard;
    if ((h.off_scales % tfq6.align_16k) != 0 or (h.off_su_sv % tfq6.align_16k) != 0 or
        (h.off_weights % tfq6.align_16k) != 0) return error.InvalidTfq6Shard;
    const sc_bytes = std.math.mul(u64, h.total_scale_halfs, 2) catch return error.InvalidTfq6Shard;
    const w_bytes = std.math.mul(u64, h.total_weight_words, 4) catch return error.InvalidTfq6Shard;
    if (h.off_meta < @sizeOf(tfq6.Tfp6Header) or !rangeFits(h.off_meta, meta_bytes, h.off_scales) or
        !rangeFits(h.off_scales, sc_bytes, h.off_su_sv) or h.off_su_sv > h.off_weights or
        h.off_weights >= len or !rangeFits(h.off_weights, w_bytes, len)) return error.InvalidTfq6Shard;
    return len;
}

/// Validates every `moe_L00..L{layers-1}.tffp6` header and returns total device bytes (shards plus ExpertMeta tables).
pub fn shardBytes(a: Allocator, io: std.Io, dir: []const u8, c: *const config.Config) !u64 {
    try checkGeometry(c);
    const total_experts = std.math.add(u64, c.experts, 1) catch return error.InvalidTfq6Geometry;
    const meta_bytes = std.math.mul(u64, total_experts, @sizeOf(tfq6.ExpertMeta)) catch return error.InvalidTfq6Geometry;
    var total: u64 = 0;
    for (0..c.layers) |layer| {
        var buf: [48]u8 = undefined;
        const name = try shardName(&buf, layer);
        const path = try std.fs.path.join(a, &.{ dir, name });
        defer a.free(path);
        const file = try openRegular(io, path);
        defer file.close(io);
        const len = try inspect(io, file, c.experts);
        total = try std.math.add(u64, total, try std.math.add(u64, len, meta_bytes));
    }
    return total;
}

const Proj = *align(1) const tfq6.Tfp6TensorMeta;

/// Converts one uniform A16 or A8 `(gate, up, down)` triple into the 80-byte device `ExpertMeta` descriptor.
pub fn expertMeta(gate: Proj, up: Proj, down: Proj, prefers_a8: bool) !tfq6.ExpertMeta {
    for ([_]Proj{ gate, up, down }) |p| {
        if (p.hasA8() != prefers_a8) return error.Tfq6MixedA8Group;
        if (p.isMixed() or p.r != p.origR() or p.c != p.origC()) return error.InvalidTfq6Geometry;
    }
    var em = std.mem.zeroes(tfq6.ExpertMeta);
    em.gate_word_off = gate.word_off;
    em.up_word_off = up.word_off;
    em.down_word_off = down.word_off;
    em.gate_sc_off = gate.sc_off;
    em.up_sc_off = up.sc_off;
    em.down_sc_off = down.sc_off;
    em.gate_su_off = if (gate.hasSu()) gate.su_off else 0;
    em.gate_sv_off = if (gate.hasSv()) gate.sv_off else 0;
    em.up_su_off = if (up.hasSu()) up.su_off else 0;
    em.up_sv_off = if (up.hasSv()) up.sv_off else 0;
    em.down_su_off = if (down.hasSu()) down.su_off else 0;
    em.down_sv_off = if (down.hasSv()) down.sv_off else 0;
    em.gate_rate_x2 = gate.rate_x2;
    em.up_rate_x2 = up.rate_x2;
    em.down_rate_x2 = down.rate_x2;
    em.flags = (@as(u32, @intFromBool(gate.hasSu())) << 0) | (@as(u32, @intFromBool(gate.hasSv())) << 1) |
        (@as(u32, @intFromBool(up.hasSu())) << 2) | (@as(u32, @intFromBool(up.hasSv())) << 3) |
        (@as(u32, @intFromBool(down.hasSu())) << 4) | (@as(u32, @intFromBool(down.hasSv())) << 5) |
        (@as(u32, @intFromBool(prefers_a8)) << 6);
    return em;
}

fn routerRows(a: Allocator, t: anytype, stem: []const u8, want_rows: usize, want_cols: usize) ![]f32 {
    var b1: [256]u8 = undefined;
    var b2: [256]u8 = undefined;
    const w = try t.get(try std.fmt.bufPrint(&b1, "{s}.weight", .{stem}));
    if (quant.convert.isFloat(w.dtype)) {
        if (w.rank != 2 or w.shape[0] != want_rows or w.shape[1] != want_cols)
            return error.UnexpectedTensor;
        const wide = try quant.convert.float32(a, w);
        defer if (wide.bytes.ptr != w.bytes.ptr) a.free(wide.bytes);
        const out = try a.alloc(f32, want_rows * want_cols);
        for (out, 0..) |*o, i| o.* = quant.convert.load(.f32, wide.bytes, i);
        return out;
    }
    const group = (try t.width(stem)).group;
    const sc = try t.get(try std.fmt.bufPrint(&b1, "{s}.scales", .{stem}));
    const bi = try t.get(try std.fmt.bufPrint(&b2, "{s}.biases", .{stem}));
    if (w.rank != 2 or sc.rank != 2 or w.shape[0] != want_rows or sc.shape[1] * group != want_cols)
        return error.UnexpectedTensor;
    return quant.mlx.dequant(a, w, sc, bi, group);
}

/// Loads `[E + 1, D]` router rows (routed gate + shared gate) in BF16 and widened FP32, matching `core.quant.experts`.
fn loadRouter(a: Allocator, t: anytype, u: quant.Uploader, base: []const u8, experts: usize, hidden: usize) !struct { rows32: u64, rows16: u64 } {
    var b1: [256]u8 = undefined;
    var b2: [256]u8 = undefined;
    const gate = try routerRows(a, t, try std.fmt.bufPrint(&b1, "{s}.mlp.gate", .{base}), experts, hidden);
    const sgate = try routerRows(a, t, try std.fmt.bufPrint(&b2, "{s}.mlp.shared_expert_gate", .{base}), 1, hidden);
    const rows = experts + 1;
    const r16 = try a.alloc(u8, rows * hidden * 2);
    const r32 = try a.alloc(u8, rows * hidden * 4);
    var at: usize = 0;
    for ([_][]f32{ gate, sgate }) |part| for (part) |v| {
        const half = quant.convert.bf16(v);
        std.mem.writeInt(u16, r16[2 * at ..][0..2], half, .little);
        std.mem.writeInt(u32, r32[4 * at ..][0..4], @as(u32, half) << 16, .little);
        at += 1;
    };
    const t16: Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ rows, hidden, 1, 1, 1 }, .bytes = r16 };
    const t32: Tensor = .{ .dtype = .f32, .rank = 2, .shape = .{ rows, hidden, 1, 1, 1 }, .bytes = r32 };
    return .{ .rows32 = (try u.tensor(t32)).ptr, .rows16 = (try u.tensor(t16)).ptr };
}

fn uploadBytes(up: hip.Upload, bytes: []const u8) !u64 {
    var b = try hip.DeviceBuffer.fromHost(up.r, bytes);
    errdefer b.free();
    try up.buffers.append(up.gpa, b);
    return b.base();
}

/// Loads one layer's `.tffp6` shard (routed + stacked shared at index E) and BF16/FP32 router onto `up`.
pub fn loadRouted(a: Allocator, io: std.Io, up: hip.Upload, t: anytype, dir: []const u8, layer: usize, base: []const u8, c: *const config.Config) !model.Routed {
    try checkGeometry(c);
    var nbuf: [48]u8 = undefined;
    const name = try shardName(&nbuf, layer);
    const path = try std.fs.path.join(a, &.{ dir, name });
    defer a.free(path);
    const file = try openRegular(io, path);
    defer file.close(io);
    const len = try inspect(io, file, c.experts);

    var map = try std.Io.File.MemoryMap.create(io, file, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
    defer map.destroy(io);
    const views = try layout.read(a, map.memory, .{
        .experts = @intCast(c.experts),
        .hidden = @intCast(c.hidden),
        .intermediate = @intCast(c.expert_width),
        .shared_intermediate = @intCast(c.shared_width),
    });
    defer views.deinit(a);

    const prefers_a8 = try hip.tfq6.uniformMoe(views.shard.metas);
    const metas = try a.alloc(tfq6.ExpertMeta, c.experts + 1);
    defer a.free(metas);
    for (views.routed, 0..) |ex, i| metas[i] = try expertMeta(ex.gate, ex.up, ex.down, prefers_a8);
    const shared = views.shared orelse return error.MissingTfq6ExpertProjection;
    metas[c.experts] = try expertMeta(shared.gate, shared.up, shared.down, prefers_a8);

    const payload_base = try uploadBytes(up, map.memory);
    const metas_base = try uploadBytes(up, std.mem.sliceAsBytes(metas));

    const h = views.shard.header;
    const rtr = try loadRouter(a, t, up.uploader(), base, c.experts, c.hidden);
    return .{
        .rows32 = rtr.rows32,
        .rows16 = rtr.rows16,
        .top_k = c.topk,
        .rows = c.experts + 1,
        .remap = 0,
        .exact = true,
        .experts = .{
            .fused = std.mem.zeroes(model.Projection),
            .down = std.mem.zeroes(model.Projection),
            .count = c.experts + 1,
            .width = c.expert_width,
            .dims = c.hidden,
            .shared = null,
            .tfq6 = .{
                .words = payload_base + h.off_weights,
                .scales = payload_base + h.off_scales,
                .su_sv = if (h.off_su_sv > 0 and h.off_su_sv < len) payload_base + h.off_su_sv else 0,
                .metas = metas_base,
                .dims = @intCast(c.hidden),
                .inter = @intCast(c.expert_width),
                .experts = @intCast(c.experts + 1),
                .prefers_a8 = prefers_a8,
            },
        },
    };
}

test "tfq6_pack: marked detects regular numeric sidecars and expertMeta packs A16/A8 flags" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try std.testing.expect(!try marked(io, dir));
    // Non-numeric sidecar name, directory, and symlink-to-directory must be ignored; symlink-to-file must match
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_Lbackup.tffp6", .data = "" });
    try tmp.dir.createDir(io, "moe_L00.tffp6", .default_dir);
    try tmp.dir.symLink(io, "moe_L00.tffp6", "moe_L02.tffp6", .{ .is_directory = true });
    try std.testing.expect(!try marked(io, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "blob.bin", .data = "" });
    try tmp.dir.symLink(io, "blob.bin", "moe_L03.tffp6", .{});
    try std.testing.expect(try marked(io, dir));
    try tmp.dir.deleteFile(io, "moe_L03.tffp6");
    // Broken numeric sidecar symlink must surface its stat error instead of falling back silently
    try tmp.dir.symLink(io, "missing_blob.bin", "moe_L04.tffp6", .{});
    try std.testing.expectError(error.FileNotFound, marked(io, dir));
    try tmp.dir.deleteFile(io, "moe_L04.tffp6");
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L01.tffp6", .data = "" });
    try std.testing.expect(try marked(io, dir));

    var mg = std.mem.zeroes(tfq6.Tfp6TensorMeta);
    mg.r = 512;
    mg.c = 2048;
    mg.orig_r = 512;
    mg.orig_c = 2048;
    mg.rate_x2 = 9;
    mg.flags = tfq6.flag_has_su | tfq6.flag_has_sv | tfq6.flag_a8_hadamard;
    mg.word_off = 100;
    mg.sc_off = 20;
    mg.su_off = 30;
    mg.sv_off = 40;
    var mu = mg;
    mu.word_off = 200;
    mu.flags = tfq6.flag_has_su | tfq6.flag_a8_hadamard;
    var md = mg;
    md.r = 2048;
    md.c = 512;
    md.orig_r = 2048;
    md.orig_c = 512;
    md.word_off = 300;
    md.flags = tfq6.flag_has_sv | tfq6.flag_a8_hadamard;
    const em_a8 = try expertMeta(&mg, &mu, &md, true);
    try std.testing.expectEqual(@as(u64, 100), em_a8.gate_word_off);
    try std.testing.expectEqual(@as(u64, 200), em_a8.up_word_off);
    try std.testing.expectEqual(@as(u64, 300), em_a8.down_word_off);
    try std.testing.expectEqual(@as(u32, (1 << 0) | (1 << 1) | (1 << 2) | (1 << 5) | 64), em_a8.flags);
    try std.testing.expectError(error.Tfq6MixedA8Group, expertMeta(&mg, &mu, &md, false));
    mg.flags = tfq6.flag_has_su | tfq6.flag_has_sv;
    mu.flags = tfq6.flag_has_su;
    md.flags = tfq6.flag_has_sv;
    const em_a16 = try expertMeta(&mg, &mu, &md, false);
    try std.testing.expectEqual(@as(u32, (1 << 0) | (1 << 1) | (1 << 2) | (1 << 5)), em_a16.flags);
    mu.flags = tfq6.flag_has_su | tfq6.flag_a8_hadamard;
    try std.testing.expectError(error.Tfq6MixedA8Group, expertMeta(&mg, &mu, &md, false));
    mu.flags = tfq6.flag_per_rowblk_rate;
    try std.testing.expectError(error.InvalidTfq6Geometry, expertMeta(&mg, &mu, &md, false));
}

test "tfq6_pack: shardBytes validates header alignment/sections and routerRows reads float and MLX affine" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    var c = try config.parse(a, @embedFile("../fixtures/config.json"));
    defer c.deinit();
    c.layers = 1;
    c.experts = 2;
    c.hidden = 128;
    c.expert_width = 128;
    c.shared_width = 128;

    const shard_len: usize = tfq6.align_16k * 4;
    const buf = try a.alloc(u8, shard_len);
    defer a.free(buf);
    @memset(buf, 0);
    var h = std.mem.zeroes(tfq6.Tfp6Header);
    h.magic = tfq6.magic_tfp6;
    h.version = tfq6.format_version;
    h.num_tensors = @intCast((c.experts + 1) * 3);
    h.off_meta = @sizeOf(tfq6.Tfp6Header);
    h.off_scales = tfq6.align_16k;
    h.off_su_sv = tfq6.align_16k * 2;
    h.off_weights = tfq6.align_16k * 3;
    h.total_scale_halfs = 16;
    h.total_weight_words = 16;
    @memcpy(buf[0..@sizeOf(tfq6.Tfp6Header)], std.mem.asBytes(&h));
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L00.tffp6", .data = buf });
    const want_bytes: u64 = shard_len + (c.experts + 1) * @sizeOf(tfq6.ExpertMeta);
    try std.testing.expectEqual(want_bytes, try shardBytes(a, io, dir, &c));

    // Unaligned off_scales or inverted section offsets are refused
    var bad_h = h;
    bad_h.off_scales = tfq6.align_16k + 64;
    @memcpy(buf[0..@sizeOf(tfq6.Tfp6Header)], std.mem.asBytes(&bad_h));
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L00.tffp6", .data = buf });
    try std.testing.expectError(error.InvalidTfq6Shard, shardBytes(a, io, dir, &c));

    bad_h = h;
    bad_h.off_su_sv = tfq6.align_16k * 3;
    bad_h.off_weights = tfq6.align_16k * 2;
    @memcpy(buf[0..@sizeOf(tfq6.Tfp6Header)], std.mem.asBytes(&bad_h));
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L00.tffp6", .data = buf });
    try std.testing.expectError(error.InvalidTfq6Shard, shardBytes(a, io, dir, &c));

    // Unaligned file length and missing layer fail cleanly
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L00.tffp6", .data = buf[0 .. shard_len - 1] });
    try std.testing.expectError(error.InvalidTfq6Shard, shardBytes(a, io, dir, &c));
    c.layers = 2;
    @memcpy(buf[0..@sizeOf(tfq6.Tfp6Header)], std.mem.asBytes(&h));
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L00.tffp6", .data = buf });
    try std.testing.expectError(error.FileNotFound, shardBytes(a, io, dir, &c));

    // routerRows unpacks both float BF16 and MLX-affine (q4g32) routers
    const MockTables = struct {
        w_f: Tensor,
        w_q: Tensor,
        sc: Tensor,
        bi: Tensor,
        pub fn get(self: *const @This(), name: []const u8) !Tensor {
            if (std.mem.eql(u8, name, "f.weight")) return self.w_f;
            if (std.mem.eql(u8, name, "q.weight")) return self.w_q;
            if (std.mem.eql(u8, name, "q.scales")) return self.sc;
            if (std.mem.eql(u8, name, "q.biases")) return self.bi;
            return error.MissingTensor;
        }
        pub fn width(_: *const @This(), _: []const u8) !quant.mlx.Width {
            return .{ .bits = 4, .group = 32 };
        }
    };
    const bf_vals = [_]u16{ 0x3f80, 0x4000 }; // 1.0, 2.0
    const q_words = [_]u32{ 0x10101010, 0x10101010, 0x10101010, 0x10101010 }; // alternating 0, 1 nibbles
    const sc_bf = [_]u16{0x4000}; // 2.0
    const bi_bf = [_]u16{0x3f80}; // 1.0
    const mock: MockTables = .{
        .w_f = .{ .dtype = .bf16, .rank = 2, .shape = .{ 1, 2, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(&bf_vals) },
        .w_q = .{ .dtype = .u32, .rank = 2, .shape = .{ 1, 4, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(&q_words) },
        .sc = .{ .dtype = .bf16, .rank = 2, .shape = .{ 1, 1, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(&sc_bf) },
        .bi = .{ .dtype = .bf16, .rank = 2, .shape = .{ 1, 1, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(&bi_bf) },
    };
    const rf = try routerRows(a, &mock, "f", 1, 2);
    defer a.free(rf);
    try std.testing.expectEqualSlices(f32, &.{ 1.0, 2.0 }, rf);
    const rq = try routerRows(a, &mock, "q", 1, 32);
    defer a.free(rq);
    try std.testing.expectEqual(@as(f32, 1.0), rq[0]); // 0 * 2 + 1
    try std.testing.expectEqual(@as(f32, 3.0), rq[1]); // 1 * 2 + 1
}

test "admitWithTfq6 caps experts at 1023, topk at 31, and exempts FP8 PLE rows from MLX group size" {
    const native = @import("native.zig");
    const a = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var c = try config.parse(a, @embedFile("../fixtures/config.json"));
    defer c.deinit();
    var problem: []const u8 = "";
    var e1024 = c;
    e1024.experts = 1024;
    try std.testing.expectError(error.Refused, native.admitWithTfq6(arena.allocator(), a, &e1024, "{}", 1, 0, 1, 1 << 40, 1, true, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "1..1023") != null);
    var k32 = c;
    k32.topk = 32;
    try std.testing.expectError(error.Refused, native.admitWithTfq6(arena.allocator(), a, &k32, "{}", 1, 0, 1, 1 << 40, 1, true, &problem));
    // 125B geometry has ple_dim/heads = 160 (not divisible by group=64), which FP8 PLE must still admit
    var fp8_c = c;
    fp8_c.global_affine = .{ .bits = 4, .group = 64 };
    const bytes = @embedFile("../fixtures/index.json");
    const no_sw = try std.mem.replaceOwned(u8, a, bytes, ".mlp.switch_mlp.", ".mlp.moved_sw.");
    defer a.free(no_sw);
    const no_sh = try std.mem.replaceOwned(u8, a, no_sw, ".mlp.shared_expert.", ".mlp.moved_sh.");
    defer a.free(no_sh);
    var fp8_idx = try a.dupe(u8, no_sh);
    defer a.free(fp8_idx);
    for (0..c.ngram_shards) |si| {
        var b1: [48]u8 = undefined;
        var b2: [48]u8 = undefined;
        const t1 = try std.mem.replaceOwned(u8, a, fp8_idx, try std.fmt.bufPrint(&b1, "ngram_embedding.shard_{d}.scales", .{si}), try std.fmt.bufPrint(&b2, "ngram_embedding.shard_{d}.weight_scale", .{si}));
        defer a.free(t1);
        const t2 = try std.mem.replaceOwned(u8, a, t1, try std.fmt.bufPrint(&b1, "ngram_embedding.shard_{d}.biases", .{si}), try std.fmt.bufPrint(&b2, "ngram_embedding.shard_{d}.unused", .{si}));
        a.free(fp8_idx);
        fp8_idx = t2;
    }
    _ = try native.admitWithTfq6(arena.allocator(), a, &fp8_c, fp8_idx, 1, 0, 1, 1 << 40, 1024, true, &problem);
}
