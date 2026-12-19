//! Inkling 2 Mini Metal EXL3 image tower loader with load-time Block-FP8 to BF16 vision linear dequantization.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const st = @import("core").safetensors;
const bf16_round = @import("bf16_round");
const config = @import("../config.zig");
const fp8d = @import("../fp8_dense.zig");
const nvfp4d = @import("../nvfp4_dense.zig");
const up = @import("../metal/vision.zig");

pub const Prepared = up.Prepared;
pub const prepare = up.prepare;
pub const problem = up.problem;
pub const Options = up.Options;

/// Wraps upstream Metal vision tower with optional load-time dequantized BF16 buffers for Block-FP8 EXL3 packs.
pub const Tower = struct {
    gpa: std.mem.Allocator,
    inner: *up.Tower,
    checkpoint: ck.Checkpoint,
    dequant: std.ArrayList(mtl.Buffer) = .empty,
    follow: ?mtl.ResidencySet.Follow = null,

    /// Loads model.visual.* from index/dense/model shards, dequantizing Block-FP8 linears to BF16 when present.
    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, device: mtl.Device, queue: mtl.Queue, cfg: *const config.Config, opts: Options) !*Tower {
        var checkpoint = ck.Checkpoint.init(gpa);
        errdefer checkpoint.deinit();
        try readShards(&checkpoint, io, dir, device);
        var dequant: std.ArrayList(mtl.Buffer) = .empty;
        errdefer {
            for (dequant.items) |b| b.deinit();
            dequant.deinit(gpa);
        }
        try dequantizeQuantLinears(gpa, device, &checkpoint, &dequant);
        const inner = try up.Tower.loadFromCheckpoint(gpa, device, queue, cfg, opts, &checkpoint);
        errdefer inner.deinit();
        const t = try gpa.create(Tower);
        t.* = .{ .gpa = gpa, .inner = inner, .checkpoint = checkpoint, .dequant = dequant };
        return t;
    }

    pub fn deinit(t: *Tower) void {
        t.setResident(null);
        t.inner.deinit();
        for (t.dequant.items) |b| b.deinit();
        t.dequant.deinit(t.gpa);
        t.checkpoint.deinit();
        t.gpa.destroy(t);
    }

    /// Total device bytes held by scratch, vision shards and any dequantized BF16 vision linear buffers.
    pub fn bytes(t: *const Tower) u64 {
        var total: u64 = t.inner.bytes();
        for (t.checkpoint.shards.items) |s| total += s.buffer.length();
        for (t.dequant.items) |b| total += b.length();
        return total;
    }

    /// Registers or removes the tower's scratch, shard and dequantized weight buffers from a residency set.
    pub fn setResident(t: *Tower, hook: ?mtl.ResidencySet.Follow) void {
        if (t.follow) |f| {
            for (t.checkpoint.shards.items) |s| f.leave(f.ctx, s.buffer);
            for (t.dequant.items) |b| f.leave(f.ctx, b);
        }
        t.inner.setResident(hook);
        t.follow = hook;
        if (hook) |f| {
            for (t.checkpoint.shards.items) |s| f.join(f.ctx, s.buffer);
            for (t.dequant.items) |b| f.join(f.ctx, b);
        }
    }

    /// Encodes one prepared image grid [gh * gw, token_width] into a new BF16 buffer [gh * gw, text_hidden].
    pub fn encodeInput(t: *Tower, pixels: []const f32, gh: u32, gw: u32) !mtl.Buffer {
        return t.inner.encodeInput(pixels, gh, gw);
    }
};

/// Reads shards containing model.visual.* via model.safetensors.index.json, dense-*.safetensors, or model.safetensors.
fn readShards(checkpoint: *ck.Checkpoint, io: std.Io, dir: []const u8, device: mtl.Device) !void {
    const gpa = checkpoint.allocator;
    const index_path = try std.fs.path.join(gpa, &.{ dir, "model.safetensors.index.json" });
    defer gpa.free(index_path);
    const index = std.Io.Dir.cwd().readFileAlloc(io, index_path, gpa, .limited(256 << 20)) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    defer if (index) |b| gpa.free(b);
    var files: std.ArrayList([]const u8) = .empty;
    defer files.deinit(gpa);
    var owned_names: std.ArrayList([]u8) = .empty;
    defer {
        for (owned_names.items) |n| gpa.free(n);
        owned_names.deinit(gpa);
    }
    var doc: ?std.json.Parsed(std.json.Value) = null;
    defer if (doc) |d| d.deinit();
    if (index) |json| {
        doc = try std.json.parseFromSlice(std.json.Value, gpa, json, .{});
        const map = st.index.weightMap(doc.?.value) catch return error.BadCheckpointIndex;
        var it = map.iterator();
        while (it.next()) |e| {
            if (!std.mem.startsWith(u8, e.key_ptr.*, "model.visual.")) continue;
            const name = e.value_ptr.string;
            const seen = for (files.items) |f| {
                if (std.mem.eql(u8, f, name)) break true;
            } else false;
            if (!seen) try files.append(gpa, name);
        }
    } else {
        try collectDenseShards(gpa, io, dir, &owned_names, &files);
        if (files.items.len == 0) try files.append(gpa, "model.safetensors");
    }
    if (files.items.len == 0) return error.NoVisionTensors;
    var loaded: usize = 0;
    for (files.items) |name| {
        const joined = try std.fs.path.join(gpa, &.{ dir, name });
        defer gpa.free(joined);
        const path = try gpa.dupeSentinel(u8, joined, 0);
        defer gpa.free(path);
        const before = checkpoint.tensors.count();
        try checkpoint.addFileSelected(device, path, "", "model.visual.");
        if (checkpoint.tensors.count() > before) loaded += 1;
    }
    if (loaded == 0) return error.NoVisionTensors;
}

/// Scans `dir` for sorted dense-*.safetensors shards when no safetensors index file is present.
fn collectDenseShards(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, owned: *std.ArrayList([]u8), out: *std.ArrayList([]const u8)) !void {
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return;
    defer d.close(io);
    var it = d.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        if (!std.mem.startsWith(u8, entry.name, "dense-") or !std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        const copy = try gpa.dupe(u8, entry.name);
        try owned.append(gpa, copy);
        try out.append(gpa, copy);
    }
    const Ctx = struct {
        fn less(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    };
    std.mem.sort([]const u8, out.items, {}, Ctx.less);
}

/// Dequantizes one 2D Block-FP8 matrix into caller-provided BF16 storage using validated 128x128 or 1x128 scales.
pub fn dequantBlockFp8Matrix(src_fp8: []const u8, n: usize, k: usize, scale_dtype: st.DType, scale_shape: []const usize, scale_bytes: []const u8, dst_bf16: []u16) !void {
    if (src_fp8.len != n * k or dst_bf16.len != n * k) return error.UnexpectedVisionTensor;
    const scale = fp8d.validateScaleMeta(scale_dtype, scale_shape, scale_bytes.len, n, k) catch return error.UnexpectedVisionTensor;
    fp8d.decodeStripBf16(src_fp8, 0, n, k, scale_dtype, scale_bytes, scale, dst_bf16);
}

/// Dequantizes one 2D ModelOpt NVFP4 matrix into caller-provided BF16 storage via nvfp4_dense.decodeStripBf16.
pub fn dequantNvfp4Matrix(
    src_u8: []const u8,
    n: usize,
    k: usize,
    scale_dtype: st.DType,
    scale_shape: []const usize,
    scale_bytes: []const u8,
    global_dtype: st.DType,
    global_shape: []const usize,
    global_bytes: []const u8,
    dst_bf16: []u16,
) !void {
    if (k % 2 != 0 or dst_bf16.len != n * k) return error.UnexpectedVisionTensor;
    const global = nvfp4d.validateMeta(
        .u8,
        &.{ n, k / 2 },
        src_u8.len,
        scale_dtype,
        scale_shape,
        scale_bytes.len,
        global_dtype,
        global_shape,
        global_bytes,
        n,
        k,
    ) catch return error.UnexpectedVisionTensor;
    nvfp4d.decodeStripBf16(src_u8, scale_bytes, n, k, global, dst_bf16);
}

/// Converts every Block-FP8 or ModelOpt NVFP4 2D vision weight in `checkpoint` to a Metal BF16 buffer at load time.
fn dequantizeQuantLinears(gpa: std.mem.Allocator, device: mtl.Device, checkpoint: *ck.Checkpoint, out_bufs: *std.ArrayList(mtl.Buffer)) !void {
    var fp8_count: usize = 0;
    var nvfp4_count: usize = 0;
    var total_bytes: usize = 0;
    var sbuf: [256]u8 = undefined;
    var gbuf: [256]u8 = undefined;
    var it = checkpoint.tensors.iterator();
    while (it.next()) |entry| {
        const key = entry.key_ptr.*;
        const x = entry.value_ptr.*;
        if (x.dtype == .f8_e4m3 and !std.mem.endsWith(u8, key, ".weight_scale")) {
            if (x.rank != 2) return error.UnexpectedVisionTensor;
            const n = x.shape[0];
            const k = x.shape[1];
            const elems = std.math.mul(usize, n, k) catch return error.UnexpectedVisionTensor;
            if (n == 0 or k == 0 or x.bytes != elems) return error.UnexpectedVisionTensor;
            const scale_name = try std.fmt.bufPrint(&sbuf, "{s}_scale_inv", .{key});
            const sc = checkpoint.get(scale_name) catch return error.UnexpectedVisionTensor;
            const dst_bytes = std.math.mul(usize, elems, 2) catch return error.UnexpectedVisionTensor;
            const dst_buf = try device.buffer(dst_bytes, mtl.ResourceOptions.shared);
            errdefer dst_buf.deinit();
            try dequantBlockFp8Matrix(x.host(u8), n, k, sc.dtype, sc.shape[0..sc.rank], sc.host(u8), dst_buf.slice(u16, elems));
            try out_bufs.append(gpa, dst_buf);
            entry.value_ptr.* = .{ .buffer = dst_buf, .offset = 0, .bytes = dst_bytes, .dtype = .bf16, .shape = x.shape, .rank = x.rank };
            fp8_count += 1;
            total_bytes += dst_bytes;
        } else if (x.dtype == .u8 and std.mem.endsWith(u8, key, ".weight")) {
            if (x.rank != 2) return error.UnexpectedVisionTensor;
            const n = x.shape[0];
            const k = std.math.mul(usize, x.shape[1], 2) catch return error.UnexpectedVisionTensor;
            const packed_bytes = std.math.mul(usize, n, x.shape[1]) catch return error.UnexpectedVisionTensor;
            if (n == 0 or x.shape[1] == 0 or x.bytes != packed_bytes or k % nvfp4d.group != 0) return error.UnexpectedVisionTensor;
            const prefix = key[0 .. key.len - ".weight".len];
            const sname = try std.fmt.bufPrint(&sbuf, "{s}.weight_scale", .{prefix});
            const gname = try std.fmt.bufPrint(&gbuf, "{s}.weight_scale_2", .{prefix});
            const sc = checkpoint.get(sname) catch return error.UnexpectedVisionTensor;
            const gl = checkpoint.get(gname) catch return error.UnexpectedVisionTensor;
            const elems = std.math.mul(usize, n, k) catch return error.UnexpectedVisionTensor;
            const dst_bytes = std.math.mul(usize, elems, 2) catch return error.UnexpectedVisionTensor;
            const global = nvfp4d.validateMeta(
                x.dtype,
                x.shape[0..x.rank],
                x.bytes,
                sc.dtype,
                sc.shape[0..sc.rank],
                sc.bytes,
                gl.dtype,
                gl.shape[0..gl.rank],
                gl.host(u8),
                n,
                k,
            ) catch return error.UnexpectedVisionTensor;
            const dst_buf = try device.buffer(dst_bytes, mtl.ResourceOptions.shared);
            errdefer dst_buf.deinit();
            nvfp4d.decodeStripBf16(x.host(u8), sc.host(u8), n, k, global, dst_buf.slice(u16, elems));
            try out_bufs.append(gpa, dst_buf);
            entry.value_ptr.* = .{ .buffer = dst_buf, .offset = 0, .bytes = dst_bytes, .dtype = .bf16, .shape = .{ n, k, 1, 1, 1 }, .rank = 2 };
            nvfp4_count += 1;
            total_bytes += dst_bytes;
        }
    }
    if (fp8_count + nvfp4_count > 0) {
        std.log.info("inkling2_exl3 vision: dequantized {d} Block-FP8 + {d} ModelOpt NVFP4 vision linears to BF16 ({d:.1} MiB)", .{ fp8_count, nvfp4_count, @as(f64, @floatFromInt(total_bytes)) / (1 << 20) });
    }
}

test "exl3 vision: Block-FP8 128x128 dequantization matches exact e4m3 * scale_inv across block tiles" {
    const n: usize = 256;
    const k: usize = 256;
    var src: [n * k]u8 = @splat(0);
    // OCP E4M3 codes: 0x38 = +1.0, 0x40 = +2.0, 0xbc = -1.5, 0x00 = 0.0
    src[0] = 0x38;
    src[128] = 0x40;
    src[128 * k + 0] = 0xbc;
    src[128 * k + 128] = 0x40;
    const scales = [_]f32{ 0.5, 1.25, 2.0, 0.25 };
    var dst: [n * k]u16 = undefined;
    try dequantBlockFp8Matrix(&src, n, k, .f32, &.{ 2, 2 }, std.mem.sliceAsBytes(&scales), &dst);
    try std.testing.expectEqual(bf16_round.bits(0.5), dst[0]);
    try std.testing.expectEqual(bf16_round.bits(2.5), dst[128]);
    try std.testing.expectEqual(bf16_round.bits(-3.0), dst[128 * k + 0]);
    try std.testing.expectEqual(bf16_round.bits(0.5), dst[128 * k + 128]);
    try std.testing.expectEqual(@as(u16, 0), dst[1]);
}

test "exl3 vision: dequantBlockFp8Matrix refuses mismatched scale shapes" {
    var src: [128 * 128]u8 = @splat(0x38);
    var dst: [128 * 128]u16 = undefined;
    const bad_scales = [_]f32{ 1.0, 1.0 };
    try std.testing.expectError(error.UnexpectedVisionTensor, dequantBlockFp8Matrix(&src, 128, 128, .f32, &.{ 1, 2 }, std.mem.sliceAsBytes(&bad_scales), &dst));
}

test "exl3 vision: ModelOpt NVFP4 dequantization matches exact e2m1 * e4m3 * global" {
    const n: usize = 2;
    const k: usize = 32;
    var codes: [n * (k / 2)]u8 = @splat(0);
    // Row 0 group 0: nibble 0 = 0x2 (+1.0), nibble 1 = 0xB (-1.5); group 1: nibble 0 = 0x7 (+6.0)
    codes[0] = 0xB2;
    codes[8] = 0x07;
    // Row 1 group 1: nibble 1 = 0xE (-4.0)
    codes[16 + 8] = 0xE0;
    // Scales (OCP E4M3): 0x38 = 1.0, 0x30 = 0.5, 0x40 = 2.0
    const scales = [_]u8{ 0x38, 0x30, 0x38, 0x40 };
    const global: f32 = 0.25;
    var dst: [n * k]u16 = undefined;
    try dequantNvfp4Matrix(&codes, n, k, .f8_e4m3, &.{ n, k / 16 }, &scales, .f32, &.{1}, std.mem.asBytes(&global), &dst);
    try std.testing.expectEqual(bf16_round.bits(0.25), dst[0]);
    try std.testing.expectEqual(bf16_round.bits(-0.375), dst[1]);
    try std.testing.expectEqual(bf16_round.bits(0.75), dst[16]);
    try std.testing.expectEqual(bf16_round.bits(-2.0), dst[k + 17]);
    try std.testing.expectEqual(@as(u16, 0), dst[2]);
}

test "exl3 vision: dequantNvfp4Matrix refuses mismatched scale and global metadata" {
    var codes: [2 * 16]u8 = @splat(0);
    var dst: [2 * 32]u16 = undefined;
    const bad_scales = [_]u8{ 0x38, 0x38 };
    const good_scales = [_]u8{ 0x38, 0x38, 0x38, 0x38 };
    const g_ok: f32 = 1.0;
    const g_bad: f32 = -1.0;
    try std.testing.expectError(error.UnexpectedVisionTensor, dequantNvfp4Matrix(&codes, 2, 32, .f8_e4m3, &.{ 1, 2 }, &bad_scales, .f32, &.{1}, std.mem.asBytes(&g_ok), &dst));
    try std.testing.expectError(error.UnexpectedVisionTensor, dequantNvfp4Matrix(&codes, 2, 32, .f8_e4m3, &.{ 2, 2 }, &good_scales, .f32, &.{1}, std.mem.asBytes(&g_bad), &dst));
}

test "exl3 vision: readShards rejects non-object index JSON and traversal shard paths" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    const bad = [_][]const u8{
        "[]",
        "null",
        "{\"weight_map\":{\"model.visual.a\":\"../victim.safetensors\"}}",
        "{\"weight_map\":{\"model.visual.a\":\"/etc/passwd\"}}",
    };
    for (bad) |body| {
        try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors.index.json", .data = body });
        var checkpoint = ck.Checkpoint.init(t.allocator);
        defer checkpoint.deinit();
        try t.expectError(error.BadCheckpointIndex, readShards(&checkpoint, t.io, root, undefined));
    }
}
