//! Dual-resident 3.25-bpw Hadamard-64 QTIP L=16 HYB-2048 LUT4 Decode MoE runtime for Jetson AGX Thor (`sm_110a`).
//! Loads Apache-2.0 ALDRISE TP=1 checkpoints (`q4_qtip_w13_optA_tp1.bin` + `q4_qtip_w2_353b_tp1.bin`, routed experts 0..255)
//! and dispatches bank-conflict-free LUT4 kernels from `thor_qtip_moe.fatbin` via `Module.loadExternal` for decode (`n <= 64`),
//! keeping prefill (`n > 64`) on TensorFold's `1,032 TF` `tcgen05` NVFP4 W4A4 path.

const std = @import("std");
const builtin = @import("builtin");
const driver_ = @import("driver.zig");
const module_ = @import("module.zig");
const launch_ = @import("launch.zig");
const memory_ = @import("memory.zig");
const stream_ = @import("stream.zig");
const grouped = @import("grouped.zig");

const Driver = driver_.Driver;
const Module = module_.Module;
const Function = module_.Function;
const DeviceBuffer = memory_.DeviceBuffer;
const Stream = stream_.Stream;

pub const dir_env = "TF_THOR_QTIP_DIR";
pub const max_n_env = "TF_THOR_QTIP_MAX_N";
/// V19 opt-in QTIP sidecar variant selector (`optA` default; `osaq10` loads ALDRISE OSAQ10 v1 sidecars, credit: ALDRISE @robertjala, Apache-2.0).
pub const v19_variant_env = "TF_THOR_V19_QTIP_VARIANT";
pub const variant_env = "TF_THOR_QTIP_VARIANT";
pub const w13_filename = "q4_qtip_w13_optA_tp1.bin";
pub const w2_filename = "q4_qtip_w2_353b_tp1.bin";
pub const osaq10_w13_filename = "q4_qtip_w13_w21_osaq10_tp1.bin";
pub const osaq10_w2_filename = "q4_qtip_w2_w21_osaq10_tp1.bin";

pub const Variant = enum {
    optA,
    osaq10,
};

pub fn resolveVariant(v19_raw: ?[]const u8, legacy_raw: ?[]const u8) Variant {
    const raw = v19_raw orelse legacy_raw orelse return .optA;
    const t = std.mem.trim(u8, raw, " \t\r\n");
    if (std.ascii.eqlIgnoreCase(t, "osaq10")) return .osaq10;
    return .optA;
}

pub fn variantFromEnv() Variant {
    const v19 = if (std.c.getenv(v19_variant_env)) |v| std.mem.span(v) else null;
    const leg = if (std.c.getenv(variant_env)) |v| std.mem.span(v) else null;
    return resolveVariant(v19, leg);
}

pub fn filenamesFor(v: Variant) struct { w13: []const u8, w2: []const u8 } {
    return switch (v) {
        .optA => .{ .w13 = w13_filename, .w2 = w2_filename },
        .osaq10 => .{ .w13 = osaq10_w13_filename, .w2 = osaq10_w2_filename },
    };
}

pub const magic: u64 = 0x5133365154495001; // "Q36QTIP\x01"
pub const version: u32 = 1;
pub const kind_w13: u32 = 1;
pub const kind_w2: u32 = 2;
pub const num_layers: usize = 40;
pub const num_routed: usize = 256;
pub const num_shared: usize = 1;
pub const moe_i: usize = 512;
pub const hidden_size: usize = 2048;
pub const had_size: usize = 64;
pub const lut_mode_hyb2048: u32 = 1;
pub const default_max_n: usize = 64;
pub const routed_top_k: usize = 8;

/// Exact 24-byte per-layer descriptor matching `aldrise-qwen4-spark/src/qtip_moe_loader.h`.
pub const QtipLayerEntry = extern struct {
    byte_offset: u64,
    byte_size: u64,
    bits_x2: u32,
    flags: u32,

    comptime {
        std.debug.assert(@sizeOf(QtipLayerEntry) == 24);
    }
};

/// Exact 2048-byte binary header matching `aldrise-qwen4-spark/src/qtip_moe_loader.h`.
pub const QtipMoeFileHdr = extern struct {
    magic: u64,
    version: u32,
    kind: u32,
    num_layers: u32,
    num_routed: u32,
    num_shared: u32,
    moe_I: u32,
    hidden_size: u32,
    had_size: u32,
    lut_mode: u32,
    flags: u32,
    reserved: [2]u64,
    lut_hyb2048: [256]u32,
    layers: [num_layers]QtipLayerEntry,

    comptime {
        std.debug.assert(@sizeOf(QtipMoeFileHdr) == 2048);
    }

    pub fn parse(bytes: []const u8, expected_kind: u32, file_size: u64) !QtipMoeFileHdr {
        if (bytes.len < @sizeOf(QtipMoeFileHdr) or file_size < @sizeOf(QtipMoeFileHdr)) return error.BadQtipHeader;
        var hdr: QtipMoeFileHdr = undefined;
        @memcpy(std.mem.asBytes(&hdr), bytes[0..@sizeOf(QtipMoeFileHdr)]);
        if (hdr.magic != magic or hdr.version != version or hdr.kind != expected_kind) return error.BadQtipHeader;
        if (hdr.num_layers != num_layers or hdr.num_routed != num_routed) return error.BadQtipHeader;
        if (hdr.moe_I != moe_i or hdr.hidden_size != hidden_size or hdr.had_size != had_size) return error.BadQtipHeader;
        if (hdr.lut_mode != lut_mode_hyb2048) return error.BadQtipHeader;
        for (hdr.layers) |ent| {
            if (ent.bits_x2 < 4 or ent.bits_x2 > 7) return error.BadQtipHeader;
            const min_bytes: u64 = if (expected_kind == kind_w13)
                expectedW13LayerBytes(ent.bits_x2)
            else
                expectedW2LayerBytes(ent.bits_x2);
            if (ent.byte_size < min_bytes) return error.BadQtipHeader;
            const end = std.math.add(u64, ent.byte_offset, ent.byte_size) catch return error.BadQtipHeader;
            if (end > file_size) return error.BadQtipHeader;
        }
        return hdr;
    }
};

pub const RoutedSpan = struct {
    q_bytes: usize,
    rs_bytes: usize,
};

/// Total on-disk payload bytes for one W13 layer (256 routed + 1 shared expert).
pub fn expectedW13LayerBytes(bits_x2: u32) u64 {
    const u4_pair: u64 = 2 * @as(u64, bits_x2);
    const q_bytes: u64 = 257 * 32 * 128 * u4_pair * 16;
    const rs_bytes: u64 = 257 * 32 * 32 * 2;
    return q_bytes + rs_bytes;
}

/// Total on-disk payload bytes for one W2 layer (256 routed + 1 shared expert).
pub fn expectedW2LayerBytes(bits_x2: u32) u64 {
    const u4_pair: u64 = 2 * @as(u64, bits_x2);
    const q_bytes: u64 = 257 * 64 * 32 * u4_pair * 16;
    const rs_bytes: u64 = 257 * 2048 * 2;
    return q_bytes + rs_bytes;
}

/// Byte sizes of the routed-only `[0..255]` W13 slices inside one layer payload.
pub fn routedW13Bytes(bits_x2: u32) RoutedSpan {
    const u4_pair: usize = 2 * @as(usize, bits_x2);
    return .{
        .q_bytes = num_routed * 32 * 128 * u4_pair * 16,
        .rs_bytes = num_routed * 32 * 32 * 2,
    };
}

/// Byte sizes of the routed-only `[0..255]` W2 slices inside one layer payload.
pub fn routedW2Bytes(bits_x2: u32) RoutedSpan {
    const u4_pair: usize = 2 * @as(usize, bits_x2);
    return .{
        .q_bytes = num_routed * 64 * 32 * u4_pair * 16,
        .rs_bytes = num_routed * hidden_size * 2,
    };
}

pub fn dirFromEnv() ?[]const u8 {
    const v = std.c.getenv(dir_env) orelse return null;
    const s = std.mem.span(v);
    return if (s.len > 0) s else null;
}

pub fn maxNFromEnv() usize {
    const raw = std.c.getenv(max_n_env) orelse return default_max_n;
    const s = std.mem.span(raw);
    if (s.len == 0) return default_max_n;
    const v = std.fmt.parseInt(usize, s, 10) catch return default_max_n;
    return v;
}

/// Selects the optimal QTIP kernel `M_TILE` in `{8, 16, 32}` for batch size `n`.
pub fn selectMTile(n: usize) usize {
    if (n <= 8) return 8;
    if (n <= 16) return 16;
    return 32;
}

fn mTileIndex(m_tile: usize) usize {
    return switch (m_tile) {
        8 => 0,
        16 => 1,
        32 => 2,
        else => unreachable,
    };
}

/// Device-resident routed-expert QTIP weights for one decoder layer (0..39).
pub const OwnedLayer = struct {
    w13_q: DeviceBuffer,
    w13_rs: DeviceBuffer,
    w2_q: DeviceBuffer,
    w2_rs: DeviceBuffer,
    w13_bits_x2: u8,
    w2_bits_x2: u8,
    layer_idx: u16,
    lut_hyb2048: [256]u32,

    pub fn deinit(self: *OwnedLayer) void {
        self.w2_rs.free();
        self.w2_q.free();
        self.w13_rs.free();
        self.w13_q.free();
        self.* = undefined;
    }
};

fn uploadFileSpan(gpa: std.mem.Allocator, io: std.Io, file: std.Io.File, d: *const Driver, file_off: u64, len: usize) !DeviceBuffer {
    var buf = try DeviceBuffer.alloc(d, len);
    errdefer buf.free();
    const chunk_cap: usize = @min(len, 32 * 1024 * 1024);
    const stage = try gpa.alloc(u8, chunk_cap);
    defer gpa.free(stage);
    var done: usize = 0;
    while (done < len) {
        const take = @min(chunk_cap, len - done);
        const got = try file.readPositionalAll(io, stage[0..take], file_off + done);
        if (got != take) return error.UnexpectedEof;
        try buf.upload(done, stage[0..take]);
        done += take;
    }
    if (comptime builtin.os.tag == .linux) {
        _ = std.os.linux.fadvise(file.handle, @intCast(file_off), @intCast(len), std.os.linux.POSIX_FADV.DONTNEED);
    }
    return buf;
}

fn readHeaderFromFile(io: std.Io, path: []const u8, expected_kind: u32) !struct { file: std.Io.File, hdr: QtipMoeFileHdr } {
    var file = try std.Io.Dir.cwd().openFile(io, path, .{});
    errdefer file.close(io);
    const file_len = try file.length(io);
    var raw: [@sizeOf(QtipMoeFileHdr)]u8 = undefined;
    const got = try file.readPositionalAll(io, &raw, 0);
    if (got != raw.len) return error.BadQtipHeader;
    const hdr = try QtipMoeFileHdr.parse(&raw, expected_kind, file_len);
    return .{ .file = file, .hdr = hdr };
}

/// Loads routed experts `0..255` for decoder `layer_idx` from `dir/{q4_qtip_w13_optA_tp1.bin,q4_qtip_w2_353b_tp1.bin}`.
/// Shared expert (`256`) stays on TensorFold's `shared.fork/join` side-stream path.
/// Pre-warms the fixed-address QTIP runtime & scratch on layer 0 so CUDA graph capture sees zero allocations.
pub fn loadLayerFromDir(gpa: std.mem.Allocator, io: std.Io, d: *const Driver, dir: []const u8, layer_idx: usize) !OwnedLayer {
    if (layer_idx >= num_layers) return error.InvalidLayerIndex;
    const variant = variantFromEnv();
    const names = filenamesFor(variant);
    const w13_path = try std.fs.path.join(gpa, &.{ dir, names.w13 });
    defer gpa.free(w13_path);
    const w2_path = try std.fs.path.join(gpa, &.{ dir, names.w2 });
    defer gpa.free(w2_path);

    var w13 = try readHeaderFromFile(io, w13_path, kind_w13);
    defer w13.file.close(io);
    var w2 = try readHeaderFromFile(io, w2_path, kind_w2);
    defer w2.file.close(io);

    if (!std.mem.eql(u32, &w13.hdr.lut_hyb2048, &w2.hdr.lut_hyb2048)) return error.QtipLutMismatch;

    const e13 = w13.hdr.layers[layer_idx];
    const e2 = w2.hdr.layers[layer_idx];
    const sp13 = routedW13Bytes(e13.bits_x2);
    const sp2 = routedW2Bytes(e2.bits_x2);

    var w13_q = try uploadFileSpan(gpa, io, w13.file, d, e13.byte_offset, sp13.q_bytes);
    errdefer w13_q.free();
    var w13_rs = try uploadFileSpan(gpa, io, w13.file, d, e13.byte_offset + sp13.q_bytes, sp13.rs_bytes);
    errdefer w13_rs.free();
    var w2_q = try uploadFileSpan(gpa, io, w2.file, d, e2.byte_offset, sp2.q_bytes);
    errdefer w2_q.free();
    var w2_rs = try uploadFileSpan(gpa, io, w2.file, d, e2.byte_offset + sp2.q_bytes, sp2.rs_bytes);
    errdefer w2_rs.free();

    // Pre-initialize shared QTIP runtime & fixed-address scratch at layer 0 (outside any CUDA graph capture!).
    if (layer_idx == 0) {
        _ = try ensureRuntime(d, w13.hdr.lut_hyb2048, @max(default_max_n, maxNFromEnv()));
        std.log.info("thor_qtip: dual-resident Had-64 QTIP decode MoE active (variant={s}, dir={s}, max_n={d}, L0 w13={d}/2b w2={d}/2b)", .{
            @tagName(variant), dir, maxNFromEnv(), e13.bits_x2, e2.bits_x2,
        });
    }

    return .{
        .w13_q = w13_q,
        .w13_rs = w13_rs,
        .w2_q = w2_q,
        .w2_rs = w2_rs,
        .w13_bits_x2 = @intCast(e13.bits_x2),
        .w2_bits_x2 = @intCast(e2.bits_x2),
        .layer_idx = @intCast(layer_idx),
        .lut_hyb2048 = w13.hdr.lut_hyb2048,
    };
}

fn align256(x: usize) usize {
    return (x + 255) & ~@as(usize, 255);
}

pub const ScratchLayout = struct {
    x_had_off: usize,
    x_sc_off: usize,
    inter_off: usize,
    amax_off: usize,
    total_bytes: usize,

    pub fn compute(max_n: usize) ScratchLayout {
        const cap_n = @max(max_n, 1);
        const max_pairs = cap_n * routed_top_k;
        const x_had_off: usize = 0;
        const x_sc_off = align256(x_had_off + cap_n * 1024 * 4);
        const inter_off = align256(x_sc_off + cap_n * 4);
        const amax_off = align256(inter_off + max_pairs * moe_i * 4);
        const total_bytes = align256(amax_off + max_pairs * 4);
        return .{
            .x_had_off = x_had_off,
            .x_sc_off = x_sc_off,
            .inter_off = inter_off,
            .amax_off = amax_off,
            .total_bytes = total_bytes,
        };
    }
};

/// Shared `thor_qtip_moe.fatbin` module, HYB-2048 LUT, and fixed-address decode scratch (CUDA-graph safe).
pub const Runtime = struct {
    d: *const Driver,
    mod: Module,
    had64_prerot: Function,
    w13: [4][3]Function,
    w2: [4][3]Function,
    lut256: DeviceBuffer,
    scratch: DeviceBuffer,
    layout: ScratchLayout,
    max_n: usize,

    const w13_names = [4][3][:0]const u8{
        .{ "tf_thor_qtip_w13_b4_m8", "tf_thor_qtip_w13_b4_m16", "tf_thor_qtip_w13_b4_m32" },
        .{ "tf_thor_qtip_w13_b5_m8", "tf_thor_qtip_w13_b5_m16", "tf_thor_qtip_w13_b5_m32" },
        .{ "tf_thor_qtip_w13_b6_m8", "tf_thor_qtip_w13_b6_m16", "tf_thor_qtip_w13_b6_m32" },
        .{ "tf_thor_qtip_w13_b7_m8", "tf_thor_qtip_w13_b7_m16", "tf_thor_qtip_w13_b7_m32" },
    };
    const w2_names = [4][3][:0]const u8{
        .{ "tf_thor_qtip_w2_b4_m8", "tf_thor_qtip_w2_b4_m16", "tf_thor_qtip_w2_b4_m32" },
        .{ "tf_thor_qtip_w2_b5_m8", "tf_thor_qtip_w2_b5_m16", "tf_thor_qtip_w2_b5_m32" },
        .{ "tf_thor_qtip_w2_b6_m8", "tf_thor_qtip_w2_b6_m16", "tf_thor_qtip_w2_b6_m32" },
        .{ "tf_thor_qtip_w2_b7_m8", "tf_thor_qtip_w2_b7_m16", "tf_thor_qtip_w2_b7_m32" },
    };

    pub fn init(d: *const Driver, lut_hyb2048: [256]u32, max_n: usize) !Runtime {
        var mod = try Module.loadExternal(d, "thor_qtip_moe", null);
        errdefer mod.unload();
        const had64 = try mod.function("tf_thor_qtip_had64_prerot");
        var w13: [4][3]Function = undefined;
        var w2: [4][3]Function = undefined;
        for (0..4) |bi| {
            for (0..3) |mi| {
                w13[bi][mi] = try mod.function(w13_names[bi][mi]);
                w2[bi][mi] = try mod.function(w2_names[bi][mi]);
            }
        }
        var lut256 = try DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(&lut_hyb2048));
        errdefer lut256.free();
        const layout = ScratchLayout.compute(max_n);
        var scratch = try DeviceBuffer.alloc(d, layout.total_bytes);
        errdefer scratch.free();
        return .{
            .d = d,
            .mod = mod,
            .had64_prerot = had64,
            .w13 = w13,
            .w2 = w2,
            .lut256 = lut256,
            .scratch = scratch,
            .layout = layout,
            .max_n = @max(max_n, 1),
        };
    }

    pub fn deinit(self: *Runtime) void {
        self.scratch.free();
        self.lut256.free();
        self.mod.unload();
        self.* = undefined;
    }

    pub fn run(
        self: *const Runtime,
        stream: Stream,
        router: grouped.Router,
        plan: grouped.Plan,
        layer: *const OwnedLayer,
        x_bf16: u64,
        picks: u64,
        y_f32: u64,
        n: usize,
        slots: usize,
    ) !void {
        if (n == 0) return;
        if (n > self.max_n or slots < 2) return error.Invalid;
        const routed_k = slots - 1;
        if (routed_k > routed_top_k) return error.Invalid;
        if (layer.w13_bits_x2 < 4 or layer.w13_bits_x2 > 7 or layer.w2_bits_x2 < 4 or layer.w2_bits_x2 > 7) {
            return error.BadQtipHeader;
        }

        const m_tile = selectMTile(n);
        const mt_idx = mTileIndex(m_tile);
        const pairs = n * slots;

        // Route only routed experts 0..255 into TensorFold's grouped plan (shared slot id=256 is automatically skipped).
        try router.route(stream, picks, pairs, num_routed, m_tile, plan);
        const max_items = grouped.maxItems(pairs, num_routed, m_tile);

        const d_x_had = self.scratch.ptr + self.layout.x_had_off;
        const d_x_sc = self.scratch.ptr + self.layout.x_sc_off;
        const d_inter = self.scratch.ptr + self.layout.inter_off;
        const d_amax = self.scratch.ptr + self.layout.amax_off;

        // 1. Sylvester Had-64 pre-rotation of X [n, 2048] + free zeroing of inter_amax [n * routed_k].
        {
            var a: launch_.Args = .{};
            a.add(x_bf16);
            a.add(d_x_had);
            a.add(d_x_sc);
            a.add(d_amax);
            a.add(@as(i32, @intCast(n)));
            a.add(@as(i32, @intCast(routed_k)));
            try launch_.launch(self.had64_prerot, .{ .grid = .{ .x = @intCast(n), .y = 1, .z = 1 }, .block = .{ .x = 256 } }, stream, &a);
        }

        // 2. Stage 1: W13 Gate+Up LUT4 QTIP + Fused SwiGLU + inter_amax.
        {
            var a: launch_.Args = .{};
            a.add(d_x_had);
            a.add(d_x_sc);
            a.add(layer.w13_q.ptr);
            a.add(layer.w13_rs.ptr);
            a.add(self.lut256.ptr);
            a.add(plan.items);
            a.add(plan.counts);
            a.add(plan.members);
            a.add(d_inter);
            a.add(d_amax);
            a.add(@as(i32, @intCast(slots)));
            const fn1 = self.w13[layer.w13_bits_x2 - 4][mt_idx];
            try launch_.launch(fn1, .{ .grid = .{ .x = 32, .y = @intCast(max_items), .z = 1 }, .block = .{ .x = 128 } }, stream, &a);
        }

        // 3. Stage 2: Inline Had-64 + W2 Down LUT4 QTIP -> UNWEIGHTED FP32 s.y [pairs, 2048].
        {
            var a: launch_.Args = .{};
            a.add(d_inter);
            a.add(d_amax);
            a.add(layer.w2_q.ptr);
            a.add(layer.w2_rs.ptr);
            a.add(self.lut256.ptr);
            a.add(plan.items);
            a.add(plan.counts);
            a.add(plan.members);
            a.add(y_f32);
            const fn2 = self.w2[layer.w2_bits_x2 - 4][mt_idx];
            try launch_.launch(fn2, .{ .grid = .{ .x = 16, .y = @intCast(max_items), .z = 1 }, .block = .{ .x = 128 } }, stream, &a);
        }
    }
};

var shared_rt: ?Runtime = null;
var shared_mu: std.atomic.Mutex = .unlocked;

pub fn ensureRuntime(d: *const Driver, lut_hyb2048: [256]u32, min_max_n: usize) !*const Runtime {
    while (!shared_mu.tryLock()) std.atomic.spinLoopHint();
    defer shared_mu.unlock();
    if (shared_rt) |*rt| {
        if (rt.d == d and rt.max_n >= min_max_n) return rt;
        rt.deinit();
        shared_rt = null;
    }
    shared_rt = try Runtime.init(d, lut_hyb2048, min_max_n);
    return &shared_rt.?;
}

pub fn runLayer(
    stream: Stream,
    router: grouped.Router,
    plan: grouped.Plan,
    layer: *const OwnedLayer,
    x_bf16: u64,
    picks: u64,
    y_f32: u64,
    n: usize,
    slots: usize,
) !void {
    const rt = try ensureRuntime(stream.d, layer.lut_hyb2048, @max(n, default_max_n));
    try rt.run(stream, router, plan, layer, x_bf16, picks, y_f32, n, slots);
}

test "QtipMoeFileHdr exact 2048B layout, byte formulas, and header validation" {
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(QtipLayerEntry));
    try std.testing.expectEqual(@as(usize, 2048), @sizeOf(QtipMoeFileHdr));

    // Verify per-layer routed & total byte sizes for bits_x2 in {4, 5, 6, 7}
    for ([_]u32{ 4, 5, 6, 7 }) |b| {
        const w13_tot = expectedW13LayerBytes(b);
        const w13_r = routedW13Bytes(b);
        try std.testing.expectEqual(@as(usize, 256 * 32 * 128 * (2 * b) * 16), w13_r.q_bytes);
        try std.testing.expectEqual(@as(usize, 256 * 32 * 32 * 2), w13_r.rs_bytes);
        try std.testing.expect(w13_tot > w13_r.q_bytes + w13_r.rs_bytes);

        const w2_tot = expectedW2LayerBytes(b);
        const w2_r = routedW2Bytes(b);
        try std.testing.expectEqual(@as(usize, 256 * 64 * 32 * (2 * b) * 16), w2_r.q_bytes);
        try std.testing.expectEqual(@as(usize, 256 * 2048 * 2), w2_r.rs_bytes);
        try std.testing.expect(w2_tot > w2_r.q_bytes + w2_r.rs_bytes);
    }

    // Build a valid heterogeneous-bitrate W13 header and verify parse succeeds
    var hdr: QtipMoeFileHdr = .{
        .magic = magic,
        .version = version,
        .kind = kind_w13,
        .num_layers = num_layers,
        .num_routed = num_routed,
        .num_shared = num_shared,
        .moe_I = moe_i,
        .hidden_size = hidden_size,
        .had_size = had_size,
        .lut_mode = lut_mode_hyb2048,
        .flags = 1,
        .reserved = .{ 0, 0 },
        .lut_hyb2048 = @splat(0x3c00_3c00),
        .layers = undefined,
    };
    var off: u64 = @sizeOf(QtipMoeFileHdr);
    for (0..num_layers) |l| {
        const bx2: u32 = if (l < 4) 7 else if (l < 36) 6 else 7;
        const sz = expectedW13LayerBytes(bx2);
        hdr.layers[l] = .{ .byte_offset = off, .byte_size = sz, .bits_x2 = bx2, .flags = 1 };
        off += sz;
    }
    const parsed = try QtipMoeFileHdr.parse(std.mem.asBytes(&hdr), kind_w13, off);
    try std.testing.expectEqual(@as(u32, 7), parsed.layers[0].bits_x2);
    try std.testing.expectEqual(@as(u32, 6), parsed.layers[10].bits_x2);

    // Reject wrong kind, bad magic, truncated file, bad bits_x2
    try std.testing.expectError(error.BadQtipHeader, QtipMoeFileHdr.parse(std.mem.asBytes(&hdr), kind_w2, off));
    try std.testing.expectError(error.BadQtipHeader, QtipMoeFileHdr.parse(std.mem.asBytes(&hdr), kind_w13, off - 1));
    var bad = hdr;
    bad.magic ^= 1;
    try std.testing.expectError(error.BadQtipHeader, QtipMoeFileHdr.parse(std.mem.asBytes(&bad), kind_w13, off));
    bad = hdr;
    bad.layers[5].bits_x2 = 8;
    try std.testing.expectError(error.BadQtipHeader, QtipMoeFileHdr.parse(std.mem.asBytes(&bad), kind_w13, off));
}

test "QTIP decode M_TILE selection and fixed-address scratch layout fit comfortably under 2 MiB at M=64" {
    try std.testing.expectEqual(@as(usize, 8), selectMTile(1));
    try std.testing.expectEqual(@as(usize, 8), selectMTile(8));
    try std.testing.expectEqual(@as(usize, 16), selectMTile(9));
    try std.testing.expectEqual(@as(usize, 16), selectMTile(16));
    try std.testing.expectEqual(@as(usize, 32), selectMTile(17));
    try std.testing.expectEqual(@as(usize, 32), selectMTile(64));

    const lay = ScratchLayout.compute(64);
    try std.testing.expectEqual(@as(usize, 0), lay.x_had_off % 256);
    try std.testing.expectEqual(@as(usize, 0), lay.x_sc_off % 256);
    try std.testing.expectEqual(@as(usize, 0), lay.inter_off % 256);
    try std.testing.expectEqual(@as(usize, 0), lay.amax_off % 256);
    try std.testing.expect(lay.total_bytes < 2 * 1024 * 1024);
}

test "V19 opt-in OSAQ10 QTIP variant selector preserves optA default and resolves osaq10 v1 filenames" {
    const t = std.testing;
    try t.expectEqual(Variant.optA, resolveVariant(null, null));
    try t.expectEqual(Variant.optA, resolveVariant("0", null));
    try t.expectEqual(Variant.optA, resolveVariant("optA", null));
    try t.expectEqual(Variant.osaq10, resolveVariant("osaq10", null));
    try t.expectEqual(Variant.osaq10, resolveVariant("OSAQ10", null));
    try t.expectEqual(Variant.osaq10, resolveVariant(null, "osaq10"));
    try t.expectEqual(Variant.optA, resolveVariant("optA", "osaq10"));

    const def_names = filenamesFor(.optA);
    try t.expectEqualStrings("q4_qtip_w13_optA_tp1.bin", def_names.w13);
    try t.expectEqualStrings("q4_qtip_w2_353b_tp1.bin", def_names.w2);
    const osaq_names = filenamesFor(.osaq10);
    try t.expectEqualStrings("q4_qtip_w13_w21_osaq10_tp1.bin", osaq_names.w13);
    try t.expectEqualStrings("q4_qtip_w2_w21_osaq10_tp1.bin", osaq_names.w2);
}
