//! Whole routed experts per rank and a shared expert with optional exact output-column partitioning.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const routed = @import("cuda_modelopt_experts.zig");
const projections = @import("cuda_projection_load.zig");

const has_thor_qtip = @hasDecl(cuda, "thor_qtip");
pub const QtipLayer = if (has_thor_qtip) cuda.thor_qtip.OwnedLayer else struct {
    pub fn deinit(_: *@This()) void {}
};

fn qtipDirFromEnv() ?[]const u8 {
    if (comptime has_thor_qtip) return cuda.thor_qtip.dirFromEnv();
    const v = std.c.getenv("TF_THOR_QTIP_DIR") orelse return null;
    const s = std.mem.span(v);
    return if (s.len > 0) s else null;
}

/// Parses decoder layer index `0..39` from `prefix` (e.g. `language_model.model.layers.17.mlp`); rejects `.mtp.`.
pub fn parseDecoderLayerIdx(prefix: []const u8) ?usize {
    if (std.mem.indexOf(u8, prefix, ".mtp.") != null) return null;
    const needle = ".layers.";
    const pos = std.mem.indexOf(u8, prefix, needle) orelse return null;
    const rest = prefix[pos + needle.len ..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse rest.len;
    return std.fmt.parseInt(usize, rest[0..dot], 10) catch null;
}

pub const OwnedExl3Moe = struct {
    layer: cuda.exl3_experts.Layer,
    gate_trellis: cuda.DeviceBuffer,
    up_trellis: cuda.DeviceBuffer,
    down_trellis: cuda.DeviceBuffer,
    gate_ptrs: cuda.DeviceBuffer,
    up_ptrs: cuda.DeviceBuffer,
    down_ptrs: cuda.DeviceBuffer,
    gate_k2: cuda.DeviceBuffer,
    up_k2: cuda.DeviceBuffer,
    down_k2: cuda.DeviceBuffer,
    suh_g: cuda.DeviceBuffer,
    suh_u: cuda.DeviceBuffer,
    svh_g: cuda.DeviceBuffer,
    svh_u: cuda.DeviceBuffer,
    suh_d: cuda.DeviceBuffer,
    svh_d: cuda.DeviceBuffer,

    pub fn deinit(self: *OwnedExl3Moe) void {
        self.svh_d.free();
        self.suh_d.free();
        self.svh_u.free();
        self.svh_g.free();
        self.suh_u.free();
        self.suh_g.free();
        self.down_k2.free();
        self.up_k2.free();
        self.gate_k2.free();
        self.down_ptrs.free();
        self.up_ptrs.free();
        self.gate_ptrs.free();
        self.down_trellis.free();
        self.up_trellis.free();
        self.gate_trellis.free();
    }
};

pub const Owned = struct {
    experts: routed.Owned,
    tfq3: ?cuda.tfq3.OwnedMoeLayer = null,
    tfq3_tables: ?cuda.DeviceBuffer = null,
    tfq4_tables: ?cuda.tfq4.UploadedTables = null,
    tfq5: ?cuda.tfq5.OwnedMoeLayer = null,
    tfq5_tables: ?cuda.tfq5.UploadedTables = null,
    /// Optional dual-resident 3.25-bpw Had-64 QTIP LUT4 decode MoE layer (`TF_THOR_QTIP_DIR`, `M <= 64`).
    qtip: ?QtipLayer = null,
    /// EXL3 routed experts (`experts.{0..255}.{gate,up,down}_proj.{trellis,suh,svh}`).
    exl3: ?OwnedExl3Moe = null,
    shared: [3]wt.Q4,
    rank: usize,
    world: usize,
    split_shared: bool = false,
    /// The shared expert's intermediate width: its gate_proj's rows (cuda_widths.zig's supported shared widths).
    shared_width: usize = wt.moe_w,

    pub fn free(self: *Owned) void {
        if (self.exl3) |*e| e.deinit();
        if (self.qtip) |*q| q.deinit();
        if (self.tfq5) |*t| t.deinit();
        if (self.tfq5_tables) |*t| t.deinit();
        if (self.tfq3) |*t| t.deinit();
        if (self.tfq4_tables) |*b| b.free();
        if (self.tfq3_tables) |*b| b.free();
        self.experts.free();
        for (&self.shared) |*p| p.free();
    }
};

pub fn load(a: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, prefix: []const u8, world: usize, rank: usize, split: bool) !Owned {
    var e = try routed.load(a, d, store, prefix, world, rank);
    errdefer e.free();
    var owned = try finish(a, d, store, prefix, world, rank, split, e);
    errdefer owned.free();
    // Optional dual-resident QTIP decode MoE alongside NVFP4 prefill experts (TP=1, 35B 256E/512/2048 decoder layers).
    if (qtipDirFromEnv()) |qtip_dir| {
        if (world == 1 and wt.dims == 2048 and wt.moe_w == 512 and wt.experts_n == 256) {
            if (parseDecoderLayerIdx(prefix)) |layer_idx| {
                if (comptime has_thor_qtip) {
                    owned.qtip = try cuda.thor_qtip.loadLayerFromDir(a, store.io, d, qtip_dir, layer_idx);
                } else {
                    std.log.err("thor_qtip: TF_THOR_QTIP_DIR={s} requested, but zig/src/cuda/root.zig does not yet export `pub const thor_qtip = @import(\"thor_qtip.zig\");`", .{qtip_dir});
                    return error.UnsupportedQuantization;
                }
            }
        }
    }
    return owned;
}

fn uniformK2(k2s: []const i32) u32 {
    if (k2s.len == 0) return 0;
    for (k2s) |k| if (k != k2s[0]) return 0;
    return @intCast(k2s[0]);
}

fn readExl3ScaleInto(store: *wt.Store, prefix: []const u8, full_suffix: []const u8, packed_suffix: []const u8, dest: []u8) !void {
    var buf: [512]u8 = undefined;
    const full_key = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ prefix, full_suffix });
    if (store.has(full_key)) {
        const t = try store.tensor(full_key);
        if (t.dtype != .f16 or t.bytes.len != dest.len) return error.UnexpectedTensor;
        @memcpy(dest, t.bytes);
        return;
    }
    const packed_key = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ prefix, packed_suffix });
    const t = try store.tensor(packed_key);
    if (t.dtype != .i16 or t.bytes.len != dest.len / 16) return error.UnexpectedTensor;
    try projections.expandSigns(t.bytes, dest);
}

const Exl3MatUpload = struct {
    trellis: cuda.DeviceBuffer,
    ptrs: cuda.DeviceBuffer,
    k2_buf: cuda.DeviceBuffer,
    suh: cuda.DeviceBuffer,
    svh: cuda.DeviceBuffer,
    k2_host: []i32,
    codebook: cuda.exl3.Codebook,
    first_suh: []u8,
    same_suh: bool,

    fn deinitDevice(self: *Exl3MatUpload) void {
        self.svh.free();
        self.suh.free();
        self.k2_buf.free();
        self.ptrs.free();
        self.trellis.free();
    }
};

fn loadExl3ExpertMat(a: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, prefix: []const u8, proj_name: []const u8, k: usize, n: usize, ref_suh: ?[]const u8) !Exl3MatUpload {
    const count = wt.experts_n;
    const kt = k / 16;
    const nt = n / 16;
    var trellis_host: std.ArrayList(u8) = .empty;
    defer trellis_host.deinit(a);
    const k2_host = try a.alloc(i32, count);
    errdefer a.free(k2_host);
    const offsets = try a.alloc(usize, count);
    defer a.free(offsets);
    const suh_host = try a.alloc(u8, count * k * 2);
    defer a.free(suh_host);
    const svh_host = try a.alloc(u8, count * n * 2);
    defer a.free(svh_host);

    var buf: [512]u8 = undefined;
    var pbuf: [512]u8 = undefined;
    var codebook: cuda.exl3.Codebook = .mul1;
    var same_suh = true;

    // Pre-reserve for typical 4-bit (k2=8) trellises to avoid repeated reallocs across 256 experts.
    try trellis_host.ensureTotalCapacity(a, count * kt * nt * 8 * 16);

    for (0..count) |e| {
        const ep = try std.fmt.bufPrint(&pbuf, "{s}.experts.{d}.{s}", .{ prefix, e, proj_name });
        const cb = try projections.detectExl3Codebook(store, ep);
        if (e == 0) {
            codebook = cb;
        } else if (cb != codebook) return error.UnsupportedQuantization;

        const t = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.trellis", .{ep}));
        if (t.dtype != .i16 or t.rank != 3 or t.dim(0) != kt or t.dim(1) != nt or t.dim(2) % 8 != 0)
            return error.UnexpectedTensor;
        const halves = t.dim(2) / 8;
        if (halves < 2 or halves > 16) return error.UnsupportedQuantization;
        if ((halves & 1) != 0 and (codebook != .mul1 or halves > 13)) return error.UnsupportedQuantization;
        const expected_bytes = kt * nt * halves * 16;
        if (t.bytes.len != expected_bytes) return error.UnexpectedTensor;
        offsets[e] = trellis_host.items.len;
        k2_host[e] = @intCast(halves);
        try trellis_host.appendSlice(a, t.bytes);

        const su_dst = suh_host[e * k * 2 ..][0 .. k * 2];
        try readExl3ScaleInto(store, ep, "suh", "su", su_dst);
        if (same_suh) {
            if (ref_suh) |r| {
                if (!std.mem.eql(u8, r, su_dst)) same_suh = false;
            } else if (e > 0) {
                if (!std.mem.eql(u8, suh_host[0 .. k * 2], su_dst)) same_suh = false;
            }
        }
        const sv_dst = svh_host[e * n * 2 ..][0 .. n * 2];
        try readExl3ScaleInto(store, ep, "svh", "sv", sv_dst);
    }

    const first_suh = try a.dupe(u8, suh_host[0 .. k * 2]);
    errdefer a.free(first_suh);

    var trellis_dev = try cuda.DeviceBuffer.fromHost(d, trellis_host.items);
    errdefer trellis_dev.free();
    const ptr_host = try a.alloc(u64, count);
    defer a.free(ptr_host);
    for (0..count) |e| ptr_host[e] = trellis_dev.ptr + offsets[e];
    var ptrs_dev = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(ptr_host));
    errdefer ptrs_dev.free();
    var k2_dev = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(k2_host));
    errdefer k2_dev.free();
    var suh_dev = try cuda.DeviceBuffer.fromHost(d, suh_host);
    errdefer suh_dev.free();
    const svh_dev = try cuda.DeviceBuffer.fromHost(d, svh_host);

    return .{
        .trellis = trellis_dev,
        .ptrs = ptrs_dev,
        .k2_buf = k2_dev,
        .suh = suh_dev,
        .svh = svh_dev,
        .k2_host = k2_host,
        .codebook = codebook,
        .first_suh = first_suh,
        .same_suh = same_suh,
    };
}

/// Load EXL3 routed experts (`experts.{0..255}.{gate,up,down}_proj.trellis`) + EXL3/dense shared expert.
pub fn loadExl3(a: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, prefix: []const u8, world: usize, rank: usize, split: bool) !Owned {
    if (world != 1 or rank != 0 or split) return error.UnsupportedQuantization;
    var gate = try loadExl3ExpertMat(a, d, store, prefix, "gate_proj", wt.dims, wt.moe_w, null);
    defer a.free(gate.k2_host);
    defer a.free(gate.first_suh);
    errdefer gate.deinitDevice();

    var up = try loadExl3ExpertMat(a, d, store, prefix, "up_proj", wt.dims, wt.moe_w, gate.first_suh);
    defer a.free(up.k2_host);
    defer a.free(up.first_suh);
    errdefer up.deinitDevice();
    if (up.codebook != gate.codebook) return error.UnsupportedQuantization;

    var down = try loadExl3ExpertMat(a, d, store, prefix, "down_proj", wt.moe_w, wt.dims, null);
    defer a.free(down.k2_host);
    defer a.free(down.first_suh);
    errdefer down.deinitDevice();
    if (down.codebook != gate.codebook) return error.UnsupportedQuantization;

    const u_g = uniformK2(gate.k2_host);
    const u_u = uniformK2(up.k2_host);
    const u_gu: u32 = if (u_g != 0 and u_g == u_u) u_g else 0;
    const u_d = uniformK2(down.k2_host);
    const u_all: u32 = if (u_gu != 0 and u_gu == u_d) u_gu else 0;
    var mixed_gu: u32 = 0;
    if (std.mem.eql(i32, gate.k2_host, up.k2_host)) {
        for (gate.k2_host) |k2| mixed_gu |= @as(u32, 1) << @intCast(k2);
    }
    var mixed_d: u32 = 0;
    for (down.k2_host) |k2| mixed_d |= @as(u32, 1) << @intCast(k2);

    const exl3_moe: OwnedExl3Moe = .{
        .layer = .{
            .gate = gate.ptrs.ptr,
            .up = up.ptrs.ptr,
            .down = down.ptrs.ptr,
            .gate_k2 = gate.k2_buf.ptr,
            .up_k2 = up.k2_buf.ptr,
            .down_k2 = down.k2_buf.ptr,
            .suh_g = gate.suh.ptr,
            .suh_u = up.suh.ptr,
            .svh_g = gate.svh.ptr,
            .svh_u = up.svh.ptr,
            .suh_d = down.suh.ptr,
            .svh_d = down.svh.ptr,
            .experts = wt.experts_n,
            .dims = wt.dims,
            .width = wt.moe_w,
            .codebook = gate.codebook,
            .uniform_k2 = u_all,
            .uniform_k2_gu = u_gu,
            .uniform_k2_d = u_d,
            .mixed_gu = mixed_gu,
            .mixed_d = mixed_d,
            .shared_input = gate.same_suh and up.same_suh,
            .act_mode = 1,
        },
        .gate_trellis = gate.trellis,
        .up_trellis = up.trellis,
        .down_trellis = down.trellis,
        .gate_ptrs = gate.ptrs,
        .up_ptrs = up.ptrs,
        .down_ptrs = down.ptrs,
        .gate_k2 = gate.k2_buf,
        .up_k2 = up.k2_buf,
        .down_k2 = down.k2_buf,
        .suh_g = gate.suh,
        .suh_u = up.suh,
        .svh_g = gate.svh,
        .svh_u = up.svh,
        .suh_d = down.suh,
        .svh_d = down.svh,
    };
    const zero_buf: cuda.DeviceBuffer = .{ .d = d, .ptr = 0, .len = 0 };
    const empty_routed: routed.Owned = .{
        .up = zero_buf,
        .down = zero_buf,
        .up_scale = zero_buf,
        .down_scale = zero_buf,
        .width = wt.moe_w,
        .dims = wt.dims,
        .count = wt.experts_n,
        .first = 0,
    };
    var owned = try finish(a, d, store, prefix, world, rank, split, empty_routed);
    owned.exl3 = exl3_moe;
    return owned;
}

/// Load fused BF16 routed experts (`experts.gate_up_proj` + `experts.down_proj`, e.g. Qwen4-35B MTP) quantized to block-128 FP8.
pub fn loadFusedBf16(a: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, prefix: []const u8, world: usize, rank: usize, split: bool) !Owned {
    var e = try @import("cuda_bf16_mtp_experts.zig").load(a, d, store, prefix, world, wt.dims, wt.moe_w, wt.experts_n);
    errdefer e.free();
    return finish(a, d, store, prefix, world, rank, split, e);
}

fn finish(a: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, prefix: []const u8, world: usize, rank: usize, split: bool, e: routed.Owned) !Owned {
    var shared: [3]wt.Q4 = @splat(wt.Q4.empty(d));
    errdefer for (&shared) |*p| p.free();
    var buf: [256]u8 = undefined;
    const gate_trel = try std.fmt.bufPrint(&buf, "{s}.shared_expert.gate_proj.trellis", .{prefix});
    const width: usize = if (store.has(gate_trel)) blk: {
        const gt = try store.tensor(gate_trel);
        if (gt.rank != 3) return error.UnexpectedTensor;
        break :blk gt.dim(1) * 16;
    } else blk: {
        const gate = try std.fmt.bufPrint(&buf, "{s}.shared_expert.gate_proj.weight", .{prefix});
        break :blk (try store.tensor(gate)).dim(0);
    };
    if (!@import("cuda_widths.zig").sharedSupported(width)) {
        std.log.err("flashnext: {s}.shared_expert.gate_proj has {d} rows; the supported shared expert widths are {d} and {d}", .{ prefix, width, wt.moe_w, 2 * wt.moe_w });
        return error.UnexpectedTensor;
    }
    // The shared branch participates exactly once in the sum across ranks.
    if (rank == 0 or split) {
        for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }, 0..) |name, i| {
            const n = if (i == 2) wt.dims else width;
            const k = if (i == 2) width else wt.dims;
            const key = try std.fmt.bufPrint(&buf, "{s}.shared_expert.{s}", .{ prefix, name });
            shared[i] = if (split) try projections.loadCut(a, d, store, key, n, k, try routed.Cut.init(n, world, rank), .rows) else try projections.load(a, d, store, key, n, k);
            if (shared[i].native == null and shared[i].exl3 == null) return error.UnsupportedQuantization;
        }
    }
    return .{ .experts = e, .shared = shared, .rank = rank, .world = world, .split_shared = split, .shared_width = width };
}

test "parseDecoderLayerIdx extracts decoder layer 0..39 and excludes MTP layers" {
    try std.testing.expectEqual(@as(?usize, 0), parseDecoderLayerIdx("language_model.model.layers.0.mlp"));
    try std.testing.expectEqual(@as(?usize, 39), parseDecoderLayerIdx("language_model.model.layers.39.mlp"));
    try std.testing.expectEqual(@as(?usize, 17), parseDecoderLayerIdx("model.language_model.layers.17.mlp"));
    try std.testing.expectEqual(@as(?usize, null), parseDecoderLayerIdx("language_model.mtp.layers.0.mlp"));
}

test {
    _ = @import("cuda_bf16_mtp_experts.zig");
}
