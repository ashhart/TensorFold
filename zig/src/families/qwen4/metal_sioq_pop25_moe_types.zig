//! Shared types, constants, header readers, and memory sizing for Qwen4 Metal SiOQ MoE.
const std = @import("std");
const cfg = @import("config.zig");
const arena = @import("arena.zig");
const moe_quant = @import("moe_quant.zig");
const sioq_fmt = @import("core").sioq_v098_types;

pub const filename = "moe_pop25.sioq";
pub const unified_shard0_filename = "model-00000.sioq";
pub const candidate_filenames = [_][]const u8{ "moe_sioq.sioq", "moe_hsq4.sioq", "moe_pop25.sioq" };
pub const max_shards: u32 = @intCast(sioq_fmt.MAX_SHARDS);
pub const magic_bytes = "SIOQ0001";
pub const header_size: usize = 256;
pub const desc_size: usize = 256;
pub const tier_trellis_i8: u32 = @backingInt(sioq_fmt.Tier.trellis_i8);
pub const tier_prq_i8: u32 = @backingInt(sioq_fmt.Tier.prq_i8);
pub const tier_hsq4: u32 = @backingInt(sioq_fmt.Tier.hsq4);
pub const tier_hi6: u32 = @backingInt(sioq_fmt.Tier.hi6);
pub const rotation_none: u32 = 0;
pub const rotation_h128: u32 = 1;
pub const scale_tile128_fp16: u32 = @backingInt(sioq_fmt.ScaleMode.tile128_fp16);
pub const scale_hsq4_row_u4_g16: u32 = @backingInt(sioq_fmt.ScaleMode.hsq4_row_u4_g16);
pub const scale_hi_row_f16: u32 = @backingInt(sioq_fmt.ScaleMode.hi_row_f16);
pub const scale_hi_g128_f16: u32 = @backingInt(sioq_fmt.ScaleMode.hi_g128_f16);
pub const scale_hsq4_row_u2_g8: u32 = @backingInt(sioq_fmt.ScaleMode.hsq4_row_u2_g8);
pub const scale_trellis_row_u4_g128: u32 = @backingInt(sioq_fmt.ScaleMode.trellis_row_u4_g128);
pub const abi_flags_known_mask: u16 = sioq_fmt.AbiFlags.KNOWN_MASK;
pub const codebook_cpt_i8: u32 = @backingInt(sioq_fmt.Codebook.cpt_i8);
pub const codebook_pop25: u32 = @backingInt(sioq_fmt.Codebook.pop25);
pub const tflag_shared_moe_seed: u8 = sioq_fmt.TensorFlags.SHARED_MOE_SEED;
pub const tflag_curvetq_norot: u8 = sioq_fmt.TensorFlags.CURVETQ_NOROT;

pub const TensorView = struct {
    data_off: usize,
    scale_off: usize,
    per_expert_data: usize,
    per_expert_scale: usize,
    tier: u32,
    scale_mode: u32,
    codebook: u32,
    rotation: u32,
    tensor_flags: u8,
    rate_q4: u16,
    state_bits: u16,
    rot_seed_left: u64,
    rot_seed_right: u64,
    shard_idx: u32 = 0,
    sub_off: u64 = 0,
    per_exp_super: u32 = 0,
    per_exp_sub: u32 = 0,
    row_off: u32 = 0,
};

pub const LayerViews = struct {
    gate: TensorView,
    up: TensorView,
    down: TensorView,
    signs_r_in_off: usize,
    signs_l_gate_off: usize,
    signs_l_up_off: usize,
    signs_r_down_off: usize,
    signs_l_down_off: usize,
};

pub const FwhtArgs = extern struct { rows: u32, hidden: u32, use_rot: u32, pad0: u32 = 0 };
pub const BucketArgs = extern struct { slots: u32, experts: u32, tile_m: u32 = 8, pad1: u32 = 0 };
pub const GuArgs = extern struct {
    rows: u32,
    hidden: u32,
    inter: u32,
    experts: u32,
    topk: u32,
    rate_q4_gate: u32,
    rate_q4_up: u32,
    state_bits: u32,
    per_expert_data_gate: u64,
    per_expert_data_up: u64,
    per_expert_scale_gate: u32,
    per_expert_scale_up: u32,
    tier_gate: u32,
    tier_up: u32,
    cb_gate: u32,
    cb_up: u32,
    rot_l_gate: u32,
    rot_l_up: u32,
    rot_r_down: u32,
    state_bits_up: u32,
    scale_mode_gate: u32,
    scale_mode_up: u32,
    sub_off_gate: u64,
    sub_off_up: u64,
    per_exp_super_gate: u32,
    per_exp_super_up: u32,
    per_exp_sub_gate: u32,
    per_exp_sub_up: u32,
    row_off_gate: u32,
    row_off_up: u32,
};

pub const DownArgs = extern struct {
    rows: u32,
    hidden: u32,
    inter: u32,
    experts: u32,
    topk: u32,
    rate_q4: u32,
    state_bits: u32,
    tier: u32,
    per_expert_data: u64,
    per_expert_scale: u32,
    cb: u32,
    rot_l: u32,
    scale_mode: u32,
    sub_off: u64,
    per_exp_super: u32,
    per_exp_sub: u32,
};

pub const MixInvFwhtArgs = extern struct { rows: u32, hidden: u32, topk: u32, pad0: u32 = 0 };

pub fn readU16(buf: []const u8, off: usize) u16 {
    return std.mem.readInt(u16, buf[off..][0..2], .little);
}
pub fn readU32(buf: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, buf[off..][0..4], .little);
}
pub fn readU64(buf: []const u8, off: usize) u64 {
    return std.mem.readInt(u64, buf[off..][0..8], .little);
}

pub fn headerCrc32c(hdr: *const [header_size]u8) u32 {
    var copy = hdr.*;
    @memset(copy[68..72], 0);
    return std.hash.crc.@"CRC-32/ISCSI".hash(&copy);
}

pub fn descName(desc: []const u8) []const u8 {
    const raw = desc[0..128];
    const nul = std.mem.indexOfScalar(u8, raw, 0) orelse raw.len;
    return raw[0..nul];
}

pub fn fillSigns(seed: u64, dst: []f32) void {
    var st = seed;
    var bits: u64 = 0;
    for (dst, 0..) |*out, i| {
        if ((i & 63) == 0) {
            st +%= 0x9E3779B97F4A7C15;
            var z = st;
            z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
            z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
            bits = z ^ (z >> 31);
        }
        out.* = if (((bits >> @intCast(i & 63)) & 1) != 0) 1.0 else -1.0;
    }
}

pub fn hasRotation(tv: TensorView) bool {
    return tv.rotation != rotation_none and (tv.tensor_flags & tflag_curvetq_norot) == 0;
}

pub fn checked(t: anytype, rows: usize, width: usize, kind: arena.Kind) !u32 {
    try moe_quant.shape(t, rows, width, kind);
    return t.allocatedElements(t.buffer.length());
}

pub fn shardPath(buf: []u8, dir: []const u8, shard_idx: u32) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}/model-{d:0>5}.sioq", .{ dir, shard_idx });
}

pub fn readMoeHeader(io: std.Io, path: []const u8, expected_shard_idx: u32) !struct {
    ver_major: u16,
    ver_minor: u16,
    abi_flags: u16,
    shard_count: u32,
    tensor_count: u32,
    table_off: u64,
    payload_off: u64,
    payload_bytes: u64,
    file_size: u64,
} {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const st = try f.stat(io);
    var hdr: [header_size]u8 = undefined;
    if ((try f.readPositionalAll(io, &hdr, 0)) != header_size) return error.InvalidSioqHeader;
    if (!std.mem.eql(u8, hdr[0..8], magic_bytes)) return error.InvalidSioqHeader;
    const ver_major = readU16(&hdr, 8);
    const ver_minor = readU16(&hdr, 10);
    const abi_flags = readU16(&hdr, 182);
    const shard_count = readU32(&hdr, 24);
    if (ver_major < 7 or ver_major > 9 or (ver_major == 9 and ver_minor > 8) or readU32(&hdr, 12) != header_size) return error.InvalidSioqHeader;
    if ((abi_flags & ~abi_flags_known_mask) != 0) return error.InvalidSioqHeader;
    if (shard_count == 0 or shard_count > max_shards or readU32(&hdr, 20) != expected_shard_idx) return error.InvalidSioqHeader;
    if (headerCrc32c(&hdr) != readU32(&hdr, 68)) return error.InvalidSioqHeader;
    return .{
        .ver_major = ver_major,
        .ver_minor = ver_minor,
        .abi_flags = abi_flags,
        .shard_count = shard_count,
        .tensor_count = readU32(&hdr, 28),
        .table_off = readU64(&hdr, 40),
        .payload_off = readU64(&hdr, 48),
        .payload_bytes = readU64(&hdr, 56),
        .file_size = st.size,
    };
}

pub fn isSupportedMoeSuffix(suffix: []const u8) bool {
    return std.mem.eql(u8, suffix, "mlp.experts.w_gate") or
        std.mem.eql(u8, suffix, "mlp.experts.w_up") or
        std.mem.eql(u8, suffix, "mlp.experts.w_down") or
        std.mem.eql(u8, suffix, "mlp.experts.gate_up_proj") or
        std.mem.eql(u8, suffix, "mlp.experts.down_proj");
}

pub fn hasUnifiedMoe(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path0 = shardPath(&path_buf, dir, 0) catch return false;
    const h0 = readMoeHeader(io, path0, 0) catch return false;
    const f = std.Io.Dir.cwd().openFile(io, path0, .{}) catch return false;
    defer f.close(io);
    const table_bytes = std.math.mul(usize, h0.tensor_count, desc_size) catch return false;
    const table = a.alloc(u8, table_bytes) catch return false;
    defer a.free(table);
    if ((f.readPositionalAll(io, table, h0.table_off) catch return false) != table_bytes) return false;
    for (0..h0.tensor_count) |i| {
        const name = descName(table[i * desc_size ..][0..desc_size]);
        if (std.mem.startsWith(u8, name, "mtp.")) continue;
        const pos = std.mem.indexOf(u8, name, "layers.") orelse continue;
        const rest = name[pos + "layers.".len ..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse continue;
        if (isSupportedMoeSuffix(rest[dot + 1 ..])) return true;
    }
    return false;
}

pub fn resolveFilename(a: std.mem.Allocator, io: std.Io, dir: []const u8) ?[]const u8 {
    if (hasUnifiedMoe(a, io, dir)) return unified_shard0_filename;
    for (candidate_filenames) |name| {
        const path = std.fs.path.join(a, &.{ dir, name }) catch continue;
        defer a.free(path);
        _ = std.Io.Dir.cwd().statFile(io, path, .{}) catch continue;
        return name;
    }
    return null;
}

pub fn hasFile(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    return resolveFilename(a, io, dir) != null;
}

pub fn bytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, max_rows: usize, p: *cfg.Problem) !usize {
    try moe_quant.geometry(c);
    if ((c.hidden & 127) != 0 or (c.intermediate & 127) != 0) return p.reject("POP25 requires hidden/intermediate % 128 == 0");
    const fname = resolveFilename(a, io, dir) orelse filename;
    const is_unified = std.mem.eql(u8, fname, unified_shard0_filename);
    const weight_bytes: usize = if (is_unified) blk: {
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path0 = shardPath(&path_buf, dir, 0) catch return p.reject(fname);
        const h0 = readMoeHeader(io, path0, 0) catch return p.reject(fname);
        const f = std.Io.Dir.cwd().openFile(io, path0, .{}) catch |err| return moe_quant.fileError(p, fname, err);
        defer f.close(io);
        const table_bytes = try std.math.mul(usize, h0.tensor_count, desc_size);
        const table = try a.alloc(u8, table_bytes);
        defer a.free(table);
        if ((try f.readPositionalAll(io, table, h0.table_off)) != table_bytes) return p.reject(fname);
        var sum: usize = 0;
        for (0..h0.tensor_count) |i| {
            const desc = table[i * desc_size ..][0..desc_size];
            const name = descName(desc);
            if (std.mem.startsWith(u8, name, "mtp.")) continue;
            const pos = std.mem.indexOf(u8, name, "layers.") orelse continue;
            const rest = name[pos + "layers.".len ..];
            const dot = std.mem.indexOfScalar(u8, rest, '.') orelse continue;
            if (!isSupportedMoeSuffix(rest[dot + 1 ..])) continue;
            sum = try std.math.add(usize, sum, try std.math.add(usize, @intCast(readU64(desc, 180)), @intCast(readU64(desc, 196))));
        }
        break :blk sum;
    } else blk: {
        const path = try std.fs.path.join(a, &.{ dir, fname });
        defer a.free(path);
        const st = std.Io.Dir.cwd().statFile(io, path, .{}) catch |err| return moe_quant.fileError(p, fname, err);
        break :blk @intCast(st.size);
    };
    return std.math.add(usize, weight_bytes, try scratchBytes(c, max_rows));
}

/// Scratch and runtime bytes only (excluding shard payloads) for unified model-*.sioq plans.
pub fn scratchBytes(c: *const cfg.Config, max_rows: usize) !usize {
    const per_layer_floats = c.hidden * 2 + c.intermediate * 3;
    const signs_b = try std.math.mul(usize, c.layers, try std.math.mul(usize, per_layer_floats, 4));
    const r_cap = @max(max_rows, 128);
    const xrot_b = try std.math.mul(usize, r_cap, try std.math.mul(usize, c.hidden, 2));
    const max_slots = try std.math.mul(usize, r_cap, c.top_k);
    const bucket_b = max_slots * 4 + max_slots * 16 + 16;
    const nax_b = r_cap * c.hidden + r_cap * (c.hidden / 128) * 4 + max_slots * c.intermediate + max_slots * (c.intermediate / 128) * 4;
    return std.math.add(usize, signs_b, try std.math.add(usize, xrot_b, try std.math.add(usize, bucket_b, nax_b)));
}
