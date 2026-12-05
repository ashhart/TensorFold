//! Block-FP8 e4m3 (128x128 or 1x128 weight_scale_inv) detection and strip dequantization for Inkling 2 Mini.
const std = @import("std");
const platform = @import("sys");
const bf16_round = @import("bf16_round");
const core = @import("core");
const fp8 = core.quant.fp8;
const convert = core.quant.convert;
const st = core.safetensors;
pub const unembed_name = "model.llm.unembed.weight";
pub const attn_names = [_][]const u8{ "wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud" };

pub fn isAttnDenseName(name: []const u8) bool {
    const prefix = "model.llm.layers.";
    if (!std.mem.startsWith(u8, name, prefix)) return false;
    inline for (attn_names) |mat| {
        if (std.mem.endsWith(u8, name, ".attn." ++ mat ++ ".weight")) return true;
    }
    return false;
}

pub const block = fp8.block;

/// Precomputed f32 LUT matching core/quant/fp8.e4m3 across all 256 byte codes.
pub const e4m3_f32: [256]f32 = blk: {
    var lut: [256]f32 = undefined;
    for (0..256) |i| {
        const b: u8 = @intCast(i);
        if (b & 0x7f == 0x7f) {
            lut[i] = std.math.nan(f32);
        } else {
            const v = @as(f32, @floatCast(@as(f16, @bitCast(@as(u16, b & 0x7f) << 7)))) * 256.0;
            lut[i] = if (b & 0x80 != 0) -v else v;
        }
    }
    break :blk lut;
};

pub const ScaleShape = struct { nb: usize, kb: usize, row_block: usize };

/// Metal kernel scale dtype selector: 0 = f32, 1 = bf16, 2 = f16.
pub fn scaleDtypeId(dtype: st.DType) error{UnexpectedTensor}!u32 {
    return switch (dtype) {
        .f32 => 0,
        .bf16 => 1,
        .f16 => 2,
        else => error.UnexpectedTensor,
    };
}

/// Validates a Block-FP8 (128x128 or 1x128) weight_scale_inv tensor metadata against an [n, k] weight matrix.
pub fn validateScaleMeta(dtype: st.DType, shape: []const usize, bytes: usize, n: usize, k: usize) error{UnexpectedTensor}!ScaleShape {
    if (!convert.tableDtype(dtype)) return error.UnexpectedTensor;
    const dims: [2]usize = if (shape.len == 2) .{ shape[0], shape[1] } else if (shape.len == 4 and shape[1] == 1 and shape[3] == 1) .{ shape[0], shape[2] } else return error.UnexpectedTensor;
    const kb = fp8.blocks(k);
    if (dims[1] != kb) return error.UnexpectedTensor;
    const row_block: usize = if (dims[0] == fp8.blocks(n)) fp8.block else if (dims[0] == n) 1 else return error.UnexpectedTensor;
    const nb = dims[0];
    if (bytes != nb * kb * dtype.size()) return error.UnexpectedTensor;
    return .{ .nb = nb, .kb = kb, .row_block = row_block };
}

/// Decodes `row_count` contiguous FP8 rows starting at `row_start` into BF16 using 128x128 or 1x128 scales.
pub fn decodeStripBf16(
    src_fp8: []const u8,
    row_start: usize,
    row_count: usize,
    k: usize,
    scale_dtype: st.DType,
    scale_bytes: []const u8,
    scale: ScaleShape,
    dst_bf16: []u16,
) void {
    std.debug.assert(src_fp8.len == row_count * k);
    std.debug.assert(dst_bf16.len == row_count * k);
    std.debug.assert(scale.kb == fp8.blocks(k));
    std.debug.assert(scale.row_block == 1 or scale.row_block == fp8.block);
    std.debug.assert(scale_bytes.len == scale.nb * scale.kb * scale_dtype.size());
    for (0..row_count) |dr| {
        const rb = (row_start + dr) / scale.row_block;
        std.debug.assert(rb < scale.nb);
        const srow = rb * scale.kb;
        const src_row = src_fp8[dr * k ..][0..k];
        const dst_row = dst_bf16[dr * k ..][0..k];
        for (0..scale.kb) |cb| {
            const s = convert.load(scale_dtype, scale_bytes, srow + cb);
            const c0 = cb * fp8.block;
            const c1 = @min(k, c0 + fp8.block);
            for (src_row[c0..c1], dst_row[c0..c1]) |code, *out| {
                out.* = bf16_round.bits(e4m3_f32[code] * s);
            }
        }
    }
}

/// Decodes sorted sparse `row_ids` inside `[row_base, ...)` from an FP8 strip buffer into BF16.
pub fn decodeRowsBf16(
    src_fp8: []const u8,
    row_ids: []const u32,
    row_base: usize,
    k: usize,
    scale_dtype: st.DType,
    scale_bytes: []const u8,
    scale: ScaleShape,
    dst_bf16: []u16,
) void {
    std.debug.assert(dst_bf16.len == row_ids.len * k);
    for (row_ids, 0..) |id, i| {
        const local = @as(usize, id) - row_base;
        decodeStripBf16(src_fp8[local * k ..][0..k], id, 1, k, scale_dtype, scale_bytes, scale, dst_bf16[i * k ..][0..k]);
    }
}

pub const EmbedFormat = enum { bf16, fp8, nvfp4, exl3 };

pub const TargetFormat = struct {
    fp8_attn: bool = false,
    fp8_unembed: bool = false,
    fp8_embed: bool = false,
    embed_format: EmbedFormat = .bf16,
};

fn readAllFd(fd: platform.c.fd_t, dest: []u8, at: usize) !void {
    var done: usize = 0;
    while (done < dest.len) {
        const n = platform.c.pread(fd, dest.ptr + done, dest.len - done, @intCast(at + done));
        if (n <= 0) return error.ShortRead;
        done += @intCast(n);
    }
}

pub fn parseHeaderFd(arena: std.mem.Allocator, path: [:0]const u8, prefix: ?[]const u8) !st.Header {
    const fd = platform.c.open(path, .{ .ACCMODE = .RDONLY });
    if (fd < 0) return error.OpenFailed;
    defer _ = platform.c.close(fd);
    var head: [8]u8 = undefined;
    try readAllFd(fd, &head, 0);
    const end = platform.c.lseek(fd, 0, platform.c.SEEK.END);
    if (end < 8) return error.BadSafetensors;
    const file_size = std.math.cast(usize, end) orelse return error.BadSafetensors;
    const header_len = try st.headerSize(std.mem.readInt(u64, &head, .little), file_size);
    const header = try arena.alloc(u8, header_len);
    try readAllFd(fd, header, 8);
    const data_len = file_size - (8 + header_len);
    return st.parseHeaderPrefix(arena, header, data_len, prefix);
}

/// Inspects shard headers under `model.llm.` to auto-detect Block-FP8 dense weights without loading shards.
pub fn detectTargetFormat(gpa: std.mem.Allocator, files: []const [:0]const u8) !TargetFormat {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var embed_dtype: ?st.DType = null;
    var embed_exl3 = false;
    var unembed_dtype: ?st.DType = null;
    var attn_fp8: usize = 0;
    var attn_bf16: usize = 0;
    for (files) |path| {
        const entries = try parseHeaderFd(arena.allocator(), path, "model.llm.");
        var it = entries.iterator();
        while (it.next()) |entry| {
            const key = entry.key_ptr.*;
            const dtype = entry.value_ptr.dtype;
            if (std.mem.eql(u8, key, "model.llm.embed.weight")) {
                embed_dtype = dtype;
            } else if (std.mem.eql(u8, key, "model.llm.embed.trellis")) {
                embed_exl3 = true;
            } else if (std.mem.eql(u8, key, unembed_name)) {
                unembed_dtype = dtype;
            } else if (isAttnDenseName(key)) {
                if (dtype == .f8_e4m3) attn_fp8 += 1 else if (dtype == .bf16) attn_bf16 += 1 else return error.UnexpectedInkling2Tensor;
            }
        }
    }
    if (attn_fp8 > 0 and attn_bf16 > 0) return error.UnexpectedInkling2Tensor;
    const embed_format: EmbedFormat = if (embed_exl3)
        .exl3
    else if (embed_dtype == .u8)
        .nvfp4
    else if (embed_dtype == .f8_e4m3)
        .fp8
    else
        .bf16;
    return .{
        .fp8_attn = attn_fp8 > 0,
        .fp8_unembed = unembed_dtype == .f8_e4m3,
        .fp8_embed = embed_format == .fp8,
        .embed_format = embed_format,
    };
}

pub const DFlash2HeaderInfo = struct {
    all_linear_fp8: bool = false,
    any_fp8: bool = false,
};

/// Whether `name` is a DFlash2 linear projection weight (all non-norm/conv/codebook weights).
pub fn isDFlash2LinearName(name: []const u8) bool {
    if (std.mem.eql(u8, name, "fc.weight") or std.mem.eql(u8, name, "candidate_selector.hidden_projection.weight")) return true;
    if (!std.mem.startsWith(u8, name, "layers.")) return false;
    inline for (.{
        ".self_attn.q_proj.weight",
        ".self_attn.k_proj.weight",
        ".self_attn.v_proj.weight",
        ".self_attn.o_proj.weight",
        ".mlp.gate_proj.weight",
        ".mlp.up_proj.weight",
        ".mlp.down_proj.weight",
        ".attention_conv.kernel_projection.weight",
        ".mlp_conv.kernel_projection.weight",
    }) |suffix| {
        if (std.mem.endsWith(u8, name, suffix)) return true;
    }
    return false;
}

/// Checkpoint.addFileSplit predicate deferring all DFlash2 linear weights when all are Block-FP8.
pub fn deferDFlash2Linear(name: []const u8, rank: usize) bool {
    return rank == 2 and isDFlash2LinearName(name);
}

/// Inspects a DFlash2 safetensors header to detect Block-FP8 linear projections.
pub fn detectDFlash2Header(gpa: std.mem.Allocator, path: [:0]const u8) !DFlash2HeaderInfo {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const entries = try parseHeaderFd(arena.allocator(), path, null);
    var linear_count: usize = 0;
    var fp8_count: usize = 0;
    var it = entries.iterator();
    while (it.next()) |entry| {
        if (!isDFlash2LinearName(entry.key_ptr.*)) continue;
        linear_count += 1;
        if (entry.value_ptr.dtype == .f8_e4m3) fp8_count += 1;
    }
    return .{
        .all_linear_fp8 = linear_count > 0 and fp8_count == linear_count,
        .any_fp8 = fp8_count > 0,
    };
}
