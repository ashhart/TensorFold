//! Opt-in reversible GGUF v3 residual control-vector loader for Muse-Glimmer CUDA (default OFF, 0 B VRAM).
const std = @import("std");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");

const max_file_bytes: usize = 64 << 20;
const gguf_magic = "GGUF";
const ggml_type_f32: u32 = 0;

pub const Spec = struct {
    path: []const u8,
    scale: f32 = 1.0,
    layer_first: usize = 1,
    layer_last: usize = 51,
};

pub const ControlVector = struct {
    gpa: std.mem.Allocator,
    scale: f32 = 0.0,
    layer_first: usize = 1,
    layer_last: usize = 0,
    hidden: usize = 0,
    layer_ptrs: [cfg_mod.max_layers]u64 = @splat(0),
    buf: ?cuda.DeviceBuffer = null,

    pub fn empty(gpa: std.mem.Allocator) ControlVector {
        return .{ .gpa = gpa };
    }

    pub fn deinit(cv: *ControlVector) void {
        if (cv.buf) |*b| b.free();
        cv.buf = null;
        cv.layer_ptrs = @splat(0);
        cv.scale = 0.0;
    }

    /// Returns device FP32 unit direction pointer for transformer block `layer`, or 0 if disabled/out of range.
    pub fn dirPtr(cv: *const ControlVector, layer: usize) u64 {
        if (cv.buf == null or cv.scale == 0.0) return 0;
        if (layer < cv.layer_first or layer > cv.layer_last or layer >= cfg_mod.max_layers) return 0;
        return cv.layer_ptrs[layer];
    }

    /// Load, validate, and host-normalize a GGUF v3 controlvector file (`direction.<L>`, F32 `[hidden]`).
    pub fn load(
        gpa: std.mem.Allocator,
        io: std.Io,
        d: *const cuda.Driver,
        hidden: usize,
        layers: usize,
        spec: Spec,
    ) !ControlVector {
        if (!std.math.isFinite(spec.scale)) return error.BadControlVector;
        if (spec.layer_first > spec.layer_last or spec.layer_last >= layers) return error.BadControlVector;
        const data = try std.Io.Dir.cwd().readFileAlloc(io, spec.path, gpa, .limited(max_file_bytes));
        defer gpa.free(data);

        const parsed = try parseGgufVectors(gpa, data, hidden, layers);
        defer gpa.free(parsed.host_f32);

        var cv: ControlVector = .{
            .gpa = gpa,
            .scale = spec.scale,
            .layer_first = spec.layer_first,
            .layer_last = spec.layer_last,
            .hidden = hidden,
        };
        if (parsed.count == 0 or spec.scale == 0.0) return cv;

        var buf = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(parsed.host_f32));
        errdefer buf.free();
        const stride_bytes: u64 = @as(u64, hidden) * @sizeOf(f32);
        for (0..layers) |li| {
            if (parsed.slot_for_layer[li]) |slot| {
                cv.layer_ptrs[li] = buf.ptr + @as(u64, slot) * stride_bytes;
            }
        }
        cv.buf = buf;
        return cv;
    }
};

const ParsedVectors = struct {
    host_f32: []f32,
    count: usize,
    slot_for_layer: [cfg_mod.max_layers]?usize,
};

const TensorInfo = struct {
    layer: usize,
    offset: u64,
};

pub fn parseGgufVectors(gpa: std.mem.Allocator, data: []const u8, hidden: usize, layers: usize) !ParsedVectors {
    if (data.len < 24 or !std.mem.eql(u8, data[0..4], gguf_magic)) return error.BadControlVector;
    const version = std.mem.readInt(u32, data[4..8], .little);
    if (version != 3) return error.BadControlVector;
    const n_tensors = std.mem.readInt(u64, data[8..16], .little);
    const n_kv = std.mem.readInt(u64, data[16..24], .little);
    if (n_tensors == 0 or n_tensors > cfg_mod.max_layers or n_kv > 256) return error.BadControlVector;

    var pos: usize = 24;
    var alignment: usize = 32;
    var saw_arch = false;
    for (0..@as(usize, @intCast(n_kv))) |_| {
        const key = try readStr(data, &pos);
        const vtype = try readInt(u32, data, &pos);
        if (std.mem.eql(u8, key, "general.architecture")) {
            if (vtype != 8) return error.BadControlVector;
            const val = try readStr(data, &pos);
            if (!std.mem.eql(u8, val, "controlvector")) return error.BadControlVector;
            saw_arch = true;
        } else if (std.mem.eql(u8, key, "general.alignment")) {
            alignment = @intCast(try readUintVal(data, &pos, vtype));
            if (alignment == 0 or (alignment & (alignment - 1)) != 0) return error.BadControlVector;
        } else {
            try skipValue(data, &pos, vtype, 0);
        }
    }
    if (!saw_arch) return error.BadControlVector;

    var infos: [cfg_mod.max_layers]TensorInfo = undefined;
    var info_n: usize = 0;
    var slot_for_layer: [cfg_mod.max_layers]?usize = @splat(null);
    for (0..@as(usize, @intCast(n_tensors))) |_| {
        const name = try readStr(data, &pos);
        const ndim = try readInt(u32, data, &pos);
        if (ndim != 1) return error.BadControlVector;
        const dim0 = try readInt(u64, data, &pos);
        if (dim0 != hidden) return error.BadControlVector;
        const ttype = try readInt(u32, data, &pos);
        if (ttype != ggml_type_f32) return error.BadControlVector;
        const offset = try readInt(u64, data, &pos);
        if (!std.mem.startsWith(u8, name, "direction.")) return error.BadControlVector;
        const layer_idx = std.fmt.parseInt(usize, name["direction.".len..], 10) catch return error.BadControlVector;
        if (layer_idx >= layers or layer_idx >= cfg_mod.max_layers) return error.BadControlVector;
        if (slot_for_layer[layer_idx] != null) return error.BadControlVector;
        slot_for_layer[layer_idx] = info_n;
        infos[info_n] = .{ .layer = layer_idx, .offset = offset };
        info_n += 1;
    }

    const data_start = (pos + alignment - 1) & ~(alignment - 1);
    const vec_bytes = try std.math.mul(usize, hidden, @sizeOf(f32));
    const host_f32 = try gpa.alloc(f32, try std.math.mul(usize, info_n, hidden));
    errdefer gpa.free(host_f32);

    for (infos[0..info_n], 0..) |info, slot| {
        const off = std.math.cast(usize, info.offset) orelse return error.BadControlVector;
        const start = try std.math.add(usize, data_start, off);
        const end = try std.math.add(usize, start, vec_bytes);
        if (end > data.len) return error.BadControlVector;
        const dst = host_f32[slot * hidden ..][0..hidden];
        var sum_sq: f64 = 0.0;
        for (0..hidden) |i| {
            const bits = std.mem.readInt(u32, data[start + i * 4 ..][0..4], .little);
            const v: f32 = @bitCast(bits);
            if (!std.math.isFinite(v)) return error.BadControlVector;
            dst[i] = v;
            const vd: f64 = v;
            sum_sq += vd * vd;
        }
        const norm = @sqrt(sum_sq);
        if (!(norm > 0.0 and std.math.isFinite(norm))) return error.BadControlVector;
        for (dst) |*v| v.* = @floatCast(@as(f64, v.*) / norm);
    }
    return .{ .host_f32 = host_f32, .count = info_n, .slot_for_layer = slot_for_layer };
}

/// Parse optional `first:last` range string (e.g., `"1:51"`).
pub fn parseLayerRange(raw: []const u8) !struct { first: usize, last: usize } {
    const colon = std.mem.indexOfScalar(u8, raw, ':') orelse return error.BadControlVector;
    const first = std.fmt.parseInt(usize, raw[0..colon], 10) catch return error.BadControlVector;
    const last = std.fmt.parseInt(usize, raw[colon + 1 ..], 10) catch return error.BadControlVector;
    if (first > last) return error.BadControlVector;
    return .{ .first = first, .last = last };
}

fn readInt(comptime T: type, data: []const u8, pos: *usize) !T {
    const n = @sizeOf(T);
    if (pos.* + n > data.len) return error.BadControlVector;
    const v = std.mem.readInt(T, data[pos.*..][0..n], .little);
    pos.* += n;
    return v;
}

fn readStr(data: []const u8, pos: *usize) ![]const u8 {
    const len = std.math.cast(usize, try readInt(u64, data, pos)) orelse return error.BadControlVector;
    if (pos.* + len > data.len) return error.BadControlVector;
    const s = data[pos.*..][0..len];
    pos.* += len;
    return s;
}

fn readUintVal(data: []const u8, pos: *usize, vtype: u32) !u64 {
    return switch (vtype) {
        0 => try readInt(u8, data, pos),
        2 => try readInt(u16, data, pos),
        4 => try readInt(u32, data, pos),
        10 => try readInt(u64, data, pos),
        else => error.BadControlVector,
    };
}

fn skipValue(data: []const u8, pos: *usize, vtype: u32, depth: u8) !void {
    if (depth > 4) return error.BadControlVector;
    switch (vtype) {
        0, 1, 7 => _ = try readInt(u8, data, pos),
        2, 3 => _ = try readInt(u16, data, pos),
        4, 5, 6 => _ = try readInt(u32, data, pos),
        10, 11, 12 => _ = try readInt(u64, data, pos),
        8 => _ = try readStr(data, pos),
        9 => {
            const elem = try readInt(u32, data, pos);
            const cnt = std.math.cast(usize, try readInt(u64, data, pos)) orelse return error.BadControlVector;
            if (cnt > 65536) return error.BadControlVector;
            for (0..cnt) |_| try skipValue(data, pos, elem, depth + 1);
        },
        else => return error.BadControlVector,
    }
}
