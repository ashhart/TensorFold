//! Cross-platform safetensors reader, dtype converter (F16/F32->BF16), and exact FP32 RoPE table generator.
const std = @import("std");
const admit = @import("day0_cuda_admit.zig");
const Allocator = std.mem.Allocator;

pub const TensorInfo = struct {
    name: []u8,
    dtype: admit.Dtype,
    shape: [4]u64 = @splat(0),
    rank: usize = 0,
    file_idx: usize,
    offset: u64,
    nbytes: u64,

    pub fn dims(self: *const TensorInfo) []const u64 {
        return self.shape[0..self.rank];
    }
};

pub const ShardSet = struct {
    gpa: Allocator,
    files: std.ArrayList([]u8) = .empty,
    tensors: std.ArrayList(TensorInfo) = .empty,
    by_name: std.StringHashMapUnmanaged(usize) = .empty,

    pub fn deinit(self: *ShardSet) void {
        self.by_name.deinit(self.gpa);
        for (self.tensors.items) |t| self.gpa.free(t.name);
        self.tensors.deinit(self.gpa);
        for (self.files.items) |f| self.gpa.free(f);
        self.files.deinit(self.gpa);
    }

    pub fn find(self: *const ShardSet, name: []const u8) ?*const TensorInfo {
        const idx = self.by_name.get(name) orelse return null;
        return &self.tensors.items[idx];
    }

    pub fn open(gpa: Allocator, io: std.Io, dir: []const u8) !ShardSet {
        var self: ShardSet = .{ .gpa = gpa };
        errdefer self.deinit();
        try self.discoverFiles(io, dir);
        if (self.files.items.len == 0) return error.NoSafetensors;
        for (self.files.items, 0..) |path, fi| try self.parseHeader(io, path, fi);
        return self;
    }

    fn discoverFiles(self: *ShardSet, io: std.Io, dir: []const u8) !void {
        var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
        defer d.close(io);
        var names: std.ArrayList([]u8) = .empty;
        defer {
            for (names.items) |n| self.gpa.free(n);
            names.deinit(self.gpa);
        }
        var it = d.iterate();
        while (try it.next(io)) |ent| {
            if (ent.kind != .file) continue;
            if (!std.mem.endsWith(u8, ent.name, ".safetensors")) continue;
            try names.append(self.gpa, try self.gpa.dupe(u8, ent.name));
        }
        std.mem.sort([]u8, names.items, {}, struct {
            fn less(_: void, a: []u8, b: []u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.less);
        for (names.items) |nm| {
            try self.files.append(self.gpa, try std.fs.path.join(self.gpa, &.{ dir, nm }));
        }
    }

    fn parseHeader(self: *ShardSet, io: std.Io, path: []const u8, file_idx: usize) !void {
        const f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer f.close(io);
        const fstat = try f.stat(io);
        if (fstat.kind != .file or fstat.size < 8) return error.InvalidSafetensors;
        var hdr_len_b: [8]u8 = undefined;
        if (try f.readPositionalAll(io, &hdr_len_b, 0) != 8) return error.InvalidSafetensors;
        const hdr_len = std.mem.readInt(u64, &hdr_len_b, .little);
        if (hdr_len == 0 or hdr_len > 128 * 1024 * 1024 or hdr_len > fstat.size - 8) return error.InvalidSafetensors;
        const hdr_buf = try self.gpa.alloc(u8, @intCast(hdr_len));
        defer self.gpa.free(hdr_buf);
        if (try f.readPositionalAll(io, hdr_buf, 8) != hdr_buf.len) return error.InvalidSafetensors;

        var parsed = try std.json.parseFromSlice(std.json.Value, self.gpa, hdr_buf, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidSafetensors;
        const data_base: u64 = 8 + hdr_len;

        var cursor = parsed.value.object.iterator();
        while (cursor.next()) |entry| {
            const tensor_key = entry.key_ptr.*;
            if (std.mem.eql(u8, tensor_key, "__metadata__")) continue;
            const meta = switch (entry.value_ptr.*) {
                .object => |o| o,
                else => return error.InvalidSafetensors,
            };
            const dt_s = if (meta.get("dtype")) |v| (if (v == .string) v.string else return error.InvalidSafetensors) else return error.InvalidSafetensors;
            const sh_v = meta.get("shape") orelse return error.InvalidSafetensors;
            const off_v = meta.get("data_offsets") orelse return error.InvalidSafetensors;
            if (sh_v != .array or off_v != .array or off_v.array.items.len != 2) return error.InvalidSafetensors;
            const s0 = off_v.array.items[0];
            const s1 = off_v.array.items[1];
            if (s0 != .integer or s1 != .integer or s0.integer < 0 or s1.integer < s0.integer) return error.InvalidSafetensors;
            if (sh_v.array.items.len > 4) return error.UnsupportedTensorRank;
            var shape: [4]u64 = @splat(0);
            for (sh_v.array.items, 0..) |dv, i| {
                if (dv != .integer or dv.integer < 0) return error.InvalidSafetensors;
                shape[i] = @intCast(dv.integer);
            }
            const off_start = std.math.add(u64, data_base, @as(u64, @intCast(s0.integer))) catch return error.InvalidSafetensors;
            const nbytes: u64 = @intCast(s1.integer - s0.integer);
            const off_end = std.math.add(u64, off_start, nbytes) catch return error.InvalidSafetensors;
            if (off_end > fstat.size) return error.InvalidSafetensors;
            const name_owned = try self.gpa.dupe(u8, tensor_key);
            errdefer self.gpa.free(name_owned);
            const idx = self.tensors.items.len;
            try self.tensors.append(self.gpa, .{
                .name = name_owned,
                .dtype = parseDtype(dt_s),
                .shape = shape,
                .rank = sh_v.array.items.len,
                .file_idx = file_idx,
                .offset = off_start,
                .nbytes = nbytes,
            });
            try self.by_name.put(self.gpa, name_owned, idx);
        }
    }

    /// Reads raw bytes `[rel_off .. rel_off + dst.len]` of `info` from its shard file.
    pub fn readRange(self: *const ShardSet, io: std.Io, info: *const TensorInfo, rel_off: u64, dst: []u8) !void {
        const rel_end = std.math.add(u64, rel_off, dst.len) catch return error.OutOfBounds;
        if (rel_end > info.nbytes) return error.OutOfBounds;
        const file_off = std.math.add(u64, info.offset, rel_off) catch return error.OutOfBounds;
        const f = try std.Io.Dir.cwd().openFile(io, self.files.items[info.file_idx], .{});
        defer f.close(io);
        const got = try f.readPositionalAll(io, dst, file_off);
        if (got != dst.len) return error.UnexpectedEof;
    }

    /// Loads a float tensor (or row slice `[row_start..row_start+rows]`) converted to BF16 u16 words.
    pub fn loadBf16Rows(self: *const ShardSet, gpa: Allocator, io: std.Io, info: *const TensorInfo, row_start: u64, rows: u64, cols: u64) ![]u16 {
        const elems_u64 = std.math.mul(u64, rows, cols) catch return error.OutOfBounds;
        if (elems_u64 > std.math.maxInt(usize)) return error.OutOfBounds;
        const elems: usize = @intCast(elems_u64);
        const elem_bytes: u64 = dtypeBytes(info.dtype);
        if (elem_bytes == 0) return error.UnsupportedDtype;
        const row_elems = std.math.mul(u64, row_start, cols) catch return error.OutOfBounds;
        const rel_off = std.math.mul(u64, row_elems, elem_bytes) catch return error.OutOfBounds;
        const raw_bytes_u64 = std.math.mul(u64, elems_u64, elem_bytes) catch return error.OutOfBounds;
        if (raw_bytes_u64 > std.math.maxInt(usize)) return error.OutOfBounds;
        const raw_bytes: usize = @intCast(raw_bytes_u64);
        const out = try gpa.alloc(u16, elems);
        errdefer gpa.free(out);
        if (info.dtype == .bf16) {
            try self.readRange(io, info, rel_off, std.mem.sliceAsBytes(out));
            return out;
        }
        const raw = try gpa.alloc(u8, raw_bytes);
        defer gpa.free(raw);
        try self.readRange(io, info, rel_off, raw);
        if (info.dtype == .f16) {
            for (0..elems) |i| {
                const h = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                out[i] = f32ToBf16(f16ToF32(h));
            }
        } else if (info.dtype == .f32) {
            for (0..elems) |i| {
                const u = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
                out[i] = f32ToBf16(@bitCast(u));
            }
        } else {
            return error.UnsupportedDtype;
        }
        return out;
    }

    /// Loads a 1D float tensor converted to FP32 (for GatedDeltaNet `A_log` and `dt_bias`).
    pub fn loadF32(self: *const ShardSet, gpa: Allocator, io: std.Io, info: *const TensorInfo) ![]f32 {
        const eb = dtypeBytes(info.dtype);
        if (eb == 0) return error.UnsupportedDtype;
        const elems: usize = @intCast(info.nbytes / eb);
        const out = try gpa.alloc(f32, elems);
        errdefer gpa.free(out);
        if (info.dtype == .f32) {
            try self.readRange(io, info, 0, std.mem.sliceAsBytes(out));
            return out;
        }
        const raw = try gpa.alloc(u8, @intCast(info.nbytes));
        defer gpa.free(raw);
        try self.readRange(io, info, 0, raw);
        for (0..elems) |i| {
            const h = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
            out[i] = if (info.dtype == .bf16) bf16ToF32(h) else f16ToF32(h);
        }
        return out;
    }
};

pub fn parseDtype(s: []const u8) admit.Dtype {
    if (std.mem.eql(u8, s, "BF16")) return .bf16;
    if (std.mem.eql(u8, s, "F16")) return .f16;
    if (std.mem.eql(u8, s, "F32")) return .f32;
    if (std.mem.eql(u8, s, "U32")) return .u32;
    return .other;
}

pub fn dtypeBytes(d: admit.Dtype) u64 {
    return switch (d) {
        .bf16, .f16 => 2,
        .f32, .u32 => 4,
        .other => 0,
    };
}

pub fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7FFFFFFF) > 0x7F800000) return @intCast((bits >> 16) | 0x0040);
    const round = ((bits >> 16) & 1) + 0x7FFF;
    return @intCast((bits +% round) >> 16);
}

pub fn f16ToF32(h: u16) f32 {
    return @floatCast(@as(f16, @bitCast(h)));
}

pub const RopeTable = struct {
    inv_freq: []f32,
    mscale: f32 = 1.0,

    pub fn deinit(self: *RopeTable, gpa: Allocator) void {
        gpa.free(self.inv_freq);
    }
};

/// Precomputes exact FP32 RoPE `inv_freq` and `mscale` for default/linear/llama3/yarn/longrope.
pub fn computeRopeTable(gpa: Allocator, rot_dim: u32, theta: f32, rope: admit.Rope, max_pos: u32, is_local: bool) !RopeTable {
    const half: usize = rot_dim / 2;
    const out = try gpa.alloc(f32, half);
    errdefer gpa.free(out);
    const base_f64: f64 = @floatCast(theta);
    const rd_f64: f64 = @floatFromInt(rot_dim);
    var mscale: f32 = 1.0;

    for (0..half) |i| {
        const exp_v = @as(f64, @floatFromInt(2 * i)) / rd_f64;
        var inv: f64 = 1.0 / std.math.pow(f64, base_f64, exp_v);
        if (!is_local) switch (rope.kind) {
            .default => {},
            .linear => inv /= @as(f64, rope.factor),
            .llama3 => {
                const wavelen = (2.0 * std.math.pi) / inv;
                const lo_wl = @as(f64, rope.orig_max_pos) / @as(f64, rope.low_freq);
                const hi_wl = @as(f64, rope.orig_max_pos) / @as(f64, rope.high_freq);
                if (wavelen > lo_wl) {
                    inv /= @as(f64, rope.factor);
                } else if (wavelen >= hi_wl) {
                    const smooth = (@as(f64, rope.orig_max_pos) / wavelen - @as(f64, rope.low_freq)) / (@as(f64, rope.high_freq) - @as(f64, rope.low_freq));
                    inv = (1.0 - smooth) * inv / @as(f64, rope.factor) + smooth * inv;
                }
            },
            .yarn => {
                const f: f64 = rope.factor;
                const orig: f64 = rope.orig_max_pos;
                const lo = @floor((rd_f64 * @log(orig / (@as(f64, rope.beta_fast) * 2.0 * std.math.pi))) / (2.0 * @log(base_f64)));
                const hi = @ceil((rd_f64 * @log(orig / (@as(f64, rope.beta_slow) * 2.0 * std.math.pi))) / (2.0 * @log(base_f64)));
                const denom = @max(hi - lo, 0.001);
                const ramp = std.math.clamp((@as(f64, @floatFromInt(i)) - lo) / denom, 0.0, 1.0);
                inv = (inv / f) * ramp + inv * (1.0 - ramp);
            },
            .longrope => {
                const use_long = @as(f32, @floatFromInt(max_pos)) > rope.orig_max_pos;
                const fac = if (use_long) (rope.long_factor orelse rope.short_factor) else (rope.short_factor orelse rope.long_factor);
                if (fac) |arr| if (i < arr.len) {
                    inv /= @as(f64, arr[i]);
                };
            },
        };
        out[i] = @floatCast(inv);
    }

    if (!is_local and rope.kind == .yarn) {
        if (rope.attention_factor > 0.0) {
            mscale = rope.attention_factor;
        } else if (rope.factor > 1.0) {
            const lm = @log(@as(f64, rope.factor));
            const num = 0.1 * @as(f64, rope.mscale) * lm + 1.0;
            const den = if (rope.mscale_all_dim > 0.0) (0.1 * @as(f64, rope.mscale_all_dim) * lm + 1.0) else 1.0;
            mscale = @floatCast(num / den);
        }
    } else if (!is_local and rope.kind == .longrope) {
        if (rope.attention_factor > 0.0) {
            mscale = rope.attention_factor;
        } else if (rope.orig_max_pos > 1.0) {
            const scale = @as(f64, @floatFromInt(max_pos)) / @as(f64, rope.orig_max_pos);
            if (scale > 1.0) {
                mscale = @floatCast(@sqrt(1.0 + @log(scale) / @log(@as(f64, rope.orig_max_pos))));
            }
        }
    }
    return .{ .inv_freq = out, .mscale = mscale };
}
