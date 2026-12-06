//! Projection loading preserves dense BF16 bits and MXFP8 codes/scales; affine layouts keep their existing packer.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const wt = @import("cuda_prompt_wt.zig");
const projection = @import("cuda_projection.zig");
const Cut = @import("cuda_modelopt_experts.zig").Cut;

pub const Micro = struct {
    n: usize,
    k: usize,
    codes: []u8,
    scales: []u8,

    pub fn deinit(self: *Micro, a: std.mem.Allocator) void {
        a.free(self.codes);
        a.free(self.scales);
        self.* = undefined;
    }
};

/// Own each plane before the store advances to a possibly different mapped shard.
pub fn readMicro(a: std.mem.Allocator, store: anytype, prefix: []const u8) !Micro {
    var buf: [512]u8 = undefined;
    const w = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}));
    if (w.dtype != .f8_e4m3 or w.rank != 2 or w.dim(0) == 0 or w.dim(1) == 0 or w.dim(1) % 64 != 0)
        return error.UnexpectedTensor;
    const n = w.dim(0);
    const k = w.dim(1);
    const count = try std.math.mul(usize, n, k);
    if (w.bytes.len != count) return error.UnexpectedTensor;
    const codes = try a.dupe(u8, w.bytes);
    errdefer a.free(codes);
    const s = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.weight_scale", .{prefix}));
    if (!s.is(.u8, &.{ n, k / 32 }) or s.bytes.len != count / 32) return error.UnexpectedTensor;
    return .{ .n = n, .k = k, .codes = codes, .scales = try a.dupe(u8, s.bytes) };
}

/// Concatenate output rows of compatible projections without converting or recalibrating either plane.
pub fn readStitched(a: std.mem.Allocator, store: anytype, prefix: []const u8, names: []const []const u8) !Micro {
    if (names.len == 0 or names.len > 6) return error.UnexpectedTensor;
    var parts: [6]Micro = undefined;
    var held: usize = 0;
    defer for (parts[0..held]) |*part| part.deinit(a);
    var n: usize = 0;
    var k: usize = 0;
    var buf: [512]u8 = undefined;
    for (names) |name| {
        parts[held] = try readMicro(a, store, try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, name }));
        held += 1;
        const part = parts[held - 1];
        if (k != 0 and k != part.k) return error.UnexpectedTensor;
        k = part.k;
        n = try std.math.add(usize, n, part.n);
    }
    const count = try std.math.mul(usize, n, k);
    const codes = try a.alloc(u8, count);
    errdefer a.free(codes);
    const scales = try a.alloc(u8, count / 32);
    var row: usize = 0;
    for (parts[0..held]) |part| {
        @memcpy(codes[row * k ..][0..part.codes.len], part.codes);
        @memcpy(scales[row * (k / 32) ..][0..part.scales.len], part.scales);
        row += part.n;
    }
    return .{ .n = n, .k = k, .codes = codes, .scales = scales };
}

fn uploadMicro(a: std.mem.Allocator, d: *const cuda.Driver, value: Micro) !wt.Q4 {
    return projection.mxfp8(a, d, .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ value.n, value.k, 1, 1, 1 }, .bytes = value.codes }, .{ .dtype = .u8, .rank = 2, .shape = .{ value.n, value.k / 32, 1, 1, 1 }, .bytes = value.scales });
}

pub const Nvfp4 = struct {
    n: usize,
    k: usize,
    codes: []u8,
    scales: []u8,
    global_scale: f32,

    pub fn deinit(self: *Nvfp4, a: std.mem.Allocator) void {
        a.free(self.codes);
        a.free(self.scales);
        self.* = undefined;
    }
};

pub fn readNvfp4(a: std.mem.Allocator, store: anytype, prefix: []const u8) !Nvfp4 {
    var buf: [512]u8 = undefined;
    const w = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}));
    if (w.dtype != .u8 or w.rank != 2 or w.dim(0) == 0 or w.dim(1) == 0 or w.dim(1) % 32 != 0)
        return error.UnexpectedTensor;
    const n = w.dim(0);
    const k = w.dim(1) * 2;
    if (w.bytes.len != n * (k / 2)) return error.UnexpectedTensor;
    const codes = try a.dupe(u8, w.bytes);
    errdefer a.free(codes);
    const s = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.weight_scale", .{prefix}));
    if (!s.is(.f8_e4m3, &.{ n, k / 16 }) or s.bytes.len != n * (k / 16)) return error.UnexpectedTensor;
    const scales = try a.dupe(u8, s.bytes);
    errdefer a.free(scales);
    const s2 = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.weight_scale_2", .{prefix}));
    if (s2.dtype != .f32 or s2.bytes.len != 4) return error.UnexpectedTensor;
    const gs: f32 = @bitCast(std.mem.readInt(u32, s2.bytes[0..4], .little));
    if (!std.math.isFinite(gs)) return error.UnexpectedTensor;
    return .{ .n = n, .k = k, .codes = codes, .scales = scales, .global_scale = gs };
}

/// Concatenate output rows of NVFP4 projections that share a single qmmf global scale (weight_scale_2).
pub fn readStitchedNvfp4(a: std.mem.Allocator, store: anytype, prefix: []const u8, names: []const []const u8) !Nvfp4 {
    if (names.len == 0 or names.len > 6) return error.UnexpectedTensor;
    var parts: [6]Nvfp4 = undefined;
    var held: usize = 0;
    defer for (parts[0..held]) |*part| part.deinit(a);
    var n: usize = 0;
    var k: usize = 0;
    var gs: f32 = 0;
    var buf: [512]u8 = undefined;
    for (names) |name| {
        parts[held] = try readNvfp4(a, store, try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, name }));
        held += 1;
        const part = parts[held - 1];
        if (k != 0 and (k != part.k or gs != part.global_scale)) return error.UnexpectedTensor;
        k = part.k;
        gs = part.global_scale;
        n = try std.math.add(usize, n, part.n);
    }
    const codes = try a.alloc(u8, n * (k / 2));
    errdefer a.free(codes);
    const scales = try a.alloc(u8, n * (k / 16));
    var row: usize = 0;
    for (parts[0..held]) |part| {
        @memcpy(codes[row * (k / 2) ..][0..part.codes.len], part.codes);
        @memcpy(scales[row * (k / 16) ..][0..part.scales.len], part.scales);
        row += part.n;
    }
    return .{ .n = n, .k = k, .codes = codes, .scales = scales, .global_scale = gs };
}

fn uploadNvfp4(a: std.mem.Allocator, d: *const cuda.Driver, value: Nvfp4) !wt.Q4 {
    return projection.nvfp4(a, d, .{ .dtype = .u8, .rank = 2, .shape = .{ value.n, value.k / 2, 1, 1, 1 }, .bytes = value.codes }, .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ value.n, value.k / 16, 1, 1, 1 }, .bytes = value.scales }, value.global_scale);
}

pub fn load(a: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, prefix: []const u8, n: usize, k: usize) !wt.Q4 {
    var buf: [512]u8 = undefined;
    const t = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}));
    switch (t.dtype) {
        .bf16 => {
            if (!t.is(.bf16, &.{ n, k })) return error.UnexpectedTensor;
            return projection.dense(a, d, t);
        },
        .f8_e4m3 => {
            var value = try readMicro(a, store, prefix);
            defer value.deinit(a);
            if (value.n != n or value.k != k) return error.UnexpectedTensor;
            return uploadMicro(a, d, value);
        },
        .u8 => {
            var value = try readNvfp4(a, store, prefix);
            defer value.deinit(a);
            if (value.n != n or value.k != k) return error.UnexpectedTensor;
            return uploadNvfp4(a, d, value);
        },
        .u32 => {
            if (t.is(.u32, &.{ n, k / 4 })) return @import("cuda_tfq3.zig").loadMlx8Dense(a, d, store, prefix, n, k);
            if (!t.is(.u32, &.{ n, k / 8 })) return error.UnexpectedTensor;
            const planes = try wt.join3(a, store, &buf, prefix, "");
            defer a.free(planes.w);
            defer a.free(planes.s);
            defer a.free(planes.b);
            return wt.uploadQ4(a, d, planes.w, planes.s, planes.b, n, k / 8);
        },
        else => return error.UnsupportedQuantization,
    }
}

pub fn loadStitched(a: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, prefix: []const u8, names: []const []const u8, n: usize, k: usize) !wt.Q4 {
    if (names.len == 0) return error.UnexpectedTensor;
    var buf: [512]u8 = undefined;
    const first = try store.tensor(try std.fmt.bufPrint(&buf, "{s}{s}.weight", .{ prefix, names[0] }));
    if (first.dtype == .f8_e4m3) {
        var value = try readStitched(a, store, prefix, names);
        defer value.deinit(a);
        if (value.n != n or value.k != k) return error.UnexpectedTensor;
        return uploadMicro(a, d, value);
    }
    if (first.dtype == .u8) {
        var value = try readStitchedNvfp4(a, store, prefix, names);
        defer value.deinit(a);
        if (value.n != n or value.k != k) return error.UnexpectedTensor;
        return uploadNvfp4(a, d, value);
    }
    if (first.dtype == .bf16) {
        const bytes = try a.alloc(u8, try std.math.mul(usize, try std.math.mul(usize, n, k), 2));
        defer a.free(bytes);
        var at: usize = 0;
        for (names) |name| {
            const t = try store.tensor(try std.fmt.bufPrint(&buf, "{s}{s}.weight", .{ prefix, name }));
            if (t.dtype != .bf16 or t.rank != 2 or t.dim(1) != k or t.bytes.len != t.dim(0) * k * 2 or t.bytes.len > bytes.len - at)
                return error.UnexpectedTensor;
            @memcpy(bytes[at..][0..t.bytes.len], t.bytes);
            at += t.bytes.len;
        }
        if (at != bytes.len) return error.UnexpectedTensor;
        return projection.dense(a, d, .{ .dtype = .bf16, .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .bytes = bytes });
    }
    if (first.dtype != .u32) return error.UnsupportedQuantization;
    if (first.rank == 2 and first.dim(1) == k / 4) return @import("cuda_tfq3.zig").loadMlx8StitchedDense(a, d, store, prefix, names, n, k);
    const planes = try wt.stitch(a, store, prefix, names);
    defer a.free(planes.w);
    defer a.free(planes.s);
    defer a.free(planes.b);
    if (planes.w.len != n * (k / 8) * 4) return error.UnexpectedTensor;
    return wt.uploadQ4(a, d, planes.w, planes.s, planes.b, n, k / 8);
}

/// What a rank's cut of a projection keeps: output rows, or each row's input columns.
pub const Axis = enum { rows, cols };

/// A rank's own BF16 [cut, k] rows or [n, cut] input columns, copied before the store moves on.
pub fn cutBytes(a: std.mem.Allocator, t: core.safetensors.Tensor, cut: Cut, axis: Axis) ![]u8 {
    if (t.dtype != .bf16 or t.rank != 2 or t.dim(0) == 0 or t.dim(1) == 0) return error.UnexpectedTensor;
    const n = t.dim(0);
    const k = t.dim(1);
    if (t.bytes.len != try std.math.mul(usize, try std.math.mul(usize, n, k), 2)) return error.UnexpectedTensor;
    if (cut.from >= cut.to or cut.to > (if (axis == .rows) n else k)) return error.UnexpectedTensor;
    const w = cut.width();
    switch (axis) {
        .rows => return a.dupe(u8, t.bytes[cut.from * k * 2 ..][0 .. w * k * 2]),
        .cols => {
            if (w % 64 != 0) return error.UnexpectedTensor;
            const out = try a.alloc(u8, n * w * 2);
            for (0..n) |row| @memcpy(out[row * w * 2 ..][0 .. w * 2], t.bytes[(row * k + cut.from) * 2 ..][0 .. w * 2]);
            return out;
        },
    }
}

/// One rank's cut of an MXFP8 [n, k] projection along output rows or input columns.
pub fn cutMicro(a: std.mem.Allocator, v: Micro, cut: Cut, axis: Axis) !Micro {
    if (v.n == 0 or v.k == 0 or v.k % 64 != 0) return error.UnexpectedTensor;
    if (v.codes.len != try std.math.mul(usize, v.n, v.k) or v.scales.len != v.codes.len / 32) return error.UnexpectedTensor;
    const lim = if (axis == .rows) v.n else v.k;
    if (cut.from >= cut.to or cut.to > lim) return error.UnexpectedTensor;
    const w = cut.width();
    const rows = if (axis == .rows) w else v.n;
    const cols = if (axis == .rows) v.k else w;
    if (axis == .cols and (w % 64 != 0 or cut.from % 32 != 0)) return error.UnexpectedTensor;
    const codes = try a.alloc(u8, try std.math.mul(usize, rows, cols));
    errdefer a.free(codes);
    const scales = try a.alloc(u8, codes.len / 32);
    switch (axis) {
        .rows => {
            @memcpy(codes, v.codes[cut.from * v.k ..][0 .. w * v.k]);
            @memcpy(scales, v.scales[cut.from * (v.k / 32) ..][0 .. w * (v.k / 32)]);
        },
        .cols => for (0..v.n) |r| {
            @memcpy(codes[r * w ..][0..w], v.codes[r * v.k + cut.from ..][0..w]);
            @memcpy(scales[r * (w / 32) ..][0 .. w / 32], v.scales[r * (v.k / 32) + cut.from / 32 ..][0 .. w / 32]);
        },
    }
    return .{ .n = rows, .k = cols, .codes = codes, .scales = scales };
}

/// One rank's cut of an NVFP4 [n, k] projection along output rows or input columns.
pub fn cutNvfp4(a: std.mem.Allocator, v: Nvfp4, cut: Cut, axis: Axis) !Nvfp4 {
    if (v.n == 0 or v.k == 0 or v.k % 64 != 0) return error.UnexpectedTensor;
    if (v.codes.len != try std.math.mul(usize, v.n, v.k / 2) or v.scales.len != try std.math.mul(usize, v.n, v.k / 16))
        return error.UnexpectedTensor;
    const lim = if (axis == .rows) v.n else v.k;
    if (cut.from >= cut.to or cut.to > lim) return error.UnexpectedTensor;
    const w = cut.width();
    const rows = if (axis == .rows) w else v.n;
    const cols = if (axis == .rows) v.k else w;
    if (axis == .cols and (w % 64 != 0 or cut.from % 16 != 0)) return error.UnexpectedTensor;
    const codes = try a.alloc(u8, try std.math.mul(usize, rows, cols / 2));
    errdefer a.free(codes);
    const scales = try a.alloc(u8, try std.math.mul(usize, rows, cols / 16));
    switch (axis) {
        .rows => {
            @memcpy(codes, v.codes[cut.from * (v.k / 2) ..][0 .. w * (v.k / 2)]);
            @memcpy(scales, v.scales[cut.from * (v.k / 16) ..][0 .. w * (v.k / 16)]);
        },
        .cols => for (0..v.n) |r| {
            @memcpy(codes[r * (w / 2) ..][0 .. w / 2], v.codes[r * (v.k / 2) + cut.from / 2 ..][0 .. w / 2]);
            @memcpy(scales[r * (w / 16) ..][0 .. w / 16], v.scales[r * (v.k / 16) + cut.from / 16 ..][0 .. w / 16]);
        },
    }
    return .{ .n = rows, .k = cols, .codes = codes, .scales = scales, .global_scale = v.global_scale };
}

/// A BF16, MXFP8 or NVFP4 [n, k] projection's cut on this rank, packed as `load` packs a whole one.
pub fn loadCut(a: std.mem.Allocator, d: *const cuda.Driver, store: anytype, prefix: []const u8, n: usize, k: usize, cut: Cut, axis: Axis) !wt.Q4 {
    var buf: [512]u8 = undefined;
    const t = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}));
    const rows = if (axis == .rows) cut.width() else n;
    const cols = if (axis == .rows) k else cut.width();
    switch (t.dtype) {
        .bf16 => {
            if (!t.is(.bf16, &.{ n, k })) return error.UnexpectedTensor;
            const bytes = try cutBytes(a, t, cut, axis);
            defer a.free(bytes);
            var value = try projection.dense(a, d, .{ .dtype = .bf16, .rank = 2, .shape = .{ rows, cols, 1, 1, 1 }, .bytes = bytes });
            if (axis == .rows) value.native.?.sk = cuda.qmmf.splitK(n, k);
            return value;
        },
        .f8_e4m3 => {
            var v = try readMicro(a, store, prefix);
            defer v.deinit(a);
            if (v.n != n or v.k != k) return error.UnexpectedTensor;
            var sliced = try cutMicro(a, v, cut, axis);
            defer sliced.deinit(a);
            var value = try uploadMicro(a, d, sliced);
            if (axis == .rows) value.native.?.sk = cuda.qmmf.splitK(n, k);
            return value;
        },
        .u8 => {
            var v = try readNvfp4(a, store, prefix);
            defer v.deinit(a);
            if (v.n != n or v.k != k) return error.UnexpectedTensor;
            var sliced = try cutNvfp4(a, v, cut, axis);
            defer sliced.deinit(a);
            var value = try uploadNvfp4(a, d, sliced);
            if (axis == .rows) value.native.?.sk = cuda.qmmf.splitK(n, k);
            return value;
        },
        else => return error.UnsupportedQuantization,
    }
}

/// Up to four [from, to) output-row ranges kept of one stitched part, copied in order.
pub const Ranges = struct {
    cuts: [4]Cut = undefined,
    len: usize = 0,

    pub fn of(cuts: []const Cut) Ranges {
        std.debug.assert(cuts.len <= 4);
        var out: Ranges = .{ .len = cuts.len };
        @memcpy(out.cuts[0..cuts.len], cuts);
        return out;
    }

    pub fn items(self: *const Ranges) []const Cut {
        return self.cuts[0..self.len];
    }

    pub fn rows(self: Ranges) usize {
        var n: usize = 0;
        for (self.items()) |c| n += c.width();
        return n;
    }
};

/// Copy `kept` rows of a row-major `src` into the front of `dst`, in order; returns the bytes written.
pub fn copyRanges(dst: []u8, src: []const u8, row_bytes: usize, kept: Ranges) !usize {
    var at: usize = 0;
    for (kept.items()) |c| {
        if (c.from >= c.to or try std.math.mul(usize, c.to, row_bytes) > src.len) return error.UnexpectedTensor;
        const len = c.width() * row_bytes;
        if (len > dst.len - at) return error.UnexpectedTensor;
        @memcpy(dst[at..][0..len], src[c.from * row_bytes ..][0..len]);
        at += len;
    }
    return at;
}

/// One rank's BF16 [n, k] rows of a stitched projection: each part's ranges in order, copied before the store moves on.
pub fn stitchCut(a: std.mem.Allocator, store: anytype, prefix: []const u8, parts: []const []const u8, ranges: []const Ranges, n: usize, k: usize) ![]u8 {
    if (parts.len == 0 or parts.len != ranges.len) return error.UnexpectedTensor;
    const out = try a.alloc(u8, try std.math.mul(usize, try std.math.mul(usize, n, k), 2));
    errdefer a.free(out);
    var buf: [512]u8 = undefined;
    var at: usize = 0;
    for (parts, ranges) |name, kept| {
        const t = try store.tensor(try std.fmt.bufPrint(&buf, "{s}{s}.weight", .{ prefix, name }));
        if (t.dtype != .bf16) return error.UnsupportedQuantization;
        if (t.rank != 2 or t.dim(0) == 0 or t.dim(1) != k or t.bytes.len != try std.math.mul(usize, t.dim(0) * k, 2))
            return error.UnexpectedTensor;
        at += try copyRanges(out[at..], t.bytes, k * 2, kept);
    }
    if (at != out.len) return error.UnexpectedTensor;
    return out;
}

pub fn stitchCutMicro(a: std.mem.Allocator, store: anytype, prefix: []const u8, parts: []const []const u8, ranges: []const Ranges, n: usize, k: usize) !Micro {
    if (parts.len == 0 or parts.len != ranges.len or k % 64 != 0) return error.UnexpectedTensor;
    const codes = try a.alloc(u8, try std.math.mul(usize, n, k));
    errdefer a.free(codes);
    const scales = try a.alloc(u8, codes.len / 32);
    errdefer a.free(scales);
    var buf: [512]u8 = undefined;
    var cat: usize = 0;
    var sat: usize = 0;
    for (parts, ranges) |name, kept| {
        var v = try readMicro(a, store, try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, name }));
        defer v.deinit(a);
        if (v.k != k) return error.UnexpectedTensor;
        cat += try copyRanges(codes[cat..], v.codes, k, kept);
        sat += try copyRanges(scales[sat..], v.scales, k / 32, kept);
    }
    if (cat != codes.len or sat != scales.len) return error.UnexpectedTensor;
    return .{ .n = n, .k = k, .codes = codes, .scales = scales };
}

/// One rank's NVFP4 rows across stitched parts sharing a single qmmf global scale (weight_scale_2).
pub fn stitchCutNvfp4(a: std.mem.Allocator, store: anytype, prefix: []const u8, parts: []const []const u8, ranges: []const Ranges, n: usize, k: usize) !Nvfp4 {
    if (parts.len == 0 or parts.len != ranges.len or k % 64 != 0) return error.UnexpectedTensor;
    const codes = try a.alloc(u8, try std.math.mul(usize, n, k / 2));
    errdefer a.free(codes);
    const scales = try a.alloc(u8, try std.math.mul(usize, n, k / 16));
    errdefer a.free(scales);
    var buf: [512]u8 = undefined;
    var cat: usize = 0;
    var sat: usize = 0;
    var gs: f32 = 0;
    var has_gs = false;
    for (parts, ranges) |name, kept| {
        var v = try readNvfp4(a, store, try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, name }));
        defer v.deinit(a);
        if (v.k != k) return error.UnexpectedTensor;
        if (has_gs and gs != v.global_scale) return error.UnexpectedTensor;
        gs = v.global_scale;
        has_gs = true;
        cat += try copyRanges(codes[cat..], v.codes, k / 2, kept);
        sat += try copyRanges(scales[sat..], v.scales, k / 16, kept);
    }
    if (cat != codes.len or sat != scales.len) return error.UnexpectedTensor;
    return .{ .n = n, .k = k, .codes = codes, .scales = scales, .global_scale = gs };
}

/// `stitchCut` packed as `loadStitched` packs, its K slices pinned to `sk` (the whole stitched shape's) for equal sums.
pub fn loadStitchedCut(a: std.mem.Allocator, d: *const cuda.Driver, store: anytype, prefix: []const u8, parts: []const []const u8, ranges: []const Ranges, n: usize, k: usize, sk: u32) !wt.Q4 {
    if (parts.len == 0 or parts.len != ranges.len) return error.UnexpectedTensor;
    // the pin is checked on the shape before anything is read, so a bad one never reaches the driver
    const view = try cuda.qmmf.pinned(cuda.modelopt.bf16Weight(0, n, k), sk);
    var buf: [512]u8 = undefined;
    const first = try store.tensor(try std.fmt.bufPrint(&buf, "{s}{s}.weight", .{ prefix, parts[0] }));
    switch (first.dtype) {
        .bf16 => {
            const bytes = try stitchCut(a, store, prefix, parts, ranges, n, k);
            defer a.free(bytes);
            var p = try projection.dense(a, d, .{ .dtype = .bf16, .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .bytes = bytes });
            p.native.?.sk = view.sk;
            return p;
        },
        .f8_e4m3 => {
            var v = try stitchCutMicro(a, store, prefix, parts, ranges, n, k);
            defer v.deinit(a);
            var p = try uploadMicro(a, d, v);
            p.native.?.sk = view.sk;
            return p;
        },
        .u8 => {
            var v = try stitchCutNvfp4(a, store, prefix, parts, ranges, n, k);
            defer v.deinit(a);
            var p = try uploadNvfp4(a, d, v);
            p.native.?.sk = view.sk;
            return p;
        },
        else => return error.UnsupportedQuantization,
    }
}
/// UE8M0 scale byte matching qmmf.cu::e8m0f: 0 -> 2^-127, 255 -> NaN, else 2^(b-127).
inline fn ue8m0(b: u8) f32 {
    return @bitCast(if (b == 0) @as(u32, 0x0040_0000) else if (b == 255) @as(u32, 0x7FC0_0000) else @as(u32, b) << 23);
}

/// Dequantize all rows (ids == null) or selected rows of an MXFP8 or NVFP4 projection into BF16 u16s.
pub fn dequantRowsBf16(a: std.mem.Allocator, store: anytype, prefix: []const u8, n: usize, k: usize, ids: ?[]const u32) ![]u16 {
    var buf: [512]u8 = undefined;
    const t = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}));
    const out_rows = if (ids) |s| s.len else n;
    const out = try a.alloc(u16, try std.math.mul(usize, out_rows, k));
    errdefer a.free(out);
    switch (t.dtype) {
        .f8_e4m3 => {
            var v = try readMicro(a, store, prefix);
            defer v.deinit(a);
            if (v.n != n or v.k != k) return error.UnexpectedTensor;
            const sg = k / 32;
            for (0..out_rows) |oi| {
                const ri: usize = if (ids) |s| s[oi] else oi;
                if (ri >= n) return error.UnexpectedTensor;
                const crow = v.codes[ri * k ..][0..k];
                const srow = v.scales[ri * sg ..][0..sg];
                const dst = out[oi * k ..][0..k];
                for (0..sg) |g| {
                    const sc = ue8m0(srow[g]);
                    const base = g * 32;
                    for (0..32) |j| {
                        const code: f32 = @floatCast(core.quant.fp8.e4m3(crow[base + j]));
                        dst[base + j] = core.quant.convert.bf16(code * sc);
                    }
                }
            }
            return out;
        },
        .u8 => {
            var v = try readNvfp4(a, store, prefix);
            defer v.deinit(a);
            if (v.n != n or v.k != k) return error.UnexpectedTensor;
            const half_k = k / 2;
            const sg = k / 16;
            for (0..out_rows) |oi| {
                const ri: usize = if (ids) |s| s[oi] else oi;
                if (ri >= n) return error.UnexpectedTensor;
                const crow = v.codes[ri * half_k ..][0..half_k];
                const srow = v.scales[ri * sg ..][0..sg];
                const dst = out[oi * k ..][0..k];
                for (0..sg) |g| {
                    const sc: f32 = @floatCast(core.quant.fp8.e4m3(srow[g]));
                    const base = g * 16;
                    const cbase = g * 8;
                    for (0..8) |j| {
                        const b = crow[cbase + j];
                        const lo: f32 = @floatCast(core.quant.nvfp4.e2m1(b & 0xF));
                        const hi: f32 = @floatCast(core.quant.nvfp4.e2m1(b >> 4));
                        // Match core/nvfp4_rows.zig: multiply code * group scale before applying global scale.
                        dst[base + j * 2] = core.quant.convert.bf16((lo * sc) * v.global_scale);
                        dst[base + j * 2 + 1] = core.quant.convert.bf16((hi * sc) * v.global_scale);
                    }
                }
            }
            return out;
        },
        else => return error.UnsupportedQuantization,
    }
}

pub fn loadHead(a: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, vocab: usize, dims: usize, world: usize, rank: usize) !wt.Q4 {
    return if (try @import("cuda_head.zig").enabled())
        loadCut(a, d, store, "language_model.lm_head", vocab, dims, try Cut.init(vocab, world, rank), .rows)
    else
        load(a, d, store, "language_model.lm_head", vocab, dims);
}

pub fn loadNativeHc(a: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, prefix: []const u8, inject: bool) !wt.HcW {
    var buf: [200]u8 = undefined;
    const n = wt.low + if (inject) wt.streams else @as(usize, 0);
    const down_inj = [_][]const u8{ ".input_mix_weight_down", ".block_inject_weight" };
    const down_one = [_][]const u8{".input_mix_weight_down"};
    var dq = try loadStitched(a, d, store, prefix, if (inject) &down_inj else &down_one, n, wt.wide);
    errdefer dq.free();
    var uq = try load(a, d, store, try std.fmt.bufPrint(&buf, "{s}.input_mix_weight_up", .{prefix}), wt.wide, wt.low);
    errdefer uq.free();
    const gamma = try store.normScale(a, try store.tensor(try std.fmt.bufPrint(&buf, "{s}.hc_norm.weight", .{prefix})));
    defer a.free(gamma);
    if (gamma.len != wt.wide) return error.UnexpectedTensor;
    return .{ .scale = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(gamma)), .down = dq, .up = uq, .n_down = n, .has_inj = @intFromBool(inject) };
}

test {
    _ = @import("cuda_projection_load_test.zig");
}
