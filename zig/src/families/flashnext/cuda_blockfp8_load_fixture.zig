//! The block-FP8 load tests' shared fixture: a fake tensor store, the packers and the planted groups.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const fp8 = core.quant.fp8;
const source = @import("cuda_blockfp8_load.zig");
const Tensor = core.safetensors.Tensor;
const testing = std.testing;

pub const Entry = struct { name: []u8, dtype: core.safetensors.DType, shape: [2]usize, bytes: []u8 };

/// A store of named tensors answering `tensor` and `has`; `churn` makes every `tensor` reuse one scratch buffer.
pub const Fake = struct {
    a: std.mem.Allocator,
    entries: std.ArrayList(Entry) = .empty,
    churn: bool = false,
    scratch: std.ArrayList(u8) = .empty,
    opened: usize = 0,

    pub fn deinit(self: *Fake) void {
        for (self.entries.items) |e| {
            self.a.free(e.name);
            self.a.free(e.bytes);
        }
        self.entries.deinit(self.a);
        self.scratch.deinit(self.a);
    }

    /// Takes ownership of `bytes` (allocated from `self.a`).
    pub fn put(self: *Fake, name: []const u8, dtype: core.safetensors.DType, shape: [2]usize, bytes: []u8) !void {
        errdefer self.a.free(bytes);
        const own = try self.a.dupe(u8, name);
        errdefer self.a.free(own);
        try self.entries.append(self.a, .{ .name = own, .dtype = dtype, .shape = shape, .bytes = bytes });
    }

    pub fn find(self: *const Fake, name: []const u8) ?*const Entry {
        for (self.entries.items) |*e| if (std.mem.eql(u8, e.name, name)) return e;
        return null;
    }

    pub fn has(self: *const Fake, name: []const u8) bool {
        return self.find(name) != null;
    }

    pub fn tensor(self: *Fake, name: []const u8) !Tensor {
        self.opened += 1;
        const e = self.find(name) orelse return error.MissingTensor;
        var bytes: []const u8 = e.bytes;
        if (self.churn) {
            try self.scratch.resize(self.a, e.bytes.len);
            @memset(self.scratch.items, 0xee);
            @memcpy(self.scratch.items, e.bytes);
            bytes = self.scratch.items;
        }
        return .{ .dtype = e.dtype, .rank = 2, .shape = .{ e.shape[0], e.shape[1], 1, 1, 1 }, .bytes = bytes };
    }

    /// The stored tensor itself, whatever the churn.
    pub fn stored(self: *const Fake, name: []const u8) *const Entry {
        return self.find(name).?;
    }
};

pub fn join(buf: []u8, prefix: []const u8, part: []const u8, tail: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "{s}{s}.{s}", .{ prefix, part, tail }) catch unreachable;
}

/// A finite e4m3 code (0x7f and 0xff are NaN).
pub fn code(r: std.Random) u8 {
    while (true) {
        const c = r.int(u8);
        if (c & 0x7f != 0x7f) return c;
    }
}

/// `{prefix}{part}.weight` e4m3 [n, k] and `.weight_scale_inv` f32 [n/128, k/128], every block its own positive scale.
pub fn putBlock(f: *Fake, prefix: []const u8, part: []const u8, n: usize, k: usize, seed: u64) !void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const w = try f.a.alloc(u8, n * k);
    for (w) |*c| c.* = code(r);
    var buf: [256]u8 = undefined;
    try f.put(join(&buf, prefix, part, "weight"), .f8_e4m3, .{ n, k }, w);
    const s = try f.a.alloc(f32, n / 128 * (k / 128));
    defer f.a.free(s);
    for (s) |*v| v.* = (1.0 + @as(f32, @floatFromInt(r.uintLessThan(u32, 1000)))) / 4096.0;
    try f.put(join(&buf, prefix, part, "weight_scale_inv"), .f32, .{ n / 128, k / 128 }, try f.a.dupe(u8, std.mem.sliceAsBytes(s)));
}

pub fn putBf16(f: *Fake, prefix: []const u8, part: []const u8, n: usize, k: usize, seed: u64) !void {
    var prng = std.Random.DefaultPrng.init(seed);
    const w = try f.a.alloc(u8, n * k * 2);
    prng.random().bytes(w);
    var buf: [256]u8 = undefined;
    try f.put(join(&buf, prefix, part, "weight"), .bf16, .{ n, k }, w);
}

pub const Part = struct { name: []const u8, rows: usize, bf16: bool = false };

pub fn putGroup(f: *Fake, prefix: []const u8, k: usize, parts: []const Part) !usize {
    var n: usize = 0;
    for (parts, 0..) |p, i| {
        if (p.bf16) try putBf16(f, prefix, p.name, p.rows, k, 0xb0 + i) else try putBlock(f, prefix, p.name, p.rows, k, 0xf8 + i);
        n += p.rows;
    }
    return n;
}

pub fn namesOf(comptime parts: []const Part) [parts.len][]const u8 {
    var out: [parts.len][]const u8 = undefined;
    for (parts, 0..) |p, i| out[i] = p.name;
    return out;
}

pub const attention = [_]Part{
    .{ .name = ".q_proj", .rows = 12288 },
    .{ .name = ".k_proj", .rows = 512 },
    .{ .name = ".v_proj", .rows = 512 },
    .{ .name = ".indexer.index_qk_proj", .rows = 640, .bf16 = true },
};
pub const linear = [_]Part{
    .{ .name = ".in_proj_qkv", .rows = 10240 },
    .{ .name = ".in_proj_z", .rows = 6144 },
    .{ .name = ".in_proj_b", .rows = 48, .bf16 = true },
    .{ .name = ".in_proj_a", .rows = 48, .bf16 = true },
};
pub const dims = 2560;

/// The lane's packed position of each stored element: pack each element's index plus one through `packCodes`.
pub fn inverse(a: std.mem.Allocator, n: usize, k: usize) ![]u32 {
    const npad = cuda.fp8.padded(n);
    const planes: usize = if (n * k + 1 < 1 << 24) 3 else 4;
    const stored = try a.alloc(u8, n * k);
    defer a.free(stored);
    const packed_codes = try a.alloc(u8, npad * k);
    defer a.free(packed_codes);
    const at = try a.alloc(u32, npad * k);
    defer a.free(at);
    @memset(at, 0);
    for (0..planes) |plane| {
        const shift: u5 = @intCast(8 * plane);
        for (stored, 0..) |*v, i| v.* = @truncate((i + 1) >> shift);
        cuda.fp8.packCodes(packed_codes, stored, n, k);
        for (at, packed_codes) |*v, c| v.* |= @as(u32, c) << shift;
    }
    const inv = try a.alloc(u32, n * k);
    errdefer a.free(inv);
    @memset(inv, std.math.maxInt(u32));
    for (at, 0..) |v, p| {
        if (v == 0) continue; // padding
        try testing.expect(v <= n * k);
        try testing.expectEqual(@as(u32, std.math.maxInt(u32)), inv[v - 1]); // every stored byte lands once
        inv[v - 1] = @intCast(p);
    }
    for (inv) |p| try testing.expect(p != std.math.maxInt(u32)); // and every stored byte lands
    return inv;
}

pub fn expectPermutation(f: *Fake, prefix: []const u8, parts: []const Part, n: usize, k: usize) !void {
    const a = testing.allocator;
    var names: [6][]const u8 = undefined;
    for (parts, 0..) |p, i| names[i] = p.name;
    var packed_value = try source.read(a, f, prefix, names[0..parts.len], n, k, null);
    defer packed_value.deinit(a);
    const inv = try inverse(a, n, k);
    defer a.free(inv);
    var buf: [256]u8 = undefined;
    var row: usize = 0;
    for (parts) |p| {
        if (!p.bf16) {
            const w = f.stored(join(&buf, prefix, p.name, "weight"));
            for (0..p.rows) |r| for (0..k) |c| {
                if (w.bytes[r * k + c] != packed_value.codes[inv[(row + r) * k + c]]) return error.TestExpectedEqual;
            };
        }
        row += p.rows;
    }
    // rows past n up to a whole 128-row block, and the BF16 tail's rows, are zero codes
    var zero_codes: usize = 0;
    for (packed_value.codes) |c| zero_codes += @intFromBool(c == 0);
    try testing.expect(zero_codes >= (cuda.fp8.padded(n) - n) * k + packed_value.tail_rows * k);
}

pub fn expectOracle(f: *Fake, prefix: []const u8, parts: []const Part, k: usize) !void {
    const a = testing.allocator;
    var names: [6][]const u8 = undefined;
    var n: usize = 0;
    for (parts, 0..) |p, i| {
        names[i] = p.name;
        n += p.rows;
    }
    var value = try source.read(a, f, prefix, names[0..parts.len], n, k, null);
    defer value.deinit(a);
    const inv = try inverse(a, n, k);
    defer a.free(inv);
    const groups = k / 64;
    var buf: [256]u8 = undefined;
    var row0: usize = 0;
    for (parts) |p| {
        defer row0 += p.rows;
        if (p.bf16) continue;
        const w = f.stored(join(&buf, prefix, p.name, "weight"));
        var sbuf: [256]u8 = undefined;
        const s = f.stored(join(&sbuf, prefix, p.name, "weight_scale_inv"));
        const want = try a.alloc(f64, p.rows * k);
        defer a.free(want);
        const host: fp8.Host = .{
            .weight = .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ p.rows, k, 1, 1, 1 }, .bytes = w.bytes },
            .scale_inv = .{ .dtype = .f32, .rank = 2, .shape = .{ p.rows / 128, k / 128, 1, 1, 1 }, .bytes = s.bytes },
        };
        try fp8.reference(host, want);
        for (0..p.rows) |r| for (0..k) |c| {
            const row = row0 + r;
            const at = inv[row * k + c];
            const scale = value.scales[(row / 64 * groups + c / 64) * 64 + row % 64];
            const got: f32 = @floatCast(fp8.e4m3(value.codes[at]) * @as(f64, scale));
            const oracle: f32 = @floatCast(want[r * k + c]);
            if (@as(u32, @bitCast(got)) != @as(u32, @bitCast(oracle))) {
                std.debug.print("{s}{s} ({d}, {d}): resident {x} oracle {x}\n", .{ prefix, p.name, r, c, @as(u32, @bitCast(got)), @as(u32, @bitCast(oracle)) });
                return error.TestExpectedEqual;
            }
        };
    }
}
