//! ERNIE 5.5 prompt projections on rank zero. Each split output pins the unsliced projection's K partition.
const std = @import("std");
const cuda = @import("cuda");
const q = cuda.qmmf;
const Gpu = @import("check.zig").Gpu;
const Buffer = cuda.DeviceBuffer;

pub const max_rows = 2048;
pub const guard = 128;
pub const Shape = struct {
    name: []const u8,
    n: usize,
    k: usize,
    out: q.Out,
    calls: usize,
    whole_n: usize = 0,
    group: ?usize = null,
    mode: q.Mode = .fp8g,

    pub fn stride(h: Shape) usize {
        return if (h.group != null) 16384 else h.k;
    }

    pub fn start(h: Shape) usize {
        return (h.group orelse 0) * h.k;
    }

    pub fn bytes(h: Shape, m: usize) usize {
        return m * h.n * @as(usize, if (h.out == .bf16) 2 else 4);
    }
};

fn fp(name: []const u8, n: usize, k: usize, whole_n: usize, out: q.Out, calls: usize) Shape {
    return .{ .name = name, .n = n, .k = k, .whole_n = whole_n, .out = out, .calls = calls };
}

fn wa(name: []const u8, group: usize) Shape {
    return .{ .name = name, .n = 1024, .k = 4096, .out = .bf16, .calls = 37, .group = group };
}

// D3 and D5 exercise the ordinary BF16 decision but do not contribute to the ckv and router total.
pub const shapes = [_]Shape{
    fp("H1", 1024, 4096, 0, .bf16, 37),
    fp("H2", 512, 4096, 0, .bf16, 37),
    fp("H4", 16384, 1024, 32768, .bf16, 37),
    wa("H5", 0),
    wa("H6", 1),
    wa("H7", 2),
    wa("H8", 3),
    fp("H9", 4096, 1024, 8192, .bf16, 37),
    fp("H10", 4096, 4096, 0, .f32, 37),
    fp("D1", 1024, 4096, 0, .bf16, 6),
    fp("D2", 576, 4096, 0, .bf16, 6),
    fp("D4", 8192, 1024, 0, .bf16, 6),
    fp("D6", 8192, 1024, 16384, .bf16, 6),
    fp("D7", 8192, 1024, 16384, .bf16, 6),
    fp("D8", 4096, 8192, 0, .f32, 6),
    fp("FF1", 7168, 4096, 14336, .bf16, 1),
    fp("FF2", 7168, 4096, 14336, .bf16, 1),
    fp("FF3", 4096, 7168, 0, .f32, 1),
    fp("M2", 2048, 4096, 0, .bf16, 42),
    fp("M3", 4096, 2048, 0, .bf16, 42),
    fp("M4", 1024, 4096, 2048, .bf16, 42),
    fp("M5", 1024, 4096, 2048, .bf16, 42),
    fp("M6", 4096, 1024, 0, .f32, 42),
    .{ .name = "H3", .n = 1024, .k = 4096, .out = .f32, .calls = 37, .mode = .bf16 },
    .{ .name = "M1", .n = 1024, .k = 4096, .out = .f32, .calls = 42, .mode = .bf16 },
    .{ .name = "D3", .n = 128, .k = 4096, .out = .bf16, .calls = 0, .mode = .bf16 },
    .{ .name = "D5", .n = 64, .k = 4096, .out = .f32, .calls = 0, .mode = .bf16 },
};

fn fillBf16(rng: std.Random, a: []u16) void {
    for (a) |*v| v.* = @truncate(@as(u32, @bitCast(rng.float(f32) * 2 - 1)) >> 16);
    a[0] = 0x8000;
}

pub const Fixture = struct {
    h: Shape,
    w: q.Weight,
    codes: Buffer,
    scales: ?Buffer,
    input: Buffer,
    outputs: [3]Buffer,

    pub fn init(gpu: Gpu, h: Shape) !Fixture {
        const a = gpu.gpa;
        var prng = std.Random.DefaultPrng.init(std.hash.Wyhash.hash(4218, h.name));
        const rng = prng.random();
        const x = try a.alloc(u16, max_rows * h.stride());
        defer a.free(x);
        fillBf16(rng, x);
        x[h.start()] = 0x8000;
        x[h.start() + 63] = 0x3f80;
        x[h.start() + 64] = 0xbf80;
        x[h.start() + 127] = 0x3f00;
        x[h.start() + 128] = 0xbf00;
        var input = try Buffer.fromHost(gpu.d, std.mem.sliceAsBytes(x));
        errdefer input.free();

        const padded = cuda.fp8.padded(h.n);
        var codes: Buffer = undefined;
        var scales: ?Buffer = null;
        errdefer if (scales) |*sc| sc.free();
        if (h.mode == .fp8g) {
            const bytes = try a.alloc(u8, h.n * h.k);
            defer a.free(bytes);
            rng.bytes(bytes);
            for (bytes) |*v| {
                if ((v.* & 127) == 127) v.* ^= 1;
            }
            bytes[0] = 0x80;
            const pack = try a.alloc(u8, padded * h.k);
            defer a.free(pack);
            cuda.fp8.packCodes(pack, bytes, h.n, h.k);
            const inv = try a.alloc(f32, (padded / 128) * (h.k / 128));
            defer a.free(inv);
            for (inv, 0..) |*v, i| {
                const col = i / (h.k / 128);
                const group = i % (h.k / 128);
                v.* = @as(f32, @floatFromInt(1 + (col * 17 + group * 7) % 61)) / 2048.0;
            }
            const tiles = try a.alloc(f32, padded * (h.k / 64));
            defer a.free(tiles);
            cuda.fp8.packScales(tiles, inv, h.n, h.k);
            scales = try Buffer.fromHost(gpu.d, std.mem.sliceAsBytes(tiles));
            codes = try Buffer.fromHost(gpu.d, pack);
        } else {
            const raw = try a.alloc(u16, h.n * h.k);
            defer a.free(raw);
            fillBf16(rng, raw);
            const pack = try a.alloc(u16, padded * h.k);
            defer a.free(pack);
            q.packBf16(pack, raw, h.n, h.k);
            codes = try Buffer.fromHost(gpu.d, std.mem.sliceAsBytes(pack));
        }
        errdefer codes.free();
        var w = if (scales) |sc| cuda.fp8.weight(codes.ptr, sc.ptr, h.n, h.k) else cuda.modelopt.bf16Weight(codes.ptr, h.n, h.k);
        if (h.whole_n != 0) w = try q.pinned(w, q.splitK(h.whole_n, h.k));
        var outputs: [3]Buffer = undefined;
        var made: usize = 0;
        errdefer for (outputs[0..made]) |*buf| buf.free();
        for (&outputs) |*buf| {
            buf.* = try Buffer.alloc(gpu.d, h.bytes(max_rows) + 2 * guard);
            made += 1;
        }
        return .{ .h = h, .w = w, .codes = codes, .scales = scales, .input = input, .outputs = outputs };
    }

    pub fn deinit(self: *Fixture) void {
        for (&self.outputs) |*buf| buf.free();
        self.input.free();
        if (self.scales) |*sc| sc.free();
        self.codes.free();
    }

    pub fn inputPtr(self: *const Fixture) u64 {
        return self.input.ptr + self.h.start() * 2;
    }
};
