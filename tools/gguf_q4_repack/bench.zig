const std = @import("std");
const gguf = @import("gguf");
const testing = std.testing;
const block_bytes = gguf.Kind.q4_0.block().bytes;
const table_bytes = 2 * 65536;

comptime {
    if (@import("builtin").cpu.arch.endian() != .little) @compileError("requires a little-endian target");
}

// Swap the middle nibbles in each adjacent byte pair, then gather low and high code bytes separately.
fn rearrange(payload: *const [16]u8) [4]u32 {
    const Pairs = @Vector(8, u16);
    const x: Pairs = @bitCast(payload.*);
    const change = (x ^ (x >> @splat(4))) & @as(Pairs, @splat(0xf0));
    const swapped: @Vector(16, u8) = @bitCast(x ^ change ^ (change << @splat(4)));
    return @bitCast(@shuffle(u8, swapped, undefined, [16]i32{ 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15 }));
}

const Output = struct {
    words: []u32,
    scales: []f32,
    biases: []f32,

    fn alloc(arena: std.mem.Allocator, groups: usize) !Output {
        return .{
            .words = try arena.alloc(u32, groups * 4),
            .scales = try arena.alloc(f32, groups),
            .biases = try arena.alloc(f32, groups),
        };
    }

    fn poison(out: Output) void {
        @memset(out.words, 0xdeadbeef);
        @memset(out.scales, std.math.nan(f32));
        @memset(out.biases, std.math.nan(f32));
    }

    fn verify(out: Output, ref: Output) !void {
        if (!std.mem.eql(u32, out.words, ref.words)) return error.CodeMismatch;
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(out.scales), std.mem.sliceAsBytes(ref.scales))) return error.ScaleMismatch;
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(out.biases), std.mem.sliceAsBytes(ref.biases))) return error.BiasMismatch;
    }
};

const Method = enum { scalar, simd };

noinline fn repack(method: Method, src: []const u8, out: Output) !void {
    if (method == .scalar) return gguf.into(.q4_0, src, out.words, out.scales, out.biases);
    const shape = try gguf.layout(.q4_0, src.len);
    if (out.words.len != shape.words or out.scales.len != shape.groups or out.biases.len != shape.groups)
        return error.InvalidRepackStorage;
    const parts = [_][]const u8{ src, std.mem.sliceAsBytes(out.words), std.mem.sliceAsBytes(out.scales), std.mem.sliceAsBytes(out.biases) };
    for (parts, 0..) |a, i| for (parts[i + 1 ..]) |b| {
        const x = @intFromPtr(a.ptr);
        const y = @intFromPtr(b.ptr);
        if (if (x < y) y - x < a.len else x - y < b.len) return error.OverlappingRepackStorage;
    };
    try gguf.validate(.q4_0, src);
    for (0..shape.groups) |i| {
        const block = src[i * block_bytes ..][0..block_bytes];
        const d: f16 = @bitCast(std.mem.readInt(u16, block[0..2], .little));
        out.scales[i] = @floatCast(d);
        out.biases[i] = -8 * out.scales[i];
        out.words[i * 4 ..][0..4].* = rearrange(block[2..18]);
    }
}

const Single = struct {
    words: [4]u32 = undefined,
    scales: [1]f32 = undefined,
    biases: [1]f32 = undefined,

    fn view(s: *Single) Output {
        return .{ .words = &s.words, .scales = &s.scales, .biases = &s.biases };
    }
};

fn checkPairs(table: ?[]const u8) !void {
    if (table) |bytes| if (bytes.len != table_bytes) return error.InvalidTableLength;
    var block: [block_bytes]u8 = @splat(0);
    var scalar: Single = .{};
    var simd: Single = .{};
    for (0..65536) |x| {
        for (0..8) |lane| {
            const value: u16 = @truncate(x + lane * 0x1131);
            std.mem.writeInt(u16, block[2 + lane * 2 ..][0..2], value, .little);
        }
        try repack(.scalar, &block, scalar.view());
        try repack(.simd, &block, simd.view());
        try simd.view().verify(scalar.view());
        const bytes = std.mem.asBytes(&simd.words);
        for (0..8) |lane| {
            const a: usize = block[2 + lane * 2];
            const b: usize = block[3 + lane * 2];
            const low = a % 16 + 16 * (b % 16);
            const high = a / 16 + 16 * (b / 16);
            if (bytes[lane] != low or bytes[8 + lane] != high) return error.LaneMismatch;
            if (table) |t| {
                const at = 2 * (a + 256 * b);
                if (t[at] != low or t[at + 1] != high) return error.OracleMismatch;
            }
        }
    }
}

test "Q4_0 every two-byte combination at every SIMD position" {
    try checkPairs(null);
}

test "Q4_0 every binary16 scale including signed zero and rejection of nonfinite fields" {
    var block: [block_bytes]u8 = @splat(0x9c);
    var scalar: Single = .{};
    var simd: Single = .{};
    for (0..65536) |x| {
        std.mem.writeInt(u16, block[0..2], @intCast(x), .little);
        if ((x & 0x7c00) == 0x7c00) {
            try testing.expectError(error.NonFiniteQuantScale, repack(.scalar, &block, scalar.view()));
            try testing.expectError(error.NonFiniteQuantScale, repack(.simd, &block, simd.view()));
        } else {
            try repack(.scalar, &block, scalar.view());
            try repack(.simd, &block, simd.view());
            try simd.view().verify(scalar.view());
        }
    }
}

test "Q4_0 unaligned input, partial final blocks, invalid storage and last scale fail before writes" {
    var storage: [3 * block_bytes + 1]u8 align(16) = @splat(0);
    const src = storage[1..];
    var words: [14]u32 = @splat(0);
    var scales: [5]f32 = @splat(0);
    var biases: [5]f32 = @splat(0);
    const out: Output = .{ .words = words[1..13], .scales = scales[1..4], .biases = biases[1..4] };
    try testing.expectError(error.InvalidBlockLength, repack(.simd, src[0..0], out));
    for (1..block_bytes) |tail| {
        try testing.expectError(error.InvalidBlockLength, repack(.simd, src[0 .. 2 * block_bytes + tail], out));
    }
    try testing.expectError(error.InvalidRepackStorage, repack(.simd, src[0..block_bytes], out));
    var alias = out;
    alias.biases = out.scales;
    try testing.expectError(error.OverlappingRepackStorage, repack(.simd, src, alias));
    @memset(src, 0x25);
    src[2 * block_bytes + 1] = 0x7c;
    try testing.expectError(error.NonFiniteQuantScale, repack(.simd, src, out));
    try testing.expectEqual(@as([14]u32, @splat(0)), words);
    try testing.expectEqual(@as([5]f32, @splat(0)), scales);
    try testing.expectEqual(@as([5]f32, @splat(0)), biases);
    src[2 * block_bytes + 1] = 0x20;
    try repack(.simd, src, out);
    var ref = try gguf.repack(testing.allocator, .q4_0, src);
    defer ref.deinit();
    try out.verify(.{ .words = ref.words, .scales = ref.scales, .biases = ref.biases });
    try testing.expect(words[0] == 0 and words[13] == 0);
    try testing.expect(scales[0] == 0 and scales[4] == 0 and biases[0] == 0 and biases[4] == 0);
}

test "Q4_0 controls detect changed last code, signed zero, and truncated or incorrect oracle" {
    const block: [block_bytes]u8 = @splat(0);
    var scalar: Single = .{};
    var simd: Single = .{};
    try repack(.scalar, &block, scalar.view());
    try repack(.simd, &block, simd.view());
    simd.words[3] ^= 0x10000000;
    try testing.expectError(error.CodeMismatch, simd.view().verify(scalar.view()));
    simd.words[3] ^= 0x10000000;
    simd.biases[0] = 0;
    try testing.expectError(error.BiasMismatch, simd.view().verify(scalar.view()));
    try testing.expectError(error.InvalidTableLength, checkPairs(&block));
    try testing.expectError(error.OracleMismatch, checkPairs(&@as([table_bytes]u8, @splat(0))));
}

fn fixture(src: []u8) void {
    var x: u32 = 42;
    for (src, 0..) |*b, i| {
        x = x *% 1664525 +% 1013904223;
        b.* = @truncate(x >> 24);
        if (i % block_bytes == 1) b.* &= 0xfb;
    }
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    const table = if (args.len == 3 and std.mem.eql(u8, args[1], "--oracle"))
        try std.Io.Dir.cwd().readFileAlloc(init.io, args[2], arena, .limited(table_bytes + 1))
    else if (args.len == 1)
        null
    else
        return error.InvalidArguments;
    try checkPairs(table);
    std.debug.print("PASS 65,536 pairs in all eight lanes, external oracle = {}\n", .{table != null});

    const groups = 262147;
    const src = try arena.alloc(u8, groups * block_bytes);
    fixture(src);
    const ref = try Output.alloc(arena, groups);
    const out = try Output.alloc(arena, groups);
    try repack(.scalar, src, ref);
    for ([_]Method{ .scalar, .simd }) |method| {
        out.poison();
        try repack(method, src, out);
        try out.verify(ref);
    }

    const stdout = std.Io.File.stdout();
    try stdout.writeStreamingAll(init.io, "round,slot,method,input_bytes,ns\n");
    for (0..4) |round| {
        for ([_]Method{ .scalar, .simd, .simd, .scalar }, 0..) |method, slot| {
            out.poison();
            const start = std.Io.Clock.awake.now(init.io);
            try repack(method, src, out);
            const ns = start.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
            try out.verify(ref);
            var buffer: [128]u8 = undefined;
            const line = try std.fmt.bufPrint(&buffer, "{d},{d},{s},{d},{d}\n", .{ round, slot, @tagName(method), src.len, ns });
            try stdout.writeStreamingAll(init.io, line);
        }
    }
}
