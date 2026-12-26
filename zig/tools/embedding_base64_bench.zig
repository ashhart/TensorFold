//! Benchmarks byte-exact OpenAI embedding encoding without inference or HTTP I/O.
const std = @import("std");
const embedding = @import("embedding");
extern "c" fn clock_gettime(id: c_int, time: *std.os.linux.timespec) c_int;

fn cpuNs() !u64 {
    var time: std.os.linux.timespec = undefined;
    if (clock_gettime(2, &time) != 0) return error.ClockFailed;
    return @as(u64, @intCast(time.sec)) * std.time.ns_per_s + @as(u64, @intCast(time.nsec));
}

fn run(n: usize) !void {
    var values: [3072]f32 = undefined;
    var bytes: [values.len * 4]u8 = undefined;
    var wire: [std.base64.standard.Encoder.calcSize(bytes.len)]u8 = undefined;
    var arena: [48 * 1024]u8 = undefined;
    var rng = std.Random.DefaultPrng.init(0xd01);
    for (values[0..n], 0..) |*v, i| {
        v.* = rng.random().float(f32) * 2.0 - 1.0;
        std.mem.writeInt(u32, bytes[i * 4 ..][0..4], @bitCast(v.*), .little);
    }
    const reference = std.base64.standard.Encoder.encode(&wire, bytes[0 .. n * 4]);
    var fba = std.heap.FixedBufferAllocator.init(&arena);
    for (0..8) |_| {
        fba.reset();
        _ = try embedding.encode(fba.allocator(), values[0..n]);
    }
    const iterations = 1_048_576 / n;
    const start = try cpuNs();
    var out: []const u8 = undefined;
    for (0..iterations) |_| {
        fba.reset();
        out = try @call(.never_inline, embedding.encode, .{ fba.allocator(), values[0..n] });
        std.mem.doNotOptimizeAway(out.ptr);
    }
    const elapsed: f64 = @floatFromInt((try cpuNs()) - start);
    if (!std.mem.eql(u8, out, reference)) return error.WireMismatch;
    std.debug.print("base64 {d} {d} {d:.2} {x}\n", .{
        n, iterations, elapsed / @as(f64, @floatFromInt(iterations)), std.hash.Wyhash.hash(0, out),
    });
}

pub fn main() !void {
    for ([_]usize{ 128, 768, 1536, 3072 }) |n| try run(n);
}
