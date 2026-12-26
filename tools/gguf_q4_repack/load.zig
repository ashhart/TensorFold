//! Time a fresh local GGUF file mapping and the real Qwen3.5 host adapter. Check the full output after timing.
const std = @import("std");
const qwen = @import("qwen");
const Sha = std.crypto.hash.sha2.Sha256;

fn include(hash: *Sha, bytes: []const u8) void {
    var size: [8]u8 = undefined;
    std.mem.writeInt(u64, &size, bytes.len, .little);
    hash.update(&size);
    hash.update(bytes);
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 2) return error.ExpectedModelPath;
    const io = init.io;
    const clock = std.Io.Clock.awake;
    const start = clock.now(io);
    const file = try std.Io.Dir.cwd().openFile(io, args[1], .{});
    defer file.close(io);
    const len = std.math.cast(usize, try file.length(io)) orelse return error.FileTooLarge;
    if (len < 24) return error.TruncatedInput;
    var map = try std.Io.File.MemoryMap.create(io, file, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
    defer map.destroy(io);
    const mapped = clock.now(io);
    var problem: qwen.Problem = .{};
    var model = qwen.Adapter.open(init.gpa, map.memory, &problem) catch |err| {
        std.debug.print("Qwen adapter: {s}\n", .{problem.message()});
        return err;
    };
    defer model.deinit();
    const opened = clock.now(io);

    // Dense arrays borrow the map. Account for their first touch separately from Adapter.open.
    for (model.tensors) |t| switch (t.data) {
        .dense => |d| {
            const p: [*]const volatile u8 = d.ptr;
            var i: usize = 0;
            while (i < d.len) : (i += 4096) _ = p[i];
            if (d.len != 0) _ = p[d.len - 1];
        },
        .affine => {},
    };
    if (try file.length(io) != len) return error.CheckpointChanged;
    const ready = clock.now(io);
    var hash = Sha.init(.{});
    var q4_bytes: usize = 0;
    var q4_count: usize = 0;
    var dense_bytes: usize = 0;
    var converted_bytes: usize = 0;
    var output_bytes: usize = 0;
    var counts: [256]usize = @splat(0);
    var sizes: [256]usize = @splat(0);
    for (model.tensors) |t| {
        const k = @backingInt(t.source.kind);
        counts[k] += 1;
        sizes[k] += t.source.bytes.len;
        if (t.source.kind == .q4_0) {
            q4_bytes += t.source.bytes.len;
            q4_count += 1;
        }
        include(&hash, t.name.native);
        include(&hash, @tagName(t.source.kind));
        switch (t.data) {
            .dense => |d| {
                include(&hash, d);
                dense_bytes += d.len;
                output_bytes += d.len;
            },
            .affine => |a| {
                converted_bytes += t.source.bytes.len;
                inline for (.{ a.words, a.scales, a.biases }) |array| {
                    include(&hash, std.mem.sliceAsBytes(array));
                    output_bytes += std.mem.sliceAsBytes(array).len;
                }
            },
        }
    }
    if (q4_count == 0 or model.tensors.len != model.document.tensors.len) return error.IncompleteModel;
    var digest: [Sha.digest_length]u8 = undefined;
    hash.final(&digest);
    var buf: [2048]u8 = undefined;
    const line = try std.fmt.bufPrint(&buf, "{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{s}\n", .{
        len,                                      model.tensors.len,                        q4_count,                                q4_bytes,                           converted_bytes, dense_bytes, output_bytes,
        start.durationTo(mapped).toNanoseconds(), start.durationTo(opened).toNanoseconds(), start.durationTo(ready).toNanoseconds(), std.fmt.bytesToHex(digest, .lower),
    });
    for (counts, 0..) |n, k| if (n != 0) {
        std.debug.print("GGML type {d} tensors {d} source bytes {d}\n", .{ k, n, sizes[k] });
    };
    try std.Io.File.stdout().writeStreamingAll(io, line);
}
