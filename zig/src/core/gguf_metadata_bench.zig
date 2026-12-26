//! Time the production GGUF document parser and fingerprint its index, without reading tensor payloads.
const std = @import("std");
const gguf = @import("gguf.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;

fn add(hash: *Sha256, value: anytype) void {
    hash.update(std.mem.asBytes(&value));
}

fn addBytes(hash: *Sha256, bytes: []const u8) void {
    add(hash, bytes.len);
    hash.update(bytes);
}

fn fingerprint(doc: *const gguf.Document) [32]u8 {
    var hash = Sha256.init(.{});
    add(&hash, doc.alignment);
    add(&hash, doc.data_offset);
    add(&hash, doc.metadata.len);
    for (doc.metadata) |entry| {
        addBytes(&hash, entry.key);
        const value = doc.get(entry.key).?;
        add(&hash, @intFromEnum(value));
        switch (value) {
            .array => |array| {
                add(&hash, @intFromEnum(array.kind));
                add(&hash, array.len);
                addBytes(&hash, array.bytes);
            },
            .string => |text| addBytes(&hash, text),
            inline else => |scalar| add(&hash, scalar),
        }
    }
    add(&hash, doc.tensors.len);
    for (doc.tensors) |tensor| {
        addBytes(&hash, tensor.name);
        const indexed = doc.getTensor(tensor.name).?;
        add(&hash, @intFromEnum(indexed.kind));
        add(&hash, indexed.rank);
        add(&hash, indexed.shape);
        add(&hash, indexed.offset);
        add(&hash, indexed.len);
    }
    return hash.finalResult();
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const a = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 3) return error.ExpectedGgufPathAndIterationCount;
    const iterations = try std.fmt.parseInt(usize, args[2], 10);
    const file = try std.Io.Dir.cwd().openFile(io, args[1], .{});
    defer file.close(io);
    var map = try std.Io.File.MemoryMap.create(io, file, .{
        .len = std.math.cast(usize, try file.length(io)) orelse return error.FileTooLarge,
        .protection = .{ .read = true, .write = false },
        .populate = false,
    });
    defer map.destroy(io);

    var warm = try gguf.Document.parse(a, map.memory, .{});
    const digest = fingerprint(&warm);
    const data_offset = warm.data_offset;
    warm.deinit();
    const start = std.Io.Clock.awake.now(io);
    for (0..iterations) |_| {
        var doc = try gguf.Document.parse(a, map.memory, .{});
        std.mem.doNotOptimizeAway(doc.metadata.ptr);
        doc.deinit();
    }
    const ns = start.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
    std.debug.print("{d} {s} {d}\n", .{ ns, &std.fmt.bytesToHex(digest, .lower), data_offset });
}
