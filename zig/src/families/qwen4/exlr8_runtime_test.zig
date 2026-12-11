//! Cold-load errors release completed buffers and never need to drain a queued constant write.
const std = @import("std");
const runtime = @import("exlr8_runtime.zig");
const t = std.testing;
const Backend = struct {
    pub const Buffer = struct { bytes: []u8 };
    attempts: usize = 0,
    live: usize = 0,
    released: usize = 0,
    uploads: usize = 0,
    queued: usize = 0,
    fail_at: usize,
    pub fn allocate(b: *Backend, n: usize) !Buffer {
        const at = b.attempts;
        b.attempts += 1;
        if (at == b.fail_at) return error.OutOfMemory;
        const bytes = try t.allocator.alloc(u8, n);
        b.live += 1;
        return .{ .bytes = bytes };
    }
    pub fn upload(b: *Backend, bytes: []const u8) !Buffer {
        const out = try b.allocate(bytes.len);
        @memcpy(out.bytes, bytes);
        b.uploads += 1;
        return out;
    }
    pub fn write(b: *Backend, _: Buffer, _: usize, _: []const u8) !void {
        b.queued += 1;
    }
    pub fn release(b: *Backend, buffer: Buffer) void {
        t.allocator.free(buffer.bytes);
        b.live -= 1;
        b.released += 1;
    }
};
const Kernels = struct {
    pub fn deinit(_: *@This()) void {}
};
test "Qwen4 EXLR8 experts: cold scratch initialization queues no write and releases every partial allocation" {
    const Owner = runtime.Experts(Backend, Kernels);
    for (0..runtime.sizes.len + 1) |fail_at| {
        var b: Backend = .{ .fail_at = fail_at };
        var made: usize = 0;
        {
            var owner: Owner = .{ .a = t.allocator, .b = &b, .k = .{} };
            defer owner.deinit();
            if (fail_at < runtime.sizes.len) {
                try t.expectError(error.OutOfMemory, runtime.openScratch(&b, &owner.scratch, &owner.made));
                try t.expectEqual(fail_at, owner.made);
            } else {
                var expected: usize = 0;
                for (runtime.sizes) |n| expected += n;
                try t.expectEqual(expected, try runtime.openScratch(&b, &owner.scratch, &owner.made));
                if (b.queued != 0) std.debug.print("QWEN4_EXLR8_COLD queued writes={d}\n", .{b.queued});
                try t.expectEqual(@as(usize, 0), b.queued);
                try t.expectEqual(@as(usize, 1), b.uploads);
                const ones: [16 * 8]f32 = @splat(1);
                try t.expectEqualSlices(u8, std.mem.asBytes(&ones), owner.scratch[9].bytes);
            }
            try t.expectEqual(@as(usize, 0), b.queued);
            made = owner.made;
        }
        try t.expectEqual(@as(usize, 0), b.live);
        try t.expectEqual(made, b.released);
    }
}
