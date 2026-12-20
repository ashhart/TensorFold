//! General-purpose allocator for server entrypoints with macOS Debug unwinder safety.
const std = @import("std");
const builtin = @import("builtin");

/// macOS Debug zero-frame SafeAllocator avoiding Zig 0.17's Mach-O unwind deadlock on spawned threads.
pub const ServerGpa = struct {
    pub const use_zero_frame = builtin.os.tag == .macos and builtin.mode == .debug;
    safe: if (use_zero_frame) std.heap.SafeAllocator else void = if (use_zero_frame) undefined else {},
    fallback: std.mem.Allocator = undefined,

    pub fn init(self: *ServerGpa, fallback: std.mem.Allocator) void {
        self.fallback = fallback;
        if (comptime use_zero_frame) {
            self.safe = .init(std.heap.page_allocator, .{ .stack_trace_frames = 0 });
        }
    }

    pub fn allocator(self: *ServerGpa) std.mem.Allocator {
        return if (comptime use_zero_frame) self.safe.allocator() else self.fallback;
    }

    pub fn deinit(self: *ServerGpa) void {
        if (comptime use_zero_frame) _ = self.safe.deinit();
    }
};

test "security: ServerGpa allocates safely across spawned threads without unwinder deadlock" {
    var sg: ServerGpa = .{};
    sg.init(std.testing.allocator);
    defer sg.deinit();
    const a = sg.allocator();

    const Worker = struct {
        fn run(alloc: std.mem.Allocator, ok: *std.atomic.Value(bool)) void {
            const buf = alloc.alloc(u8, 65536) catch return;
            defer alloc.free(buf);
            @memset(buf, 0x5a);
            ok.store(buf[0] == 0x5a and buf[buf.len - 1] == 0x5a, .release);
        }
    };
    var ok: std.atomic.Value(bool) = .init(false);
    const t = try std.Thread.spawn(.{}, Worker.run, .{ a, &ok });
    t.join();
    try std.testing.expect(ok.load(.acquire));
}
