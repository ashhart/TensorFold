//! Stream-parallel SSE deltas: one reused chunk per request, and a latched stop once a delta cannot be delivered.
const std = @import("std");
const appendJsonEscaped = @import("server.zig").appendJsonEscaped;

pub fn WaveSse(comptime Tokenizer: type, comptime writeAll: fn (c_int, []const u8) bool) type {
    return struct {
        a: std.mem.Allocator,
        fd: c_int,
        tok: *Tokenizer,
        labels: []const []const u8,
        chunk: std.ArrayList(u8) = .empty,
        broken: bool = false,

        pub fn deinit(s: *@This()) void {
            s.chunk.deinit(s.a);
        }

        pub fn emit(raw: ?*anyopaque, sidx: usize, tok_id: u32) void {
            const ptr = raw orelse return;
            const s: *@This() = @ptrCast(@alignCast(ptr));
            if (s.broken) return;
            s.push(sidx, s.tok.decodeToken(tok_id));
        }

        pub fn push(s: *@This(), sidx: usize, piece: []const u8) void {
            if (s.broken) return;
            if (sidx >= s.labels.len) {
                s.broken = true;
                return;
            }
            s.chunk.clearRetainingCapacity();
            s.append(sidx, piece) catch {
                s.broken = true;
                return;
            };
            if (!writeAll(s.fd, s.chunk.items)) s.broken = true;
        }

        fn append(s: *@This(), sidx: usize, piece: []const u8) !void {
            var hdr: [64]u8 = undefined;
            try s.chunk.appendSlice(s.a, try std.fmt.bufPrint(&hdr, "data: {{\"stream_index\":{d},\"id\":\"", .{sidx}));
            try appendJsonEscaped(s.a, &s.chunk, s.labels[sidx]);
            try s.chunk.appendSlice(s.a, "\",\"delta\":\"");
            try appendJsonEscaped(s.a, &s.chunk, piece);
            try s.chunk.appendSlice(s.a, "\"}\n\n");
        }
    };
}
