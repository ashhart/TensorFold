//! Greedy runs over one engine, for the NVFP4 expert pool's checks: the same rows by several schedules.
const std = @import("std");
const F = @import("qwen4").family;

pub const window = F.native_admission.serving_window;
pub const Mode = enum {
    plain,
    /// Passes of right and wrong next tokens, of which the accepted rows are kept.
    drafted,
    /// Each stream saved, released, its slot reclaimed, and restored: inside its prompt and its reply.
    resumed,
};
pub const Seconds = struct { prompt: f64 = 0, decode: f64 = 0 };

pub fn Drive(comptime M: type, comptime E: type, comptime decode: usize) type {
    return struct {
        pub const Result = struct { logits: [32]u8, tokens: [decode]u32 };
        pub const Counts = struct { dropped: usize = 0, restored: usize = 0, seconds: Seconds = .{} };
        const Snapshot = F.snapshot.Snapshot(@typeInfo(@FieldType(E, "backend")).pointer.child);
        const Stream = struct {
            slot: *E.Slot,
            prompt: []const u32,
            hash: std.crypto.hash.sha2.Sha256 = .init(.{}),
            at: usize = 0,
            made: usize = 0,
            rounds: usize = 0,
            pass: [window]u32 = @splat(0),
        };
        const Capture = struct {
            e: *E,
            to: M.Buffer,
            pub fn encode(c: @This(), _: anytype, x: E.Tensor, _: []const E.Segment) !void {
                try c.e.backend.copy(c.to, 0, x.buffer, x.offset, try x.bytes());
            }
        };

        pub fn best(row: []const u16) u32 {
            var at: usize = 0;
            var top: f32 = -std.math.inf(f32);
            for (row, 0..) |bits, i| {
                const v: f32 = @bitCast(@as(u32, bits) << 16);
                if (v > top) {
                    top = v;
                    at = i;
                }
            }
            return @intCast(at);
        }

        /// Up to five tokens of `right`, then one to three that differ from it.
        fn draft(s: *Stream, right: []const u32) []const u32 {
            const good = s.rounds % 6;
            const n = 1 + good + 1 + s.rounds % 3;
            for (s.pass[1..n], 0..) |*token, i| token.* = right[@min(s.made + i, decode - 1)] ^ @intFromBool(i >= good);
            s.rounds += 1;
            return s.pass[0..n];
        }

        fn swap(a: std.mem.Allocator, e: *E, s: *Stream) !void {
            const key: [32]u8 = @splat(7);
            var saved = try Snapshot.open(a, &s.slot.state, key, std.math.maxInt(u64));
            errdefer saved.close() catch {};
            // Copies are recorded in a command buffer the forward would otherwise open.
            try e.gpu.begin();
            try saved.capture(&s.slot.state, key);
            try e.gpu.submit();
            try e.release(s.slot);
            try e.reclaimIdle(true);
            s.slot = try e.lease();
            try e.gpu.begin();
            try saved.restore(&s.slot.state, key);
            try e.gpu.submit();
            try saved.close();
        }

        /// One stream a prompt; a forward takes each one's next prompt window or pass. `right`: a plain run's.
        pub fn group(a: std.mem.Allocator, e: *E, to: M.Buffer, prompts: []const []const u32, out: []Result, mode: Mode, right: []const Result, counts: *Counts, p: *F.Problem) !void {
            const vocab = e.c.vocab;
            const streams = try a.alloc(Stream, prompts.len);
            defer a.free(streams);
            const items = try a.alloc(E.Segment, prompts.len);
            defer a.free(items);
            const live = try a.alloc(usize, prompts.len);
            defer a.free(live);
            for (streams, prompts) |*s, prompt| s.* = .{ .slot = try e.lease(), .prompt = prompt };
            while (true) {
                var n: usize = 0;
                var prompting = false;
                for (streams, 0..) |*s, i| {
                    if (s.made == decode) continue;
                    if (mode == .resumed and ((s.at < s.prompt.len and s.at > 0 and s.at <= window) or s.made == decode / 2)) {
                        if (streams.len != 1) return error.ResumesOneStream;
                        try swap(a, e, s);
                        counts.restored += 1;
                    }
                    prompting = prompting or s.at < s.prompt.len;
                    live[n] = i;
                    items[n] = .{ .state = &s.slot.state, .tokens = if (s.at < s.prompt.len) s.prompt[s.at..@min(s.at + window, s.prompt.len)] else if (mode == .drafted) draft(s, &right[i].tokens) else s.pass[0..1] };
                    n += 1;
                }
                if (n == 0) break;
                const start = M.clock.seconds();
                try e.forward(items[0..n], Capture{ .e = e, .to = to }, p);
                try e.backend.drain();
                const took = M.clock.seconds() - start;
                if (prompting) counts.seconds.prompt += took else counts.seconds.decode += took;
                var row: usize = 0;
                for (items[0..n], live[0..n]) |item, i| {
                    const s = &streams[i];
                    const rows = item.tokens.len;
                    const logits = to.slice(u16, (row + rows) * vocab)[row * vocab ..];
                    row += rows;
                    var kept: usize = rows;
                    if (s.at < s.prompt.len) {
                        s.hash.update(std.mem.sliceAsBytes(logits));
                        if (s.at + rows == s.prompt.len) {
                            out[i].tokens[0] = best(logits[(rows - 1) * vocab ..]);
                            s.made = 1;
                        }
                    } else for (0..rows) |j| {
                        const of = logits[j * vocab ..][0..vocab];
                        s.hash.update(std.mem.sliceAsBytes(of));
                        out[i].tokens[s.made] = best(of);
                        s.made += 1;
                        kept = j + 1;
                        if (s.made == decode or kept == rows or item.tokens[kept] != out[i].tokens[s.made - 1]) break;
                    }
                    try e.keep(s.slot, kept);
                    counts.dropped += rows - kept;
                    s.at += kept;
                    if (s.made > 0) s.pass[0] = out[i].tokens[s.made - 1];
                }
            }
            for (streams, out) |*s, *o| {
                s.hash.final(&o.logits);
                try e.release(s.slot);
            }
        }
    };
}
