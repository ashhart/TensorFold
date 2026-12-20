//! NemoChonk under the shared lane scheduler: one lane, prompt chunks, one-token rounds, no drafts (GDP keeps no undo).
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const serve = @import("hip_serve");
const engine = @import("engine.zig");

const be = lanes.backend;

pub const Backend = struct {
    e: *engine.Engine,
    sampler: serve.draw.Drawer,
    drawn: serve.backend.Drawn = .{},
    /// The stream the lane holds, the tokens its state holds, and its first draw once the prompt is in.
    owner: ?*const lanes.Stream = null,
    filled: usize = 0,
    first: ?u64 = null,
    /// The prompt's last row, bf16 [vocab], for the first draw.
    last: hip.DeviceBuffer,
    /// The last full prompt and the recurrences after it: a next prompt that starts with it skips those rows.
    held: std.ArrayList(u32) = .empty,
    snap: hip.DeviceBuffer,
    snap_flip: u1 = 0,

    pub fn init(e: *engine.Engine) !*Backend {
        const h = try e.gpa.create(Backend);
        errdefer e.gpa.destroy(h);
        h.* = .{ .e = e, .sampler = undefined, .last = undefined, .snap = undefined };
        h.sampler = try serve.draw.Drawer.init(e.gpa, &e.r, .bf16, e.c.vocab, 1);
        errdefer h.sampler.deinit();
        h.last = try hip.DeviceBuffer.alloc(&e.r, @as(usize, e.c.vocab) * 2);
        errdefer h.last.free();
        h.snap = try hip.DeviceBuffer.alloc(&e.r, e.st.recurrentBytes());
        return h;
    }

    pub fn deinit(h: *Backend) void {
        h.e.ctx.makeCurrent() catch {};
        h.held.deinit(h.e.gpa);
        h.snap.free();
        h.last.free();
        h.sampler.deinit();
        h.e.gpa.destroy(h);
    }

    pub fn backend(h: *Backend) be.Backend {
        return .{ .ptr = h, .vtable = &vtable };
    }

    fn of(ptr: *anyopaque) !*Backend {
        const h: *Backend = @ptrCast(@alignCast(ptr));
        try h.e.ctx.makeCurrent();
        return h;
    }

    fn mine(h: *Backend, s: *const lanes.Stream) !void {
        if (h.owner != s) return error.UnknownStream;
    }

    /// One prompt chunk; true once the prompt is in and its first token drawn.
    fn stepPrompt(h: *Backend, s: *lanes.Stream) !bool {
        if (h.owner == null) {
            if (s.isCancelled()) return error.Cancelled;
            const prompt = s.prompt();
            if (prompt.len == 0 or prompt.len >= h.e.o.window) return error.NemochonkContext;
            const keep = h.held.items.len;
            // a prompt that extends the last one continues from its saved recurrences
            if (keep > 0 and keep < prompt.len and std.mem.eql(u32, prompt[0..keep], h.held.items)) {
                try h.e.st.load(h.snap, keep, h.snap_flip, h.e.stream.handle);
            } else {
                try h.e.st.reset();
                h.held.clearRetainingCapacity();
            }
            h.owner = s;
            h.filled = h.held.items.len;
            h.first = null;
            s.cached = @intCast(h.filled);
            s.fill_at.store(@intCast(h.filled), .release);
        }
        try h.mine(s);
        if (h.first != null) return true;
        if (s.isCancelled()) return error.Cancelled;
        const prompt = s.prompt();
        const to = @min(h.filled + h.e.o.prompt_rows, prompt.len);
        const y = try h.e.step(prompt[h.filled..to], 1);
        try hip.raw.copy(h.last, 0, y.ptr, @as(usize, h.e.c.vocab) * 2, h.e.stream.handle);
        try h.e.stream.synchronize();
        h.filled = to;
        s.fill_at.store(@intCast(to), .release);
        if (to < prompt.len) return false;
        try h.e.st.save(h.snap, h.e.stream.handle);
        h.snap_flip = h.e.st.flip;
        h.held.clearRetainingCapacity();
        try h.held.appendSlice(h.e.gpa, prompt);
        h.first = try h.draw(s, &.{});
        return true;
    }

    fn draw(h: *Backend, s: *lanes.Stream, mask: []const u32) !u64 {
        const req = [1]serve.draw.Request{.{ .sampling = s.sampling, .position = s.prompt_len, .mask = mask }};
        var token: [1]u32 = undefined;
        try h.sampler.draw(h.e.ops(), h.e.stream, .{ .ptr = h.last.base(), .kind = .bf16 }, &req, &token, false);
        return h.drawn.take(token[0]);
    }

    const vtable: be.Backend.VTable = .{
        .prefill = prefillFn,
        .prefill_step = stepFn,
        .first = firstFn,
        .first_masked = maskedFn,
        .queue = queueFn,
        .read = readFn,
        .verify = verifyFn,
        .keep = keepFn,
        .draft = draftFn,
        .release = releaseFn,
        .reports_fill = true,
    };

    fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
        const h = try of(ptr);
        while (!try h.stepPrompt(s)) {}
    }
    fn stepFn(ptr: *anyopaque, s: *lanes.Stream, _: u32) anyerror!bool {
        return (try of(ptr)).stepPrompt(s);
    }
    fn firstFn(ptr: *anyopaque, s: *lanes.Stream, position: u64) anyerror!u64 {
        const h = try of(ptr);
        try h.mine(s);
        if (position != s.prompt_len) return error.PositionMismatch;
        return h.first orelse error.NotPrefilled;
    }
    fn maskedFn(ptr: *anyopaque, s: *lanes.Stream, position: u64, mask: []const u32) anyerror!u64 {
        const h = try of(ptr);
        try h.mine(s);
        if (position != s.prompt_len) return error.PositionMismatch;
        return h.draw(s, mask);
    }
    fn queueFn(_: *anyopaque, _: *lanes.Stream, _: be.Feed, _: u64) anyerror!u64 {
        return error.NotPipelined;
    }
    fn readFn(ptr: *anyopaque, handle: u64) anyerror!u32 {
        return (try of(ptr)).drawn.read(handle);
    }

    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const h = try of(ptr);
        for (windows, out) |w, *result| {
            try h.mine(w.stream);
            var tokens: [1]u32 = undefined;
            // one row a round: the GDP recurrence cannot drop a rejected draft's update
            const n = try serve.backend.windowTokens(w, &.{}, h.filled, &tokens);
            if (h.filled + n >= h.e.o.window) return error.NemochonkContext;
            const y = try h.e.step(tokens[0..n], n);
            var reqs: [1]serve.draw.Request = undefined;
            serve.backend.requests(w, &reqs);
            try h.sampler.draw(h.e.ops(), h.e.stream, y, reqs[0..n], result.sampled, false);
            h.filled += n;
        }
    }
    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const h = try of(ptr);
        for (windows, paths) |w, path| {
            try h.mine(w.stream);
            if (path.len != w.rows()) return error.NemochonkNoRollback;
        }
    }
    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        _ = try of(ptr);
        for (requests) |r| if (r.depth > 0) return error.NoDraftHead;
    }
    fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
        const h: *Backend = @ptrCast(@alignCast(ptr));
        if (h.owner == s) h.owner = null;
    }
};
