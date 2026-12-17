//! Tracked grammar and target boundaries for serving hint tests, without a grammar library or device.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api");
const a = std.testing.allocator;
const be = lanes.backend;

pub const Grammar = struct {
    want: []const u32 = &.{},
    wrong: bool = false,
    empty: bool = false,
    reject_compile: bool = false,
    reject_matcher: bool = false,
    source: []const u8 = "",
    compiles: usize = 0,
    frees: usize = 0,
    created: usize = 0,
    freed: usize = 0,
    live: usize = 0,
    fills: usize = 0,
    draft_calls: usize = 0,
    const State = struct { owner: *Grammar, at: usize = 0 };

    pub fn compiler(g: *Grammar) api.grammar.Compiler {
        var c = lanes.grammar_fake.compiler();
        c.h = g;
        c.f.compile = compile;
        c.f.free = free;
        c.f.close = close;
        c.f.matcher = matcher;
        c.f.matcher_free = matcherFree;
        c.f.accept = accept;
        c.f.rollback = rollback;
        c.f.terminated = terminated;
        c.f.fill = fill;
        c.f.drafts = drafts;
        _ = lanes.grammar.swapLibrary(c.f);
        return c;
    }
    fn owner(p: *anyopaque) *Grammar {
        return @ptrCast(@alignCast(p));
    }
    fn state(p: *anyopaque) *State {
        return @ptrCast(@alignCast(p));
    }
    fn compile(p: *anyopaque, kind: c_int, text: [*]const u8, n: usize, err: [*]u8, _: usize) callconv(.c) ?*anyopaque {
        std.debug.assert(kind >= 0 and kind <= 5);
        const g = owner(p);
        if (g.reject_compile) {
            err[0] = 0;
            return null;
        }
        g.compiles += 1;
        g.source = text[0..n];
        return p;
    }
    fn free(p: *anyopaque) callconv(.c) void {
        owner(p).frees += 1;
    }
    fn close(_: *anyopaque) callconv(.c) void {}
    fn matcher(p: *anyopaque) callconv(.c) ?*anyopaque {
        const g = owner(p);
        if (g.reject_matcher) return null;
        const s = a.create(State) catch return null;
        s.* = .{ .owner = g };
        g.created += 1;
        g.live += 1;
        return s;
    }
    fn matcherFree(p: *anyopaque) callconv(.c) void {
        const s = state(p);
        s.owner.live -= 1;
        s.owner.freed += 1;
        a.destroy(s);
    }
    fn accept(p: *anyopaque, token: i32) callconv(.c) c_int {
        const s = state(p);
        if (!s.owner.wrong and (s.at >= s.owner.want.len or token != s.owner.want[s.at])) return 0;
        s.at += 1;
        return 1;
    }
    fn rollback(p: *anyopaque, n: c_int) callconv(.c) c_int {
        state(p).at -= @intCast(n);
        return 0;
    }
    fn terminated(p: *anyopaque) callconv(.c) c_int {
        const s = state(p);
        return @intFromBool(!s.owner.wrong and s.at == s.owner.want.len);
    }
    fn fill(p: *anyopaque, out: [*]i32, n: c_int) callconv(.c) c_int {
        state(p).owner.fills += 1;
        @memset(out[0..@intCast(n)], -1);
        return 0;
    }
    fn drafts(p: *anyopaque, out: [*]i32, cap: c_int) callconv(.c) c_int {
        const s = state(p);
        s.owner.draft_calls += 1;
        if (s.owner.empty) return 0;
        const n = @min(@as(usize, @intCast(cap)), if (s.owner.wrong) 3 else s.owner.want.len - s.at);
        for (out[0..n], 0..) |*t, i| t.* = if (s.owner.wrong) 95 else @intCast(s.owner.want[s.at + i]);
        return @intCast(n);
    }
};

pub const Spy = struct {
    inner: be.Backend,
    first_masks: usize = 0,
    window_masks: usize = 0,
    hinted: usize = 0,
    fail_verify: bool = false,
    pub fn backend(x: *Spy) be.Backend {
        return .{ .ptr = x, .chunk_invariant = true, .vtable = &.{
            .prefill = prefill,
            .first = first,
            .first_masked = firstMasked,
            .queue = queue,
            .read = read,
            .verify = verify,
            .keep = keep,
            .draft = draft,
            .held = held,
            .features = features,
            .release = release,
        } };
    }
    fn self(p: *anyopaque) *Spy {
        return @ptrCast(@alignCast(p));
    }
    fn prefill(p: *anyopaque, s: *lanes.Stream) !void {
        return self(p).inner.prefill(s);
    }
    fn first(p: *anyopaque, s: *lanes.Stream, pos: u64) !u64 {
        return self(p).inner.first(s, pos);
    }
    fn firstMasked(p: *anyopaque, s: *lanes.Stream, pos: u64, mask: []const u32) !u64 {
        const x = self(p);
        x.first_masks += 1;
        return x.inner.vtable.first_masked.?(x.inner.ptr, s, pos, mask);
    }
    fn queue(p: *anyopaque, s: *lanes.Stream, f: be.Feed, pos: u64) !u64 {
        return self(p).inner.queue(s, f, pos);
    }
    fn read(p: *anyopaque, h: u64) !u32 {
        return self(p).inner.read(h);
    }
    fn verify(p: *anyopaque, ws: []const be.Window, out: []be.Verified) !void {
        const x = self(p);
        for (ws) |w| {
            x.window_masks += @intFromBool(w.masks.len > 0);
            x.hinted += @intFromBool(w.stream.draft_hint != null and w.rows() > 1);
        }
        if (x.fail_verify) return error.InjectedVerify;
        return x.inner.verify(ws, out);
    }
    fn keep(p: *anyopaque, ws: []const be.Window, paths: []const []const u32) !void {
        return self(p).inner.keep(ws, paths);
    }
    fn draft(p: *anyopaque, reqs: []const be.DraftRequest) !void {
        return self(p).inner.draft(reqs);
    }
    fn held(p: *anyopaque, s: *lanes.Stream, out: []u32) !void {
        const x = self(p);
        return x.inner.vtable.held.?(x.inner.ptr, s, out);
    }
    fn features(p: *anyopaque, s: *lanes.Stream, taps: []const u32, start: u64, n: u32) !be.Features {
        return self(p).inner.features(s, taps, start, n);
    }
    fn release(p: *anyopaque, s: *lanes.Stream) void {
        self(p).inner.release(s);
    }
};

pub fn config(head: bool) !lanes.Config {
    var costs: [16]lanes.config.Cost = undefined;
    for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 5 + 0.8 * @as(f64, @floatFromInt(w)) };
    return lanes.Config.init(a, .{
        .exact_width = 16,
        .gpu_tokens = true,
        .hidden_rows = true,
        .mtp = head,
        .speculate = head,
        .speculate_early = false,
        .drafts = 4,
        .window_costs = &costs,
        .mtp_step_ms = 0.5,
        .batch_rows = 32,
        .max_streams = 8,
    }, 16, 15);
}
