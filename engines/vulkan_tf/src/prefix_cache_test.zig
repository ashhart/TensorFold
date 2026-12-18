//! Prefix cache reader regressions: a host-memory device and model drive the real prefill and commit bodies.
const std = @import("std");
const gpu = @import("gpu.zig");
const pc = @import("prefix_cache.zig");

const Hybrid = pc.HybridPrefixCache;
const vocab: u32 = 8;
const eos: u32 = 7;
const max_ctx: usize = 64;

const FakeCb = struct {
    pub fn copyBuffer(_: FakeCb, dst: gpu.Buffer, dst_off: u64, src: gpu.Buffer, src_off: u64, size: u64) void {
        const n: usize = @intCast(size);
        @memcpy(dst.ptr.?[@intCast(dst_off)..][0..n], src.ptr.?[@intCast(src_off)..][0..n]);
    }

    pub fn commit(_: FakeCb) !void {}
};

const FakeCtx = struct {
    arena: std.heap.ArenaAllocator,
    handles: u64 = 0,

    pub fn beginCommandBuffer(_: *FakeCtx) FakeCb {
        return .{};
    }

    pub fn waitIdle(_: *FakeCtx) !void {}

    pub fn allocDeviceBuffer(self: *FakeCtx, len: usize) !gpu.Buffer {
        const bytes = try self.arena.allocator().alloc(u8, len);
        @memset(bytes, 0);
        self.handles += 1;
        return .{ .handle = self.handles, .ptr = bytes.ptr, .len = len };
    }

    pub fn freeBuffer(_: *FakeCtx, _: gpu.Buffer) void {}
};

/// Its next token hashes every KV row and, when recurrent, a running state that cannot be rolled back.
const FakeModel = struct {
    ctx: *FakeCtx,
    pos: u32 = 0,
    kv: gpu.Buffer,
    rec: gpu.Buffer = .{},

    fn init(ctx: *FakeCtx, recurrent: bool) !FakeModel {
        return .{
            .ctx = ctx,
            .kv = try ctx.allocDeviceBuffer(max_ctx * 4),
            .rec = if (recurrent) try ctx.allocDeviceBuffer(8) else .{},
        };
    }

    fn row(self: *FakeModel, i: usize) *[4]u8 {
        return self.kv.ptr.?[i * 4 ..][0..4];
    }

    fn recState(self: *FakeModel) ?*[8]u8 {
        return if (self.rec.len == 8) self.rec.ptr.?[0..8] else null;
    }

    pub fn reset(self: *FakeModel) !void {
        self.pos = 0;
        if (self.recState()) |r| std.mem.writeInt(u64, r, 0, .little);
    }

    pub fn prefill(self: *FakeModel, toks: []const u32) !u32 {
        if (toks.len == 0) return error.EmptyPrompt;
        if (self.pos + toks.len > max_ctx) return error.ContextLengthExceeded;
        for (toks) |t| {
            std.mem.writeInt(u32, self.row(self.pos), t, .little);
            if (self.recState()) |r| std.mem.writeInt(u64, r, std.mem.readInt(u64, r, .little) *% 1000003 +% t + 1, .little);
            self.pos += 1;
        }
        return self.argmax();
    }

    fn argmax(self: *FakeModel) u32 {
        var h: u64 = if (self.recState()) |r| std.mem.readInt(u64, r, .little) else 0;
        for (0..self.pos) |i| h = (h ^ std.mem.readInt(u32, self.row(i), .little)) *% 0x100000001b3;
        return @intCast((h >> 29) % vocab);
    }
};

const Host = struct {
    a: std.mem.Allocator,
    m: *FakeModel,
    cache: pc.PrefixCache,
    live_tokens: std.ArrayList(u32) = .empty,
    im_end_id: u32 = 0,

    fn init(a: std.mem.Allocator, m: *FakeModel, slots: usize) !Host {
        var cache = try pc.PrefixCache.init(a, undefined, slots);
        cache.setKvLayout(.{ .num_full_layers = 1, .kv_layer_stride = max_ctx * 4, .kv_token_bytes = 4 });
        return .{ .a = a, .m = m, .cache = cache };
    }

    fn deinit(self: *Host) void {
        self.live_tokens.deinit(self.a);
        self.cache.index.deinit();
        self.a.free(self.cache.gpu_slots);
    }

    pub fn modelState(self: *const Host) pc.StateBuffers {
        return .{ .k_cache = self.m.kv, .v_cache = self.m.kv, .kv_layout = self.cache.kv_layout, .gdn_state = self.m.rec };
    }
};

const Mode = enum { greedy, sampled, penalized };

fn pick(mode: Mode, argmax: u32, seen: []const u32) u32 {
    return switch (mode) {
        .greedy => argmax,
        .sampled => (argmax + 3) % vocab,
        .penalized => if (std.mem.indexOfScalar(u32, seen, argmax) != null) (argmax + 1) % vocab else argmax,
    };
}

/// The decode loop of generateFromFirstToken: stop on EOS before appending, feed every token but the last.
fn decode(a: std.mem.Allocator, m: *FakeModel, prompt: []const u32, first: u32, mode: Mode, max_toks: usize, out: *std.ArrayList(u32)) !void {
    var seen: std.ArrayList(u32) = .empty;
    defer seen.deinit(a);
    try seen.appendSlice(a, prompt);
    var next = if (mode == .greedy) first else pick(mode, m.argmax(), seen.items);
    while (out.items.len < max_toks) {
        if (next == eos) break;
        try out.append(a, next);
        try seen.append(a, next);
        if (out.items.len >= max_toks) break;
        next = pick(mode, try m.prefill(&.{next}), seen.items);
    }
}

/// One cached completion as the server runs it, including the commit of the fed output.
fn request(h: *Host, prompt: []const u32, mode: Mode, max_toks: usize, out: *std.ArrayList(u32)) !pc.PrefillResult {
    const greedy = mode == .greedy;
    const pf = try Hybrid.prefillCachedOn(h, prompt, !greedy);
    try decode(h.a, h.m, prompt, pf.next_tok, mode, max_toks, out);
    if (h.m.pos > prompt.len and out.items.len > 0) {
        const fed = @min(out.items.len, @as(usize, h.m.pos) - prompt.len);
        try Hybrid.commitGeneratedOn(h, out.items[0..fed], pc.nextAfterFed(&.{eos}, out.items, fed, greedy));
    }
    return pf;
}

/// One cached vktf_generate call: its bridge keeps the EOS that ends the run, then it commits via `cacheCommit`.
fn capiRequest(h: *Host, prompt: []const u32, mode: Mode, max_toks: usize, out: *std.ArrayList(u32)) !void {
    const greedy = mode == .greedy;
    const pf = try Hybrid.prefillCachedOn(h, prompt, !greedy);
    var seen: std.ArrayList(u32) = .empty;
    defer seen.deinit(h.a);
    try seen.appendSlice(h.a, prompt);
    var next = if (greedy) pf.next_tok else pick(mode, h.m.argmax(), seen.items);
    while (out.items.len < max_toks) {
        try out.append(h.a, next);
        try seen.append(h.a, next);
        if (next == eos or out.items.len >= max_toks) break;
        next = pick(mode, try h.m.prefill(&.{next}), seen.items);
    }
    const cc = @import("c_api_generate.zig").cacheCommit(prompt.len, h.m.pos, out.items, greedy) orelse return;
    try Hybrid.commitGeneratedOn(h, cc.fed, cc.next);
}

fn fresh(a: std.mem.Allocator, recurrent: bool, prompt: []const u32, max_toks: usize, out: *std.ArrayList(u32)) !void {
    var ctx: FakeCtx = .{ .arena = .init(a) };
    defer ctx.arena.deinit();
    var m = try FakeModel.init(&ctx, recurrent);
    try m.reset();
    try decode(a, &m, prompt, try m.prefill(prompt), .greedy, max_toks, out);
}

test "nextAfterFed caches only a greedy next token: first unfed, the stopping EOS, or a real token 0" {
    const gen = [_]u32{ 11, 12, 13 };
    try std.testing.expectEqual(@as(?u32, 13), pc.nextAfterFed(&.{ 7, 9 }, &gen, 2, true));
    try std.testing.expectEqual(@as(?u32, 0), pc.nextAfterFed(&.{7}, &.{ 11, 0 }, 1, true));
    try std.testing.expectEqual(@as(?u32, 7), pc.nextAfterFed(&.{ 7, 9 }, &gen, 3, true));
    try std.testing.expectEqual(@as(?u32, null), pc.nextAfterFed(&.{}, &gen, 3, true));
    try std.testing.expectEqual(@as(?u32, null), pc.nextAfterFed(&.{ 7, 9 }, &gen, 3, false));
    try std.testing.expectEqual(@as(?u32, null), pc.nextAfterFed(&.{ 7, 9 }, &gen, 2, false));
}

test "prefix cache reader: a greedy prompt equal to an earlier generation's saved prefix decodes as fresh" {
    const a = std.testing.allocator;
    const Exit = enum { eos, length };
    var seen = std.EnumArray(Mode, [2]usize).initFill(.{ 0, 0 });
    var zero_next: usize = 0;
    for ([_]bool{ false, true }) |recurrent| for ([_]usize{ 1, 4 }) |slots| for ([_]Mode{ .sampled, .penalized, .greedy }) |mode| {
        for ([_]usize{ 2, 3, 5 }) |max1| for (0..48) |seed| {
            var ctx: FakeCtx = .{ .arena = .init(a) };
            defer ctx.arena.deinit();
            var m = try FakeModel.init(&ctx, recurrent);
            var h = try Host.init(a, &m, slots);
            defer h.deinit();
            const prompt = [_]u32{ @intCast(seed % 7), @intCast(seed / 7 % 7), 1 };
            var gen: std.ArrayList(u32) = .empty;
            defer gen.deinit(a);
            _ = try request(&h, &prompt, mode, max1, &gen);
            const fed = @as(usize, m.pos) - prompt.len;
            if (fed == 0) continue;
            const exit: Exit = if (gen.items.len < max1) .eos else .length;
            seen.getPtr(mode)[@backingInt(exit)] += 1;
            var p2: std.ArrayList(u32) = .empty;
            defer p2.deinit(a);
            try p2.appendSlice(a, &prompt);
            try p2.appendSlice(a, gen.items[0..fed]);
            var want: std.ArrayList(u32) = .empty;
            defer want.deinit(a);
            try fresh(a, recurrent, p2.items, 4, &want);
            for (0..2) |round| {
                var got: std.ArrayList(u32) = .empty;
                defer got.deinit(a);
                const pf = try request(&h, p2.items, .greedy, 4, &got);
                try std.testing.expectEqualSlices(u32, want.items, got.items);
                if (round == 0) try std.testing.expectEqual(mode == .greedy, pf.prefilled_tokens == 0);
                if (mode == .greedy and round == 0 and exit == .length and pf.next_tok == 0) zero_next += 1;
            }
        };
    };
    for (std.enums.values(Mode)) |mode| for (seen.get(mode)) |n| try std.testing.expect(n > 0);
    try std.testing.expect(zero_next > 0);
}

test "prefix cache reader: a greedy C API run after a sampled one on the same prefix decodes as fresh" {
    const a = std.testing.allocator;
    var checked = std.EnumArray(Mode, usize).initFill(0);
    for ([_]bool{ false, true }) |recurrent| for ([_]Mode{ .sampled, .penalized, .greedy }) |mode| for (0..48) |seed| {
        var ctx: FakeCtx = .{ .arena = .init(a) };
        defer ctx.arena.deinit();
        var m = try FakeModel.init(&ctx, recurrent);
        var h = try Host.init(a, &m, 4);
        defer h.deinit();
        const prompt = [_]u32{ @intCast(seed % 7), @intCast(seed / 7 % 7), 1 };
        var gen: std.ArrayList(u32) = .empty;
        defer gen.deinit(a);
        try capiRequest(&h, &prompt, mode, 5, &gen);
        const fed = @as(usize, m.pos) - prompt.len;
        if (fed == 0) continue;
        var p2: std.ArrayList(u32) = .empty;
        defer p2.deinit(a);
        try p2.appendSlice(a, &prompt);
        try p2.appendSlice(a, gen.items[0..fed]);
        var want: std.ArrayList(u32) = .empty;
        defer want.deinit(a);
        try fresh(a, recurrent, p2.items, 4, &want);
        if (want.items.len < 4) try want.append(a, eos);
        var got: std.ArrayList(u32) = .empty;
        defer got.deinit(a);
        try capiRequest(&h, p2.items, .greedy, 4, &got);
        try std.testing.expectEqualSlices(u32, want.items, got.items);
        checked.getPtr(mode).* += 1;
    };
    for (std.enums.values(Mode)) |mode| try std.testing.expect(checked.get(mode) >= 16);
}
