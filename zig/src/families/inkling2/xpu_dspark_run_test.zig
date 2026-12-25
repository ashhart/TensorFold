//! The DSpark drafter's absorb and block pass over a recording device: launches, key ranges and refusals.
const std = @import("std");
const config = @import("config.zig");
const fixtures = @import("config_test.zig");
const dsp = @import("xpu_dspark.zig");
const dw = @import("xpu_dspark_weights.zig");
const fwd = @import("xpu_forward.zig");
const run = @import("xpu_dspark_run.zig");
const t = std.testing;

const Launch = struct { name: []const u8, grid: [3]u32 };

/// A device that records each launch by kernel name and the copies.
const Dev = struct {
    pub const Context = u8;
    pub const Module = u8;
    pub const Kernel = struct { id: usize };
    pub const Stream = u8;
    var names: [64][]const u8 = undefined;
    var made: usize = 0;
    var launches: std.ArrayList(Launch) = .empty;
    var zeros: usize = 0;
    var syncs: usize = 0;
    var host_copies: usize = 0;

    fn reset() void {
        made = 0;
        launches.clearRetainingCapacity();
        zeros = 0;
        syncs = 0;
        host_copies = 0;
    }

    pub fn load(_: *const Context, _: []const u8) !Module {
        return 0;
    }
    pub fn unload(_: *Module) void {}
    pub fn kernel(_: Module, name: [:0]const u8, _: [3]u32) !Kernel {
        names[made] = name;
        made += 1;
        return .{ .id = made - 1 };
    }
    pub fn deinit(_: *Kernel) void {}
    pub fn indirect(_: *const Context, _: Kernel) !void {}
    pub fn dispatch(kern: Kernel, _: Stream, grid: [3]u32, _: anytype) !void {
        try launches.append(t.allocator, .{ .name = names[kern.id], .grid = grid });
    }
    pub fn copy(_: Stream, _: ?*anyopaque, _: ?*anyopaque, _: usize) !void {}
    pub fn hostCopy(_: Stream, _: ?*anyopaque, _: ?*anyopaque, _: usize) !void {
        host_copies += 1;
    }

    pub const Pool = struct {
        pub const Context = u8;
        pub const Stream = u8;
        pub const Memory = struct { at: u64 };
        var next: u64 = 1 << 44;
        var copies: usize = 0;
        pub fn alloc(_: *const Pool.Context, n: usize) !Memory {
            const m: Memory = .{ .at = next };
            next += std.mem.alignForward(u64, n, 1 << 20);
            return m;
        }
        pub fn addr(m: Memory) u64 {
            return m.at;
        }
        pub fn free(_: *const Pool.Context, _: *Memory) void {}
        pub fn copy(_: *const Pool.Context, _: Pool.Stream, _: u64, _: u64, _: u64) !void {
            copies += 1;
        }
        pub fn zero(_: *const Pool.Context, _: Pool.Stream, _: u64, _: u64) !void {
            zeros += 1;
        }
        pub fn sync(_: *const Pool.Context, _: Pool.Stream) !void {
            syncs += 1;
        }
    };
};
const F = fwd.Forward(Dev);
const Drafter = run.Drafter(Dev);

const Bump = struct {
    next: usize = 1 << 40,
    pub fn alloc(b: *Bump, n: usize) !run.Ptr {
        const at = b.next;
        b.next += std.mem.alignForward(usize, n, 256);
        return @ptrFromInt(at);
    }
};

fn joined(rows: u32) dw.Joined {
    return .{ .w = 1 << 30, .tiles = 1 << 31, .n_tiles = rows / 16 };
}

fn fakeHead(g: dsp.Geometry) dw.Head {
    var h: dw.Head = .{ .alpha = 1 << 32, .mask = 1 << 33, .fnorm = 1 << 34, .f_dflare = 1 << 35, .w1 = 1 << 36, .rnn = joined(3 * g.rank), .rnn_b = 1 << 37, .fold_w = 1 << 38, .fold_b = 1 << 39 };
    for (0..g.layers) |i| {
        h.layers[i] = .{ .ln_in = 1, .ln_post = 2, .qn = 3, .kn = 4, .knc = 5, .dflare = 6, .qkv = joined(5120), .kv = joined(2048), .o = joined(g.hidden), .gu = joined(2 * g.inter), .down = joined(g.hidden) };
    }
    return h;
}

const Fixture = struct {
    arena: std.heap.ArenaAllocator,
    bump: Bump = .{},
    fk: F.Kernels,
    g: dsp.Geometry,
    d: Drafter,

    fn init(cap: u32, slots: u32) !*Fixture {
        const f = try t.allocator.create(Fixture);
        f.arena = .init(t.allocator);
        errdefer t.allocator.destroy(f);
        var why: config.Why = .{};
        const c = try config.parse(f.arena.allocator(), fixtures.mini, &why);
        Dev.reset();
        const ctx: u8 = 0;
        f.fk = try F.load(&ctx, .{ .glue = "g", .loop = "l", .attention = .{ "a", "a" }, .proj_p = "p" }, c.text, true);
        f.g = try dsp.Geometry.fromConfig(&c);
        f.bump = .{};
        const target: run.Target = .{ .embed = 1 << 41, .embed_norm = 1 << 42, .unembed = 1 << 43, .head_tiles = 1 << 45 };
        f.d = try Drafter.init(t.allocator, &ctx, 0, &f.fk, "image", f.g, target, fakeHead(f.g), cap, slots, &f.bump);
        Dev.reset();
        return f;
    }

    fn deinit(f: *Fixture) void {
        f.d.deinit();
        Dev.launches.clearAndFree(t.allocator);
        F.unload(&f.fk);
        f.arena.deinit();
        t.allocator.destroy(f);
    }
};

fn count(name: []const u8) usize {
    var n: usize = 0;
    for (Dev.launches.items) |l| n += @intFromBool(std.mem.eql(u8, l.name, name));
    return n;
}

test "dspark run: an absorb mixes, projects and stores per layer, then f_rnn from the last row" {
    const f = try Fixture.init(8192, 2);
    defer f.deinit();
    try f.d.absorb(1, 0, 5, @ptrFromInt(1 << 20), 64);
    const layer = [_][]const u8{ "dsp_mix", "ink2_proj", "dsp_prep" };
    const want = layer ++ layer ++ layer ++ [_][]const u8{"dsp_mix"};
    try t.expectEqual(want.len, Dev.launches.items.len);
    for (want, Dev.launches.items) |w, l| try t.expectEqualStrings(w, l.name);
    try t.expectEqual(@as(u32, 5), f.d.st.end[1]);
    try t.expectEqual(@as(u32, 0), f.d.st.end[0]);
    // a wide chunk takes the prompt projection
    Dev.reset();
    try f.d.absorb(1, 5, 60, @ptrFromInt(1 << 20), 64);
    try t.expectEqual(@as(usize, 3), count("ink2_proj_p"));
    try t.expectEqual(@as(u32, 65), f.d.st.end[1]);
    try t.expectError(error.Inkling2Rows, f.d.absorb(1, 65, 0, null, 64));
    try t.expectError(error.Inkling2Rows, f.d.absorb(1, 65, 65, null, 64));
    try t.expectError(error.Inkling2Rows, f.d.absorb(2, 0, 1, null, 64));
}

test "dspark run: a start past the held rows begins the context there, and the draft reads from it" {
    const f = try Fixture.init(8192, 1);
    defer f.deinit();
    try f.d.absorb(0, 3000, 8, @ptrFromInt(1 << 20), 64);
    try t.expectEqual(@as(u32, 3008), f.d.st.end[0]);
    try t.expectEqual(@as(u32, 3000), f.d.from[0]);
    Dev.reset();
    var out: run.Drafts = .{};
    try f.d.draft(0, 3008, 77, 7, &out);
    // the global layer reads from the context's start, the local ones from the window or the start if later
    var attn: [3]u32 = undefined;
    var n: usize = 0;
    for (Dev.launches.items) |l| if (std.mem.eql(u8, l.name, "dsp_attn")) {
        attn[n] = l.grid[1];
        n += 1;
    };
    try t.expectEqual(@as(usize, 3), n);
    try t.expectEqualSlices(u32, &.{ 1, 1, 1 }, &attn); // 8 + 8 keys: one chunk each
    f.d.reset(0);
    try t.expectEqual(@as(u32, 0), f.d.from[0]);
    try t.expectEqual(@as(u32, 0), f.d.st.end[0]);
}

test "dspark run: a draft of seven launches the plan's kernels in order, and shorter ones fewer steps" {
    const f = try Fixture.init(8192, 1);
    defer f.deinit();
    try f.d.absorb(0, 0, 8, @ptrFromInt(1 << 20), 64);
    var out: run.Drafts = .{};
    for ([_]u32{ 7, 3, 1 }) |depth| {
        Dev.reset();
        try f.d.draft(0, 8, 5, depth, &out);
        var plan: [128]dsp.Launch = undefined;
        const n = dsp.draftPlan(f.g, depth, &plan);
        // steps a step_a and a step_b each: the plan counts them as two launches
        var launches: usize = 0;
        for (plan[0..n]) |l| launches += if (l == .step_b) 0 else 1;
        launches += depth; // each step_b is a launch of its own
        try t.expectEqual(launches, Dev.launches.items.len);
        try t.expectEqual(@as(u32, depth), out.n);
        try t.expectEqual(@as(usize, 3), Dev.host_copies); // anchor in, tokens and confidences out
        try t.expectEqual(@as(usize, depth), count("dsp_gates"));
        try t.expectEqual(@as(usize, 3), count("dsp_attn"));
        try t.expectEqual(@as(usize, 3), count("dsp_merge"));
        try t.expectEqual(@as(usize, 1), count("dsp_embed"));
        try t.expectEqualStrings("dsp_embed", Dev.launches.items[0].name);
        try t.expectEqual(@as(usize, 1), Dev.zeros);
        try t.expectEqual(@as(usize, 1), Dev.syncs);
    }
}

test "dspark run: a draft not at the slot's end is refused, one past the context gives none, none asked gives none" {
    const f = try Fixture.init(64, 1);
    defer f.deinit();
    try f.d.absorb(0, 0, 8, @ptrFromInt(1 << 20), 64);
    var out: run.Drafts = .{};
    try t.expectError(error.DraftContextGap, f.d.draft(0, 7, 5, 7, &out));
    try t.expectError(error.DraftContextGap, f.d.draft(0, 9, 5, 7, &out));
    Dev.reset();
    try f.d.draft(0, 8, 5, 0, &out);
    try t.expectEqual(@as(u32, 0), out.n);
    try t.expectEqual(@as(usize, 0), Dev.launches.items.len);
    try f.d.absorb(0, 8, 56, @ptrFromInt(1 << 20), 64);
    try f.d.draft(0, 64, 5, 7, &out); // 64 + 8 > the context of 64
    try t.expectEqual(@as(u32, 0), out.n);
}

test "dspark run: a kept state carries the rings when the slot holds the rows, else an empty context from there" {
    const f = try Fixture.init(8192, 3);
    defer f.deinit();
    try f.d.absorb(0, 0, 40, @ptrFromInt(1 << 20), 64);
    Dev.Pool.copies = 0;
    try f.d.copy(0, 1, 40);
    try t.expect(Dev.Pool.copies > 0);
    try t.expectEqual(@as(u32, 40), f.d.st.end[1]);
    try t.expectEqual(@as(u32, 0), f.d.from[1]);
    Dev.Pool.copies = 0;
    try f.d.copy(0, 2, 64); // slot 0 holds 40 rows, not 64
    try t.expectEqual(@as(usize, 0), Dev.Pool.copies);
    try t.expectEqual(@as(u32, 64), f.d.st.end[2]);
    try t.expectEqual(@as(u32, 64), f.d.from[2]);
}
