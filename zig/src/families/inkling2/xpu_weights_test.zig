//! Inkling 2 Mini XPU text weights without device: release header over recording allocator/uploader.
const std = @import("std");
const builtin = @import("builtin");
const core = @import("core");
const st = core.safetensors;
const config = @import("config.zig");
const plan = @import("plan.zig");
const names = @import("names.zig");
const xw = @import("xpu_weights.zig");
const proj = @import("xpu_proj.zig");
const t = std.testing;

const mini_header = @embedFile("fixtures/mini_model_header.txt");
/// The release's 1,244 tensors less the vision tower's 422.
const text_tensors = 822;
const tower_tensors = 422;

/// A device that records allocations and uploads (address, size, a hash of the bytes); memory is never read back.
const Dev = struct {
    pub const Context = u8;
    pub const Stream = u8;
    pub const Memory = struct { ptr: u64, len: usize };
    const Copy = struct { dst: u64, n: usize, hash: u64 };
    var copies: std.ArrayList(Copy) = .empty;
    var sizes: std.ArrayList(usize) = .empty;
    var frees: usize = 0;
    var next: u64 = 1 << 40;
    var fail_alloc = false;
    var fail_after: usize = std.math.maxInt(usize);
    var hash_len: usize = 0; // only the uploads of this size are read: the others are megabytes of nobody's zeros

    pub fn alloc(_: *const Context, n: usize) !Memory {
        try sizes.append(t.allocator, n);
        if (fail_alloc) return error.OutOfDeviceMemory;
        const m: Memory = .{ .ptr = next, .len = n };
        next += std.mem.alignForward(u64, n, 1 << 21);
        return m;
    }

    pub fn addr(m: Memory) u64 {
        return m.ptr;
    }

    pub fn upload(_: *const Context, _: Stream, m: Memory, offset: usize, bytes: []const u8) !void {
        if (copies.items.len >= fail_after) return error.UploadFailed;
        try copies.append(t.allocator, .{ .dst = m.ptr + offset, .n = bytes.len, .hash = if (bytes.len == hash_len) std.hash.Wyhash.hash(0, bytes) else 0 });
    }

    pub fn free(_: *const Context, _: *Memory) void {
        frees += 1;
    }

    fn reset() void {
        copies.deinit(t.allocator);
        sizes.deinit(t.allocator);
        copies = .empty;
        sizes = .empty;
        frees = 0;
        next = 1 << 40;
        fail_alloc = false;
        fail_after = std.math.maxInt(usize);
        hash_len = 0;
    }
};

const X = xw.Xpu(Dev);

/// The release's model file as one mapped safetensors file: its real tensor spans over anonymous memory.
const Release = struct {
    arena: std.heap.ArenaAllocator,
    entries: st.Header,
    space: []align(std.heap.page_size_min) u8,
    ck: core.Checkpoint,
    c: config.Config,
    p: plan.Plan,

    fn open(r: *Release) !void {
        if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
        r.arena = .init(t.allocator);
        errdefer r.arena.deinit();
        const a = r.arena.allocator();
        r.entries = try @import("names_test.zig").unfold(a, mini_header, "inkling2-mini-model");
        var end: usize = 0;
        for (r.entries.values()) |*e| {
            var n = e.dtype.size();
            for (e.shape[0..e.rank]) |d| n *= d;
            e.begin = end;
            e.end = end + n;
            end += n;
        }
        r.space = if (comptime builtin.os.tag == .windows) unreachable else try std.posix.mmap(null, end, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true, .NORESERVE = true }, -1, 0);
        errdefer if (comptime builtin.os.tag != .windows) std.posix.munmap(r.space);
        var file: st.File = undefined;
        file.lazy = null;
        file.map.memory = r.space;
        file.data = 0;
        file.names = r.entries;
        r.ck = .{ .gpa = t.allocator, .io = undefined };
        errdefer r.forget();
        try r.ck.files.append(t.allocator, file);
        var why: config.Why = .{};
        r.c = try config.parse(a, @import("config_test.zig").mini, &why);
        r.p = try xw.planOf(t.allocator, &r.ck, &r.c);
    }

    fn forget(r: *Release) void {
        r.ck.used.deinit(t.allocator);
        r.ck.files.deinit(t.allocator);
    }

    fn close(r: *Release) void {
        r.forget();
        if (comptime builtin.os.tag != .windows) std.posix.munmap(r.space);
        r.arena.deinit();
    }

    fn tensor(r: *const Release, name: []const u8) []u8 {
        const e = r.entries.get(name).?;
        return r.space[e.begin..e.end];
    }
};

fn load(r: *Release) !X.Loaded {
    var ctx: u8 = 0;
    return X.load(t.allocator, .{ .ctx = &ctx, .stream = 0 }, &r.ck, &r.c, r.p);
}

fn isJoined(name: []const u8) bool {
    const roles = [_][]const u8{ ".attn.wq_du.weight", ".attn.wr_du.weight", ".attn.gate_attn.weight", ".attn.attn_sink_proj.weight", ".attn.wk_dv.weight", ".attn.wv_dv.weight", ".attn.k_sconv.weight_proj", ".attn.v_sconv.weight_proj" };
    if (!std.mem.startsWith(u8, name, "model.llm.layers.")) return false;
    for (roles) |s| if (std.mem.endsWith(u8, name, s)) return true;
    return false;
}

test "inkling2 xpu weights: one aligned arena, each tensor uploaded once, the joined weights in place of their parts" {
    var r: Release = undefined;
    try r.open();
    defer r.close();
    try xw.skipTower(&r.ck, .{});
    Dev.reset();
    defer Dev.reset();
    // markers in layer 0's sliding projections, so the joined bytes can be told from zeros
    const marks = [_][]const u8{ "wq_du", "wr_du", "gate_attn", "attn_sink_proj", "wk_dv", "wv_dv" };
    for (marks, 1..) |m, i| {
        var buf: [96]u8 = undefined;
        const w = r.tensor(try std.fmt.bufPrint(&buf, "model.llm.layers.0.attn.{s}.weight", .{m}));
        @memset(w, @intCast(i));
    }
    Dev.hash_len = 8608 * r.c.text.hidden * 2;
    var loaded = try load(&r);
    defer loaded.deinit();
    try t.expectEqual(@as(usize, 1), Dev.sizes.items.len);
    const arena_ptr: u64 = 1 << 40;
    try t.expectEqual(Dev.sizes.items[0], loaded.arena);
    var parts: usize = 0;
    for (r.entries.keys()) |k| {
        if (std.mem.startsWith(u8, k, "model.llm.") and isJoined(k)) parts += 1;
    }
    const layers = r.c.text.layers;
    try t.expectEqual(text_tensors - parts + layers + 4, Dev.copies.items.len);
    // every upload is 256-aligned in the arena, non-overlapping, and the arena ends at the last one
    std.mem.sort(Dev.Copy, Dev.copies.items, {}, struct {
        fn lt(_: void, a: Dev.Copy, b: Dev.Copy) bool {
            return a.dst < b.dst;
        }
    }.lt);
    var end: u64 = arena_ptr;
    for (Dev.copies.items) |cp| {
        try t.expect(cp.dst % 256 == 0);
        try t.expect(cp.dst >= end);
        end = cp.dst + cp.n;
    }
    try t.expect(end <= arena_ptr + loaded.arena);
    try t.expect(arena_ptr + loaded.arena - end < 256);
    // layer 0 (sliding): q 3072 rows, rel 384, gate 3072, sink 24 (32 padded), k 1024, v 1024 at K=2304
    const k: usize = r.c.text.hidden;
    const rows = 8608;
    try t.expectEqual(@as(u32, rows / 16), loaded.attn[0].n_tiles);
    const want = try t.allocator.alloc(u8, rows * k * 2);
    defer t.allocator.free(want);
    @memset(want, 0);
    const spans = [_][2]usize{ .{ 0, 3072 }, .{ 3072, 384 }, .{ 3456, 3072 }, .{ 6528, 24 }, .{ 6560, 1024 }, .{ 7584, 1024 } };
    for (spans, 1..) |s, i| @memset(want[s[0] * k * 2 ..][0 .. s[1] * k * 2], @intCast(i));
    const at = loaded.attn[0].w;
    var seen = false;
    for (Dev.copies.items) |cp| if (cp.dst == at) {
        try t.expectEqual(want.len, cp.n);
        try t.expectEqual(std.hash.Wyhash.hash(0, want), cp.hash);
        seen = true;
    };
    try t.expect(seen);
    // a global layer joins eight (8,672 rows); the tile tables are shared by kind
    try t.expectEqual(@as(u32, 8672 / 16), loaded.attn[5].n_tiles);
    try t.expectEqual(loaded.attn[0].tiles, loaded.attn[1].tiles);
    try t.expect(loaded.attn[0].tiles != loaded.attn[5].tiles);
    try t.expect(loaded.wo_tiles != 0 and loaded.head_tiles != 0 and loaded.wo_tiles != loaded.head_tiles);
    // the shared loader's addresses stay for everything else, and the joined parts have none
    try t.expect(loaded.text.embed != 0 and loaded.text.unembed != 0 and loaded.text.layers[0].router != 0);
    try t.expectEqual(@as(u64, 0), loaded.text.layers[0].attn.wq);
}

/// Names no tensor read has taken (Checkpoint.unused logs each, and a log of an error fails a test).
fn unusedCount(ck: *const core.Checkpoint) usize {
    var n: usize = 0;
    for (ck.files.items) |f| for (f.names.keys()) |k| {
        if (!ck.used.contains(k)) n += 1;
    };
    return n;
}

test "inkling2 xpu weights: the tower is skipped unless the vision reader takes it" {
    var r: Release = undefined;
    try r.open();
    defer r.close();
    try t.expectEqual(@as(usize, text_tensors + tower_tensors), unusedCount(&r.ck));
    try xw.skipTower(&r.ck, .{});
    try t.expectEqual(@as(usize, text_tensors), unusedCount(&r.ck));
    var v: Release = undefined;
    try v.open();
    defer v.close();
    try xw.skipTower(&v.ck, .{ .vision = true });
    try t.expectEqual(@as(usize, text_tensors + tower_tensors), unusedCount(&v.ck));
    // the tower's reader takes its tensors, then the text load takes the rest and leaves none
    try v.ck.skip("model.visual.");
    Dev.reset();
    defer Dev.reset();
    var ok = try load(&v);
    ok.deinit();
    try t.expectEqual(Dev.sizes.items.len, Dev.frees);
    try t.expectEqual(@as(usize, 0), unusedCount(&v.ck));
}

test "inkling2 xpu weights: a failed allocation or upload frees everything and leaves nothing" {
    var r: Release = undefined;
    try r.open();
    defer r.close();
    try xw.skipTower(&r.ck, .{});
    Dev.reset();
    defer Dev.reset();
    Dev.fail_alloc = true;
    try t.expectError(error.OutOfDeviceMemory, load(&r));
    try t.expectEqual(@as(usize, 0), Dev.copies.items.len);
    for ([_]usize{ 0, 7, 300, 600 }) |n| {
        Dev.reset();
        Dev.fail_after = n;
        try t.expectError(error.UploadFailed, load(&r));
        try t.expectEqual(Dev.sizes.items.len, Dev.frees);
    }
}

test "inkling2 xpu weights: the plan comes from the experts' stored formats, and refusals are the loader's" {
    var r: Release = undefined;
    try r.open();
    defer r.close();
    const p = try xw.planOf(t.allocator, &r.ck, &r.c);
    for (p.layers[0..r.c.text.layers], 0..) |l, i| {
        var buf: [96]u8 = undefined;
        const hit = r.entries.get(try std.fmt.bufPrint(&buf, "model.llm.layers.{d}.mlp.experts.w13_weight", .{i})).?;
        try t.expectEqual(if (hit.dtype == .u8) plan.Precision.nvfp4 else plan.Precision.mxfp8, l.precision);
    }
    var loopless = r.c;
    loopless.text.loop = null;
    var ctx: u8 = 0;
    Dev.reset();
    defer Dev.reset();
    try t.expectError(error.Inkling2LoopRequired, X.load(t.allocator, .{ .ctx = &ctx, .stream = 0 }, &r.ck, &loopless, r.p));
    try t.expectEqual(@as(usize, 0), Dev.sizes.items.len);
}
