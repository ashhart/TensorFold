//! TF_CUDA_PREFILL_D512_OSPLIT: tf_mla_chunks_osplit_r32 against tf_mla_chunks_r16 on the device, every byte.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const osplit = cuda.mla.osplit;

const kw = 576;
const lw = 512;
const chunk = 512;
const scale: f32 = 0x1.2p-4;

/// Prompt rows from `pos` on, dense (in order or over a reversed page table) or each row's own token list.
const Case = struct { rows: usize, heads: usize, pos: usize, paged: bool = false, counts: ?[]const usize = null };
const cases = [_]Case{
    .{ .rows = 3, .heads = 16, .pos = 509 },
    .{ .rows = 3, .heads = 48, .pos = 509 },
    .{ .rows = 64, .heads = 64, .pos = 511 },
    .{ .rows = 16, .heads = 128, .pos = 8189 },
    .{ .rows = 8, .heads = 64, .pos = 32765, .paged = true },
    .{ .rows = 4, .heads = 64, .pos = 65533 },
    .{ .rows = 3, .heads = 64, .pos = 1500, .counts = &.{ 1, 513, 1100 } },
    .{ .rows = 2, .heads = 48, .pos = 300, .counts = &.{ 0, 31 } },
};

const Fns = struct { r16: cuda.Function, osplit: cuda.Function };
const Staged = struct { qa: u64, lc: u64, pos: u64, tok: u64, cnt: u64, pt: u64, w: usize, chunks: usize };

fn bf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @intCast((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn stage(rig: *rig_.Rig, a: std.mem.Allocator, c: Case, seed: u64) !Staged {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const count = c.pos + c.rows;
    const chunks = (count + chunk - 1) / chunk;
    const q = try a.alloc(u16, c.rows * c.heads * kw);
    for (q) |*x| x.* = bf16((r.float(f32) * 2 - 1) * 1.5);
    const keys = try a.alloc(u16, chunks * chunk * kw);
    for (keys) |*x| x.* = bf16(r.float(f32) * 2 - 1);
    const pt = try a.alloc(i32, chunks);
    for (pt, 0..) |*p, i| p.* = @intCast(chunks - 1 - i);
    const cache = if (!c.paged) keys else blk: {
        const s = try a.alloc(u16, keys.len);
        for (0..chunks) |z| @memcpy(s[@as(usize, @intCast(pt[z])) * chunk * kw ..][0 .. chunk * kw], keys[z * chunk * kw ..][0 .. chunk * kw]);
        break :blk s;
    };
    const w = if (c.counts) |n| std.mem.max(usize, n) + 9 else 1;
    const tok = try a.alloc(i32, c.rows * w);
    const cnt = try a.alloc(i32, c.rows);
    for (0..c.rows) |row| {
        const n = if (c.counts) |k| k[row] else 0;
        cnt[row] = @intCast(n);
        for (0..w) |i| tok[row * w + i] = if (i < n) @intCast(r.uintLessThan(usize, count)) else -1;
    }
    const pos = [_]i32{@intCast(c.pos)};
    return .{
        .qa = try rig.input(std.mem.sliceAsBytes(q)),
        .lc = try rig.input(std.mem.sliceAsBytes(cache)),
        .pos = try rig.input(std.mem.sliceAsBytes(&pos)),
        .tok = try rig.input(std.mem.sliceAsBytes(tok)),
        .cnt = try rig.input(std.mem.sliceAsBytes(cnt)),
        .pt = try rig.input(std.mem.sliceAsBytes(pt)),
        .w = w,
        .chunks = chunks,
    };
}

/// One chunk launch as cuda/mla.zig's chunksOn makes it, in the planner's form, the partials at `out`.
fn launchChunks(s: cuda.Stream, fns: Fns, form: osplit.Form, c: Case, st: Staged, out: u64, scale_: f32) !void {
    const parts = st.chunks * c.rows * c.heads;
    var a: cuda.launch.Args = .{};
    const tok: u64 = if (c.counts != null) st.tok else 0;
    const cnt: u64 = if (c.counts != null) st.cnt else 0;
    const pt: u64 = if (c.paged) st.pt else 0;
    const ps: i64 = if (c.paged) chunk * kw * 2 else 0;
    inline for (.{ st.qa, st.lc, st.pos, tok, cnt, out, out + parts * lw * 4, out + parts * (lw + 1) * 4, @as(i64, @intCast(c.rows)), @as(i64, @intCast(c.heads)), @as(i64, @intCast(st.w)), scale_, @as(c_int, @intFromBool(c.counts != null)), pt, ps }) |v| a.add(v);
    const g = osplit.grid(form, c.rows, c.heads, st.chunks);
    const f, const shared = if (form == .osplit) .{ fns.osplit, osplit.smem() } else .{ fns.r16, cuda.mla.chunksSmem(16) };
    try cuda.launch.launch(f, .{ .grid = .{ .x = g[0], .y = g[1], .z = g[2] }, .block = .{ .x = 256 }, .shared = shared }, s, &a);
}

pub fn run(gpu: check.Gpu) !void {
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var mod = try cuda.Module.load(gpu.d, cuda.kernels.mla);
    defer mod.unload();
    const fns: Fns = .{ .r16 = try mod.function("tf_mla_chunks_r16"), .osplit = try mod.function(osplit.symbol) };
    try fns.r16.allowDynamicShared(cuda.mla.chunksSmem(16));
    try fns.osplit.allowDynamicShared(osplit.smem());
    for (cases, 0..) |c, ci| {
        var arena = std.heap.ArenaAllocator.init(gpu.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var rig = rig_.Rig{ .gpu = gpu, .s = s };
        defer rig.deinit();
        const st = try stage(&rig, a, c, 0xd512 + ci);
        const n = st.chunks * c.rows * c.heads * (lw + 2) * 4;
        const want = try rig.output(n);
        const got = try rig.output(n);
        try launchChunks(s, fns, .r16, c, st, want, scale);
        try launchChunks(s, fns, .osplit, c, st, got, scale);
        const old = try a.dupe(u8, try rig.bytes(want, n));
        try check.sameBytes("mla osplit: partials against tf_mla_chunks_r16", try rig.bytes(got, n), old);
        // red control: the same launch at twice the scale must differ
        try launchChunks(s, fns, .osplit, c, st, got, scale * 2);
        try check.expect(!std.mem.eql(u8, try rig.bytes(got, n), old), "mla osplit: a doubled scale still matched at case {d}", .{ci});
        try check.expect(try rig.intact(), "mla osplit: a guard byte changed at case {d}", .{ci});
        std.debug.print("mla osplit: case {d} ({d} rows, {d} heads, {d} keys{s}) equal to r16\n", .{ ci, c.rows, c.heads, c.pos + c.rows, if (c.paged) ", paged" else if (c.counts != null) ", sparse" else "" });
    }
}
