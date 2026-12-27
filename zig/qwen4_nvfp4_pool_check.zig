//! tf-qwen4-nvfp4-pool-check DIR LIMIT[:MODE]...: three greedy prompts a limit, each logit and token the first run's.
const std = @import("std");
const M = @import("metal");
const F = @import("qwen4").family;
const G = F.metal_gpu.Gpu(M);
const E = F.engine.Engine(G);
const Loader = struct {
    pub fn load(_: @This(), a: std.mem.Allocator, b: *G.Storage, c: *const F.Config, p: *F.Problem) !G {
        return G.load(a, b, c, p, .hf);
    }
};
const drive = @import("qwen4_nvfp4_pool_drive.zig");
const decode = 256;
const D = drive.Drive(M, E, decode);
/// As the served engine's root declares, so queue4 opens.
pub const tf_metal4 = true;
const user = [_]u32{ 248045, 846, 198 };
const assistant = [_]u32{ 248046, 198, 248045, 74455, 198, 248068, 248069 };
/// A question, a coding task and a word problem, in the checkpoint's chat format with an empty thought.
const prompts = [_][]const u32{
    &(user ++ [_]u32{ 814, 20139, 303, 2250, 22157, 3069, 279, 12515, 369, 6105, 13 } ++ assistant),
    &(user ++ [_]u32{ 7734, 264, 12654, 709, 421, 78161, 1330, 10300, 11140, 1083, 799, 10300, 1103, 11, 1179, 1228, 424, 383, 2250, 9989, 13 } ++ assistant),
    &(user ++ [_]u32{ 32, 5257, 10583, 264, 7803, 506, 220, 15, 24, 25, 19, 15, 321, 33060, 220, 17, 16, 15, 12754, 506, 220, 23, 19, 12754, 7294, 13, 357, 2018, 5257, 10583, 279, 1788, 7803, 506, 220, 16, 15, 25, 16, 15, 383, 279, 1788, 3627, 321, 33060, 506, 220, 16, 15, 20, 12754, 7294, 13, 2332, 1092, 854, 1503, 279, 2018, 5257, 2213, 279, 1118, 799, 11, 1204, 2944, 494, 279, 7803, 513, 781, 1179, 11, 321, 1204, 1691, 6575, 1056, 279, 1118, 5257, 1503, 424, 16821, 506, 279, 809, 314, 279, 220, 17, 16, 15, 12754, 30, 6712, 1754, 2923, 13 } ++ assistant),
};
const Result = [prompts.len]D.Result;
/// LIMIT is bytes or `auto` (maxInt); MODE is `together` (three streams), `drafted` or `resumed`.
const Case = struct { text: []const u8, limit: u64, streams: usize = 1, mode: drive.Mode = .plain };

fn parse(text: []const u8) !Case {
    var parts = std.mem.splitScalar(u8, text, ':');
    const limit = parts.first();
    var c: Case = .{ .text = text, .limit = if (std.mem.eql(u8, limit, "auto")) std.math.maxInt(u64) else try std.fmt.parseInt(u64, limit, 10) };
    const mode = parts.rest();
    if (std.mem.eql(u8, mode, "together")) c.streams = prompts.len else if (mode.len > 0) c.mode = std.meta.stringToEnum(drive.Mode, mode) orelse return error.UnknownMode;
    return c;
}

fn run(a: std.mem.Allocator, io: std.Io, b: *G.Storage, dir: []const u8, c: Case, first: ?*const Result) !Result {
    var p: F.Problem = .{};
    const e = E.open(a, io, dir, b, .{ .capacity = 1024, .streams = c.streams, .budget = b.device.maxWorkingSet(), .expert_cache_bytes = c.limit }, &p, Loader{}) catch |err| {
        std.debug.print("{s}: refused, {t}: {s}\n", .{ c.text, err, p.name() });
        return err;
    };
    defer e.close() catch {};
    const to = try b.allocate(c.streams * drive.window * e.c.vocab * 2);
    defer b.release(to);
    var out: Result = undefined;
    var counts: D.Counts = .{};
    var from: usize = 0;
    while (from < prompts.len) : (from += c.streams) try D.group(a, e, to, prompts[from..][0..c.streams], out[from..][0..c.streams], c.mode, if (c.mode == .drafted) (first orelse return error.DraftsNeedAPlainRun)[from..] else &.{}, &counts, &p);
    const pool = &(e.gpu.nvfp4_pool orelse return error.NoExpertPool);
    const x = &pool.pool.arena;
    std.debug.print("{s}: {d} slots, {d} slab bytes, {d} experts read, {d} evicted, {d} bytes read, {d} device bytes admitted, {d} rows rolled back, {d} restores, prompts {d:.1} s, decode {d:.1} s\n", .{ c.text, pool.plan.pool.slots, pool.plan.pool.slabs, x.demand_misses, x.clock.evictions, x.io.bytes, e.plan.device, counts.dropped, counts.restored, counts.seconds.prompt, counts.seconds.decode });
    if (pool.plan.pool.slabs > c.limit) return error.PoolPastLimit;
    for (out, 0..) |r, i| {
        var tokens: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(&r.tokens), &tokens, .{});
        std.debug.print("  prompt {d}: {d} rows, logits {x}, {d} tokens {x}\n", .{ i, prompts[i].len + decode - 1, &r.logits, decode, &tokens });
    }
    return out;
}

pub fn main(init: std.process.Init) !void {
    const pool = M.objc.Pool.push();
    defer pool.pop();
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 3) return error.NeedsCheckpointAndLimits;
    const device = try M.Device.init();
    defer device.deinit();
    const queue = if (try @import("sys").environment.read(bool, "TF_METAL4", device.tensorUnits())) device.queue4() catch try device.queue() else try device.queue();
    defer queue.deinit();
    std.debug.print("{s} command queue\n", .{if (queue.m4 != null) "Metal 4" else "Metal 3"});
    var commands = M.CommandSession.init(init.gpa, queue);
    defer commands.deinit() catch {};
    var b: G.Storage = .{ .device = device, .queue = queue, .commands = &commands };
    var first: ?Result = null;
    for (args[2..]) |text| {
        const got = try run(init.gpa, init.io, &b, args[1], try parse(text), if (first) |*f| f else null);
        const want = first orelse {
            first = got;
            for (got, 0..) |r, i| std.debug.print("  prompt {d} tokens {any}\n", .{ i, r.tokens });
            continue;
        };
        if (!std.meta.eql(want, got)) return error.Qwen4PoolMismatch;
    }
    std.debug.print("PASS: {d} runs, every logit and token equal\n", .{args.len - 2});
}
