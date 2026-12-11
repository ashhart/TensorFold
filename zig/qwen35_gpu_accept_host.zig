// The drafted verify's acceptance, pinned without a device: the shared tree-round contract beside the

// lanes' host path, and the qwen3_5 CUDA verify's GPU tree-round wiring, which issue 3628 ports the

// family's host acceptance onto. The wiring pin below is RED until that port lands.

const std = @import("std");
const core = @import("core");
const lanes = @import("lanes");

const vocab = 64;

/// conclude()'s committed tokens from an accepted path: each kept draft's target pick, then the pending token.
fn committed(a: std.mem.Allocator, path: []const u32, picks: []const u32, parents: []const i32) ![]u32 {
    const out = try a.alloc(u32, path.len);
    for (path[1..], 0..) |row, i| out[i] = lanes.accept.targetPick(picks, parents, row);
    out[path.len - 1] = picks[path[path.len - 1]];
    return out;
}

fn agreeOnce(a: std.mem.Allocator, tokens: []const u32, picks32: []const u32, parents: []const i32) !void {
    const m: core.tree_round.Match = .{ .rows = @intCast(tokens.len), .vocab = vocab, .budget = @intCast(tokens.len) };
    const picks = try a.alloc(core.tree_round.Pick, picks32.len);
    for (picks, picks32) |*p, t| p.* = .{ .token = t };

    var r = try core.tree_round.oracle(m, tokens, parents, picks, &.{});
    const d = try core.tree_round.decode(&r, m);
    try std.testing.expectEqual(core.tree_round.Status.ok, d.status); // only valid windows reach the agreement below
    const path = try lanes.accept.acceptPath(a, tokens, parents, picks32);
    const want = try committed(a, path, picks32, parents);

    try std.testing.expectEqualSlices(u32, path, d.path);
    try std.testing.expectEqual(path.len - 1, d.matched);
    try std.testing.expectEqualSlices(u32, want, d.tokens);

    // the pending token the lanes commit after the kept rows is the round's bonus face: last pick at the last kept row
    if (d.pending) |token| try std.testing.expectEqual(token, want[path.len - 1]);
}

test "Qwen GPU accept: the shared tree round and the lanes' host acceptance agree on chains and trees" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng: std.Random.DefaultPrng = .init(3628);
    const rand = prng.random();

    for ([_]usize{ 1, 2, 7, 8 }) |n| {
        for (0..48) |_| {
            // a chain of rows, or a random tree in the windows' row encoding (row 0's parent is the pending -1)
            const chain = rand.boolean();
            const parents = if (chain)
                try lanes.accept.rowParents(a, n, null)
            else blk: {
                const tree = try a.alloc(i32, n);
                tree[0] = -1;
                for (1..n) |row| tree[row] = @intCast(rand.uintLessThan(usize, row));
                break :blk tree;
            };

            const tokens = try a.alloc(u32, n);
            const picks = try a.alloc(u32, n);
            for (tokens) |*t| t.* = rand.uintLessThan(u32, vocab);
            for (picks) |*p| p.* = rand.uintLessThan(u32, vocab);
            for (1..n) |row| {
                if (!rand.boolean()) continue;
                picks[@intCast(parents[row])] = tokens[row]; // a child that the pick accepts
            }

            try agreeOnce(a, tokens, picks, parents);
        }
    }
}

test "Qwen GPU accept: the CUDA verify's tree matches land on the GPU tree round" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;

    var family = try std.Io.Dir.cwd().openDir(io, "zig/src/families/qwen3_5", .{ .iterate = true });
    defer family.close(io);

    var it = family.iterate();
    var named: usize = 0;
    var wired = false;
    while (try it.next(io)) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, ".zig")) continue;
        const text = try family.readFileAlloc(io, entry.name, a, .limited(2 << 20));
        if (std.mem.indexOf(u8, text, "tree_round") == null) continue;
        named += 1;
        // the family's face on the shared module: a launch of the match, or of the keep or head it feeds
        for ([_][]const u8{ ".match(", ".keepRows(", ".keepHead(" }) |face| {
            wired = wired or std.mem.indexOf(u8, text, face) != null;
        }
    }
    if (!wired) {
        std.debug.print("qwen3_5 CUDA verify still accepts on the host: {d} family files name the tree round and none launches it\n", .{named});
        return error.QwenGpuAcceptanceNotPorted;
    }
}

test "Qwen GPU accept: a constructor failure after the tree round's buffers are owned frees them" {
    const text = @embedFile("src/families/qwen3_5/cuda_engine.zig");
    const owned = "e.round = try @import(\"cuda_tree_round.zig\").Round.init(d);\n";
    const rollback = "errdefer if (e.round) |*r| r.deinit();";
    const at = std.mem.indexOf(u8, text, owned) orelse return error.QwenGpuRoundNotOwned;
    // the rollback is the next statement, so no fallible step runs between owning the buffers and guarding them
    const next = std.mem.trimStart(u8, text[at + owned.len ..], " ");
    if (!std.mem.startsWith(u8, next, rollback)) return error.QwenGpuRoundLeaksOnLaterFailure;
    // teardown frees the same buffers once, before the engine's own modules unload
    const free = std.mem.indexOf(u8, text, "if (e.round) |*r| r.deinit();\n        for (e.mods[0..e.n_mods]) |*m| m.unload();");
    try std.testing.expect(free != null and free.? > at);
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, text, "|*r| r.deinit();"));
}

const gpu_accept = @import("src/families/qwen3_5/cuda_gpu_accept.zig");

test "Qwen GPU accept: TF_QWEN35_GPU_ACCEPT is off unset, blank or 0, on only at 1, and refuses other text" {
    try std.testing.expectEqualStrings("TF_QWEN35_GPU_ACCEPT", gpu_accept.name);
    try std.testing.expect(!try gpu_accept.parse(null));
    try std.testing.expect(!try gpu_accept.parse(""));
    try std.testing.expect(!try gpu_accept.parse("0"));
    try std.testing.expect(try gpu_accept.parse("1"));
    for ([_][]const u8{ "2", "on", "true", "-1", "1\nwrong" }) |raw| {
        if (gpu_accept.parse(raw)) |_| return error.QwenGpuAcceptTookBadText else |_| {}
    }
}

test "Qwen GPU accept: by default the engine makes no round and loads no tree-round kernel; the launch needs a round" {
    const engine = @embedFile("src/families/qwen3_5/cuda_engine.zig");
    const round = @embedFile("src/families/qwen3_5/cuda_tree_round.zig");
    const native = @embedFile("src/families/qwen3_5/cuda_native.zig");
    // the engine's one construction of the round sits behind the opt-in, after the field is cleared
    const made = "if (try @import(\"cuda_gpu_accept.zig\").enabled()) e.round = try @import(\"cuda_tree_round.zig\").Round.init(d);\n";
    const cleared = std.mem.indexOf(u8, engine, "e.round = null;") orelse return error.QwenGpuRoundStartsUndefined;
    const at = std.mem.indexOf(u8, engine, made) orelse return error.QwenGpuAcceptNotOptIn;
    try std.testing.expect(cleared < at);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, engine, "Round.init("));
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, engine, "e.round = "));
    // the engine's own module list is main's 19 images: the tree round's image loads only inside Round.init
    try std.testing.expect(std.mem.indexOf(u8, engine, "mods: [19]cuda.Module,") != null);
    try std.testing.expect(std.mem.indexOf(u8, engine, "tree_round }") == null and std.mem.indexOf(u8, engine, "kernels.tree_round") == null);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, round, "cuda.Module.load(d, cuda.kernels.tree_round)"));
    // the verify's one GPU acceptance launch runs only when the engine holds a round
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, native, ".accept(self.e, "));
    try std.testing.expect(std.mem.indexOf(u8, native, "if (self.e.round) |*r| try r.accept(self.e, ") != null);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, native, "e.round"));
}
