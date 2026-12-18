//! Native Metal qwen27_drafts.draftFn tests for initialized asks, multi-context LiteTree, and GDN isolation.
const std = @import("std");
const tf = @import("tensorfold");
const lanes = @import("lanes");
const native = @import("qwen27_lanes.zig");
const drafts = @import("qwen27_drafts.zig");
const q = tf.qwen27;
const ss = tf.solospec;
const t = std.testing;

const D: usize = 4;
const V: usize = 8;

const GdnState = struct {
    s: [D * D]f32 = @splat(0.0),
    conv: [3 * D]f32 = @splat(0.0),

    fn eql(a: *const GdnState, b: *const GdnState) bool {
        return std.mem.eql(u8, std.mem.sliceAsBytes(&a.s), std.mem.sliceAsBytes(&b.s)) and
            std.mem.eql(u8, std.mem.sliceAsBytes(&a.conv), std.mem.sliceAsBytes(&b.conv));
    }
};

const NativeSim = struct {
    model: *q.solospec.Model,
    ctx_keys: [2]usize,
    embed: [V * D]f32,
    head_w: [V * D]f32,
    committed: [2]GdnState = .{ .{}, .{} },
    staged: [2][ss.schedule.max_window]GdnState = undefined,
    observed_pending: [2]u32 = .{ 0, 0 },
    observed_nodes: [2]usize = .{ 0, 0 },
    calls: usize = 0,

    fn init(m: *q.solospec.Model, key0: usize, key1: usize) NativeSim {
        var sim: NativeSim = .{
            .model = m,
            .ctx_keys = .{ key0, key1 },
            .embed = undefined,
            .head_w = undefined,
        };
        for (0..V) |tok| {
            for (0..D) |d| {
                const ph: f32 = @floatFromInt((tok * 5 + d * 3) % 7);
                sim.embed[tok * D + d] = (ph - 3.0) * 0.3;
                sim.head_w[tok * D + d] = if ((tok % D) == d) 1.4 else -0.2;
            }
        }
        return sim;
    }

    fn slotOf(self: *const NativeSim, key: usize) usize {
        return if (key == self.ctx_keys[0]) 0 else 1;
    }

    fn embedFn(raw: *const anyopaque, tok: u32, out: []f32) bool {
        const self: *const NativeSim = @ptrCast(@alignCast(raw));
        if (tok >= V or out.len != D) return false;
        @memcpy(out, self.embed[@as(usize, tok) * D ..][0..D]);
        return true;
    }

    fn forwardDraft(
        ptr: *anyopaque,
        ctx_key: usize,
        draft_ids: []const u32,
        mask: ss.schedule.HybridMask,
        topk: usize,
        want_hidden: bool,
        out_ids: []u32,
        out_logits: []f32,
        out_hidden: ?[]f32,
    ) anyerror!void {
        const self: *NativeSim = @ptrCast(@alignCast(ptr));
        const slot = self.slotOf(ctx_key);
        try t.expectEqual(@as(u32, @intCast(slot)), self.model.active_slot);
        self.observed_pending[slot] = draft_ids[0];
        self.observed_nodes[slot] = draft_ids.len;
        self.calls += 1;
        const n = draft_ids.len;
        var h: [ss.schedule.max_window * D]f32 = undefined;
        var out_y: [ss.schedule.max_window * D]f32 = undefined;
        for (0..n) |r| {
            const parent = mask.rows[r].parent;
            var st = if (parent < 0) self.committed[slot] else self.staged[slot][@intCast(parent)];
            const tok = draft_ids[r] % V;
            for (0..D) |d| {
                const xv = self.embed[tok * D + d] + @as(f32, @floatFromInt(slot)) * 0.15;
                h[r * D + d] = xv;
                st.conv[0 * D + d] = st.conv[1 * D + d];
                st.conv[1 * D + d] = st.conv[2 * D + d];
                st.conv[2 * D + d] = xv;
            }
            for (0..D) |i| {
                for (0..D) |j| st.s[i * D + j] = 0.9 * st.s[i * D + j] + 0.1 * h[r * D + i] * h[r * D + j];
            }
            self.staged[slot][r] = st;
            for (0..D) |d| out_y[r * D + d] = h[r * D + d] * 0.8 + st.s[d * D + d];
        }
        if (self.model.bundle.adapter.layers[0]) |lw| {
            var work_buf: [ss.schedule.max_window * 8]f32 = undefined;
            const part: ss.sideband.Partition = .{ .verify_rows = mask.verify_rows, .draft_rows = mask.draft_rows };
            try ss.sideband.applyF32(part, h[0 .. n * D], D, lw.a, lw.b, D, lw.rank, self.model.bundle.adapter.config.scale, out_y[0 .. n * D], work_buf[0 .. part.draft_rows * lw.rank]);
        }
        for (0..n) |r| {
            var row_lg: [V]f32 = undefined;
            for (0..V) |tok| {
                var acc: f32 = 0.0;
                for (0..D) |d| acc += out_y[r * D + d] * self.head_w[tok * D + d];
                row_lg[tok] = acc + @as(f32, @floatFromInt((tok + draft_ids[0] + r) % V)) * 0.2;
            }
            var taken: [V]bool = @splat(false);
            for (0..topk) |ci| {
                var best_t: usize = 0;
                var best_v: f32 = -std.math.inf(f32);
                for (0..V) |tok| {
                    if (!taken[tok] and row_lg[tok] > best_v) {
                        best_v = row_lg[tok];
                        best_t = tok;
                    }
                }
                taken[best_t] = true;
                out_ids[r * topk + ci] = @intCast(best_t);
                out_logits[r * topk + ci] = best_v;
            }
            if (want_hidden) if (out_hidden) |hb| @memcpy(hb[r * D ..][0..D], out_y[r * D ..][0..D]);
        }
    }

    fn forwardOnePass(ptr: *anyopaque, key: usize, verify: []const u32, draft: []const u32, mask: ss.schedule.HybridMask, k: usize, want_hidden: bool, out_verify: []u32, out_ids: []u32, out_logits: []f32, hidden: ?[]f32) anyerror!void {
        var tokens: [64]u32 = undefined;
        @memcpy(tokens[0..verify.len], verify);
        @memcpy(tokens[verify.len .. verify.len + draft.len], draft);
        var ids: [64 * V]u32 = undefined;
        var logits: [64 * V]f32 = undefined;
        var all_hidden: [64 * D]f32 = undefined;
        const n = verify.len + draft.len;
        try forwardDraft(ptr, key, tokens[0..n], mask, k, want_hidden, ids[0 .. n * k], logits[0 .. n * k], if (want_hidden) all_hidden[0 .. n * D] else null);
        for (out_verify, 0..) |*token, row| token.* = ids[row * k];
        @memcpy(out_ids, ids[verify.len * k .. n * k]);
        @memcpy(out_logits, logits[verify.len * k .. n * k]);
        if (hidden) |h| @memcpy(h, all_hidden[verify.len * D .. n * D]);
    }

    fn commitOrRollback(ptr: *anyopaque, ctx_key: usize, accepted_rows: []const u32) anyerror!void {
        const self: *NativeSim = @ptrCast(@alignCast(ptr));
        const slot = self.slotOf(ctx_key);
        if (accepted_rows.len == 0) return;
        self.committed[slot] = self.staged[slot][accepted_rows[accepted_rows.len - 1]];
        if (self.model.runner) |runner| runner.offsets[slot] += @intCast(accepted_rows.len);
    }

    fn executor(self: *NativeSim) q.solospec.RuntimeExecutor {
        return .{
            .ptr = self,
            .forward_draft = forwardDraft,
            .forward_one_pass = forwardOnePass,
            .commit_or_rollback = commitOrRollback,
            .embed_fn = embedFn,
            .embed_ctx = self,
        };
    }
};

fn writeBundle(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, t_boost: usize) !void {
    try dir.writeFile(io, .{ .sub_path = "adapter_config.json", .data = "{\"peft_type\":\"LORA\",\"r\":2,\"lora_alpha\":4,\"bias\":\"none\",\"target_modules\":[\"o_proj\",\"out_proj\"]}" });
    const hdr = "{\"base_model.model.model.layers.0.linear_attn.out_proj.lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[2,4],\"data_offsets\":[0,32]}," ++
        "\"base_model.model.model.layers.0.linear_attn.out_proj.lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[4,2],\"data_offsets\":[32,64]}," ++
        "\"base_model.model.model.layers.1.self_attn.o_proj.lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[2,4],\"data_offsets\":[64,96]}," ++
        "\"base_model.model.model.layers.1.self_attn.o_proj.lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[4,2],\"data_offsets\":[96,128]}}";
    var pay: [128]u8 = undefined;
    var i: usize = 0;
    while (i < pay.len) : (i += 4) std.mem.writeInt(u32, pay[i..][0..4], @bitCast(@as(f32, 0.3)), .little);
    const fa = try dir.createFile(io, "adapter_model.safetensors", .{});
    defer fa.close(io);
    var pfx: [8]u8 = undefined;
    std.mem.writeInt(u64, &pfx, hdr.len, .little);
    try fa.writePositionalAll(io, &pfx, 0);
    try fa.writePositionalAll(io, hdr, 8);
    try fa.writePositionalAll(io, &pay, 8 + hdr.len);
    try dir.createDirPath(io, "litetree");
    try dir.writeFile(io, .{ .sub_path = "litetree/config.json", .data = "{\"K\":4,\"d_embed\":4,\"d_h\":4,\"depth\":8,\"hid\":6,\"m_h\":2,\"r\":2}" });
    const Spec = struct { name: []const u8, shape: []const usize };
    const specs = [_]Spec{
        .{ .name = "M.weight", .shape = &.{ 2, 2 } },
        .{ .name = "T", .shape = &.{ 8, 5, 4 } },
        .{ .name = "Wh.weight", .shape = &.{ 2, 4 } },
        .{ .name = "Wm.weight", .shape = &.{ 2, 2 } },
        .{ .name = "Wu.weight", .shape = &.{ 2, 4 } },
        .{ .name = "Wv.weight", .shape = &.{ 2, 4 } },
        .{ .name = "bn", .shape = &.{8} },
        .{ .name = "eq", .shape = &.{8} },
        .{ .name = "g", .shape = &.{ 8, 2 } },
        .{ .name = "gh", .shape = &.{ 8, 2 } },
        .{ .name = "log_a", .shape = &.{8} },
        .{ .name = "mlp.0.bias", .shape = &.{6} },
        .{ .name = "mlp.0.weight", .shape = &.{ 6, 37 } },
        .{ .name = "mlp.2.bias", .shape = &.{6} },
        .{ .name = "mlp.2.weight", .shape = &.{ 6, 6 } },
        .{ .name = "q.weight", .shape = &.{ 1, 10 } },
        .{ .name = "w.weight", .shape = &.{ 1, 4 } },
    };
    var th_hdr: std.ArrayList(u8) = .empty;
    defer th_hdr.deinit(a);
    try th_hdr.append(a, '{');
    var off: usize = 0;
    var t_off: usize = 0;
    for (specs, 0..) |sp, idx| {
        if (idx > 0) try th_hdr.append(a, ',');
        if (std.mem.eql(u8, sp.name, "T")) t_off = off;
        var bytes: usize = 4;
        for (sp.shape) |d| bytes *= d;
        try th_hdr.appendSlice(a, try std.fmt.allocPrint(a, "\"{s}\":{{\"dtype\":\"F32\",\"shape\":[", .{sp.name}));
        for (sp.shape, 0..) |d, di| {
            if (di > 0) try th_hdr.append(a, ',');
            try th_hdr.appendSlice(a, try std.fmt.allocPrint(a, "{d}", .{d}));
        }
        try th_hdr.appendSlice(a, try std.fmt.allocPrint(a, "],\"data_offsets\":[{d},{d}]}}", .{ off, off + bytes }));
        off += bytes;
    }
    try th_hdr.append(a, '}');
    const th_pay = try a.alloc(u8, off);
    defer a.free(th_pay);
    @memset(th_pay, 0);
    const slot_idx = ((0 * 5 + 4) * 4 + t_boost) * 4;
    std.mem.writeInt(u32, th_pay[t_off + slot_idx ..][0..4], @bitCast(@as(f32, 7.0)), .little);
    const fh = try dir.createFile(io, "litetree/head.safetensors", .{});
    defer fh.close(io);
    std.mem.writeInt(u64, &pfx, th_hdr.items.len, .little);
    try fh.writePositionalAll(io, &pfx, 0);
    try fh.writePositionalAll(io, th_hdr.items, 8);
    try fh.writePositionalAll(io, th_pay, 8 + th_hdr.items.len);
}

test "SoloSpec Metal native qwen27_drafts: draftFn initializes distinct asks, per-context state, and GDN rollback" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    try writeBundle(arena.allocator(), io, tmp.dir, 1);
    const root = try tmp.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(root);
    var tc = std.mem.zeroInit(q.config.Config, .{});
    tc.hidden = 4;
    tc.layers = 2;
    tc.vocab = 8;
    tc.heads = 2;
    tc.kv_heads = 1;
    tc.head_dim = 2;
    tc.k_heads = 1;
    tc.v_heads = 2;
    tc.dk = 2;
    tc.dv = 2;
    tc.conv_kernel = 3;
    tc.kinds[0] = .linear;
    tc.kinds[1] = .attention;
    var target: q.model.Model = undefined;
    target.config = tc;
    target.solospec = null;
    var ctx1_val: q.dflash.runtime_model.Context = .{
        .pending = undefined,
        .caches = &.{},
        .session = std.mem.zeroInit(@TypeOf(@as(q.dflash.runtime_model.Context, undefined).session), .{}),
        .device = undefined,
        .span = 1,
        .stride = 0,
        .held = 1,
    };
    ctx1_val.committed_end = 6;
    const ctx1: *q.dflash.runtime_model.Context = &ctx1_val;
    var sim = NativeSim.init(undefined, 0, @intFromPtr(ctx1));
    const ss_model = try q.solospec.Model.loadWithExecutor(t.allocator, io, &target, root, sim.executor());
    defer ss_model.deinit();
    sim.model = ss_model;
    ss_model.setExecutor(sim.executor());
    var runner: q.decode_round.Runner = undefined;
    runner.active = null;
    runner.kv = null;
    var offsets = [_]u32{ 5, 8 };
    runner.slots = 2;
    runner.capacity = 64;
    runner.offsets = &offsets;
    ss_model.bindRunner(&runner);
    runner.model = &target;
    var draft_holder: @import("qwen27_draft.zig").Draft = undefined;
    draft_holder.model = .{ .solospec = ss_model };
    draft_holder.generation.draft = &draft_holder.model;
    draft_holder.generation.proposer = null;
    draft_holder.generation.keep = null;
    var s0: lanes.Stream = undefined;
    s0.shared_round = true;
    s0.sampling = null;
    s0.grammar = null;
    s0.tree_over = null;
    s0.round_over = null;
    var s1: lanes.Stream = undefined;
    s1.shared_round = true;
    s1.sampling = null;
    s1.grammar = null;
    s1.tree_over = null;
    s1.round_over = null;
    var b: native.Metal = undefined;
    b.round = null;
    b.gpa = t.allocator;
    b.runner = &runner;
    b.draft = &draft_holder;
    b.pass_profile = false;
    b.window = 8;
    b.copies = false;
    b.nodes = 6;
    b.owners = @splat(null);
    b.contexts = @splat(null);
    b.trees = @splat(null);
    b.early = @splat(0);
    b.draft_slots = 2;
    b.count = 0;
    b.promote_due = false;
    b.draft_block = .{};
    b.owners[0] = &s0;
    b.owners[1] = &s1;
    b.contexts[1] = ctx1;
    ss_model.committed_end = 5;
    ctx1.committed_end = 8;
    const before0 = sim.committed[0];
    const before1 = sim.committed[1];
    const rows0 = [_]u32{0};
    const rows1 = [_]u32{ 0, 1 };
    const follow0 = [_]u32{2};
    const follow1 = [_]u32{ 5, 7 };
    const reqs = [_]lanes.backend.DraftRequest{
        .{ .stream = &s0, .start = 4, .depth = 3, .position = 6, .rows = &rows0, .follow = &follow0 },
        .{ .stream = &s1, .start = 6, .depth = 5, .position = 9, .rows = &rows1, .follow = &follow1 },
    };
    defer {
        if (b.trees[0]) |*tr| tr.deinit();
        if (b.trees[1]) |*tr| tr.deinit();
    }
    try drafts.draftFn(&b, &reqs);
    try t.expectEqual(@as(?u32, 0), (try ss_model.streamState(0)).slot);
    try t.expectEqual(@as(?u32, 1), (try ss_model.streamState(@intFromPtr(ctx1))).slot);
    // Verify BOTH asks reached the real SoloSpec runtime with their distinct pending tokens and node budgets!
    try t.expectEqual(@as(usize, 2), sim.calls);
    try t.expectEqual(@as(u32, 2), sim.observed_pending[0]);
    try t.expectEqual(@as(u32, 7), sim.observed_pending[1]);
    try t.expectEqual(@as(usize, 3), sim.observed_nodes[0]);
    try t.expectEqual(@as(usize, 5), sim.observed_nodes[1]);
    try t.expect(b.trees[0] != null and b.trees[1] != null);
    try t.expectEqual(@as(usize, 3), b.trees[0].?.tokens.len);
    try t.expectEqual(@as(usize, 5), b.trees[1].?.tokens.len);
    try t.expect(b.trees[0].?.tokens[0] != b.trees[1].?.tokens[0]);
    // Both streams' GDN recurrent matrices and conv tails rolled back cleanly (0 drift!).
    try t.expect(sim.committed[0].eql(&before0));
    try t.expect(sim.committed[1].eql(&before1));
    // Verify per-stream GDN commit isolation: Stream 0 commits verify rows, Stream 1 remains untouched.
    _ = try ss_model.stageOnePass(0, 0, 5, &.{ -1, 0 }, 1, 2);
    try t.expectError(error.DraftRowCommitForbidden, ss_model.commitAccepted(0, null, &.{ 0, 2 }, 2));
    try t.expectEqual(@as(u64, 7), try ss_model.commitAccepted(0, null, &.{ 0, 1 }, 2));
    try t.expect(sim.committed[1].eql(&before1));
    target.frame.capacity = 64;
    runner.reduce = null;
    offsets[0] = 7;
    var input: q.round_plan.Input = .{ .slot = 0, .start = 7, .capacity = 64, .ids = &.{ 2, 3 }, .parents = &.{ -1, 0 } };
    const fused_before = sim.committed[0];
    try t.expect(try q.solospec.onepass.prepare(ss_model, &input, 0));
    var round = try q.round_plan.Round.init(t.allocator, &.{input}, 3, 2, V);
    defer round.deinit();
    try q.solospec.onepass.forward(ss_model, &round);
    try t.expect(sim.committed[0].eql(&fused_before));
    const pending = ss_model.fused.?.verify_tokens[1];
    try t.expectError(error.DraftRowCommitForbidden, q.solospec.onepass.finish(ss_model, &round, &.{ 0, 2 }, pending));
    try t.expect(ss_model.guard.active);
    try q.solospec.onepass.finish(ss_model, &round, &.{ 0, 1 }, pending);
    try t.expect(ss_model.idle() and ss_model.fused == null);
    const forward_calls = sim.calls;
    var next = try ss_model.propose(pending, 3);
    defer next.deinit();
    try t.expectEqual(forward_calls, sim.calls);
    try t.expect(next.tokens.len > 0);
    const committed_before_abort = sim.committed[0];
    input = .{ .slot = 0, .start = offsets[0], .capacity = 64, .ids = &.{ 4, 5 }, .parents = &.{ -1, 0 } };
    try t.expect(try q.solospec.onepass.prepare(ss_model, &input, 0));
    b.round = try q.round_plan.Round.init(t.allocator, &.{input}, 3, 2, V);
    b.prepared_keep = null;
    b.count = 1;
    b.widths[0] = 2;
    try q.solospec.onepass.forward(ss_model, &b.round.?);
    try b.settleRound();
    try t.expect(ss_model.idle() and b.round == null and ss_model.fused == null);
    try t.expect(sim.committed[0].eql(&committed_before_abort));
}

comptime {
    if (@import("builtin").target.os.tag != .macos) {
        _ = struct {
            export fn objc_autoreleasePoolPush() callconv(.c) ?*anyopaque {
                return null;
            }
            export fn objc_autoreleasePoolPop(_: ?*anyopaque) callconv(.c) void {}
            export fn objc_retain(p: ?*anyopaque) callconv(.c) ?*anyopaque {
                return p;
            }
            export fn objc_release(_: ?*anyopaque) callconv(.c) void {}
            export fn objc_getClass(_: [*:0]const u8) callconv(.c) ?*anyopaque {
                @panic("Objective-C unavailable in host test");
            }
            export fn sel_registerName(_: [*:0]const u8) callconv(.c) ?*anyopaque {
                @panic("Objective-C unavailable in host test");
            }
            export fn objc_msgSend(_: ?*anyopaque, _: ?*anyopaque) callconv(.c) ?*anyopaque {
                @panic("Objective-C unavailable in host test");
            }
        };
    }
}
