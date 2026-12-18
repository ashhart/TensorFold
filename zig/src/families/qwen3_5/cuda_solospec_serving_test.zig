//! CUDA SoloSpecDrafter serving tests with nonzero adapter, nonzero LiteTree, and host recurrent fixtures.
const std = @import("std");
const lanes = @import("lanes");
const core = @import("core");
const bf16 = @import("bf16_round");
const E = @import("cuda_engine.zig");
const Solospec = @import("cuda_solospec.zig");
const DrafterMod = @import("cuda_solospec_drafter.zig");
const CudaTest = @import("cuda_solospec_test.zig");
const ss = core.solospec;
const t = std.testing;

const D: usize = 4;
const V: usize = 8;
const CONV_K: usize = 3;

const GdnBuf = struct {
    s: [D * D]f32 = @splat(0.0),
    conv: [CONV_K * D]f32 = @splat(0.0),
    kv_len: usize = 0,
    kv_k: [64 * D]f32 = @splat(0.0),
    kv_v: [64 * D]f32 = @splat(0.0),

    fn eqlBytes(a: *const GdnBuf, b: *const GdnBuf) bool {
        return a.kv_len == b.kv_len and
            std.mem.eql(u8, std.mem.sliceAsBytes(&a.s), std.mem.sliceAsBytes(&b.s)) and
            std.mem.eql(u8, std.mem.sliceAsBytes(&a.conv), std.mem.sliceAsBytes(&b.conv));
    }
};

const ServingSim = struct {
    state: *Solospec.State,
    embed: [V * D]f32,
    head_w: [V * D]f32,
    w_lin: [D * D]f32,
    w_att: [D * D]f32,
    streams: [2]*lanes.Stream,
    committed: [2]GdnBuf = .{ .{}, .{} },
    staged_rows: [2][ss.schedule.max_window]GdnBuf = undefined,
    staged_count: [2]usize = .{ 0, 0 },

    fn init(state: *Solospec.State, s0: *lanes.Stream, s1: *lanes.Stream) ServingSim {
        var sim: ServingSim = .{
            .state = state,
            .embed = undefined,
            .head_w = undefined,
            .w_lin = undefined,
            .w_att = undefined,
            .streams = .{ s0, s1 },
        };
        for (0..V) |tok| {
            for (0..D) |d| {
                const phase: f32 = @floatFromInt(((tok * 3 + d * 5) % 9));
                sim.embed[tok * D + d] = (phase - 4.0) * 0.25;
                sim.head_w[tok * D + d] = if ((tok % D) == d) 1.25 else -0.15 * @as(f32, @floatFromInt((tok + d) % 3));
            }
        }
        for (0..D) |r| {
            for (0..D) |c| {
                sim.w_lin[r * D + c] = if (r == c) 0.7 else 0.08 * @as(f32, @floatFromInt((r + c) % 3));
                sim.w_att[r * D + c] = if (r == c) 0.65 else -0.05 * @as(f32, @floatFromInt((r * 2 + c) % 4));
            }
        }
        return sim;
    }

    fn slotOf(self: *const ServingSim, s: *lanes.Stream) usize {
        return if (s == self.streams[0]) 0 else 1;
    }

    fn embedFn(raw: *const anyopaque, tok: u32, out: []f32) bool {
        const self: *const ServingSim = @ptrCast(@alignCast(raw));
        if (tok >= V or out.len != D) return false;
        @memcpy(out, self.embed[@as(usize, tok) * D ..][0..D]);
        return true;
    }

    fn runLayers(
        self: *ServingSim,
        slot: usize,
        ids: []const u32,
        mask: ss.schedule.HybridMask,
        apply_lora: bool,
        out_logits_bf16: [][V]u16,
        out_hidden: [][D]f32,
    ) !void {
        const n = ids.len;
        const base = self.committed[slot];
        var h: [ss.schedule.max_window][D]f32 = undefined;
        for (0..n) |r| {
            const tok = ids[r] % V;
            @memcpy(&h[r], self.embed[@as(usize, tok) * D ..][0..D]);
        }
        // Layer 0: GDN recurrent matrix S + depth-3 conv tail, computed strictly from parent row state.
        var lin_in: [ss.schedule.max_window * D]f32 = undefined;
        var lin_out: [ss.schedule.max_window * D]f32 = undefined;
        for (0..n) |r| {
            const parent = mask.rows[r].parent;
            var cur = if (parent < 0) base else self.staged_rows[slot][@intCast(parent)];
            var conv_y: [D]f32 = undefined;
            for (0..D) |d| {
                const c0 = cur.conv[0 * D + d];
                const c1 = cur.conv[1 * D + d];
                const c2 = cur.conv[2 * D + d];
                conv_y[d] = 0.5 * h[r][d] + 0.25 * c2 + 0.15 * c1 + 0.1 * c0;
                cur.conv[0 * D + d] = c1;
                cur.conv[1 * D + d] = c2;
                cur.conv[2 * D + d] = h[r][d];
            }
            for (0..D) |i| {
                for (0..D) |j| cur.s[i * D + j] = 0.85 * cur.s[i * D + j] + 0.15 * conv_y[i] * h[r][j];
            }
            var y: [D]f32 = @splat(0.0);
            for (0..D) |i| {
                for (0..D) |j| y[i] += cur.s[i * D + j] * conv_y[j];
            }
            @memcpy(lin_in[r * D ..][0..D], &y);
            for (0..D) |o| {
                var acc: f32 = 0.0;
                for (0..D) |i| acc += y[i] * self.w_lin[o * D + i];
                lin_out[r * D + o] = acc;
            }
            self.staged_rows[slot][r] = cur;
        }
        if (apply_lora and mask.draft_rows > 0) {
            if (self.state.bundle.adapter.layers[0]) |lw| {
                const part: ss.sideband.Partition = .{ .verify_rows = mask.verify_rows, .draft_rows = mask.draft_rows };
                var work_buf: [ss.schedule.max_window * 8]f32 = undefined;
                try ss.sideband.applyF32(part, lin_in[0 .. n * D], D, lw.a[0 .. lw.rank * D], lw.b[0 .. D * lw.rank], D, lw.rank, self.state.bundle.adapter.config.scale, lin_out[0 .. n * D], work_buf[0 .. part.draft_rows * lw.rank]);
            }
        }
        for (0..n) |r| {
            for (0..D) |d| h[r][d] += lin_out[r * D + d];
        }
        // Layer 1: Hybrid masked attention using exact mask.rows[r].bits + draft-only LoRA on o_proj.
        var att_in: [ss.schedule.max_window * D]f32 = undefined;
        var att_out: [ss.schedule.max_window * D]f32 = undefined;
        var k_buf: [64 * D]f32 = base.kv_k;
        var v_buf: [64 * D]f32 = base.kv_v;
        for (0..n) |r| {
            @memcpy(k_buf[(base.kv_len + r) * D ..][0..D], &h[r]);
            @memcpy(v_buf[(base.kv_len + r) * D ..][0..D], &h[r]);
            self.staged_rows[slot][r].kv_k = k_buf;
            self.staged_rows[slot][r].kv_v = v_buf;
            self.staged_rows[slot][r].kv_len = base.kv_len + r + 1;
        }
        self.staged_count[slot] = n;
        for (0..n) |r| {
            var scores: [64]f32 = undefined;
            var mx: f32 = -std.math.inf(f32);
            const total_k = base.kv_len + n;
            for (0..total_k) |tk| {
                if (tk >= base.kv_len) {
                    if (!mask.attends(r, tk - base.kv_len)) {
                        scores[tk] = -std.math.inf(f32);
                        continue;
                    }
                }
                var dot: f32 = 0.0;
                for (0..D) |d| dot += h[r][d] * k_buf[tk * D + d];
                scores[tk] = dot * 0.5;
                mx = @max(mx, scores[tk]);
            }
            var sum_w: f32 = 0.0;
            var acc_v: [D]f32 = @splat(0.0);
            for (0..total_k) |tk| {
                if (!std.math.isFinite(scores[tk])) continue;
                const w = @exp(scores[tk] - mx);
                sum_w += w;
                for (0..D) |d| acc_v[d] += w * v_buf[tk * D + d];
            }
            for (0..D) |d| att_in[r * D + d] = acc_v[d] / sum_w;
            for (0..D) |o| {
                var acc: f32 = 0.0;
                for (0..D) |i| acc += att_in[r * D + i] * self.w_att[o * D + i];
                att_out[r * D + o] = acc;
            }
        }
        if (apply_lora and mask.draft_rows > 0) {
            if (self.state.bundle.adapter.layers[1]) |lw| {
                const part: ss.sideband.Partition = .{ .verify_rows = mask.verify_rows, .draft_rows = mask.draft_rows };
                var work_buf: [ss.schedule.max_window * 8]f32 = undefined;
                try ss.sideband.applyF32(part, att_in[0 .. n * D], D, lw.a[0 .. lw.rank * D], lw.b[0 .. D * lw.rank], D, lw.rank, self.state.bundle.adapter.config.scale, att_out[0 .. n * D], work_buf[0 .. part.draft_rows * lw.rank]);
            }
        }
        for (0..n) |r| {
            for (0..D) |d| {
                h[r][d] += att_out[r * D + d];
                out_hidden[r][d] = h[r][d];
            }
            for (0..V) |tok| {
                var lg: f32 = 0.0;
                for (0..D) |d| lg += h[r][d] * self.head_w[tok * D + d];
                out_logits_bf16[r][tok] = bf16.bits(lg);
            }
        }
    }

    fn forwardDraft(
        ptr: *anyopaque,
        s: *lanes.Stream,
        draft_ids: []const u32,
        mask: ss.schedule.HybridMask,
        topk: usize,
        want_hidden: bool,
        out_ids: []u32,
        out_logits: []f32,
        out_hidden: ?[]f32,
    ) anyerror!void {
        const self: *ServingSim = @ptrCast(@alignCast(ptr));
        var logits: [ss.schedule.max_window][V]u16 = undefined;
        var hidden: [ss.schedule.max_window][D]f32 = undefined;
        try self.runLayers(self.slotOf(s), draft_ids, mask, true, logits[0..draft_ids.len], hidden[0..draft_ids.len]);
        for (0..draft_ids.len) |r| {
            try Solospec.extractTopKBf16(&logits[r], topk, out_ids[r * topk ..][0..topk], out_logits[r * topk ..][0..topk]);
            if (want_hidden) if (out_hidden) |hb| @memcpy(hb[r * D ..][0..D], &hidden[r]);
        }
    }

    fn forwardOnePass(
        ptr: *anyopaque,
        s: *lanes.Stream,
        verify_ids: []const u32,
        draft_ids: []const u32,
        mask: ss.schedule.HybridMask,
        topk: usize,
        want_hidden: bool,
        out_verify_tokens: []u32,
        out_ids: []u32,
        out_logits: []f32,
        out_hidden: ?[]f32,
    ) anyerror!void {
        const self: *ServingSim = @ptrCast(@alignCast(ptr));
        var all_ids: [ss.schedule.max_window]u32 = undefined;
        @memcpy(all_ids[0..verify_ids.len], verify_ids);
        @memcpy(all_ids[verify_ids.len .. verify_ids.len + draft_ids.len], draft_ids);
        const total = verify_ids.len + draft_ids.len;
        var logits: [ss.schedule.max_window][V]u16 = undefined;
        var hidden: [ss.schedule.max_window][D]f32 = undefined;
        try self.runLayers(self.slotOf(s), all_ids[0..total], mask, true, logits[0..total], hidden[0..total]);
        for (0..verify_ids.len) |vr| {
            var id1: [1]u32 = undefined;
            var lg1: [1]f32 = undefined;
            try Solospec.extractTopKBf16(&logits[vr], 1, &id1, &lg1);
            out_verify_tokens[vr] = id1[0];
        }
        for (0..draft_ids.len) |dr_i| {
            try Solospec.extractTopKBf16(
                &logits[verify_ids.len + dr_i],
                topk,
                out_ids[dr_i * topk ..][0..topk],
                out_logits[dr_i * topk ..][0..topk],
            );
            if (want_hidden) if (out_hidden) |hb| @memcpy(hb[dr_i * D ..][0..D], &hidden[verify_ids.len + dr_i]);
        }
    }

    fn commitOrRollback(ptr: *anyopaque, s: *lanes.Stream, accepted_rows: []const u32) anyerror!void {
        const self: *ServingSim = @ptrCast(@alignCast(ptr));
        const slot = self.slotOf(s);
        if (accepted_rows.len == 0) {
            self.staged_count[slot] = 0;
            return;
        }
        const last_row = accepted_rows[accepted_rows.len - 1];
        self.committed[slot] = self.staged_rows[slot][last_row];
        self.staged_count[slot] = 0;
    }

    fn executor(self: *ServingSim) DrafterMod.RuntimeExecutor {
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

fn causalMask(parents: []const i32) ss.schedule.HybridMask {
    var m: ss.schedule.HybridMask = .{ .verify_rows = parents.len, .draft_rows = 0, .anchor_row = 0 };
    for (parents, 0..) |p, r| {
        const bit: u64 = @as(u64, 1) << @intCast(r);
        m.rows[r] = if (p < 0) .{ .bits = bit, .depth = 0, .parent = p } else .{ .bits = m.rows[@intCast(p)].bits | bit, .depth = m.rows[@intCast(p)].depth + 1, .parent = p };
    }
    return m;
}

fn writeNonzeroTreeHead(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, t_boost_tok: usize) !void {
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
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    try hdr.append(a, '{');
    var off: usize = 0;
    var t_off: usize = 0;
    for (specs, 0..) |sp, idx| {
        if (idx > 0) try hdr.append(a, ',');
        if (std.mem.eql(u8, sp.name, "T")) t_off = off;
        var bytes: usize = 4;
        for (sp.shape) |d| bytes *= d;
        try hdr.appendSlice(a, try std.fmt.allocPrint(a, "\"{s}\":{{\"dtype\":\"F32\",\"shape\":[", .{sp.name}));
        for (sp.shape, 0..) |d, di| {
            if (di > 0) try hdr.append(a, ',');
            try hdr.appendSlice(a, try std.fmt.allocPrint(a, "{d}", .{d}));
        }
        try hdr.appendSlice(a, try std.fmt.allocPrint(a, "],\"data_offsets\":[{d},{d}]}}", .{ off, off + bytes }));
        off += bytes;
    }
    try hdr.append(a, '}');
    const payload = try a.alloc(u8, off);
    defer a.free(payload);
    @memset(payload, 0);
    // Boost rank `t_boost_tok` at row 0 (root parent slot = K = 4) inside T [8, 5, 4].
    const slot_idx = ((0 * 5 + 4) * 4 + t_boost_tok) * 4;
    std.mem.writeInt(u32, payload[t_off + slot_idx ..][0..4], @bitCast(@as(f32, 8.0)), .little);
    const f = try dir.createFile(io, "litetree/head.safetensors", .{});
    defer f.close(io);
    var pfx: [8]u8 = undefined;
    std.mem.writeInt(u64, &pfx, hdr.items.len, .little);
    try f.writePositionalAll(io, &pfx, 0);
    try f.writePositionalAll(io, hdr.items, 8);
    try f.writePositionalAll(io, payload, 8 + hdr.items.len);
}

test "SoloSpec CUDA serving: nonzero adapter + LiteTree steer drafter, 0-ULP verify, multi-stream GDN isolation" {
    const io = t.io;
    var tmp_a = t.tmpDir(.{});
    defer tmp_a.cleanup();
    var tmp_b = t.tmpDir(.{});
    defer tmp_b.cleanup();
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var g = CudaTest.makeTinyGeometry();
    g.k_heads = 1;
    g.v_heads = 1;
    g.q_heads = 1;
    g.kv_heads = 1;
    // Match tiny 4-wide simulator by setting specs directly via custom adapter header matching 4x4 dims.
    const cfg_json = "{\"peft_type\":\"LORA\",\"r\":2,\"lora_alpha\":4,\"bias\":\"none\",\"target_modules\":[\"o_proj\",\"out_proj\"]}";
    try tmp_a.dir.writeFile(io, .{ .sub_path = "adapter_config.json", .data = cfg_json });
    try tmp_b.dir.writeFile(io, .{ .sub_path = "adapter_config.json", .data = cfg_json });
    try CudaTest.writeTinyAdapter(t.allocator, io, tmp_a.dir, g, 0.35, 0.45);
    try CudaTest.writeTinyAdapter(t.allocator, io, tmp_b.dir, g, 0.35, 0.45);
    try writeNonzeroTreeHead(arena.allocator(), io, tmp_a.dir, 0);
    try writeNonzeroTreeHead(arena.allocator(), io, tmp_b.dir, 2);
    const root_a = try tmp_a.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(root_a);
    const root_b = try tmp_b.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(root_b);
    const drv = CudaTest.makeMockDriver();
    var eng: E.Engine = undefined;
    eng.d = &drv;
    eng.g = g;
    eng.stream = .{ .d = &drv, .handle = null };
    var mock_img: [64]u8 align(16) = @splat(0x55);
    const d_a = try DrafterMod.SoloSpecDrafter.initWithImage(t.allocator, io, &eng, root_a, &mock_img);
    defer d_a.deinit();
    const d_b = try DrafterMod.SoloSpecDrafter.initWithImage(t.allocator, io, &eng, root_b, &mock_img);
    defer d_b.deinit();
    // Override layer dims in-memory to 4x4 matching the 4-wide serving sim while keeping loaded nonzero weights.
    for (d_a.state.bundle.adapter.layers) |*opt| if (opt.*) |*lw| {
        lw.in_dim = D;
        lw.out_dim = D;
    };
    for (d_b.state.bundle.adapter.layers) |*opt| if (opt.*) |*lw| {
        lw.in_dim = D;
        lw.out_dim = D;
    };
    var s0: lanes.Stream = undefined;
    var s1: lanes.Stream = undefined;
    var sim_a = ServingSim.init(d_a.state, &s0, &s1);
    var sim_b = ServingSim.init(d_b.state, &s0, &s1);
    var sim_ref = ServingSim.init(d_a.state, &s0, &s1);
    d_a.setExecutor(sim_a.executor());
    d_b.setExecutor(sim_b.executor());
    const dr_a = d_a.drafter();
    const dr_b = d_b.drafter();
    try dr_a.vtable.open(dr_a.ptr, &s0);
    try dr_a.vtable.open(dr_a.ptr, &s1);
    try dr_b.vtable.open(dr_b.ptr, &s0);
    // 1. Serving vtable hold -> tree depends on input AND nonzero loaded LiteTree head (T boost rank 0 vs rank 2).
    const before_s0 = sim_a.committed[0];
    try dr_a.vtable.hold(dr_a.ptr, &.{.{ .stream = &s0, .pending = 1, .depth = 4, .position = 1 }});
    try dr_b.vtable.hold(dr_b.ptr, &.{.{ .stream = &s0, .pending = 1, .depth = 4, .position = 1 }});
    try t.expect(sim_a.committed[0].eqlBytes(&before_s0));
    const tree_a = (try dr_a.vtable.tree.?(dr_a.ptr, &s0, t.allocator)).?;
    defer {
        if (tree_a.tokens) |tk| t.allocator.free(tk);
        if (tree_a.parents) |p| t.allocator.free(p);
    }
    const tree_b = (try dr_b.vtable.tree.?(dr_b.ptr, &s0, t.allocator)).?;
    defer {
        if (tree_b.tokens) |tk| t.allocator.free(tk);
        if (tree_b.parents) |p| t.allocator.free(p);
    }
    try t.expect(tree_a.tokens.?[0] != tree_b.tokens.?[0]);
    try dr_a.vtable.hold(dr_a.ptr, &.{.{ .stream = &s1, .pending = 6, .depth = 4, .position = 1 }});
    const tree_s1 = (try dr_a.vtable.tree.?(dr_a.ptr, &s1, t.allocator)).?;
    defer {
        if (tree_s1.tokens) |tk| t.allocator.free(tk);
        if (tree_s1.parents) |p| t.allocator.free(p);
    }
    var input_changed_tree = false;
    for (0..V) |token| {
        try dr_a.vtable.hold(dr_a.ptr, &.{.{ .stream = &s1, .pending = @intCast(token), .depth = 4, .position = 1 }});
        const changed = (try dr_a.vtable.tree.?(dr_a.ptr, &s1, t.allocator)).?;
        defer {
            if (changed.tokens) |tokens| t.allocator.free(tokens);
            if (changed.parents) |parents| t.allocator.free(parents);
        }
        if (!std.mem.eql(u32, changed.tokens.?, tree_a.tokens.?)) {
            input_changed_tree = true;
            break;
        }
    }
    try t.expect(input_changed_tree);
    // 2. Multi-stream One-Pass 0-ULP verify parity and byte-exact GDN commit/partial-reject isolation.
    const verify_s0 = [_]u32{ 1, 3, 5 };
    const parents_s0 = [_]i32{ -1, 0, 1 };
    var fused_toks0: [3]u32 = undefined;
    // Planted negative control: draft row 3 cannot commit!
    try t.expectError(
        error.DraftRowCommitForbidden,
        d_a.runOnePassRound(&s0, &verify_s0, &parents_s0, 2, 3, &.{ 0, 1, 3 }, &fused_toks0),
    );
    try t.expect(sim_a.committed[0].eqlBytes(&before_s0));
    // Partial acceptance on Stream 0 (rows 0, 1 accepted; row 2 rejected; draft rows 3..5 discarded).
    _ = try d_a.runOnePassRound(&s0, &verify_s0, &parents_s0, 2, 3, &.{ 0, 1 }, &fused_toks0);
    // Undrafted baseline on Stream 0 committing exact same accepted prefix {1, 3}.
    var ref_logits0: [2][V]u16 = undefined;
    var ref_hid0: [2][D]f32 = undefined;
    const ref_mask0 = causalMask(&.{ -1, 0 });
    try sim_ref.runLayers(0, verify_s0[0..2], ref_mask0, false, &ref_logits0, &ref_hid0);
    try ServingSim.commitOrRollback(&sim_ref, &s0, &.{ 0, 1 });
    try t.expect(sim_a.committed[0].eqlBytes(&sim_ref.committed[0]));
    // Full acceptance on Stream 1 (rows 0, 1, 2 accepted) while Stream 0 remains completely untouched.
    const verify_s1 = [_]u32{ 6, 2, 4 };
    var fused_toks1: [3]u32 = undefined;
    _ = try d_a.runOnePassRound(&s1, &verify_s1, &parents_s0, 2, 3, &.{ 0, 1, 2 }, &fused_toks1);
    var ref_logits1: [3][V]u16 = undefined;
    var ref_hid1: [3][D]f32 = undefined;
    const ref_mask1 = causalMask(&parents_s0);
    try sim_ref.runLayers(1, &verify_s1, ref_mask1, false, &ref_logits1, &ref_hid1);
    try ServingSim.commitOrRollback(&sim_ref, &s1, &.{ 0, 1, 2 });
    try t.expect(sim_a.committed[1].eqlBytes(&sim_ref.committed[1]));
    try t.expect(sim_a.committed[0].eqlBytes(&sim_ref.committed[0]));
    // Subsequent decode turn on Stream 0 after partial rejection matches baseline 0-ULP!
    var next_tok0: [1]u32 = undefined;
    _ = try d_a.runOnePassRound(&s0, &.{7}, &.{-1}, 0, 2, &.{0}, &next_tok0);
    var ref_next_lg: [1][V]u16 = undefined;
    var ref_next_h: [1][D]f32 = undefined;
    const ref_m_next = causalMask(&.{-1});
    try sim_ref.runLayers(0, &.{7}, ref_m_next, false, &ref_next_lg, &ref_next_h);
    try ServingSim.commitOrRollback(&sim_ref, &s0, &.{0});
    var ref_top: [1]u32 = undefined;
    var ref_val: [1]f32 = undefined;
    try Solospec.extractTopKBf16(&ref_next_lg[0], 1, &ref_top, &ref_val);
    try t.expectEqual(ref_top[0], next_tok0[0]);
    try t.expect(sim_a.committed[0].eqlBytes(&sim_ref.committed[0]));
    eng.round = null;
    eng.window_rows = 16;
    eng.verify_rows = 64;
    sim_a.committed[0] = .{};
    var cache: E.Cache = undefined;
    cache.len = 0;
    cache.cap = 64;
    cache.tap = null;
    eng.n_taps = 0;
    const Lookup = struct {
        fn get(ptr: *anyopaque, _: *lanes.Stream) ?*E.Cache {
            return @ptrCast(@alignCast(ptr));
        }
    };
    d_a.bindCacheLookup(&cache, Lookup.get);
    var host: @import("cuda_native.zig").Lanes = undefined;
    host.e = &eng;
    host.gpa = t.allocator;
    host.io = io;
    host.timing_on = false;
    host.trace = null;
    host.ring = null;
    host.draft = null;
    host.mtp = null;
    host.solospec = null;
    host.record = .{};
    host.readout = .{};
    host.caches = .empty;
    defer host.caches.deinit(t.allocator);
    try host.caches.put(t.allocator, &s0, &cache);
    const saved_eng_solospec = eng.solospec;
    eng.solospec = null;
    try t.expectError(error.NoTaps, host.backend().features(&s0, &.{}, 0, 2));
    eng.solospec = saved_eng_solospec;
    try t.expectError(error.NoTaps, host.backend().features(&s0, &.{}, 0, 2));
    host.solospec = d_a;
    eng.solospec = null;
    try t.expectError(error.NoTaps, host.backend().features(&s0, &.{}, 0, 2));
    eng.solospec = saved_eng_solospec;
    const empty_features = try host.backend().features(&s0, &.{}, 0, 2);
    try t.expectEqual(@as(u32, 0), empty_features.row_bytes);
    try t.expectEqual(@as(u32, 2), empty_features.rows);
    var sampled: [3]u32 = undefined;
    var checked: [2]u32 = undefined;
    const window: lanes.backend.Window = .{ .stream = &s0, .pending = 1, .held = 0, .tokens = &.{ 2, 3 }, .parents = &.{ -1, 0, 1 }, .positions = &.{ 1, 2, 3 } };
    var verified = [_]lanes.backend.Verified{.{ .sampled = &sampled, .drafts = &checked }};
    try host.backend().verify(&.{window}, &verified);
    try t.expect(d_a.fused != null and d_a.state.guard.active);
    const accepted = [_]u32{ 0, 1, 2 };
    try dr_a.vtable.absorb(dr_a.ptr, &.{.{ .stream = &s0, .start = 0, .follow = &sampled, .rows = &accepted, .features = .{ .buffer = 0, .rows = 0, .row_bytes = 0, .space = .host, .dtype = .bf16 }, .prompt = false, .propose = true, .offered = 2 }});
    try t.expect(d_a.fused == null and !d_a.state.guard.active);
    try t.expect(d_a.streams.getPtr(&s0).?.has_held);
    const saved = sim_a.staged_count[0];
    try dr_a.vtable.hold(dr_a.ptr, &.{.{ .stream = &s0, .pending = sampled[2], .depth = 3, .position = 4 }});
    try t.expectEqual(saved, sim_a.staged_count[0]);
    try t.expect(d_a.streams.getPtr(&s0).?.held.len <= 3);
}
