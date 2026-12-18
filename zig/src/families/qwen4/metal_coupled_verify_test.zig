//! Host oracle, ABI, shader inventory and recording Metal drawer tests for coupled sampled verification.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const L = @import("core").lanes;
const coupled = @import("metal_coupled_verify.zig");
const host = @import("metal_coupled_contract_test.zig");

fn syntheticLogits(buf: []u16, step: u64, prev: u32, vocab: usize) void {
    const base = coupled.keyBase(0x9182736455667788, prev, @intCast(step));
    for (0..vocab) |i| {
        const bits = coupled.mix64(base ^ @as(u64, @intCast(i)));
        const raw: i32 = @as(i32, @intCast(bits & 0x3FF)) - 512;
        const val: f32 = @as(f32, @floatFromInt(raw)) * 0.015625;
        buf[i] = coupled.f32ToBf16(val);
    }
}

fn plainStep(
    vocab: usize,
    history: []const u32,
    prompt_len: usize,
    fed: u32,
    abs_pos: u32,
    stream_id: u64,
    sampling: ?L.Sampling,
    pen: L.Penalties,
) !u32 {
    const logits = try a.alloc(u16, vocab);
    defer a.free(logits);
    syntheticLogits(logits, abs_pos, fed, vocab);
    var stream: L.Stream = undefined;
    stream.context = .fromOwnedSlice(@constCast(history));
    stream.prompt_len = prompt_len;
    stream.penalties = pen;
    var staged: coupled.StagedPenalties = .{};
    defer staged.deinit(a);
    try staged.stageOne(a, &stream, history.len, fed, 0);
    coupled.applyPenaltiesBf16(logits, vocab, staged.slice());
    const cfg = coupled.RowParams.fromSampling(sampling, stream_id, abs_pos);
    return coupled.sampleRowOracle(a, logits, cfg);
}

fn verifyRound(
    vocab: usize,
    history: []const u32,
    prompt_len: usize,
    pending: u32,
    drafts: []const u32,
    first_pos: u32,
    stream_id: u64,
    sampling: ?L.Sampling,
    pen: L.Penalties,
) !coupled.VerifyResult {
    const rows = 1 + drafts.len;
    const logits = try a.alloc(u16, rows * vocab);
    defer a.free(logits);
    var positions: [coupled.max_window_tokens]u64 = undefined;
    for (0..rows) |r| {
        const fed = if (r == 0) pending else drafts[r - 1];
        positions[r] = first_pos + @as(u64, @intCast(r));
        syntheticLogits(logits[r * vocab ..][0..vocab], positions[r], fed, vocab);
    }
    var stream: L.Stream = undefined;
    stream.context = .fromOwnedSlice(@constCast(history));
    stream.prompt_len = prompt_len;
    stream.penalties = pen;
    const win: L.backend.Window = .{
        .stream = &stream,
        .pending = pending,
        .held = 0,
        .tokens = drafts,
        .parents = null,
        .positions = positions[0..rows],
    };
    var staged: coupled.StagedPenalties = .{};
    defer staged.deinit(a);
    try staged.stageWindow(a, win, drafts, 0);
    coupled.applyPenaltiesBf16(logits, vocab, staged.slice());
    var sampled: [coupled.max_window_tokens]u32 = @splat(0);
    for (0..rows) |r| {
        const cfg = coupled.RowParams.fromSampling(sampling, stream_id, @intCast(positions[r]));
        sampled[r] = try coupled.sampleRowOracle(a, logits[r * vocab ..][0..vocab], cfg);
    }
    return coupled.acceptWindowOracle(sampled[0..rows], drafts, @intCast(vocab));
}

test "Qwen4 coupled verify: shader audit, kernel names, ABI sizes and stream-0 uniform parity" {
    try @import("metal_control.zig").audit(coupled.source);
    try t.expect(std.mem.indexOf(u8, coupled.source, coupled.kernel_penalties) != null);
    try t.expect(std.mem.indexOf(u8, coupled.source, coupled.kernel_sample) != null);
    try t.expect(std.mem.indexOf(u8, coupled.source, coupled.kernel_accept) != null);
    try t.expectEqual(@as(usize, 32), @sizeOf(coupled.PenaltyEntry));
    try t.expectEqual(@as(usize, 48), @sizeOf(coupled.RowParams));
    try t.expectEqual(@as(usize, 16), @sizeOf(coupled.VerifyWindow));
    try t.expectEqual(@as(usize, 80), @sizeOf(coupled.VerifyResult));
    for ([_]u64{ 0, 7, 0x0123_4567_89ab_cdef }) |seed| {
        for ([_]u32{ 1, 17, 1024 }) |pos| {
            for ([_]u32{ 0, 5, 319 }) |tok| {
                const u_val = coupled.uniform24(seed, 0, pos, tok);
                try t.expectEqual(L.gpu_full.raceUniform(seed, pos, tok), u_val);
                try t.expect(u_val > 0.0 and u_val < 1.0);
            }
        }
    }
}

test "Qwen4 coupled verify: plain vs multi-row drafted bit-exactness across T, top-k, top-p, min-p and penalties" {
    const vocab: usize = 320;
    const Case = struct {
        sampling: ?L.Sampling,
        pen: L.Penalties,
        stream_id: u64,
        start_pos: u32,
    };
    const cases = [_]Case{
        .{ .sampling = null, .pen = .{}, .stream_id = 0, .start_pos = 12 },
        .{ .sampling = .{ .seed = 7, .temperature = 0.0, .top_k = 0, .top_p = 1.0 }, .pen = .{ .presence = 0.8, .frequency = 0.2, .repetition = 1.25 }, .stream_id = 0, .start_pos = 16 },
        .{ .sampling = .{ .seed = 19, .temperature = 0.7, .top_k = 20, .top_p = 0.9, .min_p = 0.05 }, .pen = .{ .presence = 0.5, .frequency = 0.25, .repetition = 1.15 }, .stream_id = 0, .start_pos = 24 },
        .{ .sampling = .{ .seed = 0x1234_5678_9abc_def0, .temperature = 1.0, .top_k = 0, .top_p = 0.9, .min_p = 0.0 }, .pen = .{ .presence = 0.0, .frequency = 0.3, .repetition = 1.3 }, .stream_id = 42, .start_pos = 1024 },
        .{ .sampling = .{ .seed = 99, .temperature = 1.0, .top_k = 1, .top_p = 1.0, .min_p = 0.0 }, .pen = .{ .repetition = 1.2 }, .stream_id = 7, .start_pos = 512 },
        .{ .sampling = .{ .seed = 404, .temperature = 0.7, .top_k = 64, .top_p = 1.0, .min_p = 0.0 }, .pen = .{}, .stream_id = 3, .start_pos = 2048 },
    };
    for (cases) |c| {
        var plain_hist: std.ArrayList(u32) = .empty;
        defer plain_hist.deinit(a);
        const prompt_len: usize = 4;
        for (0..c.start_pos - 1) |k| try plain_hist.append(a, @intCast((k * 13 + 3) % vocab));
        var plain_out: [12]u32 = undefined;
        var pending: u32 = 11;
        for (0..plain_out.len) |step| {
            const abs_pos: u32 = c.start_pos + @as(u32, @intCast(step));
            const tok = try plainStep(vocab, plain_hist.items, prompt_len, pending, abs_pos, c.stream_id, c.sampling, c.pen);
            plain_out[step] = tok;
            try plain_hist.append(a, pending);
            pending = tok;
        }
        var spec_hist: std.ArrayList(u32) = .empty;
        defer spec_hist.deinit(a);
        for (0..c.start_pos - 1) |k| try spec_hist.append(a, @intCast((k * 13 + 3) % vocab));
        var spec_out: [12]u32 = undefined;
        var emitted: usize = 0;
        var spec_pending: u32 = 11;
        var round: usize = 0;
        while (emitted < spec_out.len) : (round += 1) {
            const rem = spec_out.len - emitted;
            const d_count = @min(@as(usize, 4), rem - 1);
            var drafts: [4]u32 = undefined;
            for (0..d_count) |k| {
                // Exercise accept-all (round 0), reject-middle (round 1), reject-first (round 2).
                drafts[k] = switch (round % 3) {
                    0 => plain_out[emitted + k],
                    1 => if (k < d_count / 2) plain_out[emitted + k] else (plain_out[emitted + k] + 1) % @as(u32, @intCast(vocab)),
                    else => (plain_out[emitted + k] + 3) % @as(u32, @intCast(vocab)),
                };
            }
            const first_pos: u32 = c.start_pos + @as(u32, @intCast(emitted));
            const res = try verifyRound(vocab, spec_hist.items, prompt_len, spec_pending, drafts[0..d_count], first_pos, c.stream_id, c.sampling, c.pen);
            try t.expectEqual(@as(u32, 0), res.status);
            try t.expectEqual(res.accepted_count + 1, res.committed_count);
            try t.expectEqual(res.committed_tokens[res.accepted_count], res.bonus_token);
            if (round % 3 == 0) try t.expectEqual(@as(u32, @intCast(d_count)), res.accepted_count);
            if (round % 3 == 2 and d_count > 0) try t.expectEqual(@as(u32, 0), res.accepted_count);
            for (0..res.committed_count) |k| {
                if (emitted < spec_out.len) {
                    spec_out[emitted] = res.committed_tokens[k];
                    try spec_hist.append(a, spec_pending);
                    spec_pending = res.committed_tokens[k];
                    emitted += 1;
                }
            }
        }
        try t.expectEqualSlices(u32, &plain_out, &spec_out);
    }
}

test "Qwen4 coupled verify: nucleus extension past 256, repetition sign rule, stream isolation and NaN fail-closed" {
    const vocab: usize = 400;
    const flat = try a.alloc(u16, vocab);
    defer a.free(flat);
    for (flat, 0..) |*w, i| w.* = coupled.f32ToBf16(1.0 - @as(f32, @floatFromInt(i)) * 0.0005);
    const cfg_s0 = coupled.RowParams.fromRule(777, 0, 64, 1.0, 0, 0.9, 0.0);
    const cfg_s1 = coupled.RowParams.fromRule(777, 1, 64, 1.0, 0, 0.9, 0.0);
    const cfg_pos = coupled.RowParams.fromRule(777, 0, 65, 1.0, 0, 0.9, 0.0);
    const tok_a = try coupled.sampleRowOracle(a, flat, cfg_s0);
    const tok_b = try coupled.sampleRowOracle(a, flat, cfg_s0);
    try t.expectEqual(tok_a, tok_b);
    var stream_diff: usize = 0;
    var pos_diff: usize = 0;
    for (0..16) |k| {
        const s0 = try coupled.sampleRowOracle(a, flat, coupled.RowParams.fromRule(100 + k, 0, 64, 1.0, 0, 0.9, 0.0));
        const s1 = try coupled.sampleRowOracle(a, flat, coupled.RowParams.fromRule(100 + k, 1, 64, 1.0, 0, 0.9, 0.0));
        const p1 = try coupled.sampleRowOracle(a, flat, coupled.RowParams.fromRule(100 + k, 0, 65, 1.0, 0, 0.9, 0.0));
        if (s0 != s1) stream_diff += 1;
        if (s0 != p1) pos_diff += 1;
    }
    try t.expect(stream_diff > 0 and pos_diff > 0);
    _ = try coupled.sampleRowOracle(a, flat, cfg_s1);
    _ = try coupled.sampleRowOracle(a, flat, cfg_pos);
    const pos_w = coupled.f32ToBf16(2.0);
    const neg_w = coupled.f32ToBf16(-2.0);
    const inf_w: u16 = 0xff80;
    const rep_e: coupled.PenaltyEntry = .{ .row = 0, .tok = 0, .count = 2, .presence = 0.5, .frequency = 0.25, .repetition = 2.0 };
    try t.expectEqual(coupled.f32ToBf16(0.0), coupled.applyPenaltyWord(pos_w, rep_e));
    try t.expectEqual(coupled.f32ToBf16(-5.0), coupled.applyPenaltyWord(neg_w, rep_e));
    try t.expectEqual(inf_w, coupled.applyPenaltyWord(inf_w, rep_e));
    flat[7] = 0x7fc0;
    const nan_tok = try coupled.sampleRowOracle(a, flat, cfg_s0);
    try t.expectEqual(coupled.nan_sentinel, nan_tok);
    const nan_res = coupled.acceptWindowOracle(&.{ nan_tok, 1 }, &.{1}, @intCast(vocab));
    try t.expectEqual(@as(u32, 1), nan_res.status);
    const many_drafts: [coupled.max_window_tokens]u32 = @splat(0);
    const bad_win = coupled.acceptWindowOracle(&.{ 0, 1 }, &many_drafts, @intCast(vocab));
    try t.expectEqual(@as(u32, 2), bad_win.status);
}

const Rec = struct {
    pub const Size = struct {
        width: usize,
        height: usize = 1,
        depth: usize = 1,
        pub fn of(x: usize, y: usize, z: usize) @This() {
            return .{ .width = x, .height = y, .depth = z };
        }
    };
    pub const Buffer = struct {
        bytes: []align(16) u8,
        pub fn deviceId(_: @This()) usize {
            return 1;
        }
        pub fn length(b: @This()) usize {
            return b.bytes.len;
        }
        pub fn contents(b: @This()) [*]u8 {
            return b.bytes.ptr;
        }
    };
    pub const Device = struct { id: usize = 1 };
    pub const CompileOptions = struct {
        pub fn mlx() @This() {
            return .{};
        }
    };
    var pipes: usize = 0;
    var fail_name: ?[]const u8 = null;
    var selected: []const u8 = "";
    var views: [8]struct { b: Buffer, off: usize } = undefined;
    var inline_bytes: [8][4096]u8 = undefined;
    var coupled_dispatches: usize = 0;
    var launches: [16]coupled.Launch = undefined;
    var refused: usize = 0;
    fn launch(kernel: []const u8, groups: bool, grid: Size, tg: Size, count: usize, need: []const [2]usize) void {
        const l: coupled.Launch = .{
            .kernel = kernel,
            .groups = groups,
            .grid = .{ grid.width, grid.height, grid.depth },
            .tg = .{ tg.width, tg.height, tg.depth },
        };
        launches[coupled_dispatches] = l;
        coupled_dispatches += 1;
        coupled.checkLaunch(l, count) catch {
            refused += 1;
        };
        for (need) |n| refused += @intFromBool(views[n[0]].off + n[1] > views[n[0]].b.bytes.len);
    }
    pub const Library = struct {
        text: []const u8,
        pub fn fromSource(_: Device, text: []const u8, _: CompileOptions) !@This() {
            return .{ .text = text };
        }
        pub fn deinit(_: @This()) void {}
    };
    pub const Pipeline = struct {
        name: []const u8,
        pub fn init(_: Device, lib: Library, name: []const u8, _: bool) !@This() {
            if (fail_name) |f| if (std.mem.eql(u8, f, name)) return error.PlantedCoupledPipeline;
            try t.expect(std.mem.indexOf(u8, lib.text, name) != null);
            pipes += 1;
            return .{ .name = name };
        }
        pub fn maxThreads(p: @This()) usize {
            return coupled.maxThreads(p.name) orelse if (std.mem.eql(u8, p.name, "tf_grammar_mask")) 256 else 1024;
        }
        pub fn simdWidth(_: @This()) usize {
            return 32;
        }
        pub fn deinit(_: @This()) void {
            pipes -= 1;
        }
    };
    pub const Encoder = struct {
        pub fn setPipeline(_: @This(), pipe: Pipeline) void {
            selected = pipe.name;
        }
        pub fn setBuffer(_: @This(), buffer: Buffer, off: usize, i: usize) void {
            views[i] = .{ .b = buffer, .off = off };
        }
        pub fn setBytes(_: @This(), bytes: []const u8, i: usize) void {
            @memcpy(inline_bytes[i][0..bytes.len], bytes);
        }
        pub fn dispatchThreads(_: @This(), grid: Size, tg: Size) void {
            if (std.mem.eql(u8, selected, coupled.kernel_penalties)) {
                const dims = std.mem.bytesToValue([2]u32, inline_bytes[2][0..8]);
                launch(selected, false, grid, tg, dims[1], &.{.{ 1, dims[1] * @sizeOf(coupled.PenaltyEntry) }});
                const logits: [*]u16 = @ptrCast(@alignCast(views[0].b.bytes[views[0].off..].ptr));
                const entries = views[1].b.bytes[views[1].off..].ptr;
                const threads: c_uint = @intCast(grid.width);
                std.debug.assert(host.tf_q4cv_penalties(0, logits, entries, dims[0], dims[1], threads) == 0);
            } else if (std.mem.eql(u8, selected, "tf_grammar_mask")) {
                const dims = std.mem.bytesToValue([4]u32, inline_bytes[2][0..16]);
                const vocab = dims[0];
                const words = dims[1];
                const rows = dims[2];
                const logits: []u16 = @alignCast(std.mem.bytesAsSlice(u16, views[0].b.bytes[views[0].off..]));
                const mask: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, views[1].b.bytes[views[1].off .. views[1].off + rows * words * 4]));
                for (0..rows) |r| {
                    for (0..vocab) |col| {
                        const bit = (mask[r * words + col / 32] >> @intCast(col % 32)) & 1;
                        if (bit == 0) logits[r * vocab + col] = 0xff80;
                    }
                }
            } else {
                std.debug.assert(grid.width > 0);
            }
        }
        pub fn dispatchGroups(_: @This(), grid: Size, tg: Size) void {
            const n = grid.width;
            const groups: c_uint = @intCast(n);
            const width: c_uint = @intCast(tg.width);
            if (std.mem.eql(u8, selected, coupled.kernel_sample)) {
                const vocab = std.mem.bytesToValue(u32, inline_bytes[3][0..4]);
                const need = [_][2]usize{
                    .{ 0, n * vocab * 2 },
                    .{ 1, n * @sizeOf(coupled.RowParams) },
                    .{ 2, n * 4 },
                };
                launch(selected, true, grid, tg, n, &need);
                const logits: [*]const u16 = @ptrCast(@alignCast(views[0].b.bytes[views[0].off..].ptr));
                const out: [*]u32 = @ptrCast(@alignCast(views[2].b.bytes[views[2].off..].ptr));
                const rows = views[1].b.bytes[views[1].off..].ptr;
                std.debug.assert(host.tf_q4cv_sample(0, logits, rows, out, vocab, groups, width) == 0);
            } else if (std.mem.eql(u8, selected, coupled.kernel_accept)) {
                const vocab = std.mem.bytesToValue(u32, inline_bytes[4][0..4]);
                const need = [_][2]usize{
                    .{ 2, n * @sizeOf(coupled.VerifyWindow) },
                    .{ 3, n * @sizeOf(coupled.VerifyResult) },
                };
                launch(selected, true, grid, tg, n, &need);
                const sampled: [*]const u32 = @ptrCast(@alignCast(views[0].b.bytes[views[0].off..].ptr));
                const drafts: [*]const u32 = @ptrCast(@alignCast(views[1].b.bytes[views[1].off..].ptr));
                const wins = views[2].b.bytes[views[2].off..].ptr;
                const res = views[3].b.bytes[views[3].off..].ptr;
                std.debug.assert(host.tf_q4cv_accept(0, sampled, drafts, wins, res, vocab, groups, width) == 0);
            }
        }
        pub fn barrier(_: @This()) void {}
    };
    pub const Session = struct {
        pub fn encoder(_: *@This()) !Encoder {
            return .{};
        }
    };
};

const RecBackend = struct {
    pub const Buffer = Rec.Buffer;
    device: Rec.Device = .{},
    commands: ?*Rec.Session,
    held: usize = 0,
    pub fn allocate(b: *@This(), n: usize) !Buffer {
        b.held += n;
        return .{ .bytes = try a.alignedAlloc(u8, .@"16", n) };
    }
    pub fn release(b: *@This(), x: Buffer) void {
        b.held -= x.bytes.len;
        a.free(x.bytes);
    }
    pub fn write(_: *@This(), x: Buffer, off: usize, bytes: []const u8) !void {
        @memcpy(x.bytes[off..][0..bytes.len], bytes);
    }
    pub fn drain(_: *@This()) !void {}
};

test "Qwen4 coupled verify drawer: default off untouched, opt-in dispatches coupled verify and cleans up on error" {
    const D = @import("metal_draw.zig").Drawer(Rec, L, RecBackend);
    var session: Rec.Session = .{};
    var backend: RecBackend = .{ .commands = &session };
    Rec.pipes = 0;
    Rec.fail_name = null;
    Rec.coupled_dispatches = 0;
    Rec.refused = 0;
    host.sameMath();
    const vocab: usize = 64;
    var d = try D.load(a, &backend, vocab, 8, 2);
    try t.expect(!d.coupled_verify);
    try t.expectEqual(@as(usize, 3), Rec.pipes);
    const base_held = backend.held;
    for ([_][]const u8{ coupled.kernel_penalties, coupled.kernel_sample, coupled.kernel_accept }) |bad| {
        Rec.fail_name = bad;
        try t.expectError(error.PlantedCoupledPipeline, d.enableCoupledVerify());
        try t.expect(!d.coupled_verify);
        try t.expectEqual(@as(usize, 3), Rec.pipes);
        try t.expectEqual(base_held, backend.held);
    }
    Rec.fail_name = null;
    try d.enableCoupledVerify();
    try t.expect(d.coupled_verify);
    try t.expectEqual(base_held + 8 * coupled.row_bytes, backend.held);
    try t.expectEqual(@as(usize, 6), Rec.pipes);
    const rule: L.Sampling = .{ .seed = 0x55aa_1122_3344_5566, .temperature = 0.7, .top_k = 16, .top_p = 0.9, .min_p = 0.05 };
    const plain_buf = try backend.allocate(vocab * 2);
    defer backend.release(plain_buf);
    const verify_buf = try backend.allocate(3 * vocab * 2);
    defer backend.release(verify_buf);
    const pen = [_]coupled.PenaltyEntry{.{ .row = 0, .tok = 5, .count = 2, .presence = 0.4, .frequency = 0.2, .repetition = 1.2 }};
    var plain_toks: [3]u32 = undefined;
    for (0..3) |r| {
        const dst: []u16 = @alignCast(std.mem.bytesAsSlice(u16, plain_buf.bytes));
        syntheticLogits(dst, 100 + r, @intCast(r + 1), vocab);
        const tensor: @import("arena.zig").Arena(RecBackend).Tensor = .{ .buffer = plain_buf, .offset = 0, .rows = 1, .width = vocab, .kind = .bf16 };
        if (r == 0) try d.applyCoupledPenalties(tensor, &pen);
        try d.draw(tensor, 0, &.{100 + r}, rule, &.{});
        try d.read(0, plain_toks[r .. r + 1]);
    }
    const v_dst: []u16 = @alignCast(std.mem.bytesAsSlice(u16, verify_buf.bytes));
    for (0..3) |r| syntheticLogits(v_dst[r * vocab ..][0..vocab], 100 + r, @intCast(r + 1), vocab);
    const v_tensor: @import("arena.zig").Arena(RecBackend).Tensor = .{ .buffer = verify_buf, .offset = 0, .rows = 3, .width = vocab, .kind = .bf16 };
    const row_params = [_]coupled.RowParams{
        coupled.RowParams.fromSampling(rule, 0, 100),
        coupled.RowParams.fromSampling(rule, 0, 101),
        coupled.RowParams.fromSampling(rule, 0, 102),
    };
    const drafts_ok = [_]u32{ plain_toks[0], plain_toks[1] };
    const win = [_]coupled.VerifyWindow{.{ .row_offset = 0, .draft_offset = 0, .draft_count = 2 }};
    try d.drawCoupledVerify(v_tensor, &row_params, &win, &drafts_ok, &pen, &.{});
    var res: [1]coupled.VerifyResult = undefined;
    try d.readVerifyResults(&res);
    try t.expectEqual(@as(u32, 2), res[0].accepted_count);
    try t.expectEqual(@as(u32, 3), res[0].committed_count);
    try t.expectEqual(plain_toks[2], res[0].bonus_token);
    try t.expectEqualSlices(u32, &plain_toks, res[0].committed_tokens[0..3]);
    const S = struct { k: []const u8, grid: usize, tg: usize };
    const want = [_]S{
        .{ .k = coupled.kernel_penalties, .grid = 1, .tg = 256 }, .{ .k = coupled.kernel_sample, .grid = 1, .tg = 256 },
        .{ .k = coupled.kernel_sample, .grid = 1, .tg = 256 },    .{ .k = coupled.kernel_sample, .grid = 1, .tg = 256 },
        .{ .k = coupled.kernel_penalties, .grid = 1, .tg = 256 }, .{ .k = coupled.kernel_sample, .grid = 3, .tg = 256 },
        .{ .k = coupled.kernel_accept, .grid = 1, .tg = 32 },
    };
    try t.expectEqual(want.len, Rec.coupled_dispatches);
    for (want, Rec.launches[0..want.len]) |w, l| {
        try t.expectEqualStrings(w.k, l.kernel);
        try t.expectEqual(w.grid, l.grid[0]);
        try t.expectEqual(w.tg, l.tg[0]);
    }
    try t.expectEqual(@as(usize, 0), Rec.refused);
    v_dst[0] = 0x7fc0;
    try d.drawCoupledVerify(v_tensor, &row_params, &win, &drafts_ok, &.{}, &.{});
    try t.expectError(error.Qwen4DrawToken, d.readVerifyResults(&res));
    try d.close();
    try t.expectEqual(@as(usize, 0), Rec.pipes);
    try t.expectEqual(plain_buf.bytes.len + verify_buf.bytes.len, backend.held);
}
