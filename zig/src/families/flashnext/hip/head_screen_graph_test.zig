//! Real graph choice, screen staging and draw consumer over partially written logits on a recording HIP runtime.
const std = @import("std");
const hip = @import("hip");
const draw = @import("hip_serve").draw;
const engine = @import("engine.zig");
const screen = @import("head_screen.zig");
const t = std.testing;
const Record = struct {
    var scans: usize = 0;
    fn download(dst: [*]u8, src: hip.abi.DevicePtr, n: usize, _: hip.abi.Stream) callconv(.c) hip.abi.Result {
        @memcpy(dst[0..n], @as([*]const u8, @ptrCast(src.?))[0..n]);
        return 0;
    }
    fn wait(_: hip.abi.Stream) callconv(.c) hip.abi.Result {
        return 0;
    }
    fn arg(comptime T: type, args: ?[*]?*anyopaque, i: usize) T {
        return @as(*const T, @ptrCast(@alignCast(args.?[i].?))).*;
    }
    fn launch(_: hip.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: hip.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) hip.abi.Result {
        scans += 1;
        const row: [*]const u16 = @ptrFromInt(arg(u64, args, 0));
        const n: usize = @intCast(arg(c_int, args, 2));
        const out: *i32 = @ptrFromInt(arg(u64, args, 3));
        var best: usize = 0;
        for (1..n) |i| {
            const x: f32 = @bitCast(@as(u32, row[i]) << 16);
            const y: f32 = @bitCast(@as(u32, row[best]) << 16);
            if (x > y) best = i;
        }
        out.* = @intCast(best);
        return 0;
    }
};
test "head screen graph: repeated ready shapes stay eager and never scan poisoned pruned logits" {
    var r: hip.Runtime = undefined;
    r.api.hipMemcpyDtoHAsync = Record.download;
    r.api.hipStreamSynchronize = Record.wait;
    r.api.hipModuleLaunchKernel = Record.launch;
    var launcher: hip.launches.Launcher = undefined;
    launcher.r = &r;
    launcher.fuse = false;
    launcher.op.argmax = .{ .r = &r, .handle = @ptrFromInt(1) };
    const ops: hip.ops.Ops = .{ .l = &launcher, .bf16 = true, .stream = null, .arena = undefined };
    const stream: hip.Stream = .{ .r = &r, .handle = null };
    var e: engine.Engine = undefined;
    e.graphed = true;
    e.chosen = null;
    e.anchor = null;
    e.weights.model.head_screen = @as(@TypeOf(e.weights.model.head_screen.?), undefined);
    e.weights.model.tp = null;
    e.weights.model.act = .bf16;
    e.weights.model.head.k = 128;
    e.weights.model.head.n = 128;
    e.graphs = engine.Graphs.init(t.allocator);
    defer e.graphs.deinit();
    const entry = try e.graphs.find(.{ .count = 0, .tree = false });
    entry.state = .ready;
    const clock = e.graphs.clock;
    var host: [draw.Drawer.deviceBytes(1) + draw.max_screen_rows * 4]u8 align(16) = @splat(0);
    var device: [draw.Drawer.deviceBytes(1)]u8 align(16) = @splat(0);
    e.drawer = .{ .gpa = t.allocator, .d = &r, .dtype = .bf16, .vocab = 128, .rows = 1, .host = .{ .r = &r, .bytes = &host }, .dev = .{ .r = &r, .ptr = @ptrCast(&device), .len = device.len }, .row = undefined };
    var row: [128]u16 = @splat(0x7f80);
    row[7] = 0x3f80;
    const logits: hip.ops.Tensor = .{ .ptr = @intFromPtr(&row), .kind = .bf16 };
    const requests = [_]draw.Request{.{ .sampling = null, .position = 0 }};
    const sampled = [_]draw.Request{.{ .sampling = .{ .temperature = 0.7, .top_k = 8, .seed = 1 }, .position = 0 }};
    var out: [1]u32 = undefined;
    Record.scans = 0;
    for (0..6) |_| {
        screen.stageK(&e, &sampled);
        const pick = try e.choose(&.{});
        try t.expect(!e.drawer.screen_argmaxed);
        try t.expectEqual(engine.Pick.eager, pick);
        try t.expect(e.chosen == null);
        try t.expectEqual(clock, e.graphs.clock);
        try t.expectEqual(@as(usize, 0), Record.scans);
    }
    // Greedy staged rounds use a distinct greedy_screen key, never colliding with the ready full-logit entry.
    screen.stageK(&e, &requests);
    try t.expectEqual(engine.Pick.eager, try e.choose(&.{}));
    try t.expectEqual(engine.Pick.capture, try e.choose(&.{}));
    const greedy_entry = e.chosen.?;
    greedy_entry.state = .ready;
    greedy_entry.out.screen_argmaxed = true;
    try t.expectEqual(engine.Pick.replay, try e.choose(&.{}));
    @as(*i32, @ptrFromInt(e.drawer.argmaxAt())).* = 7;
    e.drawer.screen_argmaxed = greedy_entry.out.screen_argmaxed;
    try e.drawer.draw(ops, stream, logits, &requests, &out, e.drawer.screen_argmaxed);
    try t.expectEqual(@as(u32, 7), out[0]);
    try t.expectEqual(@as(usize, 0), Record.scans);
    try e.drawer.draw(ops, stream, logits, &requests, &out, false);
    try t.expectEqual(@as(u32, 0), out[0]);
    try t.expectEqual(@as(usize, 1), Record.scans);
    try t.expectEqual(@as(u16, 0x7f80), row[0]);
    e.weights.model.head_screen = null;
    e.drawer.greedy_round = false;
    try t.expectEqual(engine.Pick.replay, try e.choose(&.{}));
}

const Sim = struct {
    const sl = hip.launches.exl3.screen;
    const max_rows = 2;
    const vocab = 384;
    const dim_k = 128;
    const poison: u16 = 0x7f7f;
    const approx_pruned: u16 = 0x3400;
    const approx_refined: u16 = 0x3480;
    const approx_hot: u16 = 0x3c00;

    const Fn = enum(usize) {
        argmax = 1,
        topk = 2,
        rot_in = 3,
        linear = 4,
        linear_list = 5,
        screen = 6,
        pick = 7,
        mark = 8,
        refine = 9,
        screen_argmax = 10,
    };

    var exact: [max_rows][vocab]u16 = undefined;
    var argmax_calls: usize = 0;
    var topk_calls: usize = 0;
    var screen_y: u64 = 0;
    var refine_y: u64 = 0;
    var mark_k_req_ptr: u64 = 0;
    var mark_k_req: [max_rows]i32 = @splat(0);
    var topk_top_val: [max_rows]u16 = @splat(0);

    fn fnOf(r: *const hip.Runtime, tag: Fn) hip.Function {
        return .{ .r = r, .handle = @ptrFromInt(@backingInt(tag)) };
    }

    fn bf16(bits: u16) f32 {
        return @bitCast(@as(u32, bits) << 16);
    }

    fn upload(dst: hip.abi.DevicePtr, src: [*]const u8, n: usize, _: hip.abi.Stream) callconv(.c) hip.abi.Result {
        @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], src[0..n]);
        return 0;
    }

    fn reset() void {
        argmax_calls = 0;
        topk_calls = 0;
        screen_y = 0;
        refine_y = 0;
        mark_k_req_ptr = 0;
        mark_k_req = @splat(0);
        topk_top_val = @splat(0);
    }

    fn launch(
        f: hip.abi.Function,
        gx: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: hip.abi.Stream,
        args: ?[*]?*anyopaque,
        _: ?[*]?*anyopaque,
    ) callconv(.c) hip.abi.Result {
        const tag: Fn = @fromBackingInt(@intCast(@intFromPtr(f.?)));
        switch (tag) {
            .rot_in => {},
            .argmax => {
                argmax_calls += 1;
                const y: [*]const u16 = @ptrFromInt(Record.arg(u64, args, 0));
                const n: usize = @intCast(Record.arg(c_int, args, 2));
                const out: [*]i32 = @ptrFromInt(Record.arg(u64, args, 3));
                for (0..gx) |r| {
                    var best: usize = 0;
                    for (1..n) |j| if (bf16(y[r * n + j]) > bf16(y[r * n + best])) {
                        best = j;
                    };
                    out[r] = @intCast(best);
                }
            },
            .topk => {
                topk_calls += 1;
                const y: [*]const u16 = @ptrFromInt(Record.arg(u64, args, 0));
                const n: usize = @intCast(Record.arg(c_int, args, 1));
                const ks: [*]const i32 = @ptrFromInt(Record.arg(u64, args, 2));
                const stride: usize = @intCast(Record.arg(c_int, args, 3));
                const ids: [*]i32 = @ptrFromInt(Record.arg(u64, args, 4));
                const vals: [*]u16 = @ptrFromInt(Record.arg(u64, args, 5));
                for (0..gx) |r| {
                    const k: usize = @intCast(ks[r]);
                    if (k == 0) continue;
                    var used: [vocab]bool = @splat(false);
                    for (0..k) |slot| {
                        var best_j: ?usize = null;
                        for (0..n) |j| {
                            if (used[j]) continue;
                            if (best_j) |bj| {
                                const vj = bf16(y[r * n + j]);
                                const vb = bf16(y[r * n + bj]);
                                if (vj > vb or (vj == vb and j < bj)) best_j = j;
                            } else best_j = j;
                        }
                        const pick = best_j.?;
                        used[pick] = true;
                        ids[r * stride + slot] = @intCast(pick);
                        vals[r * stride + slot] = y[r * n + pick];
                    }
                    topk_top_val[r] = vals[r * stride];
                }
            },
            .screen => {
                const a = Record.arg(sl.ScreenArgs, args, 0);
                screen_y = a.y;
                if (a.y != 0) {
                    const y: [*]u16 = @ptrFromInt(a.y);
                    const rows: usize = @intCast(a.m);
                    const n: usize = @intCast(a.n);
                    for (0..rows) |r| for (0..n) |j| {
                        y[r * n + j] = if (j < 256) approx_hot else approx_pruned;
                    };
                }
            },
            .pick => {
                const list: [*]i32 = @ptrFromInt(Record.arg(u64, args, 1));
                const hot: usize = @intCast(Record.arg(c_int, args, 3));
                for (0..gx * hot) |i| list[i] = -1;
                for (0..gx) |r| list[r * hot] = @intCast(r);
            },
            .mark => {
                const a = Record.arg(sl.MarkArgs, args, 0);
                mark_k_req_ptr = a.k_req;
                if (a.k_req != 0) {
                    const ks: [*]const i32 = @ptrFromInt(a.k_req);
                    for (0..@as(usize, @intCast(a.m))) |r| mark_k_req[r] = ks[r];
                }
            },
            .refine => {
                const a = Record.arg(sl.RefineArgs, args, 0);
                refine_y = a.y;
                const nb: usize = @intCast(@divExact(a.n, 128));
                const surv: [*]i32 = @ptrFromInt(a.surv_list);
                for (0..nb) |b| surv[b] = -1;
                if (a.y != 0) {
                    const y: [*]u16 = @ptrFromInt(a.y);
                    for (0..@as(usize, @intCast(a.m))) |r| y[r * @as(usize, @intCast(a.n)) + 256] = approx_refined;
                }
            },
            .linear_list => {
                const y: [*]u16 = @ptrFromInt(Record.arg(u64, args, 5));
                const rows: usize = @intCast(Record.arg(c_int, args, 7));
                const n: usize = @intCast(Record.arg(c_int, args, 9));
                const list: [*]const i32 = @ptrFromInt(Record.arg(u64, args, 10));
                for (0..gx) |bi| {
                    const blk = list[bi];
                    if (blk < 0) continue;
                    const base: usize = @intCast(blk * 128);
                    for (0..rows) |r| @memcpy(y[r * n + base ..][0..128], exact[r][base..][0..128]);
                }
            },
            .linear => {
                const y: [*]u16 = @ptrFromInt(Record.arg(u64, args, 5));
                const rows: usize = @intCast(Record.arg(c_int, args, 7));
                const n: usize = @intCast(Record.arg(c_int, args, 9));
                for (0..rows) |r| @memcpy(y[r * n ..][0..n], exact[r][0..n]);
            },
            .screen_argmax => {
                const y: [*]const u16 = @ptrFromInt(Record.arg(u64, args, 0));
                const list0: [*]const i32 = @ptrFromInt(Record.arg(u64, args, 1));
                const n: usize = @intCast(Record.arg(c_int, args, 4));
                const hot: usize = @intCast(Record.arg(c_int, args, 6));
                const out: [*]i32 = @ptrFromInt(Record.arg(u64, args, 7));
                for (0..gx) |r| {
                    var best: ?usize = null;
                    for (0..gx * hot) |bi| {
                        const blk = list0[bi];
                        if (blk < 0) continue;
                        const base: usize = @intCast(blk * 128);
                        for (base..base + 128) |j| {
                            if (best) |bj| {
                                if (bf16(y[r * n + j]) > bf16(y[r * n + bj])) best = j;
                            } else best = j;
                        }
                    }
                    out[r] = @intCast(best.?);
                }
            },
        }
        return 0;
    }

    fn poisonArena(buf: []u8) void {
        const words = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(buf)));
        @memset(words, poison);
    }
};

test "head screen graph: sampled top_k=1 and mixed rounds populate pruned logits and match full head" {
    var r: hip.Runtime = undefined;
    r.api.hipMemcpyDtoHAsync = Record.download;
    r.api.hipMemcpyHtoDAsync = Sim.upload;
    r.api.hipStreamSynchronize = Record.wait;
    r.api.hipModuleLaunchKernel = Sim.launch;
    var launcher: hip.launches.Launcher = undefined;
    launcher.r = &r;
    launcher.fuse = true;
    launcher.dense.wmma12 = true;
    launcher.op.argmax = Sim.fnOf(&r, .argmax);
    launcher.op.topk = Sim.fnOf(&r, .topk);
    launcher.exl3.rot_in = Sim.fnOf(&r, .rot_in);
    const wi = hip.launches.exl3.widthIndex(8).?;
    launcher.exl3.linear[wi][0] = Sim.fnOf(&r, .linear);
    launcher.exl3.linear_list[wi][0] = Sim.fnOf(&r, .linear_list);
    launcher.exl3.screen.screen[0] = Sim.fnOf(&r, .screen);
    launcher.exl3.screen.screen[1] = Sim.fnOf(&r, .screen);
    launcher.exl3.screen.pick = Sim.fnOf(&r, .pick);
    launcher.exl3.screen.mark = Sim.fnOf(&r, .mark);
    launcher.exl3.screen.refine[0] = Sim.fnOf(&r, .refine);
    launcher.exl3.screen.refine[1] = Sim.fnOf(&r, .refine);
    launcher.exl3.screen.argmax = Sim.fnOf(&r, .screen_argmax);

    var list_buf: [Sim.max_rows * screen.exact_hot]i32 align(16) = @splat(-1);
    var surv_buf: [Sim.vocab / 128]i32 align(16) = @splat(-1);
    var k_req_buf: [draw.max_screen_rows]i32 align(16) = @splat(0);
    var sc = std.mem.zeroes(screen.Screen);
    sc.list = @intFromPtr(&list_buf);
    sc.surv_list = @intFromPtr(&surv_buf);
    sc.k_req = @intFromPtr(&k_req_buf);

    var e: engine.Engine = undefined;
    e.driver = r;
    e.cfg.vocab = Sim.vocab;
    e.weights.model.head_screen = sc;
    e.weights.model.tp = null;
    e.weights.model.act = .bf16;
    e.weights.model.head = .{
        .n = Sim.vocab,
        .k = Sim.dim_k,
        .exl3 = .{ .trellis = 0x1000, .suh = 0x2000, .svh = 0x3000, .halves = 8 },
    };
    var host: [draw.Drawer.deviceBytes(Sim.max_rows) + draw.max_screen_rows * 4]u8 align(16) = @splat(0);
    var device: [draw.Drawer.deviceBytes(Sim.max_rows)]u8 align(16) = @splat(0);
    e.drawer = .{
        .gpa = t.allocator,
        .d = &r,
        .dtype = .bf16,
        .vocab = Sim.vocab,
        .rows = Sim.max_rows,
        .host = .{ .r = &r, .bytes = &host },
        .dev = .{ .r = &r, .ptr = @ptrCast(&device), .len = device.len },
        .row = undefined,
    };

    var screen_arena_buf: [16384]u8 align(256) = undefined;
    var full_arena_buf: [16384]u8 align(256) = undefined;
    var mixed_buf: [Sim.max_rows * Sim.dim_k]u16 align(16) = @splat(0);
    const mixed: hip.ops.Tensor = .{ .ptr = @intFromPtr(&mixed_buf), .kind = .bf16 };
    const stream: hip.Stream = .{ .r = &r, .handle = null };

    @memset(&Sim.exact[0], 0x3800);
    @memset(&Sim.exact[1], 0x3800);
    Sim.exact[0][7] = 0x4005;
    Sim.exact[0][5] = 0x3fc3;
    Sim.exact[1][133] = 0x4043;
    Sim.exact[1][131] = 0x3fe1;
    for (0..Sim.max_rows) |row| @memset(Sim.exact[row][256..], 0x3400);

    const greedy_null: draw.Request = .{ .sampling = null, .position = 3 };
    const greedy_zero: draw.Request = .{ .sampling = .{ .seed = 1, .temperature = 0.0, .top_k = 1 }, .position = 4 };
    const sampled_k1: draw.Request = .{ .sampling = .{ .seed = 42, .temperature = 0.7, .top_k = 1 }, .position = 5 };
    const cases = [_]struct { reqs: []const draw.Request, want_greedy: bool }{
        .{ .reqs = &.{sampled_k1}, .want_greedy = false },
        .{ .reqs = &.{ greedy_null, sampled_k1 }, .want_greedy = false },
        .{ .reqs = &.{ sampled_k1, greedy_zero }, .want_greedy = false },
        .{ .reqs = &.{ greedy_null, greedy_zero }, .want_greedy = true },
    };

    for (cases) |tc| {
        const rows = tc.reqs.len;
        Sim.poisonArena(&screen_arena_buf);
        Sim.poisonArena(&full_arena_buf);
        @memset(&k_req_buf, 0);
        Sim.reset();

        var s_arena: hip.Arena = .{ .buf = null, .base = @intFromPtr(&screen_arena_buf), .len = screen_arena_buf.len };
        const s_ops: hip.ops.Ops = .{ .l = &launcher, .bf16 = true, .stream = null, .arena = &s_arena };
        screen.stageK(&e, tc.reqs);
        try t.expect(!e.drawer.full_round);
        try t.expectEqual(tc.want_greedy, e.drawer.greedy_round);
        const raw_logits = try screen.roundLogits(&e, s_ops, mixed, rows);
        const s_logits = try screen.resolveFull(&e, s_ops, mixed, raw_logits, tc.reqs);
        var s_out: [Sim.max_rows]u32 = undefined;
        try e.drawer.draw(s_ops, stream, s_logits, tc.reqs, s_out[0..rows], e.drawer.screen_argmaxed);
        const got_topk_calls = Sim.topk_calls;
        const got_topk_vals = Sim.topk_top_val;

        if (tc.want_greedy) {
            try t.expectEqual(@as(u64, 0), Sim.screen_y);
            try t.expectEqual(@as(u64, 0), Sim.refine_y);
            try t.expectEqual(@as(usize, 0), got_topk_calls);
        } else {
            try t.expectEqual(s_logits.ptr, Sim.screen_y);
            try t.expectEqual(s_logits.ptr, Sim.refine_y);
            try t.expectEqual(sc.k_req, Sim.mark_k_req_ptr);
            for (0..rows) |row| try t.expectEqual(@as(i32, 1), Sim.mark_k_req[row]);
            try t.expectEqual(@as(usize, 1), got_topk_calls);
        }
        try t.expectEqual(@as(usize, 0), Sim.argmax_calls);

        Sim.reset();
        var f_arena: hip.Arena = .{ .buf = null, .base = @intFromPtr(&full_arena_buf), .len = full_arena_buf.len };
        const f_ops: hip.ops.Ops = .{ .l = &launcher, .bf16 = true, .stream = null, .arena = &f_arena };
        const f_logits = try e.logits(f_ops, mixed, rows);
        var f_out: [Sim.max_rows]u32 = undefined;
        try e.drawer.draw(f_ops, stream, f_logits, tc.reqs, f_out[0..rows], false);

        const s_mem: [*]const u16 = @ptrFromInt(s_logits.ptr);
        const f_mem: [*]const u16 = @ptrFromInt(f_logits.ptr);
        for (0..rows) |row| {
            const s_row = s_mem[row * Sim.vocab ..][0..Sim.vocab];
            const f_row = f_mem[row * Sim.vocab ..][0..Sim.vocab];
            try t.expectEqual(f_out[row], s_out[row]);
            try t.expectEqual(f_row[f_out[row]], s_row[s_out[row]]);
            const hot_base = row * 128;
            try t.expectEqualSlices(u16, f_row[hot_base..][0..128], s_row[hot_base..][0..128]);
            if (tc.want_greedy) {
                try t.expectEqual(Sim.poison, s_row[256]);
            } else {
                try t.expectEqual(Sim.approx_refined, s_row[256]);
                for (s_row[257..]) |bits| try t.expectEqual(Sim.approx_pruned, bits);
                if (!tc.reqs[row].isGreedy()) try t.expectEqual(f_row[f_out[row]], got_topk_vals[row]);
            }
        }
    }
}
