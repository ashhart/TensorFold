//! The registered fused-argmax cases run on the shared CPU models of both backends' bodies under guarded host buffers.
const std = @import("std");
const core = @import("core");
const wo = core.weight_only;
const contract = core.contract;
const argmax = core.weight_only_contract.argmax;
const HostRig = @import("contract_rig.zig").HostRig;
const t = std.testing;
const a = t.allocator;
const Fill = contract.gates.Fill;
const bf = contract.spec.fromBf16;

extern fn tf_weight_only_cpu(
    x: [*]const u16,
    w: [*]const u8,
    s: [*]const u8,
    b: [*]const u8,
    out: [*]u16,
    p: wo.Params,
    control: c_int,
    repetition: c_int,
) void;
extern fn tf_weight_only_argmax_metal_ref_cpu(logits: [*]const u16, out: [*]u32, rows: c_int, n: c_int) void;
extern fn tf_weight_only_argmax_metal_fused_cpu(
    x: [*]const u16,
    w: [*]const u8,
    out: [*]u32,
    p: wo.Params,
    cols: c_int,
) void;
extern fn tf_weight_only_argmax_cuda_ref_cpu(logits: [*]const u16, out: [*]i32, rows: c_int, n: c_int) void;
extern fn tf_weight_only_argmax_cuda_fused_cpu(
    x: [*]const u16,
    w: [*]const u8,
    out: [*]i32,
    p: wo.Params,
    cols: c_int,
) void;

fn Host(comptime which: argmax.Rule) type {
    return struct {
        const Self = @This();
        pub const name = if (which == .cuda) "host cuda" else "host metal";
        pub const Rig = HostRig;
        pub const rule = which;
        pub const replaces = "host baseline projection then greedy pick";
        pub const served = argmax.host_served;
        shift: argmax.Shift = .{},
        x: []u8 = &.{},
        w: []u8 = &.{},
        out: []u8 = &.{},
        logit_words: std.ArrayList(u16) = .empty,
        picks: std.ArrayList(u32) = .empty,
        pub fn deinit(b: *Self) void {
            b.logit_words.deinit(a);
            b.picks.deinit(a);
        }
        pub fn bind(b: *Self, r: *HostRig, f: argmax.Fixture) !void {
            b.x = try r.add(f.xb, f.xb.len);
            b.w = try r.add(f.wb, f.wb.len);
            b.out = try r.add(null, f.rows() * 4);
            b.shift = f.shift;
            try b.logit_words.resize(a, f.rows() * f.n());
            try b.picks.resize(a, f.rows());
        }
        fn xs(b: *Self) [*]const u16 {
            return @ptrCast(@alignCast(b.x.ptr + b.shift.x));
        }
        fn pickInto(dest: [*]u8, words: [*]const u16, rows: c_int, n: c_int) void {
            if (which == .cuda) {
                tf_weight_only_argmax_cuda_ref_cpu(words, @ptrCast(@alignCast(dest)), rows, n);
            } else tf_weight_only_argmax_metal_ref_cpu(words, @ptrCast(@alignCast(dest)), rows, n);
        }
        pub fn fused(b: *Self, _: *HostRig, p: wo.Params, late: bool) !void {
            var q = p;
            if (late) q.n -= 1;
            const w = b.w.ptr + b.shift.w + (if (late) 2 * @as(usize, @intCast(p.k)) else 0);
            if (which == .cuda) {
                tf_weight_only_argmax_cuda_fused_cpu(b.xs(), w, @ptrCast(@alignCast(b.out.ptr)), q, 256);
            } else tf_weight_only_argmax_metal_fused_cpu(b.xs(), w, @ptrCast(@alignCast(b.out.ptr)), q, 256);
        }
        pub fn oracle(b: *Self, _: *HostRig, p: wo.Params, sums: bool, into_output: bool) !void {
            const empty: [0]u8 = .{};
            const words = b.logit_words.items.ptr;
            tf_weight_only_cpu(b.xs(), b.w.ptr + b.shift.w, &empty, &empty, words, p, if (sums) 4 else 0, 0);
            const dest: [*]u8 = if (into_output) b.out.ptr else @ptrCast(b.picks.items.ptr);
            pickInto(dest, words, p.rows, p.n);
        }
        pub fn oracleBytes(b: *Self, _: *HostRig) ![]const u8 {
            return std.mem.sliceAsBytes(b.picks.items);
        }
        pub fn logits(b: *Self, _: *HostRig) ![]const u8 {
            return std.mem.sliceAsBytes(b.logit_words.items);
        }
        pub fn spoil(b: *Self, _: *HostRig) !void {
            (b.out.ptr + b.out.len)[0] = 0;
        }
    };
}

test "weight-only fused argmax contract: each backend's real cases pass gates 1-4 and every control fails its gate" {
    const g = contract.gates;
    const previous = g.quiet;
    g.quiet = true;
    defer g.quiet = previous;
    inline for (.{ argmax.Rule.cuda, argmax.Rule.metal }) |which| {
        const Case = argmax.Case(contract, Host(which));
        for (argmax.variants) |v| {
            var case: Case = .{ .a = a, .rig = .{}, .backend = .{}, .shift = v.shift, .control = v.control };
            defer case.deinit();
            const k = case.kernel();
            if (k.control) |gate| {
                try t.expectEqual(g.Verdict.fail, try g.one(a, gate, k, 0x6b63));
            } else for ([_]g.Gate{ .nonfinite, .repeat, .shapes, .sums }) |gate| {
                const verdict = try g.one(a, gate, k, 0x6b63);
                if (verdict != .pass) std.debug.print("{s} failed {t}\n", .{ k.spec.name, gate });
                try t.expectEqual(g.Verdict.pass, verdict);
            }
        }
    }
}

test "weight-only fused argmax contract: fixtures separate the rules, round before ties and defeat reduced sums" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const m = arena.allocator();
    const row = try m.alloc(u16, 520);
    // Every planted nonfinite row picks differently under the two rules once the FP32 body overflows.
    const nan = (try argmax.Fixture.init(m, .{ .rows = 5, .n = 520, .k = 2048 }, .{}, Fill.nonfinite, 7)).?;
    const logits = try m.alloc(u16, 5 * 520);
    const empty: [0]u8 = .{};
    tf_weight_only_cpu(@ptrCast(@alignCast(nan.xb.ptr)), nan.wb.ptr, &empty, &empty, logits.ptr, nan.p, 0, 0);
    const want_cuda = [_]u32{ 260, 260, 0, 0, 1 };
    for (0..5) |r| {
        try t.expectEqual(want_cuda[r], argmax.pick(.cuda, logits[520 * r ..][0..520]));
        try t.expect(argmax.pick(.metal, logits[520 * r ..][0..520]) != want_cuda[r]);
    }
    // Row 1's FP32 maximum is id 519, yet BF16 rounding ties it with id 104, which wins.
    const tie = (try argmax.Fixture.init(m, .{ .rows = 3, .n = 520, .k = 512 }, .{}, Fill.random, 7)).?;
    var best: usize = 0;
    for (row, 0..) |*v, col| {
        v.* = contract.spec.toBf16(@floatCast(tie.dot(1, col)));
        if (tie.dot(1, col) > tie.dot(1, best)) best = col;
    }
    try t.expectEqual(@as(usize, 519), best);
    for ([_]argmax.Rule{ .cuda, .metal }) |rule| try t.expectEqual(@as(u32, 104), argmax.pick(rule, row));
    // Row 2's largest logits are signed zeros at ids 173 and 346.
    for (row, 0..) |*v, col| v.* = contract.spec.toBf16(@floatCast(tie.dot(2, col)));
    for ([_]argmax.Rule{ .cuda, .metal }) |rule| try t.expectEqual(@as(u32, 173), argmax.pick(rule, row));
    try t.expectEqual(@as(u16, 0), row[346] & 0x7fff);
    // FP32 sums keep id 519's eight in every order; FP16 and BF16 sums lose it and pick id 130.
    const stress = (try argmax.Fixture.init(m, .{ .rows = 1, .n = 520, .k = 2048 }, .{}, Fill.stress, 7)).?;
    const terms = try m.alloc(f64, 2048);
    const orders = [_]contract.gates.Order{ .sequential, .pairwise, .strided };
    for ([_]contract.spec.Accum{ .f32, .f16, .bf16 }) |acc| for (orders) |order| {
        for (row, 0..) |*v, col| {
            for (terms, 0..) |*term, i| term.* = @as(f64, bf(stress.x(0, i))) * bf(stress.w(col, i));
            v.* = contract.spec.toBf16(@floatCast(contract.rows.sumIn(acc, order, terms)));
        }
        try t.expectEqual(@as(u32, if (acc == .f32) 519 else 130), argmax.pick(.cuda, row));
    };
}
