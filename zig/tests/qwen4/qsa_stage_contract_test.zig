//! The staged prep's actual MSL on CPU through the contract's gates, its planted faults and its launch record.
const std = @import("std");
const ct = @import("core").contract;
const common = @import("../../src/families/qwen4/qsa_stage_contract.zig");
const stage = @import("../../src/families/qwen4/metal_attention_stage.zig");
const a = std.testing.allocator;
extern fn tf_q4_qsa_stage_contract_cpu(c_int, [*]const [*]const u8, [*]const [*]u8, c_int, c_uint, c_uint, c_uint) void;
const Fault = enum { none, short_grid, narrow };
const Backend = struct {
    pub const name = "host actual MSL";
    pub const Rig = @import("contract_rig.zig").HostRig;
    pub const served: []const ct.spec.Shape = &.{ .{ .rows = 1, .n = 24, .k = 4 }, .{ .rows = 16, .n = 24, .k = 4 } };
    input: [6][*]const u8 = undefined,
    output: [5][*]u8 = undefined,
    launched: [4]usize = @splat(0),
    fault: Fault = .none,
    pub fn bind(b: *@This(), r: *Rig, f: common.Fixture) !void {
        for (f.norm.inputs[0..6], 0..) |bytes, i| b.input[i] = (try r.add(bytes, bytes.len)).ptr;
        for (std.enums.values(common.Part)) |part| if (part != f.part) {
            b.output[@backingInt(part)] = (try r.add(null, 2 * common.elements(part, f.rows))).ptr + common.offset(part);
        };
        const mine = try r.add(null, 2 * f.want.len);
        for (std.mem.bytesAsSlice(u16, mine)) |*v| v.* = common.sentinel;
        b.output[@backingInt(f.part)] = mine.ptr + common.offset(f.part);
    }
    pub fn launch(b: *@This(), _: *Rig, f: common.Fixture, control: common.Control, repeat: u32) !void {
        var l = common.launch(f.rows);
        switch (b.fault) {
            .none => {},
            .short_grid => l[1] -= 1,
            .narrow => l[3] /= 2,
        }
        tf_q4_qsa_stage_contract_cpu(@intCast(@backingInt(control)), &b.input, &b.output, @intCast(f.rows), repeat, @intCast(l[1]), @intCast(l[3]));
        b.launched = l;
    }
};
const Case = common.Case(ct, Backend);
const g = ct.gates;

fn verdict(case: *Case, gate: g.Gate) !g.Verdict {
    const got = try g.one(a, gate, case.kernel(), 0x5a6e);
    if (got == .fail and case.control == .production and case.backend.fault == .none) {
        g.quiet = false;
        _ = try g.one(a, gate, case.kernel(), 0x5a6e);
        g.quiet = true;
    }
    return got;
}

test "Qwen4 rowpar QK-norm: every staged store passes gates 1-4 against binary64 nodes and the blits' raw bytes" {
    const old = g.quiet;
    g.quiet = true;
    defer g.quiet = old;
    for (std.enums.values(common.Part)) |part| {
        var good: Case = .{ .a = a, .rig = .{}, .backend = .{}, .part = part };
        defer good.deinit();
        for ([_]g.Gate{ .nonfinite, .repeat, .shapes }) |gate| try std.testing.expectEqual(g.Verdict.pass, try verdict(&good, gate));
        try std.testing.expectEqual(if (Case.copies(part)) g.Verdict.na else g.Verdict.pass, try verdict(&good, .sums));
    }
}

test "Qwen4 rowpar QK-norm: each planted fault in the staged source goes red at its own gate" {
    const old = g.quiet;
    g.quiet = true;
    defer g.quiet = old;
    var red: usize = 0;
    for (std.enums.values(common.Part)) |part| for ([_]common.Control{ .nan, .repeat, .tail, .sums }) |control| {
        if (control == .sums and Case.copies(part)) continue;
        var bad: Case = .{ .a = a, .rig = .{}, .backend = .{}, .part = part, .control = control };
        defer bad.deinit();
        const got = try verdict(&bad, bad.kernel().control.?);
        if (got != .fail) std.debug.print("QSA_STAGE_CONTROL {t} {t}: {t}\n", .{ part, control, got });
        try std.testing.expectEqual(g.Verdict.fail, got);
        red += 1;
    };
    try std.testing.expectEqual(@as(usize, 18), red);
}

test "Qwen4 rowpar QK-norm: a grid one group short or half-width threadgroups break the launch record" {
    const old = g.quiet;
    g.quiet = true;
    defer g.quiet = old;
    for ([_]Fault{ .short_grid, .narrow }) |fault| for (std.enums.values(common.Part)) |part| {
        var bad: Case = .{ .a = a, .rig = .{}, .backend = .{ .fault = fault }, .part = part };
        defer bad.deinit();
        try std.testing.expectEqual(g.Verdict.fail, try verdict(&bad, .shapes));
        const why = (try bad.check(.shapes)).?;
        const bytes = std.mem.startsWith(u8, why, "element ");
        // The last group holds only the index-key copy; half-width groups miss half of every 256-wide store.
        if (fault == .short_grid) try std.testing.expectEqual(part == .index_key, bytes) else if (part != .index and part != .index_key) try std.testing.expect(bytes);
    };
}

test "Qwen4 rowpar QK-norm: the staged prep's launch record is the prep's and resolves the staged library" {
    const registry = ct.registry;
    var prep: ?ct.limits.MetalLaunch = null;
    var staged: usize = 0;
    for (registry.all_metal) |record| {
        if (std.mem.eql(u8, record.name, "qwen4-native qsa qwen4_attn_prep")) prep = record;
        if (!std.mem.endsWith(u8, record.name, " " ++ stage.name)) continue;
        try std.testing.expectEqual(stage.threads, record.threads);
        try std.testing.expectEqual(stage.threads, record.reserved);
        const text = try @import("../../src/families/qwen4/limits_sources.zig").source(a, record.name);
        defer a.free(text);
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, text, "void " ++ stage.name ++ "("));
        try std.testing.expect(std.mem.indexOf(u8, text, "void qwen4_attn_prep(") == null);
        const planted = std.mem.indexOf(u8, record.name, " bad_") != null;
        try std.testing.expectEqual(planted, std.mem.indexOf(u8, text, "qwen4_qsa_control(") != null or std.mem.indexOf(u8, text, "half(simd_sum") != null or std.mem.indexOf(u8, text, "if (false)") != null);
        staged += 1;
    }
    try std.testing.expectEqual(@as(usize, 5), staged);
    try std.testing.expectEqual(prep.?.tg_memory, for (registry.all_metal) |record| {
        if (std.mem.eql(u8, record.name, "qwen4-native qsa " ++ stage.name)) break record.tg_memory;
    } else unreachable);
    try std.testing.expectEqualSlices(usize, &.{ 1, 24 + 4 + 4 + 5, 3, 256 }, &common.launch(3));
}
