//! The real selector body runs the same raw-byte contracts collected by the CUDA and Metal runners.
const std = @import("std");
const ct = @import("core").contract;
const common = @import("exlr8_jobs_contract.zig");
const pack = @import("exlr8_pack.zig");
const t = std.testing;
const a = t.allocator;
extern fn qwen4_exlr8_jobs_host([*]const pack.Descriptor, [*]const i32, [*]pack.Job, [*]pack.Job, [*]u32, [*]u32, [*]u32, u32) void;
const HostRig = struct {
    base: @import("../../../tests/qwen4/contract_rig.zig").HostRig = .{},
    outs: std.ArrayList(u8) = .empty,
    pub fn input(r: *HostRig, bytes: []const u8) ![]u8 {
        return r.base.add(bytes, bytes.len);
    }
    pub fn output(r: *HostRig, n: usize) ![]u8 {
        return r.base.add(null, n);
    }
    pub fn reset(r: *HostRig) void {
        r.base.reset();
    }
    pub fn deinit(r: *HostRig) void {
        r.base.deinit();
        r.outs.deinit(a);
    }
    pub fn inputBytes(r: *HostRig) ![]const u8 {
        return r.base.inputBytes();
    }
    pub fn outputBytes(r: *HostRig) ![]const u8 {
        r.outs.clearRetainingCapacity();
        for (r.base.slots.items) |s| if (s.output) try r.outs.appendSlice(a, s.bytes[64 .. s.bytes.len - 64]);
        return r.outs.items;
    }
    pub fn intact(r: *HostRig) !bool {
        return r.base.intact();
    }
    pub fn overlap(_: *HostRig) bool {
        return false;
    }
};
const Backend = struct {
    pub const name = "host shared selector";
    pub const Rig = HostRig;
    buffers: [7][]u8 = undefined,
    pub fn bind(b: *@This(), r: *HostRig, f: common.Fixture) !void {
        b.buffers[0] = try r.input(std.mem.sliceAsBytes(f.descriptors));
        b.buffers[1] = try r.input(std.mem.sliceAsBytes(f.picks));
        for (f.lengths, 2..) |n, i| b.buffers[i] = try r.output(n);
    }
    pub fn launch(b: *@This(), _: *Rig, f: common.Fixture, control: common.Control) !void {
        var start: usize = 0;
        while (start < f.rows) : (start += @min(16, f.rows - start)) {
            const at = start * 8;
            const n: usize = @min(16, f.rows - start);
            const slots = n * 8;
            qwen4_exlr8_jobs_host(@ptrCast(@alignCast(b.buffers[0].ptr)), @ptrCast(@alignCast(b.buffers[1].ptr + (at + @intFromBool(control == .wrong_selector)) * 4)), @ptrCast(@alignCast(b.buffers[2].ptr + at * 8 * @sizeOf(pack.Job))), @ptrCast(@alignCast(b.buffers[3].ptr + at * 16 * @sizeOf(pack.Job))), @ptrCast(@alignCast(b.buffers[4].ptr + at * 2 * 4)), @ptrCast(@alignCast(b.buffers[5].ptr + at * 4)), @ptrCast(@alignCast(b.buffers[6].ptr + at * 4)), @intCast(slots));
        }
    }
};
test "Qwen4 EXLR8 experts: real selector contract gates and wrong-selector control reach both device collectors" {
    const Case = common.Case(ct, Backend);
    const old = ct.gates.quiet;
    ct.gates.quiet = true;
    defer ct.gates.quiet = old;
    var good: Case = .{ .a = a, .rig = .{}, .backend = .{} };
    defer good.deinit();
    for ([_]ct.gates.Gate{ .nonfinite, .repeat, .shapes }) |gate| try t.expectEqual(ct.gates.Verdict.pass, try ct.gates.one(a, gate, good.kernel(), 0x367));
    try t.expectEqual(ct.gates.Verdict.na, try ct.gates.one(a, .sums, good.kernel(), 0x367));
    var bad: Case = .{ .a = a, .rig = .{}, .backend = .{}, .control = .wrong_selector };
    defer bad.deinit();
    try t.expectEqual(ct.gates.Verdict.fail, try ct.gates.one(a, .shapes, bad.kernel(), 0x367));
    const cuda = @embedFile("../../../tests/cuda/contract_weight_only_suite.zig");
    const metal = @embedFile("../../../tests/contract/metal_qwen4_main.zig");
    try t.expect(std.mem.indexOf(u8, cuda, "contract_qwen4_exlr8.zig").? < std.mem.indexOf(u8, cuda, "self.exlr8_suite").?);
    try t.expect(std.mem.indexOf(u8, metal, "metal_qwen4_exlr8.zig").? < std.mem.indexOf(u8, metal, ".exlr8 = exlr8").?);
}
