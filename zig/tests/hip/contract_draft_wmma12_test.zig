//! Host tests for contract_draft_wmma12 vtable hooks, approximate attention spec, and replaced baseline reads.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const dw = @import("contract_draft_wmma12.zig");
const kit = @import("contract_kit.zig");

const g = core.contract.gates;

const Mock = struct {
    var heap: [8192]u8 align(16) = undefined;
    var used: usize = 0;

    fn reset() void {
        used = 0;
    }

    fn malloc(out: *hip.abi.DevicePtr, len: usize) callconv(.c) hip.abi.Result {
        const at = std.mem.alignForward(usize, used, 16);
        if (at + len > heap.len) return 2;
        used = at + len;
        out.* = @ptrCast(&heap[at]);
        return 0;
    }

    fn free(_: hip.abi.DevicePtr) callconv(.c) hip.abi.Result {
        return 0;
    }

    fn htod(dst: hip.abi.DevicePtr, src: [*]const u8, len: usize) callconv(.c) hip.abi.Result {
        const p: [*]u8 = @ptrCast(dst.?);
        @memcpy(p[0..len], src[0..len]);
        return 0;
    }

    fn dtoh(dst: [*]u8, src: hip.abi.DevicePtr, len: usize) callconv(.c) hip.abi.Result {
        const p: [*]const u8 = @ptrCast(src.?);
        @memcpy(dst[0..len], p[0..len]);
        return 0;
    }

    fn sync(_: hip.abi.Stream) callconv(.c) hip.abi.Result {
        return 0;
    }

    fn runtime() hip.Runtime {
        var r: hip.Runtime = undefined;
        r.api.hipMalloc = malloc;
        r.api.hipFree = free;
        r.api.hipMemcpyHtoD = htod;
        r.api.hipMemcpyDtoH = dtoh;
        r.api.hipStreamSynchronize = sync;
        return r;
    }
};

test "draft wmma12 contract registrations wire replaced hooks for exact targets and approximate specs otherwise" {
    const t = std.testing;
    var rt = Mock.runtime();
    var launcher: hip.Launcher = undefined;
    const st: hip.Stream = .{ .r = &rt, .handle = null };
    try t.expectEqual(@as(usize, 12), dw.registrations.len);
    try t.expectEqual(@as(usize, 14), dw.gfx12_registrations.len);
    for (dw.registrations ++ dw.gfx12_registrations) |r| {
        var cs: dw.Case = .{ .rig = .{ .a = t.allocator, .r = &rt, .s = st }, .l = &launcher, .reg = r, .k = .bf16, .arena = .init(t.allocator) };
        defer cs.deinit();
        const k = cs.kernel();
        try t.expect(k.spec.served.len > 0);
        if (r.control) {
            try t.expect(std.mem.startsWith(u8, k.spec.name, "control: "));
            try t.expectEqual(@as(?g.Gate, .shapes), k.control);
        } else {
            try t.expect(std.mem.startsWith(u8, k.spec.name, "hip "));
            try t.expectEqual(@as(?g.Gate, null), k.control);
        }
        if (k.spec.replaces != null) try t.expect(k.vt.replaced != null);
        if (k.spec.accum == .f32) try t.expect(k.vt.simulate != null);
        switch (r.kind) {
            .attn_wmma12 => {
                try t.expectEqual(@as(?[]const u8, null), k.spec.replaces);
                try t.expect(k.vt.replaced == null and k.vt.check != null and k.vt.simulate == null);
                try t.expectEqual(core.contract.spec.Accum.none, k.spec.accum);
                try t.expect(!k.spec.sums.exact);
                try t.expect(std.mem.indexOf(u8, k.spec.sums.why, "TF_HIP_DRAFT_WMMA=1") != null);
            },
            .affine_wmma12 => {
                try t.expectEqual(@as(?[]const u8, null), k.spec.replaces);
                try t.expect(k.vt.replaced == null and k.vt.check == null and k.vt.simulate != null);
                try t.expectEqual(core.contract.spec.Accum.f32, k.spec.accum);
            },
            else => {
                try t.expect(k.spec.replaces != null);
                try t.expect(k.vt.replaced != null and k.vt.check != null and k.vt.simulate == null);
            },
        }
    }
}

test "draft wmma12 replaced reads ref_out without aliasing outputBytes and check guards attention classes" {
    const t = std.testing;
    Mock.reset();
    var rt = Mock.runtime();
    var launcher: hip.Launcher = undefined;
    const st: hip.Stream = .{ .r = &rt, .handle = null };
    var exact: dw.Case = .{ .rig = .{ .a = t.allocator, .r = &rt, .s = st }, .l = &launcher, .reg = .{ .kind = .gather_pass }, .k = .bf16, .arena = .init(t.allocator) };
    defer exact.deinit();
    try t.expectError(error.Invalid, exact.replaced());
    exact.out_bytes = 8;
    exact.ref_out = try exact.rig.scratch(8);
    exact.got_out = try exact.rig.output(8);
    const base = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const alt = [_]u8{ 1, 2, 3, 9, 5, 6, 7, 8 };
    try exact.rig.put(exact.ref_out, &base);
    try exact.rig.put(exact.got_out, &base);
    const out_same = try exact.rig.outputBytes();
    const want_same = try exact.replaced();
    try t.expectEqualSlices(u8, out_same, want_same);
    try exact.rig.put(exact.got_out, &alt);
    const out_diff = try exact.rig.outputBytes();
    const want_diff = try exact.replaced();
    try t.expectEqualSlices(u8, &base, want_diff);
    try t.expect(!std.mem.eql(u8, out_diff, want_diff));

    var attn: dw.Case = .{ .rig = .{ .a = t.allocator, .r = &rt, .s = st }, .l = &launcher, .reg = .{ .kind = .attn_wmma12 }, .k = .f16, .arena = .init(t.allocator) };
    defer attn.deinit();
    attn.k = .f16;
    attn.out_bytes = 6;
    attn.ref_out = try attn.rig.scratch(6);
    attn.got_out = try attn.rig.output(6);
    var rb: [6]u8 = undefined;
    var gb: [6]u8 = undefined;
    kit.put(.f16, &rb, 0, 1.0);
    kit.put(.f16, &rb, 1, std.math.nan(f64));
    kit.put(.f16, &rb, 2, std.math.inf(f64));
    kit.put(.f16, &gb, 0, 1.01);
    kit.put(.f16, &gb, 1, std.math.nan(f64));
    kit.put(.f16, &gb, 2, std.math.inf(f64));
    try attn.rig.put(attn.ref_out, &rb);
    try attn.rig.put(attn.got_out, &gb);
    try t.expectEqual(@as(?[]const u8, null), try attn.check(.shapes));
    kit.put(.f16, &gb, 0, 1.05);
    try attn.rig.put(attn.got_out, &gb);
    try t.expect((try attn.check(.shapes)) != null);
    kit.put(.f16, &gb, 0, 1.0);
    kit.put(.f16, &gb, 2, -std.math.inf(f64));
    try attn.rig.put(attn.got_out, &gb);
    try t.expect((try attn.check(.shapes)) != null);
    kit.put(.f16, &gb, 2, 0.0);
    try attn.rig.put(attn.got_out, &gb);
    try t.expect((try attn.check(.shapes)) != null);
    kit.put(.f16, &gb, 2, std.math.inf(f64));
    kit.put(.f16, &gb, 1, 0.0);
    try attn.rig.put(attn.got_out, &gb);
    try t.expect((try attn.check(.shapes)) != null);
}
