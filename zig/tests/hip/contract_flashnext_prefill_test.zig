//! Host tests for contract_flashnext_prefill registrations, infinity controls, replaced hooks, and wave64 tiles.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const fp = @import("contract_flashnext_prefill.zig");

const c = core.contract.spec;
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

fn f32Bytes(vals: []const f32, out: []u8) []const u8 {
    for (vals, 0..) |v, i| std.mem.writeInt(u32, out[4 * i ..][0..4], @bitCast(v), .little);
    return out[0 .. vals.len * 4];
}

test "flashnext prefill contract: every portable and gfx12 operator is registered with matching hooks and controls" {
    const t = std.testing;
    var rt = Mock.runtime();
    var launcher: hip.Launcher = undefined;
    const st: hip.Stream = .{ .r = &rt, .handle = null };
    try t.expectEqual(@as(usize, 13), fp.registrations.len);
    try t.expectEqual(@as(usize, 26), fp.gfx12_registrations.len);
    const kind_count = @typeInfo(fp.Kind).@"enum".field_names.len;
    var seen_real: [kind_count]bool = @splat(false);
    var seen_ctl: [kind_count]bool = @splat(false);
    var seen_inf = false;
    for (fp.registrations ++ fp.gfx12_registrations) |r| {
        var cs = fp.Case.init(t.allocator, &rt, st, &launcher, r);
        defer cs.deinit();
        const k = cs.kernel();
        try t.expect(k.spec.served.len > 0);
        const idx = @backingInt(r.kind);
        if (r.activeFault() == .none) {
            seen_real[idx] = true;
            try t.expect(std.mem.startsWith(u8, k.spec.name, "hip "));
            try t.expectEqual(@as(?g.Gate, null), k.control);
        } else {
            seen_ctl[idx] = true;
            if (r.activeFault() == .inf_mismatch) seen_inf = true;
            try t.expect(std.mem.startsWith(u8, k.spec.name, "control: "));
            try t.expectEqual(@as(?g.Gate, .shapes), k.control);
        }
        if (r.kind.isApprox()) {
            try t.expectEqual(@as(?[]const u8, null), k.spec.replaces);
            try t.expect(k.vt.replaced == null and k.vt.check != null and k.vt.simulate == null);
            try t.expectEqual(c.Accum.none, k.spec.accum);
            try t.expect(!k.spec.sums.exact and k.spec.sums.why.len > 0);
        } else {
            try t.expect(k.spec.replaces != null);
            try t.expect(k.vt.replaced != null and k.vt.check != null and k.vt.simulate == null);
        }
    }
    for (seen_real, seen_ctl) |sr, sc| try t.expect(sr and sc);
    try t.expect(seen_inf);
}

test "flashnext prefill contract: rel_l2 classifies infinities/signs, avoids masking, and rejects non-finite norms" {
    const t = std.testing;
    const inf = std.math.inf(f32);
    const nan = std.math.nan(f32);
    var rb: [16]u8 = undefined;
    var gb: [16]u8 = undefined;
    var msg: [192]u8 = undefined;
    const lim: f64 = 1e-2;
    // Planted infinity-mismatch controls: +Inf vs 0, 0 vs +Inf, -Inf vs 0, +Inf vs -Inf, NaN vs +Inf, NaN vs 0.
    try t.expect((try fp.checkRelL2Elem(.f32, f32Bytes(&.{ inf, 1.0 }, &rb), f32Bytes(&.{ 0.0, 1.0 }, &gb), lim, &msg)) != null);
    try t.expect((try fp.checkRelL2Elem(.f32, f32Bytes(&.{ 0.0, 1.0 }, &rb), f32Bytes(&.{ inf, 1.0 }, &gb), lim, &msg)) != null);
    try t.expect((try fp.checkRelL2Elem(.f32, f32Bytes(&.{ -inf, 1.0 }, &rb), f32Bytes(&.{ 0.0, 1.0 }, &gb), lim, &msg)) != null);
    try t.expect((try fp.checkRelL2Elem(.f32, f32Bytes(&.{ inf, 1.0 }, &rb), f32Bytes(&.{ -inf, 1.0 }, &gb), lim, &msg)) != null);
    try t.expect((try fp.checkRelL2Elem(.f32, f32Bytes(&.{ nan, 1.0 }, &rb), f32Bytes(&.{ inf, 1.0 }, &gb), lim, &msg)) != null);
    try t.expect((try fp.checkRelL2Elem(.f32, f32Bytes(&.{ nan, 1.0 }, &rb), f32Bytes(&.{ 0.0, 1.0 }, &gb), lim, &msg)) != null);
    // Exact infinity must not mask a finite mismatch in another element.
    try t.expect((try fp.checkRelL2Elem(.f32, f32Bytes(&.{ inf, 1.0 }, &rb), f32Bytes(&.{ inf, 2.0 }, &gb), lim, &msg)) != null);
    // Matching non-finite classes + matching finite elements pass.
    try t.expectEqual(@as(?[]const u8, null), try fp.checkRelL2Elem(.f32, f32Bytes(&.{ inf, -inf, nan, 1.0 }, &rb), f32Bytes(&.{ inf, -inf, nan, 1.001 }, &gb), lim, &msg));
    // Non-finite limit (NaN) cannot pass.
    try t.expect((try fp.checkRelL2Elem(.f32, f32Bytes(&.{1.0}, &rb), f32Bytes(&.{1.0}, &gb), std.math.nan(f64), &msg)) != null);

    Mock.reset();
    var rt = Mock.runtime();
    var launcher: hip.Launcher = undefined;
    const st: hip.Stream = .{ .r = &rt, .handle = null };
    var exact = fp.Case.init(t.allocator, &rt, st, &launcher, .{ .kind = .qsa_idx_prefill });
    defer exact.deinit();
    try t.expectError(error.Invalid, exact.replaced());
    exact.out_bytes = 8;
    exact.ref_out = try exact.rig.scratch(8);
    exact.got_out = try exact.rig.output(8);
    try exact.rig.put(exact.ref_out, f32Bytes(&.{ 1.0, 2.0 }, &rb));
    try exact.rig.put(exact.got_out, f32Bytes(&.{ 1.0, 3.0 }, &gb));
    const out = try exact.rig.outputBytes();
    const want = try exact.replaced();
    try t.expectEqualSlices(u8, rb[0..8], want);
    try t.expect(!std.mem.eql(u8, out, want));

    var approx = fp.Case.init(t.allocator, &rt, st, &launcher, .{ .kind = .exl3_dense });
    defer approx.deinit();
    approx.out_bytes = 8;
    approx.ref_out = try approx.rig.scratch(8);
    approx.got_out = try approx.rig.output(8);
    try approx.rig.put(approx.ref_out, f32Bytes(&.{ 0.0, 1.0 }, &rb));
    try approx.rig.put(approx.got_out, f32Bytes(&.{ inf, 1.0 }, &gb));
    try t.expect((try approx.check(.shapes)) != null);
}

test "flashnext prefill contract: host quantRows oracle and shifted-row negative control diverge" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x7890);
    const rng = prng.random();
    const src = try a.alloc(u16, 17 * 128);
    defer a.free(src);
    for (src) |*v| v.* = c.toBf16(rng.float(f32) - 0.5);
    const ref = try fp.quantRowsCpu(a, src[0 .. 16 * 128], 16, 128);
    defer a.free(ref);
    const shifted = try fp.quantRowsCpu(a, src[128 .. 17 * 128], 16, 128);
    defer a.free(shifted);
    try std.testing.expect(!std.mem.eql(u8, ref, shifted));
}

test "flashnext prefill contract: native wave64 logical32 subwave_id and (wa, wn) cover all 8 tiles without collision" {
    var fixed_tiles: [8]u32 = @splat(0);
    var buggy_tiles: [8]u32 = @splat(0);
    for (0..256) |tid| {
        // Wave64 hw wave groups [0..63],[64..127],[128..191],[192..255]; readfirstlane returns wave 0's value.
        const fixed_wave = tid >> 5;
        const fixed_wa = fixed_wave >> 2;
        const fixed_wn = fixed_wave & 3;
        fixed_tiles[fixed_wa * 4 + fixed_wn] += 1;

        const hw_first = (tid / 64) * 64;
        const buggy_wave = hw_first >> 5;
        const buggy_wa = buggy_wave >> 2;
        const buggy_wn = buggy_wave & 3;
        buggy_tiles[buggy_wa * 4 + buggy_wn] += 1;
    }
    for (fixed_tiles) |cnt| try std.testing.expectEqual(@as(u32, 32), cnt);
    var missing_cols: usize = 0;
    for (buggy_tiles) |cnt| if (cnt == 0) {
        missing_cols += 1;
    };
    try std.testing.expectEqual(@as(usize, 4), missing_cols);
}
