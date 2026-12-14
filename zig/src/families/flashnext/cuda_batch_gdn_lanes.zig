//! A shared pass's DeltaNet steps over its lanes in one launch each (fn_gdn_lanes_*; TF_FLASHNEXT_GDN_LANES=0: off).
const std = @import("std");
const cuda = @import("cuda");
const gdn = @import("cuda_gdn.zig");
const parts = @import("cuda_batch_state.zig");
const LayerKeep = parts.LayerKeep;
const Layer = @import("cuda_prompt_load.zig").Layer;
const gdn_recover = @import("cuda_gdn_recover.zig");

/// A shared pass's lanes for the one-launch DeltaNet steps (fn_lanes::Lane / Lanes in flashnext_batch.cu, by value).
pub const GdnLane = extern struct { proj: u64 = 0, conv: u64 = 0, state: u64 = 0, state_out: u64 = 0, log: u64 = 0, ctl: u64 = 0, keep_proj: u64 = 0, keep_hist: u64 = 0, row0: c_int = 0, rows: c_int = 0 };
pub const gdn_lanes_max = 16;
pub const GdnLanes = extern struct { l: [gdn_lanes_max]GdnLane = @splat(.{}), n: c_int = 0 };

comptime {
    std.debug.assert(@sizeOf(GdnLane) == 72 and @sizeOf(GdnLanes) == 1160);
}

fn cint(v: usize) c_int {
    return @intCast(v);
}

pub const gdn_s_fp16_env = "TF_THOR_V13_GDN_S_FP16";
pub const v13_env = "TF_THOR_V13";
pub const v162_prefill_many_env = "TF_THOR_V162_PREFILL_MANY";
pub const GdnStateFmt = @import("cuda_seq_bytes.zig").GdnStateFmt;

pub fn v162PrefillManyEnabledFor(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

pub fn v162PrefillManyEnabled() bool {
    const v = if (std.c.getenv(v162_prefill_many_env)) |p| std.mem.span(p) else null;
    return v162PrefillManyEnabledFor(v);
}

/// Per-lane row ceiling for batched GDN lanes:
/// - Default OFF, legacy non-RecoverSsm path (`!has_rec`), or lanes keeping rollback logs (`has_log`): `63` (`< 64`).
/// - V16.2 (`TF_THOR_V162_PREFILL_MANY=1`) on RecoverSsm with no rollback log (`has_rec and !has_log`): `att_rows` (`512`),
///   preventing 64x30=1,920 serial GDN fallback launches on cold >= 64-token prompt bursts.
pub fn maxLaneRowsFor(v162_many: bool, has_rec: bool, has_log: bool) usize {
    if (v162_many and has_rec and !has_log) return parts.att_rows;
    return 63;
}

/// Pure parser for `TF_THOR_V13_GDN_S_FP16` (`0`/unset -> f32, `1`/`f16`/`fp16`/`true` -> f16, `2`/`bf16` -> bf16).
pub fn stateFormatFrom(val: ?[]const u8) GdnStateFmt {
    const s = val orelse return .f32;
    if (std.ascii.eqlIgnoreCase(s, "1") or std.ascii.eqlIgnoreCase(s, "f16") or
        std.ascii.eqlIgnoreCase(s, "fp16") or std.ascii.eqlIgnoreCase(s, "true")) return .f16;
    if (std.ascii.eqlIgnoreCase(s, "2") or std.ascii.eqlIgnoreCase(s, "bf16")) return .bf16;
    return .f32;
}

/// Unified V13-F4 parser honoring `TF_THOR_V13_GDN_S_FP16` override first, then promoting `.f16` under `TF_THOR_V13=1`.
pub fn stateFormatFromEnv(fp16_val: ?[]const u8, v13_val: ?[]const u8) GdnStateFmt {
    if (fp16_val != null) return stateFormatFrom(fp16_val);
    if (v13_val) |s| {
        if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true")) return .f16;
    }
    return .f32;
}

/// Active GDN decode state S storage format (default `.f16` under `TF_THOR_V13=1` unless `TF_THOR_V13_GDN_S_FP16=0`).
pub fn stateFormat() GdnStateFmt {
    const fp16_v = if (std.c.getenv(gdn_s_fp16_env)) |v| std.mem.span(v) else null;
    const v13_v = if (std.c.getenv(v13_env)) |v| std.mem.span(v) else null;
    return stateFormatFromEnv(fp16_v, v13_v);
}

pub fn stateFp16On() bool {
    return stateFormat() != .f32;
}

pub fn stateBytesPerElem(fmt: GdnStateFmt) usize {
    return if (fmt == .f32) 4 else 2;
}

/// Per-layer per-stream GDN state S byte footprint (`2.0 MiB` FP32 -> `1.0 MiB` FP16/BF16 -> `-4.03 GB/step` at C64!).
pub fn stateLayerBytes(fmt: GdnStateFmt) usize {
    return gdn.nv * gdn.dv * gdn.dk * stateBytesPerElem(fmt);
}

pub fn lanesChainSymbol(fmt: GdnStateFmt) [:0]const u8 {
    return switch (fmt) {
        .f32 => "tf_thor_gdn_recover_lanes_chain_v32",
        .f16 => "tf_thor_gdn_recover_lanes_chain_v32_f16",
        .bf16 => "tf_thor_gdn_recover_lanes_chain_v32_bf16",
    };
}

pub fn lanesChainDevSymbol(fmt: GdnStateFmt) [:0]const u8 {
    return switch (fmt) {
        .f32 => "tf_thor_gdn_recover_lanes_chain_dev_v32",
        .f16 => "tf_thor_gdn_recover_lanes_chain_dev_v32_f16",
        .bf16 => "tf_thor_gdn_recover_lanes_chain_dev_v32_bf16",
    };
}

pub fn convertStateF32ToCompact(r: gdn_recover.RecoverSsm, stream: cuda.Stream, fmt: GdnStateFmt, src_f32: u64, dst_compact: u64, n_elems: usize) !void {
    return r.convertF32ToCompact(stream, fmt, src_f32, dst_compact, n_elems);
}

pub fn convertStateCompactToF32(r: gdn_recover.RecoverSsm, stream: cuda.Stream, fmt: GdnStateFmt, src_compact: u64, dst_f32: u64, n_elems: usize) !void {
    return r.convertCompactToF32(stream, fmt, src_compact, dst_f32, n_elems);
}

/// TF_FLASHNEXT_GDN_LANES=0: a shared pass's DeltaNet steps a lane at a time (default: one launch a step).
pub fn on() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_GDN_LANES", true) catch true;
}

/// A shared pass's DeltaNet steps, one launch each; false: the caller loops (off, one lane, many, TP, half the heads).
pub fn once(self: anytype, lw: *const Layer, layer: usize, li: usize) !bool {
    const K = switch (@typeInfo(@TypeOf(self.k))) {
        .pointer => |p| p.child,
        else => @TypeOf(self.k),
    };
    const rec: ?gdn_recover.RecoverSsm = if (@hasField(K, "gdn_recover")) self.k.gdn_recover else null;
    const limit: usize = if (rec != null) gdn_recover.max_lanes else gdn_lanes_max;
    if (!on() or self.lanes.len < 2 or self.lanes.len > limit or self.m.collective != null or !lw.heads.eql(.full)) return false;
    const s = self.s;
    var row0: usize = 0;
    var widest: usize = 0;
    var keeps = false;
    var any_recover = false;
    var any_state_out = false;
    const v162_many = v162PrefillManyEnabled();
    for (self.lanes) |l| {
        const lk: LayerKeep = if (l.keep) |kp| kp.layers[layer] else .{};
        if (l.rows == 0 or l.rows > maxLaneRowsFor(v162_many, rec != null, lk.log != 0 or lk.state_out != 0)) return false;
        if (lk.log != 0 and lk.state_out == 0) {
            if (rec == null) return error.UnexpectedTensor;
            any_recover = true;
        }
        if (lk.state_out != 0) any_state_out = true;
        const proj = s.proj + row0 * gdn.proj_width * 2;
        for ([_]u64{ proj, l.seq.conv[li].ptr, lk.proj, lk.hist }) |p| if (p % 16 != 0) return false;
        keeps = keeps or lk.proj != 0 or lk.hist != 0;
        widest = @max(widest, l.rows);
        row0 += l.rows;
    }
    const n: u32 = @intCast(self.lanes.len);
    const sfmt = self.lanes[0].seq.gdn_state_fmt;
    for (self.lanes[1..]) |l| if (l.seq.gdn_state_fmt != sfmt) return error.UnexpectedTensor;
    const S = switch (@typeInfo(@TypeOf(s))) {
        .pointer => |p| p.child,
        else => @TypeOf(s),
    };
    const has_dev = if (@hasField(S, "lanes_dev_gdn_ok")) s.lanes_dev_gdn_ok else false;
    if (rec != null and !any_state_out and (sfmt != .f32 or any_recover or !keeps or self.lanes.len > gdn_lanes_max or widest >= 64)) {
        const r = rec.?;
        if (has_dev and r.lanes_front_dev != null and r.lanes_chain_dev != null and r.lanes_keep_shift_dev != null) {
            const dev_base = s.lanes_dev;
            try r.lanesFrontDev(self.stream, lw.cw.ptr, lw.a_log.ptr, lw.dt.ptr, s.gq, s.gk, s.gv, s.ggb, widest, self.lanes.len, dev_base + parts.dev_front_off + li * parts.dev_front_stride);
            try r.lanesChainDevFmt(self.stream, s.gq, s.gk, s.gv, s.ggb, s.ys, self.lanes.len, dev_base + parts.dev_recover_off + li * parts.dev_recover_stride, sfmt);
            try r.lanesKeepShiftDev(self.stream, self.lanes.len, dev_base + parts.dev_keep_off + li * parts.dev_keep_stride);
            return true;
        }
        var ft: gdn_recover.FrontLanes = .{ .n = @intCast(n) };
        var rt: gdn_recover.RecoverLanes = .{ .n = @intCast(n) };
        var kt: gdn_recover.KeepShiftLanes = .{ .n = @intCast(n) };
        row0 = 0;
        for (self.lanes, ft.l[0..self.lanes.len], rt.l[0..self.lanes.len], kt.l[0..self.lanes.len]) |l, *fl, *rl, *kl| {
            const lk: LayerKeep = if (l.keep) |kp| kp.layers[layer] else .{};
            const proj = s.proj + row0 * gdn.proj_width * 2;
            fl.* = .{ .proj = proj, .conv = l.seq.conv[li].ptr, .log = lk.log, .ctl = lk.log_ctl, .row0 = @intCast(row0), .rows = @intCast(l.rows) };
            rl.* = .{ .state = l.seq.state[li].ptr, .log = lk.log, .ctl = lk.log_ctl, .row0 = @intCast(row0), .rows = @intCast(l.rows) };
            kl.* = .{ .proj = proj, .conv = l.seq.conv[li].ptr, .keep_proj = lk.proj, .keep_hist = lk.hist, .rows = @intCast(l.rows) };
            row0 += l.rows;
        }
        try r.lanesFront(self.stream, lw.cw.ptr, lw.a_log.ptr, lw.dt.ptr, s.gq, s.gk, s.gv, s.ggb, widest, ft);
        try r.lanesChainFmt(self.stream, s.gq, s.gk, s.gv, s.ggb, s.ys, rt, sfmt);
        try r.lanesKeepShift(self.stream, kt);
        return true;
    }
    if (sfmt != .f32 or self.lanes.len > gdn_lanes_max or widest >= 64) return false;
    var t: GdnLanes = .{ .n = @intCast(n) };
    row0 = 0;
    for (self.lanes, t.l[0..self.lanes.len]) |l, *x| {
        const lk: LayerKeep = if (l.keep) |kp| kp.layers[layer] else .{};
        const proj = s.proj + row0 * gdn.proj_width * 2;
        x.* = .{ .proj = proj, .conv = l.seq.conv[li].ptr, .state = l.seq.state[li].ptr, .state_out = lk.state_out, .log = lk.log, .ctl = lk.log_ctl, .keep_proj = lk.proj, .keep_hist = lk.hist, .row0 = @intCast(row0), .rows = @intCast(l.rows) };
        row0 += l.rows;
    }
    if (keeps) {
        var a: cuda.Args = .{};
        a.add(t);
        try cuda.launch.launch(self.k.lanes_keep, .{ .grid = .{ .x = 64, .y = n }, .block = .{ .x = 256 } }, self.stream, &a);
    }
    var f: cuda.Args = .{};
    f.add(lw.cw.ptr);
    f.add(lw.a_log.ptr);
    f.add(lw.dt.ptr);
    f.add(s.gq);
    f.add(s.gk);
    f.add(s.gv);
    f.add(s.ggb);
    f.add(cint(parts.late_rows));
    f.add(t);
    try cuda.launch.launch(self.k.lanes_front, .{ .grid = .{ .x = @intCast(widest), .y = gdn.nk + gdn.nv, .z = n }, .block = .{ .x = 256 } }, self.stream, &f);
    var c: cuda.Args = .{};
    c.add(s.gq);
    c.add(s.gk);
    c.add(s.gv);
    c.add(s.ggb);
    c.add(s.ys);
    c.add(cint(parts.late_rows));
    c.add(cint(parts.late_store));
    c.add(t);
    try cuda.launch.launch(self.k.lanes_chain, .{ .grid = .{ .x = gdn.nv, .y = gdn.dv / 16, .z = n }, .block = .{ .x = 128 } }, self.stream, &c);
    var w: cuda.Args = .{};
    w.add(t);
    try cuda.launch.launch(self.k.lanes_shift, .{ .grid = .{ .x = @intCast((gdn.conv_dim + 255) / 256), .y = n }, .block = .{ .x = 256 } }, self.stream, &w);
    return true;
}

/// Read-only eligibility check for per-layer RecoverSsm device tables (safe to call before staging `host`).
pub fn devTablesReady(self: anytype) bool {
    const rec = self.k.gdn_recover orelse return false;
    if (rec.lanes_front_dev == null or rec.lanes_chain_dev == null or rec.lanes_keep_shift_dev == null) return false;
    if (!on() or self.lanes.len < 2 or self.lanes.len > gdn_recover.max_lanes or self.m.collective != null) return false;
    const s = self.s;
    for (self.m.layers) |*lw| if (lw.linear and !lw.heads.eql(.full)) return false;
    const v162_many = v162PrefillManyEnabled();
    for (self.m.layers, 0..) |*lw, layer| {
        if (!lw.linear) continue;
        for (self.lanes) |l| {
            const lk: LayerKeep = if (l.keep) |kp| kp.layers[layer] else .{};
            if (lk.state_out != 0) return false;
            if (l.rows == 0 or l.rows > maxLaneRowsFor(v162_many, true, lk.log != 0)) return false;
        }
    }
    var row0_chk: usize = 0;
    for (self.lanes) |l| {
        const proj = s.proj + row0_chk * gdn.proj_width * 2;
        if (proj % 16 != 0) return false;
        row0_chk += l.rows;
    }
    return true;
}

/// Populate per-layer RecoverSsm device tables in pinned host `dev` buffer (one HtoD upload covers all 30 linear layers).
pub fn stageDevTables(self: anytype, dev: []u8) bool {
    if (!devTablesReady(self)) return false;
    const s = self.s;
    const n_l = self.lanes.len;
    var li: usize = 0;
    for (self.m.layers, 0..) |*lw, layer| {
        if (!lw.linear) continue;
        defer li += 1;
        const ft: *gdn_recover.FrontLanes = @ptrCast(@alignCast(dev[parts.dev_front_off + li * parts.dev_front_stride ..].ptr));
        const rt: *gdn_recover.RecoverLanes = @ptrCast(@alignCast(dev[parts.dev_recover_off + li * parts.dev_recover_stride ..].ptr));
        const kt: *gdn_recover.KeepShiftLanes = @ptrCast(@alignCast(dev[parts.dev_keep_off + li * parts.dev_keep_stride ..].ptr));
        ft.n = @intCast(n_l);
        rt.n = @intCast(n_l);
        kt.n = @intCast(n_l);
        var row0: usize = 0;
        for (self.lanes, 0..) |l, i| {
            const lk: LayerKeep = if (l.keep) |kp| kp.layers[layer] else .{};
            const proj = s.proj + row0 * gdn.proj_width * 2;
            const conv = l.seq.conv[li].ptr;
            if (((conv | lk.proj | lk.hist) & 15) != 0) return false;
            ft.l[i] = .{ .proj = proj, .conv = conv, .log = lk.log, .ctl = lk.log_ctl, .row0 = @intCast(row0), .rows = @intCast(l.rows) };
            rt.l[i] = .{ .state = l.seq.state[li].ptr, .log = lk.log, .ctl = lk.log_ctl, .row0 = @intCast(row0), .rows = @intCast(l.rows) };
            kt.l[i] = .{ .proj = proj, .conv = conv, .keep_proj = lk.proj, .keep_hist = lk.hist, .rows = @intCast(l.rows) };
            row0 += l.rows;
        }
    }
    return true;
}

test "v13-f4 GDN FP16/BF16 state S toggle, byte halving (-4.03 GB/step at C64), and symbol routing" {
    try std.testing.expectEqual(GdnStateFmt.f32, stateFormatFrom(null));
    try std.testing.expectEqual(GdnStateFmt.f32, stateFormatFrom("0"));
    try std.testing.expectEqual(GdnStateFmt.f16, stateFormatFrom("1"));
    try std.testing.expectEqual(GdnStateFmt.f16, stateFormatFrom("fp16"));
    try std.testing.expectEqual(GdnStateFmt.bf16, stateFormatFrom("bf16"));
    try std.testing.expectEqual(GdnStateFmt.bf16, stateFormatFrom("2"));
    try std.testing.expectEqual(GdnStateFmt.f32, stateFormatFromEnv(null, null));
    try std.testing.expectEqual(GdnStateFmt.f16, stateFormatFromEnv(null, "1"));
    try std.testing.expectEqual(GdnStateFmt.f32, stateFormatFromEnv("0", "1"));
    try std.testing.expectEqual(GdnStateFmt.bf16, stateFormatFromEnv("bf16", "1"));
    const f32_bytes = gdn.nv * gdn.dv * gdn.dk * 4;
    try std.testing.expectEqual(f32_bytes, stateLayerBytes(.f32));
    try std.testing.expectEqual(f32_bytes / 2, stateLayerBytes(.f16));
    try std.testing.expectEqual(f32_bytes / 2, stateLayerBytes(.bf16));
    try std.testing.expectEqualStrings("tf_thor_gdn_recover_lanes_chain_v32_f16", lanesChainSymbol(.f16));
    try std.testing.expectEqualStrings("tf_thor_gdn_recover_lanes_chain_dev_v32_f16", lanesChainDevSymbol(.f16));
    try std.testing.expectEqualStrings("tf_thor_gdn_recover_lanes_chain_v32_bf16", lanesChainSymbol(.bf16));
    try std.testing.expectEqualStrings("tf_thor_gdn_recover_lanes_chain_dev_v32_bf16", lanesChainDevSymbol(.bf16));
    comptime {
        _ = &convertStateF32ToCompact;
        _ = &convertStateCompactToF32;
    }
}

test "V16.2 batched GDN lane row ceiling preserves OFF/rollback safety and lifts RecoverSsm prefill bursts to att_rows" {
    const t = std.testing;
    try t.expect(!v162PrefillManyEnabledFor(null));
    try t.expect(!v162PrefillManyEnabledFor("0"));
    try t.expect(!v162PrefillManyEnabledFor("false"));
    try t.expect(v162PrefillManyEnabledFor("1"));
    try t.expect(v162PrefillManyEnabledFor("true"));
    try t.expect(v162PrefillManyEnabledFor("ON"));

    // Strict OFF invariance: < 64 rows (C32/C64 45-row burst fits; 64-row cold burst keeps legacy gate).
    try t.expectEqual(@as(usize, 63), maxLaneRowsFor(false, true, false));
    try t.expectEqual(@as(usize, 63), maxLaneRowsFor(false, false, false));
    try t.expect(45 <= maxLaneRowsFor(false, true, false));
    try t.expect(64 > maxLaneRowsFor(false, true, false));

    // V16.2 ON + RecoverSsm + no rollback log: accepts 45, 64, 128, and up to att_rows (512) per lane.
    try t.expectEqual(parts.att_rows, maxLaneRowsFor(true, true, false));
    for ([_]usize{ 1, 45, 64, 128, 256, 512 }) |r| {
        try t.expect(r <= maxLaneRowsFor(true, true, false));
    }
    try t.expect(513 > maxLaneRowsFor(true, true, false));

    // Rollback logs and non-RecoverSsm legacy kernels always preserve strict <= 63 safety cap.
    try t.expectEqual(@as(usize, 63), maxLaneRowsFor(true, true, true));
    try t.expectEqual(@as(usize, 63), maxLaneRowsFor(true, false, false));
    try t.expectEqual(@as(usize, 63), maxLaneRowsFor(true, false, true));
}

test {
    _ = @import("cuda_batch_gdn_lanes_test.zig");
}
