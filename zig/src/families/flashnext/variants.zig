//! Recorded any-width kernels (0.6.6's qa_ texts) at another width: the same text with its constants swapped.
const std = @import("std");
const mtl = @import("metal");
const replay = @import("replay.zig");
const Run = replay.Run;
const Buf = replay.Buf;
const Variant = replay.Variant;
const Hc = replay.Hc;
const experts4 = @import("experts4.zig");
const rows_w = @import("rows_w.zig");

/// A recorded `constexpr int` and the value it takes.
pub const Const = struct { name: []const u8, value: usize };

/// `text` with `constexpr int name = ...;` set to `value`; the declaration must appear exactly once.
pub fn constant(a: std.mem.Allocator, text: []const u8, name: []const u8, value: usize) ![]const u8 {
    const key = try std.fmt.allocPrint(a, "constexpr int {s} = ", .{name});
    if (std.mem.count(u8, text, key) != 1) return error.KernelPatch;
    const at = std.mem.indexOf(u8, text, key).? + key.len;
    const end = at + (std.mem.indexOfScalar(u8, text[at..], ';') orelse return error.KernelPatch);
    return std.fmt.allocPrint(a, "{s}{d}{s}", .{ text[0..at], value, text[end..] });
}

/// A pack table of u32s read into host memory: read on the host only, so never a device buffer.
pub fn table(r: *Run, name: []const u8) ![]const u32 {
    const e = try r.entry(name);
    if (e.len % 4 != 0) return error.BadPackTable;
    const out = try r.arena.alloc(u32, e.len / 4);
    try replay.readAll(e.fd, std.mem.sliceAsBytes(out), e.at);
    return out;
}

/// The recorded variant `v` at `consts`, compiled once and kept beside the recorded variants under its own key.
pub fn patched(r: *Run, v: *Variant, consts: []const Const) !*Variant {
    const slotted = r.fsr != null and r.fsr.?.pool != null and std.mem.indexOf(u8, v.name, "qa_expert_") != null;
    const ix = r.sb_index and std.mem.indexOf(u8, v.name, "qa_expert_") != null and experts4.q4(consts);
    // Built on the stack: this runs on every launch and r.arena lives as long as the model.
    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    const key: []const u8 = if (variantKey(&w, v.name, slotted, ix, consts)) w.buffered() else |_| blk: {
        var long: std.Io.Writer.Allocating = .init(r.arena); // a key past 512 bytes lives in the arena
        variantKey(&long.writer, v.name, slotted, ix, consts) catch return error.OutOfMemory;
        break :blk long.written();
    };
    if (r.variants.get(key)) |hit| return hit;
    const text = try source(r.arena, try Run.variantText(r.arena, v), consts, rows_w.nib(r.device.generation(), 2) == 1, slotted, std.mem.indexOf(u8, v.name, "gateup") != null, ix);
    const lib = try r.ownResource(try mtl.Library.fromSource(r.device, text, mtl.CompileOptions.mlx()));
    const nv = try r.arena.create(Variant);
    nv.* = v.*;
    nv.pipe = try r.ownResource(try mtl.Pipeline.init(r.device, lib, try std.fmt.allocPrintSentinel(r.arena, "{s}", .{v.name}, 0), false));
    nv.text = text;
    try r.variants.put(r.arena, try r.arena.dupe(u8, key), nv);
    return nv;
}

/// `name`, then `|fsr`, `|ix` and `|NAME=VALUE` per constant: the key a patched variant is kept under.
fn variantKey(w: *std.Io.Writer, name: []const u8, slotted: bool, ix: bool, consts: []const Const) std.Io.Writer.Error!void {
    try w.writeAll(name);
    if (slotted) try w.writeAll("|fsr");
    if (ix) try w.writeAll("|ix");
    for (consts) |c| try w.print("|{s}={d}", .{ c.name, c.value });
}

/// `role` launched as recorded at `as_rows` rows on its kernel at `consts` (Run.callAs when there are none).
pub fn callAs(r: *Run, role: []const u8, as_rows: usize, ins: []const Buf, outs: []const Buf, consts: []const Const) !void {
    if (consts.len == 0 and !(r.fsr != null and r.fsr.?.pool != null and std.mem.indexOf(u8, role, "qa_expert_") != null)) return r.callAs(role, as_rows, ins, outs);
    if (r.skip & Run.class(role) != 0) return;
    if (r.hcskip != 0) for ([_][]const u8{ "hc_norm", "hc_down", "hc_up" }, 0..) |n, i| {
        if (r.hcskip & (@as(u32, 1) << @intCast(i)) != 0 and std.mem.indexOf(u8, role, n) != null) return;
    };
    var name: [96]u8 = undefined;
    const s = r.roles.get(try std.fmt.bufPrint(&name, "{s}|{d}", .{ role, as_rows })) orelse return error.NoSite;
    const original = try patched(r, s.v, consts);
    if (bands(r, role, as_rows, consts, s)) {
        const gate = s.grid.height == 64;
        try r.bindV(try bandFour(r, original, gate), ins, outs);
        r.enc.dispatchThreads(mtl.Size.of(64, 4 * s.grid.depth, s.grid.height / 4), s.tg);
    } else {
        try r.bindV(original, ins, outs);
        r.enc.dispatchThreads(s.grid, s.tg);
    }
    if (!r.serial) r.enc.barrier();
}

/// Reorder Q8 visits so a band of channels runs across all rows; each visit keeps the original dot and reduction.
fn bandFour(r: *Run, original: *Variant, gate: bool) !*Variant {
    var tmp: [512]u8 = undefined;
    const key = try std.fmt.bufPrint(&tmp, "{s}|{s}", .{ if (r.q8_unpack) "q8-fast" else "q8-band4", original.name });
    if (r.variants.get(key)) |hit| return hit;
    const y = "threadgroup_position_in_grid.y";
    const z = "threadgroup_position_in_grid.z";
    if (std.mem.count(u8, original.text, z) != 1 or
        std.mem.count(u8, original.text, y) != @as(usize, if (gate) 2 else 1)) return error.BadQ8Grid;
    const a = r.arena;
    const first = try std.mem.replaceOwned(u8, a, original.text, y, "(threadgroup_position_in_grid.z * 4 + threadgroup_position_in_grid.y % 4)");
    // Avoid re-substituting the z inserted in the new channel coordinate.
    const xyz = if (gate) "const int p = int(threadgroup_position_in_grid.z)" else "const int pair = int(threadgroup_position_in_grid.z)";
    if (std.mem.count(u8, first, xyz) != 1) return error.BadQ8Visit;
    const replacement = if (gate) "const int p = int(threadgroup_position_in_grid.y / 4)" else "const int pair = int(threadgroup_position_in_grid.y / 4)";
    const grid = try std.mem.replaceOwned(u8, a, first, xyz, replacement);
    const text = if (r.q8_unpack) blk: {
        const signature = "inline void lane_codes(const device uint8_t* row, int v0, thread float* q) {";
        const specialized = "inline void lane_codes(const device uint8_t* row, int v0, thread float* q) {\n  // Q8 byte b is exact in FP32. At 2^23 the distance between adjacent floats is one.\n  if (BITS == 8 && VPT == 8) {\n    const uint2 u = *(const device uint2*)(row + v0);\n    for (int i = 0; i < 8; i++) {\n      const uint b = (u[i/4] >> (8*(i%4))) & 255u;\n      q[i] = as_type<float>(0x4b000000u | b) - 8388608.0f;\n    }\n    return;\n  }";
        if (std.mem.count(u8, grid, signature) != 1) return error.BadQ8Unpack;
        break :blk try std.mem.replaceOwned(u8, a, grid, signature, specialized);
    } else grid;
    const lib = try r.ownResource(try mtl.Library.fromSource(r.device, text, mtl.CompileOptions.mlx()));
    const next = try a.create(Variant);
    next.* = original.*;
    next.pipe = try r.ownResource(try mtl.Pipeline.init(r.device, lib, try std.fmt.allocPrintSentinel(a, "{s}", .{original.name}, 0), false));
    next.text = text;
    try r.variants.put(a, try a.dupe(u8, key), next);
    if (r.q8_unpack) {
        std.log.info("Q8_FAST compiled {s}", .{original.name});
    } else {
        std.log.info("Q8_BAND4 compiled {s}", .{original.name});
    }
    return next;
}

fn bands(r: *Run, role: []const u8, rows: usize, cs: []const Const, s: replay.Site) bool {
    if (!r.q8_band4 or rows < 2 or r.fsr != null or r.tp != null or r.shape.hidden != 2048 or
        r.shape.topk != 8 or r.shape.expert_width != 512 or r.shape.experts != 256 or cs.len != 4) return false;
    const gu = std.mem.eql(u8, role, "qa_expert_gateup@moe.gate");
    if (!gu and !std.mem.eql(u8, role, "qa_expert_down_y@moe.down")) return false;
    if (cs[0].value != 8 or cs[1].value != 64 or cs[2].value != 8 or cs[3].value != 64) return false;
    const h: usize = if (gu) 64 else 256;
    const p = if (gu) 9 * rows else (9 * rows + 1) / 2;
    return s.grid.width == 64 and s.grid.height == h and s.grid.depth == p and
        s.tg.width == 64 and s.tg.height == 1 and s.tg.depth == 1;
}

/// The one-row variant of `role` at `consts`, as callRows takes an override; null for the recorded width.
pub fn oneRow(r: *Run, role: []const u8, consts: []const Const) !?*Variant {
    if (consts.len == 0) return null;
    var name: [96]u8 = undefined;
    const s = r.roles.get(try std.fmt.bufPrint(&name, "{s}|1", .{role})) orelse return error.NoSite;
    return try patched(r, s.v, consts);
}

/// A width's two constants under the names a kernel declares them; none for the recorded 6/32 (null).
pub fn width(buf: *[2]Const, bits: []const u8, group: []const u8, w: ?[2]usize) []const Const {
    const v = w orelse return &.{};
    buf.* = .{ .{ .name = bits, .value = v[0] }, .{ .name = group, .value = v[1] } };
    return buf;
}

/// Expert widths as the expert kernels name them: routed (WB, WG) and shared (SWB, SWG), gate/up and down apart.
pub const Experts = struct { gu: [4]usize, down: [4]usize };

pub fn four(buf: *[4]Const, w: [4]usize) []const Const {
    buf.* = .{ .{ .name = "WB", .value = w[0] }, .{ .name = "WG", .value = w[1] }, .{ .name = "SWB", .value = w[2] }, .{ .name = "SWG", .value = w[3] } };
    return buf;
}

/// The routed and shared experts on the recorded any-width kernels at `w` (Run.experts' recorded path).
pub fn experts(r: *Run, gu_role: []const u8, down_role: []const u8, x: Buf, lg: Buf, e_direct: [18]Buf, act: Buf, pick: Buf, wts: Buf, rows_buf: Buf, y: Buf, w: Experts) !void {
    if (r.skip & (1 << 2) != 0) return;
    var e = e_direct;
    var cg: [4]Const = undefined;
    var cd: [4]Const = undefined;
    if (r.sb_index) try @import("scale_index.zig").bind(r, &e, experts4.q4(four(&cg, w.gu)), experts4.q4(four(&cd, w.down)));
    if (r.fsr) |stream| if (stream.pool != null) stream.bind(r, 18, 19, 0);
    r.enc.setBuffer(rows_buf.b, rows_buf.off, 17); // the 4/32 gate/up's row count (experts4.gated)
    try callAs(r, gu_role, r.rows, &.{ x, lg, e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7], e[8], e[9], e[10], e[11] }, &.{ act, pick, wts }, four(&cg, w.gu));
    if (r.fsr) |stream| if (stream.pool != null) stream.bind(r, 10, 11, 0);
    try callAs(r, down_role, r.rows, &.{ act, pick, e[12], e[13], e[14], e[15], e[16], e[17], rows_buf }, &.{y}, four(&cd, w.down));
}

/// A pack hyper-connection: its seven tensors, and its `.widths` table (down, up) when not 6/32.
pub fn hcOf(r: *Run, comptime fmt: []const u8, args: anytype) !Hc {
    var name: [96]u8 = undefined;
    const stem = try std.fmt.bufPrint(&name, fmt, args);
    var full: [128]u8 = undefined;
    const parts = [_][]const u8{ "scale", "down.w", "down.s", "down.b", "up.w", "up.s", "up.b" };
    var out: [7]Buf = undefined;
    for (parts, 0..) |p, i| out[i] = try r.load(try std.fmt.bufPrint(&full, "{s}.{s}", .{ stem, p }));
    var hc: Hc = .{ .scale = out[0], .dw = out[1], .ds = out[2], .db = out[3], .uw = out[4], .us = out[5], .ub = out[6] };
    const widths = try std.fmt.bufPrint(&full, "{s}.widths", .{stem}); // any width but 6/32 (pack.putHc)
    if (r.index.contains(widths)) {
        const v = try table(r, widths);
        if (v.len != 4) return error.BadPackTable;
        hc.w = .{ .{ v[0], v[1] }, .{ v[2], v[3] } };
    }
    return hc;
}

/// The loader's width and expert-layout transformations before compilation.
pub fn source(a: std.mem.Allocator, original: []const u8, consts: []const Const, half_lanes: bool, slotted: bool, gate_up: bool, ix: bool) ![]const u8 {
    var text = original;
    for (consts) |c| text = try constant(a, text, c.name, c.value);
    if (experts4.halfApplies(text, consts) and half_lanes) text = try experts4.half(a, text);
    if (experts4.applies(text, consts)) text = try experts4.balanced(a, text);
    if (experts4.gateApplies(text, consts)) text = try experts4.gated(a, text);
    if (ix) text = try experts4.indexed(a, text, consts);
    if (slotted) text = try @import("fsr_source.zig").patch(a, text, if (gate_up) .gate else .down);
    return text;
}
