//! Opt-in TF_DSV41_EXL3_ROUND (docs/dsv41-exl3-round-proof.md): dense mcg sums rounded once from the exact sum.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const x3 = @import("exl3_proj").exl3_projection;
const nax = @import("exl3_proj").exl3_nax;
const glue = @import("glue.zig");
const lane = @import("exl3_lane.zig");
const x3_dec = @import("exl3_decode_lane.zig");
const xd = @import("exl3_exact_dense.zig");
const copies_ = @import("exl3_exact_copies.zig");
const weights = @import("weights.zig");
const Config = @import("dsv41").config.Config;
pub const check = @import("exl3_round_check.zig");

const Ref = glue.Ref;
pub const Matrix = x3.Matrix;
pub const Entry = copies_.Entry;

/// Rows of one launch: sixteen 16-row groups, each one decode of the weights.
pub const max_rows: u32 = 256;
pub const max_wave = xd.max_wave;
/// K slices (simdgroups) of the one-row kernel's threadgroup; its integer sums are the same at any count.
pub const row_slices: u32 = 16;

/// The tensor kernels' text (after core's tensor-unit decode and the digit helpers) and the 64-bit kernels'.
pub const units_text = xd.units_text ++ sources.dsv41.exl3_round_units;
pub const wide_text = sources.core_exl3_walk ++ sources.dsv41.exl3_round_wide ++ sources.dsv41.exl3_round_row;

/// The kernels' TfDsv41X3rArgs and TfDsv41X3rWide.
const Args = extern struct { rows: u32, k: u32, n: u32, g0: u32 = 0 };
const Wide = extern struct { k: u32, n: u32, halves: u32, codebook: u32, direct: u32, pad0: u32 = 0, pad1: u32 = 0, pad2: u32 = 0 };

/// The matrices the lane sums: the exact lane's shapes (mcg at 6 or 8 bits a weight, K in whole 256s up to 8192).
pub const eligible = xd.eligible;
pub const eligibleShape = xd.eligibleShape;

fn align16(bytes: usize) usize {
    return (bytes + 15) & ~@as(usize, 15);
}

/// Threadgroups of 512 k the digit kernel takes over one row.
fn kGroups(k: usize) u32 {
    return @intCast((k + 511) / 512);
}

fn tiles(rows: usize) u32 {
    return @intCast((rows + 3) / 4);
}

/// One projection's scratch slices: rotated rows, sums, x digits, row flags, the wide grid, the wide rows' list.
pub const Slices = struct {
    rot: usize = 0,
    sums: usize,
    digits: usize,
    flags: usize,
    count: usize,
    list: usize,
    end: usize,

    pub fn of(k: usize, n: usize, rows: usize) !Slices {
        const sums = try x3.rotatedBytes(k, rows);
        const plane = align16(try std.math.mul(usize, try std.math.mul(usize, n, rows), 4));
        const digits = try std.math.add(usize, sums, plane);
        const flags = digits + 64 * ((rows + 15) / 16) * k;
        const count = flags + align16(rows * 4);
        const list = count + 16;
        return .{ .sums = sums, .digits = digits, .flags = flags, .count = count, .list = list, .end = list + align16(rows * 4) };
    }
};

pub fn span(k: usize, n: usize, rows: usize) !usize {
    return (try Slices.of(k, n, rows)).end;
}

/// The most rows of `rows` whose `items` launches of K x N fit `bytes` of scratch side by side.
pub fn step(k: usize, n: usize, rows: u32, items: usize, bytes: usize) !u32 {
    var r: u32 = @min(rows, max_rows);
    while (r > 0) : (r = if (r > 16) (r - 1) & ~@as(u32, 15) else r - 1) {
        if (items * try span(k, n, r) <= bytes) return r;
    }
    return error.ScratchTooSmall;
}

/// The lane's scratch: a full launch of every shape (the head at its 16 rows), decode's waves side by side.
pub fn scratchBytes(c: *const Config) !usize {
    if (c.format != .exl3) return 0;
    var buf: [11][2]usize = undefined;
    var most: usize = 0;
    for (lane.shapes(c, &buf), 0..) |s, i| {
        if (!eligibleShape(s[0], s[1], .mcg, 12)) continue;
        const at_once: usize = if (i == 3) max_wave else if (i >= 9) 1 else 4;
        // the shared expert's w1 and w3 are one launch of two
        const whole: usize = if (i == 7) 2 else 1;
        most = @max(most, at_once * try span(s[0], s[1], xd.tier_rows));
        most = @max(most, whole * try span(s[0], s[1], if (i == 9) lane.head_max_rows else max_rows));
    }
    return most;
}

fn view(r: Ref) x3.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

fn at(r: Ref, bytes: usize) Ref {
    return .{ .buf = r.buf, .off = r.off + bytes };
}

fn rowsOf(m: Matrix, count: usize, f32_out: bool) x3.Rows {
    return .{ .count = count, .x_stride = m.k, .y_stride = m.n, .output = if (f32_out) .f32 else .bf16 };
}

pub const kernel_names = [12][:0]const u8{ "tf_dsv41_x3r_clear", "tf_dsv41_x3r_prep", "tf_dsv41_x3r_12_1", "tf_dsv41_x3r_12_2", "tf_dsv41_x3r_12_3", "tf_dsv41_x3r_12_4", "tf_dsv41_x3r_16_1", "tf_dsv41_x3r_16_2", "tf_dsv41_x3r_16_3", "tf_dsv41_x3r_16_4", "tf_dsv41_x3r_wide", "tf_dsv41_x3r_row" };

pub const Pipes = struct {
    clear: mtl.Pipeline,
    prep: mtl.Pipeline,
    /// [6 bpw, 8 bpw][16-row tiles of digit rows - 1]
    sums: [2][4]mtl.Pipeline,
    wide: mtl.Pipeline,
    /// one row of a 6 bpw matrix, rotate_in fused
    row: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipes {
        return loadSource(device, units_text, wide_text);
    }

    pub fn loadSource(device: mtl.Device, units: []const u8, wide: []const u8) !Pipes {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const ul = try mtl.Library.fromSource(device, units, mtl.CompileOptions.mlx());
        defer ul.deinit();
        const wl = try mtl.Library.fromSource(device, wide, mtl.CompileOptions.mlx());
        defer wl.deinit();
        var made: [12]mtl.Pipeline = undefined;
        var n: usize = 0;
        errdefer for (made[0..n]) |q| q.deinit();
        for (kernel_names, 0..) |name, i| {
            made[i] = try mtl.Pipeline.init(device, if (i >= 10) wl else ul, name, false);
            n = i + 1;
        }
        for (made[2..10]) |q| if (q.maxThreads() < 256) return error.Exl3RoundThreads;
        if (made[0].maxThreads() < 32 or made[1].maxThreads() < 32 or made[10].maxThreads() < 32) return error.Exl3RoundThreads;
        if (made[11].maxThreads() < row_slices * 32) return error.Exl3RoundThreads;
        return .{ .clear = made[0], .prep = made[1], .sums = .{ made[2..6].*, made[6..10].* }, .wide = made[10], .row = made[11] };
    }

    pub fn deinit(p: *Pipes) void {
        p.clear.deinit();
        p.prep.deinit();
        for (p.sums) |set| for (set) |q| q.deinit();
        p.wide.deinit();
        p.row.deinit();
    }
};

/// A launch's kernels: tensor units with the wide kernel for flagged rows; tests: wide or one-row kernel alone.
pub const Path = enum { units, direct, row };

/// The kernels and the K-contiguous copies made at load
pub const Lane = struct {
    pipes: Pipes,
    copies: copies_.Copies,
    /// tests: counts the one-row kernel's launches
    row_seen: ?*u64 = null,

    /// The switch asked for this lane: a GPU without tensor units, or one whose sums fail the check, refuses it.
    pub fn load(device: mtl.Device, base: *const x3.Pipelines) !Lane {
        if (!device.tensorUnits()) {
            std.log.err("dsv41 metal: TF_DSV41_EXL3_ROUND=1 needs a GPU with tensor units (M5 or later)", .{});
            return error.Exl3RoundNeedsTensorUnits;
        }
        var pipes = try Pipes.load(device);
        errdefer pipes.deinit();
        const wrong = try check.run(device, &pipes, base);
        if (wrong != 0) {
            std.log.err("dsv41 metal: TF_DSV41_EXL3_ROUND=1 refused: {d} of this GPU's test sums are not the exact sum rounded once", .{wrong});
            return error.Exl3RoundSelfCheck;
        }
        return .{ .pipes = pipes, .copies = try copies_.Copies.load(device) };
    }

    pub fn deinit(l: *Lane) void {
        l.copies.deinit();
        l.pipes.deinit();
    }

    pub fn find(l: *const Lane, m: Matrix) ?Entry {
        return l.copies.find(m);
    }

    /// K-contiguous copies of the eligible matrices of `mats` not yet copied; returns how many it made.
    pub fn repack(l: *Lane, a: std.mem.Allocator, device: mtl.Device, mats: []const Matrix) !usize {
        var take: std.ArrayList(Matrix) = .empty;
        defer take.deinit(a);
        each: for (mats) |m| {
            if (!eligible(m) or l.find(m) != null) continue;
            for (take.items) |t| if (copies_.key(t) == copies_.key(m)) continue :each;
            try take.append(a, m);
        }
        try l.copies.repack(a, device, take.items);
        return take.items.len;
    }

    fn args(m: Matrix, rows: usize, g0: u32) Args {
        return .{ .rows = @intCast(rows), .k = @intCast(m.k), .n = @intCast(m.n), .g0 = g0 };
    }

    /// Before the digits (beside rotate_in): the launch's row flags and its wide grid emptied.
    fn clear(l: *const Lane, e: mtl.ComputeEncoder, m: Matrix, s: Ref, v: Slices, rows: usize) void {
        e.setPipeline(l.pipes.clear);
        x3.bind(e, view(at(s, v.flags)), 0);
        x3.bind(e, view(at(s, v.count)), 1);
        e.setValue(args(m, rows, 0), 2);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
    }

    fn prep(l: *const Lane, e: mtl.ComputeEncoder, m: Matrix, s: Ref, v: Slices, rows: usize) void {
        e.setPipeline(l.pipes.prep);
        x3.bind(e, view(at(s, v.rot)), 0);
        x3.bind(e, view(at(s, v.digits)), 1);
        e.setValue(args(m, rows, 0), 2);
        x3.bind(e, view(at(s, v.flags)), 3);
        x3.bind(e, view(at(s, v.count)), 4);
        x3.bind(e, view(at(s, v.list)), 5);
        e.dispatchGroups(mtl.Size.of(kGroups(m.k), rows, 1), mtl.Size.of(32, 1, 1));
    }

    /// Every unflagged row's sums from the int8 products: whole 16-row groups, then the last group.
    fn sums(l: *const Lane, e: mtl.ComputeEncoder, m: Matrix, copy: Entry, s: Ref, v: Slices, rows: usize) void {
        const wide8 = @intFromBool(m.width.halves == 16);
        const full: u32 = @intCast(rows / 16);
        const rest = rows % 16;
        for ([2]u32{ full, @intFromBool(rest != 0) }, 0..) |groups, i| {
            if (groups == 0) continue;
            e.setPipeline(l.pipes.sums[wide8][if (i == 0) 3 else tiles(rest) - 1]);
            x3.bind(e, view(at(s, v.digits)), 0);
            e.setBuffer(copy.buf, copy.off, 1);
            x3.bind(e, view(at(s, v.sums)), 2);
            e.setValue(args(m, rows, if (i == 0) 0 else full), 3);
            x3.bind(e, view(at(s, v.flags)), 4);
            e.dispatchGroups(mtl.Size.of(m.n / 32, groups, 1), mtl.Size.of(256, 1, 1));
        }
    }

    /// Rows in two 64-bit limbs a thread, any half, IEEE's Inf and NaN: the listed rows, or (`all`) every row.
    fn wide(l: *const Lane, e: mtl.ComputeEncoder, m: Matrix, copy: Entry, s: Ref, v: Slices, all: ?usize) void {
        e.setPipeline(l.pipes.wide);
        x3.bind(e, view(at(s, v.rot)), 0);
        e.setBuffer(copy.buf, copy.off, 1);
        x3.bind(e, view(at(s, v.sums)), 2);
        e.setValue(Wide{ .k = @intCast(m.k), .n = @intCast(m.n), .halves = m.width.halves, .codebook = @intCast(@backingInt(m.codebook)), .direct = @intFromBool(all != null) }, 3);
        x3.bind(e, view(at(s, v.list)), 4);
        if (all) |rows| {
            e.dispatchGroups(mtl.Size.of(m.n, rows, 1), mtl.Size.of(32, 1, 1));
        } else e.dispatchIndirect(s.buf, s.off + v.count, mtl.Size.of(32, 1, 1));
    }

    /// One row of a 6 bpw matrix, its sums at `v.sums` of `s`: raw bf16 `in`, or (`rotated`) the scratch's halves.
    pub fn row(l: *const Lane, e: mtl.ComputeEncoder, it: lane.Wave, s: Ref, v: Slices, rotated: bool) !void {
        const in = if (rotated) at(s, v.rot) else it.in;
        const m = it.m;
        // the kernel is written for 6-bit mcg, K <= 8192 and tiles on 4-byte offsets
        if (!rowTakes(m, 1)) return error.InvalidExl3View;
        try x3.check(m.trellis, try m.storageBytes(), 4);
        try x3.check(view(in), m.k * 2, 2);
        try x3.check(view(at(s, v.sums)), m.n * 4, 4);
        try x3.disjoint(view(in), m.k * 2, view(at(s, v.sums)), m.n * 4);
        // the fused rotate_in reads the scales, as f16 or as packed signs
        const su_bytes = m.k * 2 / (if (m.suh_format == .packed_signs) @as(usize, 16) else 1);
        if (!rotated) {
            try x3.check(m.suh, su_bytes, 2);
            try x3.disjoint(m.suh, su_bytes, view(at(s, v.sums)), m.n * 4);
        }
        const a: x3.Args = .{ .k = @intCast(m.k), .n = @intCast(m.n), .rows = 1, .halves = m.width.halves, .codebook = @intCast(@backingInt(m.codebook)), .su_signs = @intFromBool(m.suh_format == .packed_signs), .sv_signs = 0, .has_bias = 0, .output_f32 = 1, .input_ids = 0, .output_ids = 0, .routed = 0, .expert_id = row_slices, .repeat = @intFromBool(rotated), .x_stride = m.k, .y_stride = m.n, .tile_k_stride = try m.kStride(), .tile_n_stride = m.nStride() };
        e.setPipeline(l.pipes.row);
        x3.bind(e, view(in), 0);
        x3.bind(e, m.suh, 1);
        x3.bind(e, m.trellis, 2);
        x3.bind(e, view(at(s, v.sums)), 3);
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of(m.n / 16, 1, 1), mtl.Size.of(row_slices * 32, 1, 1));
        if (l.row_seen) |seen| seen.* += 1;
    }

    /// Each item's sums in its slice, stage by stage and side by side; `base` issues rotate_in in the first stage.
    fn stages(l: *const Lane, base: ?*const x3.Pipelines, e: mtl.ComputeEncoder, items: []const lane.Wave, ents: []const Entry, offs: []const usize, rows: u32, scratch: Ref, path: Path) !void {
        var v: [max_wave]Slices = undefined;
        var one: [max_wave]bool = undefined;
        var all = true;
        for (items, offs, 0..) |it, off, i| {
            if (rows == 0 or rows > max_rows or !eligible(it.m)) return error.InvalidExl3Rows;
            v[i] = try Slices.of(it.m.k, it.m.n, rows);
            try x3.check(view(at(scratch, off)), v[i].end, 16);
            one[i] = path == .row or (path == .units and base != null and rowTakes(it.m, rows));
            if (path == .row and !rowTakes(it.m, rows)) return error.InvalidExl3Rows;
            all = all and one[i];
            // a one-row item needs no rotate_in, digits or flags: its kernel shares the launch's first stage
            if (one[i]) {
                try l.row(e, it, at(scratch, off), v[i], path == .row);
                continue;
            }
            if (base) |b| try nax.encodeRotateIn(b, e, it.m, view(it.in), view(at(scratch, off)), rowsOf(it.m, rows, it.f32_out));
            if (path == .units) l.clear(e, it.m, at(scratch, off), v[i], rows);
        }
        if (base != null or path != .direct) e.barrier();
        if (all) return;
        if (path == .direct) {
            for (items, ents, offs, 0..) |it, r, off, i| l.wide(e, it.m, r, at(scratch, off), v[i], rows);
            return e.barrier();
        }
        for (items, offs, 0..) |it, off, i| if (!one[i]) l.prep(e, it.m, at(scratch, off), v[i], rows);
        e.barrier();
        // the tensor kernels leave a flagged row to the wide kernel, so the two share a stage
        for (items, ents, offs, 0..) |it, r, off, i| {
            if (one[i]) continue;
            l.sums(e, it.m, r, at(scratch, off), v[i], rows);
            l.wide(e, it.m, r, at(scratch, off), v[i], null);
        }
        e.barrier();
    }

    /// The sums of rotated rows already in `scratch`'s first slice, left in its sums slice (tests, load's check).
    pub fn sumsOf(l: *const Lane, e: mtl.ComputeEncoder, m: Matrix, ent: Entry, rows: u32, scratch: Ref, path: Path) !Slices {
        const one = [1]lane.Wave{.{ .m = m, .in = scratch, .out = scratch }};
        try l.stages(null, e, &one, &.{ent}, &.{0}, rows, scratch, path);
        return Slices.of(m.k, m.n, rows);
    }

    /// 1-8 projections of 1-256 rows, each in its own scratch slice, then every rotate_out.
    pub fn wave(l: *const Lane, base: *const x3.Pipelines, e: mtl.ComputeEncoder, items: []const lane.Wave, ents: []const Entry, rows: u32, scratch: Ref, trail_barrier: bool) !void {
        if (items.len == 0 or items.len > max_wave or items.len != ents.len) return error.InvalidExl3Rows;
        var offs: [max_wave]usize = undefined;
        var need: usize = 0;
        for (items, 0..) |it, i| {
            offs[i] = need;
            need += try span(it.m.k, it.m.n, rows);
        }
        if (scratch.buf.length() -| scratch.off < need) return error.ScratchTooSmall;
        try l.stages(base, e, items, ents, offs[0..items.len], rows, scratch, .units);
        for (items, 0..) |it, i| {
            const sv = at(scratch, offs[i] + try x3.rotatedBytes(it.m.k, rows));
            try nax.encodeRotateOut(base, e, it.m, view(sv), view(it.out), rowsOf(it.m, rows, it.f32_out));
        }
        if (trail_barrier) e.barrier();
    }

    /// The shared expert's w1 and w3 staged together, then the default lane's SwiGLU over their sums.
    pub fn gateUp(l: *const Lane, base: *const x3.Pipelines, gu: *const x3.gate_up.Pipelines, e: mtl.ComputeEncoder, w1: Matrix, w3: Matrix, r1: Entry, r3: Entry, in: Ref, y: Ref, yq: Ref, rows: u32, limit: f32, scratch: Ref) !void {
        const half = try span(w1.k, w1.n, rows);
        if (scratch.buf.length() -| scratch.off < 2 * half) return error.ScratchTooSmall;
        const items = [2]lane.Wave{ .{ .m = w1, .in = in, .out = y }, .{ .m = w3, .in = in, .out = yq } };
        try l.stages(base, e, &items, &.{ r1, r3 }, &.{ 0, half }, rows, scratch, .units);
        const rot_bytes = try x3.rotatedBytes(w1.k, rows);
        try x3_dec.swigluSums(gu, e, w1, w3, view(in), y, yq, view(at(scratch, rot_bytes)), view(at(scratch, half + rot_bytes)), rows, limit);
        e.barrier();
    }
};

/// Whether a launch of `rows` rows of `m` goes to the one-row kernel: 6 bpw, its tiles on 4-byte offsets.
pub fn rowTakes(m: Matrix, rows: u32) bool {
    if (rows != 1 or m.width.halves != 12 or !eligible(m)) return false;
    return m.trellis.offset % 4 == 0 and m.nStride() % 4 == 0 and (m.kStride() catch return false) % 4 == 0;
}

/// The rows the last units launch of this shape sent to the wide kernel, read from its scratch slice.
pub fn listed(scratch: Ref, k: usize, n: usize, rows: usize) !u32 {
    const v = try Slices.of(k, n, rows);
    return std.mem.readInt(u32, (scratch.buf.contents() + scratch.off + v.count + 4)[0..4], .little);
}

/// the copy made at load for this matrix
pub fn entry(p: *const lane.Pipes, m: Matrix) ?Entry {
    return if (p.round) |*l| l.find(m) else null;
}

fn usesTensorOps(p: *const lane.Pipes, m: Matrix, rows: u32, f32_out: bool) bool {
    // plain decode and every verify launch must round the same sum
    if (rows <= @import("launch_rows.zig").max_rows) return false;
    return p.tensorops != null and lane.x3_to.supports(m, rows, rowsOf(m, rows, f32_out));
}

/// use ROUND unless TensorOps can run this projection
pub fn entryFor(p: *const lane.Pipes, m: Matrix, rows: u32, f32_out: bool) ?Entry {
    const l = if (p.round) |*v| v else return null;
    if (usesTensorOps(p, m, rows, f32_out)) return null;
    return l.find(m);
}

const WaveKind = enum { none, individual, whole };

fn waveEntries(p: *const lane.Pipes, items: []const lane.Wave, rows: u32, ents: *[max_wave]Entry) WaveKind {
    if (p.round == null or rows == 0) return .none;
    var n: usize = 0;
    for (items, 0..) |it, i| {
        const ent = entryFor(p, it.m, rows, it.f32_out) orelse continue;
        if (items.len > max_wave or rows > max_rows) return .individual;
        ents[i] = ent;
        n += 1;
    }
    if (n == 0) return .none;
    return if (n == items.len) .whole else .individual;
}

/// whether ROUND can run the whole wave if scratch has enough space
pub fn takesRows(p: *const lane.Pipes, items: []const lane.Wave, rows: u32) bool {
    var ents: [max_wave]Entry = undefined;
    return waveEntries(p, items, rows, &ents) == .whole;
}

/// `lane.proj` under the switch: launches of the rows the scratch holds, a barrier after each.
pub fn proj(p: *const lane.Pipes, e: mtl.ComputeEncoder, m: Matrix, ent: Entry, in: Ref, out: Ref, rows: u32, f32_out: bool, scratch: Ref) !void {
    const ob: usize = if (f32_out) 4 else 2;
    const st = try step(m.k, m.n, rows, 1, scratch.buf.length() -| scratch.off);
    var r: u32 = 0;
    while (r < rows) : (r += st) {
        const n = @min(st, rows - r);
        const one = [1]lane.Wave{.{ .m = m, .in = at(in, @as(usize, r) * m.k * 2), .out = at(out, @as(usize, r) * m.n * ob), .f32_out = f32_out }};
        try p.round.?.wave(&p.proj, e, &one, &.{ent}, n, scratch, true);
    }
}

/// `lane.projWaveBatch` under the switch for a wave with a copy: staged together when all have one and it fits.
pub fn waveBatch(p: *const lane.Pipes, e: mtl.ComputeEncoder, items: []const lane.Wave, rows: u32, scratch: Ref, trail_barrier: bool) !bool {
    var ents: [max_wave]Entry = undefined;
    switch (waveEntries(p, items, rows, &ents)) {
        .none => return false,
        .individual => {
            // proj ends each launch with a barrier before the next one can reuse scratch
            for (items) |it| try lane.proj(p, e, it.m, it.in, it.out, rows, it.f32_out, scratch);
            return true;
        },
        .whole => {},
    }
    var need: usize = 0;
    for (items) |it| need += try span(it.m.k, it.m.n, rows);
    if (need <= scratch.buf.length() -| scratch.off) {
        try p.round.?.wave(&p.proj, e, items, ents[0..items.len], rows, scratch, trail_barrier);
        return true;
    }
    for (items, 0..) |it, i| try proj(p, e, it.m, ents[i], it.in, it.out, rows, it.f32_out, scratch);
    return true;
}

/// split a mixed pair before SwiGLU when TensorOps can run only one projection
pub fn gateUp(p: *const lane.Pipes, e: mtl.ComputeEncoder, w1: Matrix, w3: Matrix, in: Ref, y: Ref, yq: Ref, rows: u32, limit: f32, scratch: Ref) !bool {
    if (rows == 0 or w1.k != w3.k or w1.n != w3.n) return false;
    const r1 = entry(p, w1) orelse return false;
    const r3 = entry(p, w3) orelse return false;
    if (p.tensorops_moe) |*moe| {
        const gate = usesTensorOps(p, w1, rows, false);
        const up = usesTensorOps(p, w3, rows, false);
        if (gate and up) return false;
        if (gate or up) {
            // both projections must finish before SwiGLU writes to the same buffers
            try lane.proj(p, e, w1, in, y, rows, false, scratch);
            try lane.proj(p, e, w3, in, yq, rows, false, scratch);
            lane.x3_to_moe.encodeSwigluActq(moe, e, view(y), view(yq), view(y), view(yq), rows, @intCast(w1.n), limit);
            return true;
        }
    }
    const st = try step(w1.k, w1.n, rows, 2, scratch.buf.length() -| scratch.off);
    var r: u32 = 0;
    while (r < rows) : (r += st) {
        const n = @min(st, rows - r);
        const yo = @as(usize, r) * w1.n * 2;
        try p.round.?.gateUp(&p.proj, &p.gate_up, e, w1, w3, r1, r3, at(in, @as(usize, r) * w1.k * 2), at(y, yo), at(yq, yo), n, limit, scratch);
    }
    return true;
}

/// Whose matrices a load pass copies: the drafter's copies alone join the drafter's residency set.
pub const Part = enum { backbone, drafter };

/// Load's pass under the switch: copies of `layers`' eligible dense matrices and of `extra` (the head).
pub fn repackModel(a: std.mem.Allocator, device: mtl.Device, p: *lane.Pipes, layers: []const weights.Layer, extra: ?Matrix, follow: ?mtl.ResidencySet.Follow, part: Part) !void {
    const l = if (p.round) |*q| q else return;
    var mats: std.ArrayList(Matrix) = .empty;
    defer mats.deinit(a);
    try xd.collect(a, &mats, layers, extra);
    if (mats.items.len == 0) return;
    const before = l.copies.bytes;
    const first = l.copies.slabs.items.len;
    const made = try l.repack(a, device, mats.items);
    if (follow) |f| {
        for (l.copies.slabs.items[first..]) |b| f.join(f.ctx, b);
    } else if (part == .drafter and l.copies.unheld_first == null and l.copies.slabs.items.len > first) l.copies.unheld_first = first;
    const mib = (l.copies.bytes - before) >> 20;
    std.log.info("dsv41 metal: TF_DSV41_EXL3_ROUND {s}: {d} of {d} dense matrices copied K-contiguous ({d} MiB more) for launches outside TensorOps prefill", .{ @tagName(part), made, mats.items.len, mib });
}

test {
    _ = check;
}

test "dsv41 exl3 round host: a launch's slices follow each other, and the scratch holds a full launch of each shape" {
    const t = std.testing;
    const v = try Slices.of(5120, 1280, 256);
    try t.expectEqual(@as(usize, 256 * 5120 * 2), v.sums);
    try t.expectEqual(v.sums + 256 * 1280 * 4, v.digits);
    try t.expectEqual(v.digits + 64 * 16 * 5120, v.flags);
    try t.expectEqual(v.flags + 256 * 4, v.count);
    try t.expectEqual(v.count + 16 + 256 * 4, v.end);
    // 17 rows hold two groups of digit rows
    try t.expectEqual((try Slices.of(256, 128, 16)).flags + 64 * 256, (try Slices.of(256, 128, 17)).flags - 2 * 256 - 128 * 4);
    try t.expectEqual(@as(u32, 256), try step(5120, 1280, 4096, 1, try span(5120, 1280, 256)));
    try t.expectEqual(@as(u32, 128), try step(5120, 2304, 256, 2, 2 * try span(5120, 2304, 128)));
    try t.expectEqual(@as(u32, 3), try step(5120, 1280, 16, 4, 4 * try span(5120, 1280, 3)));
    try t.expectError(error.ScratchTooSmall, step(5120, 1280, 16, 1, 64));
}

test "dsv41 exl3 round host: only supported projections leave the wave for TensorOps" {
    const t = std.testing;
    // cached addresses let the copy table run without a device
    var p: lane.Pipes = .{
        .proj = undefined,
        .gate_up = undefined,
        .experts = undefined,
        .round = .{ .pipes = undefined, .copies = .{ .pipes = undefined } },
    };
    const table = &p.round.?.copies.table;
    defer table.deinit(t.allocator);
    const buf: mtl.Buffer = .{ .id = undefined, .gpu_addr = 256 };
    const dense: Matrix = .{ .trellis = .{ .buffer = buf }, .suh = undefined, .svh = undefined, .k = 5120, .n = 1280, .width = .{ .halves = 12 }, .codebook = .mcg };
    var head = dense;
    head.trellis.offset = 512;
    head.width.halves = 16;
    head.n = 129280;
    const wave = [_]lane.Wave{
        .{ .m = dense, .in = undefined, .out = undefined },
        .{ .m = head, .in = undefined, .out = undefined, .f32_out = true },
    };
    for (wave) |it| try table.put(t.allocator, copies_.key(it.m), .{ .buf = buf, .off = it.m.trellis.offset });
    for (1..max_rows + 1) |rows| try t.expect(takesRows(&p, &wave, @intCast(rows)));
    p.tensorops = @as(lane.x3_to.Pipelines, undefined);
    try checkVerifySums(&p, dense);
    var entries: [max_wave]Entry = undefined;
    for (1..max_rows + 1) |r| {
        const rows: u32 = @intCast(r);
        try t.expectEqual(head.trellis.offset, entryFor(&p, head, rows, true).?.off);
        if (rows <= 16) {
            try t.expect(takesRows(&p, &wave, rows));
            try t.expectEqual(dense.trellis.offset, entryFor(&p, dense, rows, false).?.off);
        } else {
            try t.expectEqual(WaveKind.individual, waveEntries(&p, &wave, rows, &entries));
            try t.expectEqual(WaveKind.none, waveEntries(&p, wave[0..1], rows, &entries));
            try t.expect(entryFor(&p, dense, rows, true) == null);
        }
    }
}

// one column of the 6 bit matrix with unit scales and no bias after input rotation
fn checkVerifySums(p: *const lane.Pipes, m: Matrix) !void {
    const t = std.testing;
    const a = t.allocator;
    const words = try a.alloc(i16, try m.storageBytes() / 2);
    defer a.free(words);
    @memset(std.mem.sliceAsBytes(words), 0xaa);
    const wf = try a.alloc(f16, m.k * m.n);
    defer a.free(wf);
    const w = try a.alloc(i16, wf.len);
    defer a.free(w);
    check.integers(m.width, words, m.k, m.n, wf, w);

    var x: [5120]f16 = @splat(0);
    x[0] = 23168;
    x[128] = 0x1.6ap-14;
    x[320] = -23168;
    // turbo sums alternate groups of 64 products in two fp32 accumulators
    var split = [_]f32{ 0, 0 };
    for (x, 0..) |v, k| split[k / 64 % 2] += @as(f32, v) * @as(f32, wf[k * m.n]);
    try t.expectEqual(@as(f32, -44752.25), split[0]);
    try t.expectEqual(@as(f32, 44752.25), split[1]);
    const turbo: u32 = @bitCast(split[0] + split[1]);
    const bits: *const [5120]u16 = @ptrCast(&x);
    const exact = check.rounded(bits, w, m.n, 0);
    try t.expectEqual(@as(u32, @bitCast(@as(f32, -0x1.5da08p-13))), exact);
    const plain = if (entryFor(p, m, 1, true) != null) exact else turbo;
    try t.expectEqual(exact, plain);
    for (2..17) |rows| {
        const verify = if (entryFor(p, m, @intCast(rows), true) != null) exact else turbo;
        try t.expectEqual(plain, verify);
    }
}
