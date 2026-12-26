//! Opt-in TF_DSV41_EXL3_EXACT (docs/dsv41-exl3-exact-proof.md): decode's dense mcg sums in the default's bits.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const x3 = @import("exl3_proj").exl3_projection;
const nax = @import("exl3_proj").exl3_nax;
const glue = @import("glue.zig");
const lane = @import("exl3_lane.zig");
const x3_dec = @import("exl3_decode_lane.zig");
const copies_ = @import("exl3_exact_copies.zig");
const weights = @import("weights.zig");
const x3w = @import("weights_exl3.zig");
const Config = @import("dsv41").config.Config;

const Ref = glue.Ref;
pub const Matrix = x3.Matrix;

/// Rows of one launch; longer launches keep the default lane.
pub const tier_rows: u32 = 16;
/// The walk's K slices the certificate and the fallback are written for (TF_EXL3_ROW_SPLIT_K's default).
pub const slices: u32 = 16;
/// Items of one staged wave (attention's first wave has up to 4, wo_a's groups up to 8).
pub const max_wave = 8;
/// The proof's K bound is 65536; the release's widest K is 8192 (wo_b).
pub const max_k: usize = 8192;
/// A flagged sum is listed as row << 20 | column.
pub const max_n: usize = 1 << 20;

/// The tensor kernels' text (after core's tensor-unit decode) and the fallback's (after core's walk).
pub const units_text = sources.core_exl3_nax ++ sources.dsv41.exl3_exact_units;
pub const walk_text = sources.core_exl3_walk ++ sources.dsv41.exl3_exact_walk;

/// The kernels' TfDsv41X3xArgs.
const Args = extern struct { rows: u32, k: u32, n: u32, tm16: u32, w: u32 = slices, cap: u32, pad0: u32 = 0, pad1: u32 = 0 };

/// The shapes, widths and codebook the kernels and the proof take: mcg at 6 or 8 bits a weight, K in whole 256s.
pub fn eligibleShape(k: usize, n: usize, book: x3.format.Codebook, halves: u16) bool {
    if (book != .mcg or (halves != 12 and halves != 16)) return false;
    return k != 0 and n != 0 and k % 256 == 0 and n % 128 == 0 and k <= max_k and n < max_n;
}

pub fn eligible(m: Matrix) bool {
    m.validate() catch return false;
    return eligibleShape(m.k, m.n, m.codebook, m.width.halves);
}

/// Whether `rows` rows over `work` weights (K x N, summed over a wave's `items`) are faster here than on the walk.
pub fn faster(work: usize, rows: u32, items: usize) bool {
    // by the timings of the proof's section 10; both lanes give the same bits, so this choice changes no output
    if (rows == 0 or rows > tier_rows) return false;
    const from: u32 = if (work >= 1 << 28) 1 else if (work >= 1 << 26) 2 else if (work >= 1 << 25) 3 else if (items > 1)
        (if (work >= 1 << 22) 3 else if (work >= 1 << 21) 5 else return false)
    else if (work >= 5 << 20) 5 else return false;
    return rows >= from;
}

fn align16(bytes: usize) usize {
    return (bytes + 15) & ~@as(usize, 15);
}

/// 16-row tiles of digit rows for `rows` rows (four digit rows a row).
fn tiles(rows: usize) u32 {
    return @intCast((rows + 3) / 4);
}

/// One projection's scratch slices: rotated rows, sums, x digits, certificate row sums, flag count, flag list.
const Slices = struct {
    rot: usize = 0,
    sums: usize,
    digits: usize,
    row_s: usize,
    count: usize,
    list: usize,
    end: usize,

    fn of(k: usize, n: usize, rows: usize) !Slices {
        const sums = try x3.rotatedBytes(k, rows);
        const plane = align16(try std.math.mul(usize, try std.math.mul(usize, n, rows), 4));
        const digits = try std.math.add(usize, sums, plane);
        const row_s = digits + 16 * @as(usize, tiles(rows)) * k;
        const count = row_s + @as(usize, tier_rows) * slices * 4;
        const list = count + 16;
        return .{ .sums = sums, .digits = digits, .row_s = row_s, .count = count, .list = list, .end = try std.math.add(usize, list, plane) };
    }
};

/// Scratch one projection of `rows` rows takes here; the list holds every sum, so it cannot overflow.
pub fn span(k: usize, n: usize, rows: usize) !usize {
    return (try Slices.of(k, n, rows)).end;
}

/// Scratch for the release's launches with the switch on: the head alone, wo_a's eight groups, four of the rest.
pub fn scratchBytes(c: *const Config) !usize {
    if (c.format != .exl3) return 0;
    var buf: [11][2]usize = undefined;
    var most: usize = 0;
    for (lane.shapes(c, &buf), 0..) |s, i| {
        if (s[0] % 256 != 0 or s[1] % 128 != 0 or s[0] > max_k or s[1] >= max_n) continue;
        const at_once: usize = if (i == 3) max_wave else if (i >= 9) 1 else 4;
        most = @max(most, at_once * try span(s[0], s[1], tier_rows));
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

const key = copies_.key;

/// A matrix's K-contiguous copy and its columns' norms.
pub const Entry = struct { copy: copies_.Entry, norms: Ref };

pub const Pipes = struct {
    prep: mtl.Pipeline,
    /// [6 bpw, 8 bpw][16-row tiles of digit rows - 1]
    sums: [2][4]mtl.Pipeline,
    colnorm: mtl.Pipeline,
    redo: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipes {
        return loadSource(device, units_text, walk_text);
    }

    /// The same kernels from other text: the device test's controls edit it.
    pub fn loadSource(device: mtl.Device, units: []const u8, walk: []const u8) !Pipes {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const ul = try mtl.Library.fromSource(device, units, mtl.CompileOptions.mlx());
        defer ul.deinit();
        const wl = try mtl.Library.fromSource(device, walk, mtl.CompileOptions.mlx());
        defer wl.deinit();
        var made: [11]mtl.Pipeline = undefined;
        var n: usize = 0;
        errdefer for (made[0..n]) |q| q.deinit();
        const names = [11][:0]const u8{ "tf_dsv41_x3x_prep", "tf_dsv41_x3x_12_1", "tf_dsv41_x3x_12_2", "tf_dsv41_x3x_12_3", "tf_dsv41_x3x_12_4", "tf_dsv41_x3x_16_1", "tf_dsv41_x3x_16_2", "tf_dsv41_x3x_16_3", "tf_dsv41_x3x_16_4", "tf_dsv41_x3x_colnorm", "tf_dsv41_x3x_redo" };
        for (names, 0..) |name, i| {
            made[i] = try mtl.Pipeline.init(device, if (i < 9) ul else wl, name, false);
            n = i + 1;
        }
        // the kernels' threadgroups: 256 threads a tensor tile, 4 chains a slice of one redone sum
        for (made[1..9]) |q| if (q.maxThreads() < 256) return error.Exl3ExactThreads;
        if (made[0].maxThreads() < 32 or made[9].maxThreads() < 32 or made[10].maxThreads() < 4 * slices) return error.Exl3ExactThreads;
        return .{ .prep = made[0], .sums = .{ made[1..5].*, made[5..9].* }, .colnorm = made[9], .redo = made[10] };
    }

    pub fn deinit(p: *Pipes) void {
        p.prep.deinit();
        for (p.sums) |set| for (set) |q| q.deinit();
        p.colnorm.deinit();
        p.redo.deinit();
    }
};

/// The kernels, the K-contiguous copies and the column norms load made; a matrix with both may take this lane.
pub const Lane = struct {
    pipes: Pipes,
    /// the copies (core's repack kernel, the slabs and their table), and the norm buffers among the slabs
    copies: copies_.Copies,
    norms: std.AutoHashMapUnmanaged(u64, Ref) = .empty,

    /// The switch asked for this lane: a GPU or a walk setting that cannot give the default's bits refuses it.
    pub fn load(device: mtl.Device, base: *const x3.Pipelines) !Lane {
        if (!device.tensorUnits()) {
            std.log.err("dsv41 metal: TF_DSV41_EXL3_EXACT=1 needs a GPU with tensor units (M5 or later)", .{});
            return error.Exl3ExactNeedsTensorUnits;
        }
        // the fallback repeats the 16-slice walk: any other default arithmetic would not be the one it equals
        const want = @as(usize, slices) * 32;
        const one = base.row_walk != null and base.row_walk.?.maxThreads() >= want and (base.row_walk_rot == null or base.row_walk_rot.?.maxThreads() >= want);
        var many = base.rows_walk != null;
        if (base.rows_walk) |set| for (set) |q| {
            many = many and q.maxThreads() >= want;
        };
        if (base.split_k != slices or !one or !many) {
            std.log.err("dsv41 metal: TF_DSV41_EXL3_EXACT=1 needs the default {d}-slice walk (TF_EXL3_ROW_SPLIT_K unset or {d})", .{ slices, slices });
            return error.Exl3ExactNeedsWalk;
        }
        var pipes = try Pipes.load(device);
        errdefer pipes.deinit();
        return .{ .pipes = pipes, .copies = try copies_.Copies.load(device) };
    }

    pub fn deinit(l: *Lane) void {
        if (l.copies.a) |a| l.norms.deinit(a);
        l.copies.deinit();
        l.pipes.deinit();
    }

    /// Drops every copy and norm (the kernel contract's suite: a trellis address is free again once freed).
    pub fn clear(l: *Lane) void {
        l.norms.clearRetainingCapacity();
        l.copies.clear();
    }

    pub fn find(l: *const Lane, m: Matrix) ?Entry {
        const norms = l.norms.get(key(m)) orelse return null;
        return .{ .copy = l.copies.find(m) orelse return null, .norms = norms };
    }

    /// Slabs and norm buffers load put in no residency set: whoever binds them holds them resident.
    pub fn unheld(l: *const Lane) []const mtl.Buffer {
        return l.copies.unheld();
    }

    /// Copies and column norms of the eligible matrices of `mats`; waits for the GPU. The others keep the default.
    pub fn repack(l: *Lane, a: std.mem.Allocator, device: mtl.Device, mats: []const Matrix) !void {
        var take: std.ArrayList(Matrix) = .empty;
        defer take.deinit(a);
        var bytes: usize = 0;
        each: for (mats) |m| {
            if (!eligible(m) or l.norms.contains(key(m))) continue;
            for (take.items) |t| if (key(t) == key(m)) continue :each;
            try take.append(a, m);
            bytes += align16(m.n * 4);
        }
        if (take.items.len == 0) return;
        try l.copies.repack(a, device, take.items);
        try l.norms.ensureUnusedCapacity(a, @intCast(take.items.len));
        try l.copies.slabs.ensureUnusedCapacity(a, 1);
        const buf = try device.buffer(bytes, mtl.ResourceOptions.shared);
        errdefer buf.deinit();
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const q = try device.queue();
        defer q.deinit();
        const cb = q.commandBuffer();
        const enc = cb.compute(.concurrent);
        var off: usize = 0;
        var bad: ?anyerror = null;
        for (take.items) |m| {
            l.encodeNorms(enc, m, .{ .buf = buf, .off = off }) catch |err| {
                bad = bad orelse err;
            };
            off += align16(m.n * 4);
        }
        enc.end();
        if (bad) |err| return err;
        cb.commit();
        cb.wait();
        if (cb.status() != .completed) return error.MetalRepackFailed;
        off = 0;
        for (take.items) |m| {
            l.norms.putAssumeCapacity(key(m), .{ .buf = buf, .off = off });
            off += align16(m.n * 4);
        }
        l.copies.slabs.appendAssumeCapacity(buf);
    }

    fn walkArgs(m: Matrix, rows: usize) !x3.Args {
        return .{ .k = @intCast(m.k), .n = @intCast(m.n), .rows = @intCast(rows), .halves = m.width.halves, .codebook = @intCast(@backingInt(m.codebook)), .su_signs = 0, .sv_signs = 0, .has_bias = 0, .output_f32 = 0, .input_ids = 0, .output_ids = 0, .routed = 0, .expert_id = slices, .repeat = 0, .x_stride = m.k, .y_stride = m.n, .tile_k_stride = try m.kStride(), .tile_n_stride = m.nStride() };
    }

    /// ||w_col * 2^13|| of every column from the weights the walk decodes, rounded up, into `out` [n] fp32.
    pub fn encodeNorms(l: *const Lane, e: mtl.ComputeEncoder, m: Matrix, out: Ref) !void {
        try x3.check(m.trellis, try m.storageBytes(), 2);
        try x3.check(view(out), m.n * 4, 16);
        e.setPipeline(l.pipes.colnorm);
        x3.bind(e, m.trellis, 0);
        x3.bind(e, view(out), 1);
        e.setValue(try walkArgs(m, 1), 2);
        e.dispatchGroups(mtl.Size.of(m.n / 16, 1, 1), mtl.Size.of(32, 1, 1));
    }

    fn args(m: Matrix, rows: usize) Args {
        return .{ .rows = @intCast(rows), .k = @intCast(m.k), .n = @intCast(m.n), .tm16 = tiles(rows), .cap = @intCast(rows * m.n) };
    }

    /// Stage 2: the rotated rows' int8 digits and each (row, slice)'s certificate sum; zeroes the flag count.
    fn prep(l: *const Lane, e: mtl.ComputeEncoder, m: Matrix, s: Ref, v: Slices, rows: usize) void {
        e.setPipeline(l.pipes.prep);
        x3.bind(e, view(at(s, v.rot)), 0);
        x3.bind(e, view(at(s, v.digits)), 1);
        e.setValue(args(m, rows), 2);
        x3.bind(e, view(at(s, v.row_s)), 3);
        x3.bind(e, view(at(s, v.count)), 4);
        e.dispatchGroups(mtl.Size.of(slices, rows, 1), mtl.Size.of(32, 1, 1));
    }

    /// Stage 3: every sum from the int8 products, rounded once; the sums not proven to be the walk's are listed.
    fn sums(l: *const Lane, e: mtl.ComputeEncoder, m: Matrix, r: Entry, s: Ref, v: Slices, rows: usize) void {
        e.setPipeline(l.pipes.sums[@intFromBool(m.width.halves == 16)][tiles(rows) - 1]);
        x3.bind(e, view(at(s, v.digits)), 0);
        e.setBuffer(r.copy.buf, r.copy.off, 1);
        x3.bind(e, view(at(s, v.sums)), 2);
        e.setValue(args(m, rows), 3);
        x3.bind(e, view(at(s, v.row_s)), 4);
        x3.bind(e, view(r.norms), 5);
        x3.bind(e, view(at(s, v.count)), 6);
        x3.bind(e, view(at(s, v.list)), 7);
        e.dispatchGroups(mtl.Size.of(m.n / 32, 1, 1), mtl.Size.of(256, 1, 1));
    }

    /// Stage 4: each listed sum again by the walk's adds in the walk's order, one threadgroup a sum.
    fn redo(l: *const Lane, e: mtl.ComputeEncoder, m: Matrix, r: Entry, s: Ref, v: Slices, rows: usize) !void {
        e.setPipeline(l.pipes.redo);
        x3.bind(e, view(at(s, v.rot)), 0);
        e.setBuffer(r.copy.buf, r.copy.off, 1);
        x3.bind(e, view(at(s, v.sums)), 2);
        e.setValue(try walkArgs(m, rows), 3);
        x3.bind(e, view(at(s, v.list)), 4);
        e.dispatchIndirect(s.buf, s.off + v.count, mtl.Size.of(4 * slices, 1, 1));
    }

    fn checked(m: Matrix, r: Entry, s: Ref, rows: usize) !Slices {
        if (rows == 0 or rows > tier_rows or !eligible(m)) return error.InvalidExl3Rows;
        const v = try Slices.of(m.k, m.n, rows);
        try x3.check(.{ .buffer = r.copy.buf, .offset = r.copy.off }, try nax.repackedBytes(m.k, m.n, m.width), 16);
        try x3.check(view(r.norms), m.n * 4, 16);
        try x3.check(view(s), v.end, 16);
        return v;
    }

    /// The fp32 sums of 1-8 projections of 1-16 rows in their slices, through the barrier after the redo.
    fn stages(l: *const Lane, base: *const x3.Pipelines, e: mtl.ComputeEncoder, items: []const lane.Wave, ents: []const Entry, offs: []const usize, rows: u32, scratch: Ref) !void {
        var v: [max_wave]Slices = undefined;
        for (items, ents, offs, 0..) |it, r, off, i| v[i] = try checked(it.m, r, at(scratch, off), rows);
        for (items, offs) |it, off|
            try nax.encodeRotateIn(base, e, it.m, view(it.in), view(at(scratch, off)), rowsOf(it.m, rows, it.f32_out));
        e.barrier();
        for (items, offs, 0..) |it, off, i| l.prep(e, it.m, at(scratch, off), v[i], rows);
        e.barrier();
        for (items, ents, offs, 0..) |it, r, off, i| l.sums(e, it.m, r, at(scratch, off), v[i], rows);
        e.barrier();
        for (items, ents, offs, 0..) |it, r, off, i| try l.redo(e, it.m, r, at(scratch, off), v[i], rows);
        e.barrier();
    }

    /// 1-8 projections of 1-16 rows, each in its own scratch slice, then every rotate_out.
    pub fn wave(l: *const Lane, base: *const x3.Pipelines, e: mtl.ComputeEncoder, items: []const lane.Wave, ents: []const Entry, rows: u32, scratch: Ref, trail_barrier: bool) !void {
        if (items.len == 0 or items.len > max_wave or items.len != ents.len) return error.InvalidExl3Rows;
        var offs: [max_wave]usize = undefined;
        var need: usize = 0;
        for (items, 0..) |it, i| {
            offs[i] = need;
            need += try span(it.m.k, it.m.n, rows);
        }
        if (scratch.buf.length() -| scratch.off < need) return error.ScratchTooSmall;
        try l.stages(base, e, items, ents, offs[0..items.len], rows, scratch);
        for (items, 0..) |it, i| {
            const sv = at(scratch, offs[i] + try x3.rotatedBytes(it.m.k, rows));
            try nax.encodeRotateOut(base, e, it.m, view(sv), view(it.out), rowsOf(it.m, rows, it.f32_out));
        }
        if (trail_barrier) e.barrier();
    }

    /// The shared expert's w1 and w3 of the same rows side by side, then the default lane's SwiGLU and act_quant.
    pub fn gateUp(l: *const Lane, base: *const x3.Pipelines, gu: *const x3.gate_up.Pipelines, e: mtl.ComputeEncoder, w1: Matrix, w3: Matrix, r1: Entry, r3: Entry, in: Ref, y: Ref, yq: Ref, rows: u32, limit: f32, scratch: Ref) !void {
        if (w1.k != w3.k or w1.n != w3.n) return error.Exl3GateUpShape;
        const half = try span(w1.k, w1.n, rows);
        if (scratch.buf.length() -| scratch.off < 2 * half) return error.ScratchTooSmall;
        const items = [2]lane.Wave{ .{ .m = w1, .in = in, .out = y }, .{ .m = w3, .in = in, .out = yq } };
        try l.stages(base, e, &items, &.{ r1, r3 }, &.{ 0, half }, rows, scratch);
        const rot_bytes = try x3.rotatedBytes(w1.k, rows);
        try x3_dec.swigluSums(gu, e, w1, w3, view(in), y, yq, view(at(scratch, rot_bytes)), view(at(scratch, half + rot_bytes)), rows, limit);
        e.barrier();
    }
};

/// Whether load made `m` a copy and norms here (false with the switch off).
pub fn has(p: *const lane.Pipes, m: Matrix) bool {
    return if (p.exact) |*l| l.find(m) != null else false;
}

/// The entries of a launch this lane takes: every item has one, the count is faster here and the scratch holds it.
fn taken(p: *const lane.Pipes, items: []const lane.Wave, rows: u32, scratch: Ref, ents: *[max_wave]Entry) bool {
    const l = if (p.exact) |*q| q else return false;
    if (items.len == 0 or items.len > max_wave or rows == 0 or rows > tier_rows) return false;
    // TF_EXL3_PREFILL_TENSOROPS: from min_rows rows the default lane may launch its own tensor kernels, not the walk
    if (p.tensorops != null and rows >= lane.x3_to.min_rows) return false;
    var need: usize = 0;
    var work: usize = 0;
    for (items, 0..) |it, i| {
        ents[i] = l.find(it.m) orelse return false;
        need += span(it.m.k, it.m.n, rows) catch return false;
        work += it.m.k * it.m.n;
    }
    return faster(work, rows, items.len) and scratch.buf.length() -| scratch.off >= need;
}

/// Whether the dispatch below runs `items` here as one staged wave (false with the switch off).
pub fn takes(p: *const lane.Pipes, items: []const lane.Wave, rows: u32, scratch: Ref) bool {
    var ents: [max_wave]Entry = undefined;
    return taken(p, items, rows, scratch, &ents);
}

/// The sums the last launch of this shape listed for the fallback, read from its scratch slice (shared storage).
pub fn flagged(scratch: Ref, k: usize, n: usize, rows: usize) !u32 {
    const v = try Slices.of(k, n, rows);
    return std.mem.readInt(u32, (scratch.buf.contents() + scratch.off + v.count)[0..4], .little);
}

/// Decode's `lane.proj`: this lane when it takes the launch, else the default lane unchanged.
pub fn proj(p: *const lane.Pipes, e: mtl.ComputeEncoder, m: Matrix, in: Ref, out: Ref, rows: u32, f32_out: bool, scratch: Ref) !void {
    var ents: [max_wave]Entry = undefined;
    const one = [1]lane.Wave{.{ .m = m, .in = in, .out = out, .f32_out = f32_out }};
    if (taken(p, &one, rows, scratch, &ents)) return p.exact.?.wave(&p.proj, e, &one, ents[0..1], rows, scratch, true);
    return lane.proj(p, e, m, in, out, rows, f32_out, scratch);
}

/// Decode's `lane.projWave`; a launch taken here keeps its trailing barrier, as the default lane's does.
pub fn projWave(p: *const lane.Pipes, e: mtl.ComputeEncoder, m: Matrix, in: Ref, out: Ref, rows: u32, f32_out: bool, scratch: Ref) !void {
    var ents: [max_wave]Entry = undefined;
    const one = [1]lane.Wave{.{ .m = m, .in = in, .out = out, .f32_out = f32_out }};
    if (taken(p, &one, rows, scratch, &ents)) return p.exact.?.wave(&p.proj, e, &one, ents[0..1], rows, scratch, true);
    return lane.projWave(p, e, m, in, out, rows, f32_out, scratch);
}

/// Decode's `lane.projWaveBatch`: staged here when the whole wave is taken, else as it was.
pub fn projWaveBatch(p: *const lane.Pipes, e: mtl.ComputeEncoder, items: []const lane.Wave, rows: u32, scratch: Ref, trail_barrier: bool) !void {
    if (rows == 0 or items.len == 0) return;
    var ents: [max_wave]Entry = undefined;
    if (taken(p, items, rows, scratch, &ents)) return p.exact.?.wave(&p.proj, e, items, ents[0..items.len], rows, scratch, trail_barrier);
    return lane.projWaveBatch(p, e, items, rows, scratch, trail_barrier);
}

/// Decode's `lane.gateUp`: the pair here when both matrices are taken, else as it was.
pub fn gateUp(p: *const lane.Pipes, e: mtl.ComputeEncoder, w1: Matrix, w3: Matrix, in: Ref, y: Ref, yq: Ref, rows: u32, limit: f32, scratch: Ref) !void {
    var ents: [max_wave]Entry = undefined;
    const pair = [2]lane.Wave{ .{ .m = w1, .in = in, .out = y }, .{ .m = w3, .in = in, .out = yq } };
    if (w1.k == w3.k and w1.n == w3.n and taken(p, &pair, rows, scratch, &ents))
        return p.exact.?.gateUp(&p.proj, &p.gate_up, e, w1, w3, ents[0], ents[1], in, y, yq, rows, limit, scratch);
    return lane.gateUp(p, e, w1, w3, in, y, yq, rows, limit, scratch);
}

/// Every dense matrix of `layers` and `extra` (the head, or the drafter's main_proj), in the order they are held.
pub fn collect(a: std.mem.Allocator, out: *std.ArrayList(Matrix), layers: []const weights.Layer, extra: ?Matrix) !void {
    for (layers) |*w| {
        const m = if (w.x3) |*x| &x.m else continue;
        const s = @typeInfo(x3w.Dense(Matrix)).@"struct";
        inline for (s.field_names, s.field_types) |name, T| {
            const v = @field(m, name);
            switch (T) {
                Matrix => try out.append(a, v),
                ?Matrix => if (v) |g| try out.append(a, g),
                [lane.max_groups]?Matrix => for (v) |o| if (o) |g| try out.append(a, g),
                // w1 and w3 feed one SwiGLU launch, which this lane takes only with both copies
                [3]Matrix => {
                    if (eligible(v[0]) and eligible(v[2])) try out.appendSlice(a, &.{ v[0], v[2] });
                    try out.append(a, v[1]);
                },
                else => @compileError("an unhandled dense field"),
            }
        }
    }
    if (extra) |m| try out.append(a, m);
}

/// Copies and norms of every eligible dense matrix of `layers` and `extra`, joined to `follow`; off, nothing.
pub fn repackModel(a: std.mem.Allocator, device: mtl.Device, p: *lane.Pipes, layers: []const weights.Layer, extra: ?Matrix, follow: ?mtl.ResidencySet.Follow, what: []const u8) !void {
    const l = if (p.exact) |*q| q else return;
    var mats: std.ArrayList(Matrix) = .empty;
    defer mats.deinit(a);
    try collect(a, &mats, layers, extra);
    if (mats.items.len == 0) return;
    const before = l.copies.bytes;
    const had = l.norms.count();
    const first = l.copies.slabs.items.len;
    try l.repack(a, device, mats.items);
    if (follow) |f| {
        for (l.copies.slabs.items[first..]) |b| f.join(f.ctx, b);
    } else if (l.copies.unheld_first == null and l.copies.slabs.items.len > first) l.copies.unheld_first = first;
    const mib = (l.copies.bytes - before) >> 20;
    std.log.info("dsv41 metal: TF_DSV41_EXL3_EXACT {s}: {d} of {d} dense matrices copied K-contiguous with column norms ({d} MiB more); the rest keep the default lane", .{ what, l.norms.count() - had, mats.items.len, mib });
}

test "dsv41 exl3 exact host: the lane takes mcg at 6 and 8 bits a weight on K of whole 256s, and nothing else" {
    const t = std.testing;
    try t.expect(eligibleShape(5120, 1280, .mcg, 12));
    try t.expect(eligibleShape(5120, 129280, .mcg, 16));
    try t.expect(eligibleShape(256, 128, .mcg, 12));
    try t.expect(!eligibleShape(5120, 2304, .mcg, 5));
    try t.expect(!eligibleShape(5120, 1280, .mul1, 12));
    try t.expect(!eligibleShape(5120, 1280, .inst3, 12));
    try t.expect(!eligibleShape(384, 128, .mcg, 12));
    try t.expect(!eligibleShape(256, 64, .mcg, 12));
    try t.expect(!eligibleShape(16384, 128, .mcg, 12));
    try t.expect(!eligibleShape(256, 1 << 20, .mcg, 16));
}

test "dsv41 exl3 exact host: the launch choice by rows and shape, and scratch slices that cannot overflow" {
    const t = std.testing;
    try t.expect(faster(5120 * 129280, 1, 1));
    try t.expect(!faster(4096 * 25600, 1, 1) and faster(4096 * 25600, 2, 1));
    try t.expect(!faster(1280 * 32768, 2, 1) and faster(8192 * 5120, 3, 1));
    try t.expect(!faster(5120 * 1280, 4, 1) and faster(5120 * 1280, 5, 1) and faster(1280 * 4096, 5, 1));
    try t.expect(!faster(4096 * 1024, 16, 1) and !faster(512 * 128, 16, 8));
    try t.expect(!faster(4096 * 1024, 2, 8) and faster(4096 * 1024, 3, 8));
    try t.expect(!faster(5120 * 512, 4, 2) and faster(5120 * 512, 5, 2));
    try t.expect(!faster(5120 * 129280, 17, 1) and !faster(5120 * 1280, 0, 2));
    for ([_]usize{ 1, 3, 4, 5, 8, 9, 13, 16 }) |rows| {
        const v = try Slices.of(4096, 1024, rows);
        inline for (.{ "sums", "digits", "row_s", "count", "list", "end" }) |f| try t.expectEqual(@as(usize, 0), @field(v, f) % 16);
        // the digit plane holds four digit rows a row in whole 16-row tiles; the list holds every sum
        try t.expect(v.row_s - v.digits >= 4 * rows * 4096);
        try t.expectEqual(v.sums + rows * 1024 * 4, v.digits);
        try t.expect(v.end - v.list >= rows * 1024 * 4);
        // the SwiGLU epilogue checks a whole default scratch from the sums slice on
        try t.expect(v.end - v.sums >= try x3.scratchBytes(4096, 1024, rows));
    }
    try t.expectEqual(@as(u32, 1), tiles(4));
    try t.expectEqual(@as(u32, 2), tiles(5));
    try t.expectEqual(@as(u32, 4), tiles(16));
}

test "dsv41 exl3 exact host: every mcg value is a whole number of 2^-13 no larger than 32352 of them (the proof's A3)" {
    var most: f64 = 0;
    for (0..65536) |state| {
        const n = @as(f64, x3.format.codebookValue(.mcg, @intCast(state))) * 8192;
        try std.testing.expectEqual(@round(n), n);
        most = @max(most, @abs(n));
    }
    try std.testing.expectEqual(@as(f64, 32352), most);
}
