//! Thor's exact 262K sparse block-union pre-pass against the pure-Zig integer oracle and a planted red control.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const thor_union = @import("thor_union");
const check = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const c = core.contract.spec;
const g = core.contract.gates;

const rule = "match sorted 4-key block page table, seqused_k, cu_seqlens_q, and row bitmasks bit for bit up to 262K keys";

const fatbin = struct {
    pub const bytes align(16) = @embedFile("fatbin_thor_union").*;
};

const shapes = [_]c.Shape{
    .{ .rows = 10, .n = 64, .k = 0 },
    .{ .rows = 13, .n = 128, .k = 1 },
    .{ .rows = 20, .n = 256, .k = 2 },
};
const control_shapes = [_]c.Shape{shapes[0]};

fn noSums(_: c.Shape) usize {
    return 0;
}

const UnionCase = struct {
    rig: Rig,
    f: cuda.Function,
    planted: bool,
    shape: c.Shape = shapes[0],
    ids: u64 = 0,
    nkr: u64 = 0,
    spr: u64 = 0,
    pos0: u64 = 0,
    pt: u64 = 0,
    seqk: u64 = 0,
    cuq: u64 = 0,
    bits: u64 = 0,
    want_pt: std.ArrayList(i32) = .empty,
    want_seqk: std.ArrayList(i32) = .empty,
    want_cuq: std.ArrayList(i32) = .empty,
    want_bits: std.ArrayList(u32) = .empty,

    fn kernel(self: *UnionCase) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.planted) "control: Thor sparse union with one corrupted sparse key" else "cuda Thor 262K sparse union",
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = rule },
                .served = if (self.planted) &control_shapes else &shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.planted) .shapes else null,
        };
    }

    const vt = g.hooks(UnionCase);

    pub fn prepare(self: *UnionCase, shape: c.Shape, _: g.Fill, seed: u64) !bool {
        self.rig.reset();
        self.shape = shape;
        const rows = shape.rows;
        const idw = shape.n;
        const lay = thor_union.layout(rows);
        const a = self.rig.gpu.gpa;
        const ids = try a.alloc(i32, rows * idw);
        defer a.free(ids);
        @memset(ids, 0);
        const nkr = try a.alloc(i32, rows);
        defer a.free(nkr);
        const spr = try a.alloc(i32, rows);
        defer a.free(spr);
        var prng = std.Random.DefaultPrng.init(seed ^ @as(u64, shape.k));
        const rng = prng.random();
        const pos0: i32 = if (shape.k == 0) 5 else 17;
        for (0..rows) |r| {
            const sparse = (shape.k == 2) or (r % 3 == 1);
            spr[r] = if (sparse) 1 else 0;
            if (sparse) {
                const blocks = 1 + (rng.int(usize) % @min(@as(usize, 16), idw / 4));
                const tail = rng.int(usize) % 4;
                var n: usize = 0;
                for (0..blocks) |bi| {
                    const high = shape.k == 2 and bi == 0 and r == 0;
                    const blk: i32 = if (high) 65535 else @intCast(rng.int(u16) % 4096);
                    for (0..4) |lane| {
                        if (n < idw) {
                            ids[r * idw + n] = 4 * blk + @as(i32, @intCast(lane));
                            n += 1;
                        }
                    }
                }
                if (tail > 0 and n + tail <= idw) {
                    const t_blk: i32 = @intCast(rng.int(u16) % 4096);
                    for (0..tail) |lane| {
                        ids[r * idw + n] = 4 * t_blk + @as(i32, @intCast(lane));
                        n += 1;
                    }
                }
                nkr[r] = @intCast(n);
            } else {
                nkr[r] = 0;
            }
        }
        try self.want_pt.resize(a, lay.pt_len);
        try self.want_seqk.resize(a, lay.seqk_len);
        try self.want_cuq.resize(a, lay.cuq_len);
        try self.want_bits.resize(a, lay.bits_len);
        @memset(self.want_pt.items, 0);
        @memset(self.want_seqk.items, 0);
        @memset(self.want_cuq.items, 0);
        @memset(self.want_bits.items, 0);
        try thor_union.referenceAll(ids, nkr, spr, pos0, rows, idw, .{
            .pt = self.want_pt.items,
            .seqk = self.want_seqk.items,
            .cuq = self.want_cuq.items,
            .bits = self.want_bits.items,
        });
        if (self.planted) {
            // Corrupt one sparse block after computing reference so the control must fail.
            ids[idw] ^= 16;
        }
        const pos_buf = [1]i32{pos0};
        self.ids = try self.rig.input(std.mem.sliceAsBytes(ids));
        self.nkr = try self.rig.input(std.mem.sliceAsBytes(nkr));
        self.spr = try self.rig.input(std.mem.sliceAsBytes(spr));
        self.pos0 = try self.rig.input(std.mem.sliceAsBytes(&pos_buf));
        self.pt = try self.rig.output(lay.pt_len * @sizeOf(i32));
        self.seqk = try self.rig.output(lay.seqk_len * @sizeOf(i32));
        self.cuq = try self.rig.output(lay.cuq_len * @sizeOf(i32));
        self.bits = try self.rig.output(lay.bits_len * @sizeOf(u32));
        return true;
    }

    pub fn run(self: *UnionCase) !void {
        const lay = thor_union.layout(self.shape.rows);
        var args: cuda.Args = .{};
        args.add(self.ids);
        args.add(self.nkr);
        args.add(self.spr);
        args.add(self.pos0);
        args.add(@as(c_int, @intCast(self.shape.rows)));
        args.add(@as(c_int, @intCast(self.shape.n)));
        args.add(self.pt);
        args.add(self.seqk);
        args.add(self.cuq);
        args.add(self.bits);
        try cuda.launch.launch(self.f, .{
            .grid = .{ .x = @intCast(lay.groups), .y = 1, .z = 1 },
            .block = .{ .x = thor_union.threads },
        }, self.rig.s, &args);
    }

    pub fn check(self: *UnionCase, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const lay = thor_union.layout(self.shape.rows);
        try self.rig.s.synchronize();
        const got_pt = try a.alloc(i32, lay.pt_len);
        defer a.free(got_pt);
        const got_seqk = try a.alloc(i32, lay.seqk_len);
        defer a.free(got_seqk);
        const got_cuq = try a.alloc(i32, lay.cuq_len);
        defer a.free(got_cuq);
        const got_bits = try a.alloc(u32, lay.bits_len);
        defer a.free(got_bits);
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.pt, .len = lay.pt_len * @sizeOf(i32) }).download(0, std.mem.sliceAsBytes(got_pt));
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.seqk, .len = lay.seqk_len * @sizeOf(i32) }).download(0, std.mem.sliceAsBytes(got_seqk));
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.cuq, .len = lay.cuq_len * @sizeOf(i32) }).download(0, std.mem.sliceAsBytes(got_cuq));
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.bits, .len = lay.bits_len * @sizeOf(u32) }).download(0, std.mem.sliceAsBytes(got_bits));
        thor_union.checkSeqk(got_seqk) catch return rule;
        if (!std.mem.eql(i32, got_seqk, self.want_seqk.items)) return rule;
        if (!std.mem.eql(i32, got_cuq, self.want_cuq.items)) return rule;
        for (0..lay.groups) |gi| {
            const u_blocks: usize = @intCast(@divExact(self.want_seqk.items[gi], @as(i32, @intCast(thor_union.block_keys))));
            const pad = thor_union.paddedBlocks(u_blocks);
            const pt_off = gi * thor_union.union_max_blocks;
            if (!std.mem.eql(i32, got_pt[pt_off .. pt_off + pad], self.want_pt.items[pt_off .. pt_off + pad])) return rule;
            const words = thor_union.writtenBitWords(u_blocks);
            const b_off = gi * thor_union.row_slots * thor_union.bit_words;
            for (0..thor_union.row_slots) |j| {
                const row_off = b_off + j * thor_union.bit_words;
                if (!std.mem.eql(u32, got_bits[row_off .. row_off + words], self.want_bits.items[row_off .. row_off + words])) {
                    return rule;
                }
            }
        }
        return null;
    }

    pub fn count(self: *UnionCase) usize {
        return self.want_pt.items.len * @sizeOf(i32) + self.want_bits.items.len * @sizeOf(u32);
    }

    pub fn reference(_: *UnionCase, _: []f64, _: []f64) !void {}

    fn deinit(self: *UnionCase) void {
        const a = self.rig.gpu.gpa;
        self.want_pt.deinit(a);
        self.want_seqk.deinit(a);
        self.want_cuq.deinit(a);
        self.want_bits.deinit(a);
        self.rig.deinit();
    }
};

pub fn run(gpu: check.Gpu) !void {
    if (try gpu.d.currentCapability() != thor_union.capability) return;
    if (fatbin.bytes.len == 0) return;
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var mod = try cuda.Module.load(gpu.d, &fatbin.bytes);
    defer mod.unload();
    const f = try mod.function(thor_union.symbol);
    var real: UnionCase = .{ .rig = .{ .gpu = gpu, .s = stream }, .f = f, .planted = false };
    defer real.deinit();
    var control: UnionCase = .{ .rig = .{ .gpu = gpu, .s = stream }, .f = f, .planted = true };
    defer control.deinit();
    var tally: g.Tally = .{};
    try g.runAll(gpu.gpa, &.{ real.kernel(), control.kernel() }, 0x7432, &tally);
    try checkOverflow(gpu, stream, f);
    std.debug.print("SUMMARY thor_union: {d} pass, {d} fail; {d} controls red, {d} missed\n", .{
        tally.passed, tally.failed, tally.caught, tally.missed,
    });
    try check.expect(tally.problems() == 0, "Thor sparse union contract: {d} failures", .{tally.problems()});
}

fn checkOverflow(gpu: check.Gpu, stream: cuda.Stream, f: cuda.Function) !void {
    var rig: Rig = .{ .gpu = gpu, .s = stream };
    defer rig.deinit();
    const lay = thor_union.layout(1);
    const nkr = [1]i32{0};
    const spr = [1]i32{0};
    const pos0 = [1]i32{@intCast(thor_union.max_keys - 1)};
    const ids_dev = try rig.input(std.mem.sliceAsBytes(&nkr));
    const nkr_dev = try rig.input(std.mem.sliceAsBytes(&nkr));
    const spr_dev = try rig.input(std.mem.sliceAsBytes(&spr));
    const pos0_dev = try rig.input(std.mem.sliceAsBytes(&pos0));
    const pt_dev = try rig.output(lay.pt_len * @sizeOf(i32));
    const seqk_dev = try rig.output(lay.seqk_len * @sizeOf(i32));
    const cuq_dev = try rig.output(lay.cuq_len * @sizeOf(i32));
    const bits_dev = try rig.output(lay.bits_len * @sizeOf(u32));
    var args: cuda.Args = .{};
    args.add(ids_dev);
    args.add(nkr_dev);
    args.add(spr_dev);
    args.add(pos0_dev);
    args.add(@as(c_int, 1));
    args.add(@as(c_int, 0));
    args.add(pt_dev);
    args.add(seqk_dev);
    args.add(cuq_dev);
    args.add(bits_dev);
    try cuda.launch.launch(f, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = thor_union.threads } }, stream, &args);
    try stream.synchronize();
    var got_seqk = [1]i32{0};
    try (cuda.DeviceBuffer{ .d = gpu.d, .ptr = seqk_dev, .len = @sizeOf(i32) }).download(0, std.mem.sliceAsBytes(&got_seqk));
    try check.expect(got_seqk[0] == -@as(i32, @intCast(thor_union.max_blocks)), "Thor overflow SEQK: got {d}, want -{d}", .{
        got_seqk[0], thor_union.max_blocks,
    });
}
