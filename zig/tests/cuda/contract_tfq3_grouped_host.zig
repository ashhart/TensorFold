//! TFQ3 grouped MoE and fused dense SwiGLU CUDA bodies on host threads: output bytes, planted faults, launch bounds.
const std = @import("std");
const cuda = @import("cuda");
const ref = @import("contract_tfq3_grouped_ref.zig");
const faults = @import("tfq3_grouped_faults.zig");
const data = @import("tfq3_test_data.zig");

const t = std.testing;
const gpa = t.allocator;
const abi = cuda.abi;
const tfq3 = cuda.tfq3;
const Args = ?[*]?*anyopaque;

extern fn tf_tq3h_math(e: *const fn (f32) callconv(.c) f32) void;
extern fn tf_tq3h_run(
    variant: c_int,
    kernel: c_int,
    bits: c_uint,
    args: *const [17]u64,
    gx: c_uint,
    gy: c_uint,
    threads: c_uint,
) c_int;

pub const dims: u32 = 128;
pub const inter: u32 = 256;
const experts: u32 = 6;
const rows: usize = 48;
const top_k: u32 = 3;
const pick_stride: u32 = top_k + 1;
const out_slot_stride: u32 = pick_stride + 1;
const poison: u8 = 0xA5;

/// The three kernels, their pointer and total argument counts, and a launch the recording driver saw.
pub const Kind = enum(u8) { gate_up, down, swiglu };
const ptr_args = [3]usize{ 9, 10, 7 };
const all_args = [3]usize{ 15, 16, 17 };
pub const Launch = struct { kind: Kind, bits: u32, grid: [3]u32, block: [3]u32, pdl: bool, args: [17]u64 };

const tag_fwht: usize = 1;
const tag_plan: usize = 2;
const tag_other: usize = 3;
fn tagOf(kind: Kind, bi: usize) usize {
    return 16 + @as(usize, @backingInt(kind)) * 4 + bi;
}

/// The driver's launch entry points: each kernel launch is recorded, then run as the CUDA source on host threads.
pub const Rig = struct {
    var variant: c_int = 0;
    pub var launches: [32]Launch = undefined;
    pub var len: usize = 0;
    var other: usize = 0;
    var failed: usize = 0;

    fn reset(v: c_int) void {
        variant = v;
        len = 0;
        other = 0;
        failed = 0;
    }

    fn record(tag: usize, grid: [3]u32, block: [3]u32, pdl: bool, args: Args) void {
        if (tag == tag_fwht or tag == tag_plan) return;
        if (tag < 16 or tag >= 28 or (tag - 16) % 4 > 2) {
            other += 1;
            return;
        }
        const kind: Kind = @fromBackingInt(@intCast((tag - 16) / 4));
        const k = @backingInt(kind);
        var l: Launch = .{
            .kind = kind,
            .bits = @intCast((tag - 16) % 4 + 3),
            .grid = grid,
            .block = block,
            .pdl = pdl,
            .args = @splat(0),
        };
        const list = args orelse {
            failed += 1;
            return;
        };
        for (0..all_args[k]) |i| {
            const p = list[i] orelse {
                failed += 1;
                return;
            };
            const wide: *align(1) const u64 = @ptrCast(p);
            const narrow: *align(1) const u32 = @ptrCast(p);
            l.args[i] = if (i < ptr_args[k]) wide.* else narrow.*;
        }
        launches[len] = l;
        len += 1;
        failed += @intFromBool(tf_tq3h_run(variant, k, l.bits, &l.args, grid[0], grid[1], block[0]) != 0);
    }

    fn plain(
        f: abi.Function,
        gx: c_uint,
        gy: c_uint,
        gz: c_uint,
        bx: c_uint,
        by: c_uint,
        bz: c_uint,
        _: c_uint,
        _: abi.Stream,
        args: Args,
        _: Args,
    ) callconv(.c) abi.Result {
        record(@intFromPtr(f), .{ gx, gy, gz }, .{ bx, by, bz }, false, args);
        return abi.success;
    }

    fn ex(lc: *const abi.LaunchConfig, f: abi.Function, args: Args, _: Args) callconv(.c) abi.Result {
        var pdl = false;
        if (lc.attrs) |attrs| for (attrs[0..lc.num_attrs]) |attr| {
            pdl = pdl or (attr.id == .programmatic_stream_serialization and attr.value.int == 1);
        };
        record(
            @intFromPtr(f),
            .{ lc.grid_x, lc.grid_y, lc.grid_z },
            .{ lc.block_x, lc.block_y, lc.block_z },
            pdl,
            args,
        );
        return abi.success;
    }
};

fn addr(p: anytype) u64 {
    return @intFromPtr(p.ptr);
}

fn kernels(d: *cuda.Driver, pdl: bool, xrot: []f16) tfq3.Kernels {
    d.* = undefined;
    d.api.cuLaunchKernel = Rig.plain;
    d.api.cuLaunchKernelEx = Rig.ex;
    const F = struct {
        fn of(drv: *const cuda.Driver, tag: usize) cuda.Function {
            return .{ .d = drv, .handle = @ptrFromInt(tag) };
        }
    };
    const p = F.of(d, tag_plan);
    const o = F.of(d, tag_other);
    var k: tfq3.Kernels = .{
        .d = d,
        .mod_dense = undefined,
        .mod_moe = undefined,
        .mod_tfq4 = undefined,
        .fwht_x = o,
        .fwht_x_off = o,
        .fwht_y = o,
        .wmma_sk8 = .{ o, o, o },
        .wmma_fused = .{ o, o, o },
        .wmma_prefill64 = .{ o, o, o },
        .wmma_rowtp = .{ o, o, o },
        .moe_gu = o,
        .moe_gu_softcap = o,
        .moe_down = o,
        .moe_own_picks = o,
        .moe4_gu = o,
        .moe4_gu_softcap = o,
        .moe4_down = o,
        .xrot = .{ .d = d, .ptr = addr(xrot), .len = xrot.len * 2 },
        .xrot_elems = xrot.len,
    };
    k.opt = .{
        .mod = undefined,
        .mod_experts = undefined,
        .router = .{
            .plan_small = p,
            .plan_rows = p,
            .plan_rank = p,
            .plan_offsets = p,
            .plan_scatter = p,
            .plan_rank_rows = p,
            .plan_scatter_rows = p,
        },
        .pdl = pdl,
        .fwht_x = F.of(d, tag_fwht),
        .fwht_y = o,
        .wmma_sk8 = .{ o, o, o },
        .wmma_fused = .{ o, o, o },
        .wmma_prefill64 = .{ o, o, o },
        .wmma_prefill64_swiglu = undefined,
        .moe_gu = o,
        .moe_down = o,
        .moe_grouped_gateup = undefined,
        .moe_grouped_down = undefined,
    };
    for (0..3) |bi| {
        k.opt.?.moe_grouped_gateup[bi] = F.of(d, tagOf(.gate_up, bi));
        k.opt.?.moe_grouped_down[bi] = F.of(d, tagOf(.down, bi));
        k.opt.?.wmma_prefill64_swiglu[bi] = F.of(d, tagOf(.swiglu, bi));
    }
    return k;
}

/// The mixed fixture at dims x inter, its tables and decoded gate, up and down matrices for every weight set.
pub const Fixture = struct {
    ws: ref.Weights,
    mats: [data.mixed_unique][3]ref.Mat,

    pub fn init() !*Fixture {
        const f = try gpa.create(Fixture);
        errdefer gpa.destroy(f);
        f.ws = try ref.Weights.init(gpa);
        errdefer f.ws.deinit();
        try f.ws.ensure(dims, inter);
        for (&f.mats, 0..) |*set, u| for (set, 0..) |*m, which| {
            m.* = try ref.Mat.init(gpa, &f.ws, u, which);
        };
        return f;
    }

    pub fn deinit(f: *Fixture) void {
        for (f.mats) |set| for (set) |m| m.deinit(gpa);
        f.ws.deinit();
        gpa.destroy(f);
    }

    fn mixed(f: *Fixture) *const data.Mixed {
        return &f.ws.mixed.?;
    }

    fn layer(f: *Fixture) tfq3.MoeLayer {
        const m = f.mixed();
        return .{
            .weights = addr(m.words),
            .scales = addr(m.scales),
            .metas = @intFromPtr(&m.metas),
            .tables = @intFromPtr(&f.ws.tables),
            .experts = experts,
            .dims = dims,
            .inter = inter,
        };
    }
};

/// Expert of (row, slot): slot 0 always expert 1, so it fills a 64-pair item and spills to a second; slot 3 is skip.
fn expertOf(row: usize, slot: usize) u32 {
    return switch (slot) {
        0 => 1,
        1 => if (row % 3 == 0) 1 else @intCast(row % experts),
        2 => @intCast((row * 5 + 2) % experts),
        else => experts,
    };
}

/// One routed layer run: the inputs, a host plan in the router's format, and poisoned outputs.
pub const Moe = struct {
    lim: f32,
    mode: u32,
    out_f32: bool,
    weighted: bool,
    pdl: bool,
    x: []f16,
    wts: []f32,
    members: []i32,
    items: []i32,
    counts: [4]i32 = @splat(0),
    act: []u16,
    ey: []u8,
    want_act: []u16,
    want_ey: []u8,

    pub fn init(f: *Fixture, lim: f32, mode: u32, out_f32: bool, weighted: bool, pdl: bool) !*Moe {
        const m = try gpa.create(Moe);
        const elem: usize = if (out_f32) 4 else 2;
        m.* = .{
            .lim = lim,
            .mode = mode,
            .out_f32 = out_f32,
            .weighted = weighted,
            .pdl = pdl,
            .x = try gpa.alloc(f16, rows * dims),
            .wts = try gpa.alloc(f32, rows * pick_stride),
            .members = try gpa.alloc(i32, rows * pick_stride),
            .items = try gpa.alloc(i32, 3 * 16),
            .act = try gpa.alloc(u16, rows * pick_stride * inter),
            .ey = try gpa.alloc(u8, rows * out_slot_stride * dims * elem),
            .want_act = undefined,
            .want_ey = undefined,
        };
        ref.dyadic(m.x, 0);
        @memset(m.members, 0);
        for (m.wts, 0..) |*w, i| w.* = @as(f32, @floatFromInt(i % 7 + 1)) * 0.140625;
        var first: usize = 0;
        var n: usize = 0;
        for (0..experts) |e| {
            var count: usize = 0;
            for (0..rows) |r| for (0..top_k) |s| if (expertOf(r, s) == e) {
                m.members[first + count] = @intCast(r * pick_stride + s);
                count += 1;
            };
            var done: usize = 0;
            while (done < count) : (n += 1) {
                const nb = @min(count - done, 64);
                m.items[3 * n ..][0..3].* = .{ @intCast(e), @intCast(first + done), @intCast(nb) };
                done += nb;
            }
            first += count;
        }
        m.counts[0] = @intCast(n);
        m.want_act = try gpa.alloc(u16, m.act.len);
        m.want_ey = try gpa.alloc(u8, m.ey.len);
        try m.expect(f, first);
        return m;
    }

    pub fn deinit(m: *Moe) void {
        gpa.free(m.x);
        gpa.free(m.wts);
        gpa.free(m.members);
        gpa.free(m.items);
        gpa.free(m.act);
        gpa.free(m.ey);
        gpa.free(m.want_act);
        gpa.free(m.want_ey);
        gpa.destroy(m);
    }

    /// The oracle's bytes: act_rot rows in plan order, every routed (row, slot) of ey, poison everywhere else.
    fn expect(m: *Moe, f: *Fixture, planned: usize) !void {
        @memset(std.mem.sliceAsBytes(m.want_act), poison);
        @memset(m.want_ey, poison);
        var out: [dims]f32 = undefined;
        for (m.members[0..planned], 0..) |pair_i, q| {
            const pair: usize = @intCast(pair_i);
            const row = pair / pick_stride;
            const slot = pair % pick_stride;
            const set = f.mats[expertOf(row, slot) % data.mixed_unique];
            const act = m.want_act[q * inter ..][0..inter];
            ref.gateUp(set[0], set[1], m.x[row * dims ..][0..dims], m.lim, m.mode, act);
            ref.down(set[2], @ptrCast(act), if (m.weighted) m.wts[pair] else null, &out);
            const at = (row * out_slot_stride + slot) * dims;
            for (out, 0..) |v, i| {
                if (m.out_f32) {
                    std.mem.writeInt(u32, m.want_ey[(at + i) * 4 ..][0..4], @bitCast(v), .little);
                } else std.mem.writeInt(u16, m.want_ey[(at + i) * 2 ..][0..2], ref.bf16(v), .little);
            }
        }
    }

    /// Runs the layer through the shipped launcher at `variant`; the count of output bytes unlike the oracle's.
    pub fn run(m: *Moe, f: *Fixture, variant: c_int) !usize {
        var d: cuda.Driver = undefined;
        const k = kernels(&d, m.pdl, m.x);
        const s: cuda.Stream = .{ .d = &d, .handle = null };
        @memset(std.mem.sliceAsBytes(m.act), poison);
        @memset(m.ey, poison);
        const plan: cuda.grouped.Plan = .{
            .members = addr(m.members),
            .items = addr(m.items),
            .counts = @intFromPtr(&m.counts),
            .rank = 0,
            .hist = 0,
        };
        const ext: tfq3.GroupedScratch = .{
            .router = &k.opt.?.router,
            .plan = plan,
            .act_rot = addr(m.act),
            .act_rot_elems = m.act.len,
            .route_experts = experts + 1,
            .wts = if (m.weighted) addr(m.wts) else 0,
        };
        Rig.reset(variant);
        try k.moeGrouped(
            s,
            f.layer(),
            addr(m.x),
            dims,
            addr(m.members),
            pick_stride,
            addr(m.ey),
            out_slot_stride,
            rows,
            top_k,
            m.lim,
            m.mode,
            m.out_f32,
            ext,
        );
        try t.expectEqual(@as(usize, 0), Rig.failed + Rig.other);
        return differ(std.mem.sliceAsBytes(m.act), std.mem.sliceAsBytes(m.want_act)) + differ(m.ey, m.want_ey);
    }
};

fn differ(got: []const u8, want: []const u8) usize {
    var n: usize = 0;
    for (got, want) |g, w| n += @intFromBool(g != w);
    return n;
}

/// One fused dense SwiGLU call: 80 rows (a full 64-row tile and a 16-row one), gate and up of weight set `u`.
pub const Dense = struct {
    u: usize,
    signs: [2]ref.Signs,
    ldo: u32,
    lim: f32,
    mode: u32,
    out_f32: bool,
    x: []f16,
    out: []u8,
    want: []u8,
    const n_rows = 80;

    pub fn init(f: *Fixture, u: usize, signs: [2]ref.Signs, ldo: u32, lim: f32, mode: u32, out_f32: bool) !*Dense {
        const d = try gpa.create(Dense);
        const elem: usize = if (out_f32) 4 else 2;
        d.* = .{
            .u = u,
            .signs = signs,
            .ldo = ldo,
            .lim = lim,
            .mode = mode,
            .out_f32 = out_f32,
            .x = try gpa.alloc(f16, n_rows * dims),
            .out = try gpa.alloc(u8, n_rows * ldo * elem),
            .want = try gpa.alloc(u8, n_rows * ldo * elem),
        };
        ref.dyadic(d.x, u + 3);
        @memset(d.want, poison);
        var row: [inter]f32 = undefined;
        for (0..n_rows) |r| {
            ref.denseSwiglu(f.mats[u][0], f.mats[u][1], d.x[r * dims ..][0..dims], signs, lim, mode, &row);
            for (row, 0..) |v, i| {
                const at = r * ldo + i;
                if (out_f32) {
                    std.mem.writeInt(u32, d.want[at * 4 ..][0..4], @bitCast(v), .little);
                } else std.mem.writeInt(u16, d.want[at * 2 ..][0..2], ref.bf16(v), .little);
            }
        }
        return d;
    }

    pub fn deinit(d: *Dense) void {
        gpa.free(d.x);
        gpa.free(d.out);
        gpa.free(d.want);
        gpa.destroy(d);
    }

    pub fn run(d: *Dense, f: *Fixture, variant: c_int) !usize {
        var drv: cuda.Driver = undefined;
        const k = kernels(&drv, true, d.x);
        const s: cuda.Stream = .{ .d = &drv, .handle = null };
        const m = f.mixed();
        const e = m.metas[d.u];
        const words = addr(m.words);
        const scales = addr(m.scales);
        const g: tfq3.DenseWeight = .{
            .words = words + e.gate_word_off * 4,
            .scales = scales + @as(u64, e.gate_sc_off) * 2,
            .tables = @intFromPtr(&f.ws.tables),
            .n = inter,
            .k = dims,
            .bits = @intCast(e.b_bits),
            .row_off = d.signs[0].row_off,
            .sr_split = d.signs[0].split,
        };
        var up = g;
        up.words = words + e.up_word_off * 4;
        up.scales = scales + @as(u64, e.up_sc_off) * 2;
        up.row_off = d.signs[1].row_off;
        up.sr_split = d.signs[1].split;
        @memset(d.out, poison);
        Rig.reset(variant);
        try k.denseSwiglu(s, g, up, addr(d.x), dims, addr(d.out), d.ldo, n_rows, d.lim, d.mode, d.out_f32);
        try t.expectEqual(@as(usize, 0), Rig.failed + Rig.other);
        return differ(d.out, d.want);
    }
};

fn counts(l: Launch) u32 {
    return @intCast(@as(*const i32, @ptrFromInt(l.args[6])).*);
}

/// The kernels' launch: 256 threads, x one block per 128 of `n` output rows, y one per plan item or 64 dense rows.
pub fn checkLaunch(l: Launch, n: u32) error{Tfq3GroupedLaunch}!void {
    const bad = error.Tfq3GroupedLaunch;
    if (!std.mem.eql(u32, &l.block, &.{ 256, 1, 1 }) or l.grid[2] != 1 or n == 0 or n % 128 != 0) return bad;
    if (l.grid[0] != n / 128) return bad;
    switch (l.kind) {
        .gate_up, .down => if (l.args[10] != n or l.grid[1] < counts(l)) return bad,
        .swiglu => if (l.args[9] < n or l.grid[1] != (l.args[7] + 63) / 64) return bad,
    }
}

pub fn setMath() void {
    tf_tq3h_math(ref.expF);
}

test {
    _ = @import("contract_tfq3_grouped_cases.zig");
}
