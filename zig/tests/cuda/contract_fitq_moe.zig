//! `fitq-contract`'s routed experts: one FITQ layer call against each expert alone; two planted controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const Rig = @import("contract_rig.zig").Rig;
const mc = @import("fitq_moe_case.zig");
const c = core.contract.spec;
const g = core.contract.gates;
const fq = cuda.fitq;
const moe = fq.moe;

/// `split`: SiLU and down producer apart; `mix10*`: mixed-code decode/verify/prefill; code names: uniform gu & dn.
pub const Fault = enum { none, split, signs, items, t2, t2p5, t3, t3p5, t4, t5, t6, plain8, mix10, mix10_pre4, mix10_pre8, mix10_pre2 };
pub const entries = [_]Fault{ .none, .split, .signs, .items, .t2, .t2p5, .t3, .t3p5, .t4, .t5, .t6, .plain8, .mix10, .mix10_pre4, .mix10_pre8, .mix10_pre2 };

const fq10_mix8 = [_]fq.Code{ .t4, .t5, .t2p5, .t3p5, .t2, .t3, .t6, .plain8 };

fn preTileOf(f: Fault) u32 {
    return switch (f) {
        .mix10_pre4 => moe.quarter_tile,
        .mix10_pre8 => moe.prompt_tile,
        .mix10_pre2 => moe.item_tile,
        else => 0,
    };
}

fn isMix(f: Fault) bool {
    return f == .mix10 or preTileOf(f) != 0;
}

/// The code types of gate_up and down: t4 / t5 by default, or the named FITQ code on both sides.
fn codesOf(f: Fault) [2]fq.Code {
    const own = std.meta.stringToEnum(fq.Code, @tagName(f)) orelse return .{ .t4, .t5 };
    return .{ own, own };
}

fn production(f: Fault) bool {
    return f != .signs and f != .items;
}

fn noDepth(_: c.Shape) usize {
    return 0;
}

/// rows x H x I at 64 experts, top 4 of 5 slots: tiny folder's widths and Flash-Next's.
const served = [_]c.Shape{
    .{ .rows = 1, .n = 256, .k = 128 },   .{ .rows = 16, .n = 256, .k = 128 },  .{ .rows = 136, .n = 256, .k = 128 },
    .{ .rows = 1, .n = 2560, .k = 640 },  .{ .rows = 3, .n = 2560, .k = 640 },  .{ .rows = 8, .n = 2560, .k = 640 },
    .{ .rows = 16, .n = 2560, .k = 640 }, .{ .rows = 24, .n = 2560, .k = 640 }, .{ .rows = 128, .n = 2560, .k = 640 },
};

const pre_served = [_]c.Shape{
    .{ .rows = 1, .n = 256, .k = 128 },     .{ .rows = 16, .n = 256, .k = 128 },
    .{ .rows = 136, .n = 256, .k = 128 },   .{ .rows = 260, .n = 256, .k = 128 },
    .{ .rows = 136, .n = 2304, .k = 1152 },
};

pub fn spec(f: Fault) c.Spec {
    return .{
        .name = switch (f) {
            .none => "cuda fitq_moe tf_fitq_moe_gu_/dn_ (1..128 rows, fed _f512/_f128, verify _guv/_dnv, table+out)",
            .split => "cuda fitq_moe tf_fitq_moe_table, tf_fitq_moe_act, tf_fitq_rot, tf_fitq_moe_out (split act)",
            .signs => "control: FITQ experts' down producer on one expert's signs",
            .items => "control: FITQ experts' table cut to its first item",
            .mix10 => "cuda fitq_mix tf_fitq_moe_gum10/dnm10/gumf10_f512/gum810_f512/dnmf10_f128/guvm10/dnvm10 (7-code mixed)",
            .mix10_pre4 => "cuda fitq_pre tf_fitq_pre4_mix (8-code unified 64-row mixed MoE prefill)",
            .mix10_pre8 => "cuda fitq_pre tf_fitq_pre8_mix (8-code unified compact 66 KiB 128-row mixed MoE prefill)",
            .mix10_pre2 => "cuda fitq_pre tf_fitq_pre2_mix (8-code unified 256-row mixed MoE prefill)",
            inline .t2, .t2p5, .t3, .t3p5, .t4, .t5, .t6, .plain8 => |code| "cuda fitq_moe tf_fitq_moe_gu_/dn_ (decode/fed/verify/table); gate_up and down in " ++ @tagName(code),
        },
        .accum = .none,
        .depth = noDepth,
        .out = .raw,
        .replaces = "each expert alone through tf_fitq_rot, tf_fitq_dec and tf_fitq_act",
        .nan = .{ .stated = "a token row holding NaN or an infinity gives NaN in every routed pair row of it, as the experts alone" },
        .tiles = .{ .{ .size = 16, .step = 1, .min = 1 }, .{}, .{} },
        .served = if (preTileOf(f) != 0) &pre_served else &served,
        .sums = .{ .f16 = 0, .bf16 = 0, .why = "the dense kernels' exact int32 sums, per expert as alone" },
    };
}

pub const Case = struct {
    rig: Rig,
    kit: *const mc.Kit,
    fault: Fault,
    arena: ?std.heap.ArenaAllocator = null,
    layer: ?mc.Layer = null,
    work: ?moe.Work = null,
    geo: mc.Geo = undefined,
    rows: usize = 0,
    ph: []i32 = &.{},
    x: u64 = 0,
    pk: u64 = 0,
    y: u64 = 0,
    plan: cuda.grouped.Plan = undefined,

    pub fn deinit(self: *Case) void {
        self.drop();
        self.rig.deinit();
    }

    /// Gates done: the last prepare's layer, work and host arena go (prepare makes them again).
    pub fn finishGates(self: *Case) void {
        self.drop();
        self.ph = &.{};
    }

    fn drop(self: *Case) void {
        self.rig.s.synchronize() catch {};
        if (self.work) |*w| w.free();
        if (self.layer) |*l| l.deinit();
        if (self.arena) |*a| a.deinit();
        self.work = null;
        self.layer = null;
        self.arena = null;
    }

    const vt = g.hooks(Case);

    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = spec(self.fault), .ctx = self, .vt = &vt, .control = if (production(self.fault)) null else .shapes };
    }

    pub fn prepare(self: *Case, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.n % 128 != 0 or s.k % 128 != 0 or s.n > 4096 or s.k > 4096) return false;
        self.rig.reset();
        self.drop();
        self.arena = std.heap.ArenaAllocator.init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        const n: u32 = @intCast(s.n);
        const k: u32 = @intCast(s.k);
        const cs = codesOf(self.fault);
        const gu_mix: []const fq.Code = if (isMix(self.fault)) &mc.fq10_mix7 else &.{};
        const dn_mix: []const fq.Code = if (preTileOf(self.fault) != 0) &fq10_mix8 else if (self.fault == .mix10) &mc.fq10_mix7 else &.{};
        self.geo = .{
            .name = "contract",
            .experts = 64,
            .dims = n,
            .width = k,
            .topk = 4,
            .slots = 5,
            .gu = if (isMix(self.fault)) .t4 else cs[0],
            .dn = if (isMix(self.fault)) .t4 else cs[1],
            .gu_in = @min(512, n & (~n +% 1)),
            .dn_in = 128,
            .gu_out = 128,
            .dn_out = 128,
            .gu_mix = gu_mix,
            .dn_mix = dn_mix,
            .ranks = if (self.fault == .mix10) 2 else 1,
        };
        const geo = self.geo;
        self.rows = s.rows;
        self.layer = try mc.Layer.init(a, self.rig.gpu.gpa, self.kit, geo, 0x3E + s.n + s.k);
        self.work = try moe.Work.init(self.rig.gpu.d, @intCast(s.rows), geo.slots, geo.experts, geo.width, geo.dims);
        try self.work.?.buf.fill8(0, self.rig.s.handle);
        const x = try mc.rowsIn(a, geo, s.rows, seed);
        if (fill == .nonfinite) for ([_]u16{ 0x7FC0, 0x7F80, 0xFF80 }, 1..) |v, r| {
            if (r < s.rows) x[r * geo.dims + (r * 7) % geo.dims] = v;
        };
        self.ph = try mc.picks(a, geo, s.rows, seed + 1);
        self.x = try self.rig.input(std.mem.sliceAsBytes(x));
        self.pk = try self.rig.input(std.mem.sliceAsBytes(self.ph));
        const pairs = s.rows * geo.slots;
        const nblk = (pairs + cuda.grouped.small - 1) / cuda.grouped.small;
        self.plan = .{
            .members = try self.rig.scratch(pairs * 4),
            .items = try self.rig.scratch(moe.items(s.rows, geo.slots, geo.experts) * 12),
            .counts = try self.rig.scratch(8),
            .rank = try self.rig.scratch(pairs * 4),
            .hist = try self.rig.scratch(nblk * (geo.experts + 1) * 4),
        };
        self.y = try self.rig.output(pairs * geo.dims * 4);
        return true;
    }

    pub fn run(self: *Case) !void {
        const geo = self.geo;
        const kit = self.kit;
        const s = self.rig.s;
        const l = self.layer.?.owned.layer;
        const w = &self.work.?;
        const rows: u32 = @intCast(self.rows);
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.y, .len = self.rows * geo.slots * geo.dims * 4 }).fill8(0xFF, s.handle);
        const pt = preTileOf(self.fault);
        const rt: usize = if (pt != 0) moe.capTileForSmem(pt, kit.k.smem_optin) else moe.tile;
        const call: moe.Call = .{ .x = self.x, .ldx = geo.dims, .rows = rows, .topk = geo.topk, .picks = self.pk, .plan = self.plan, .y = self.y, .ldy = geo.dims, .tile = if (pt != 0) @intCast(rt) else 0 };
        if (production(self.fault) and self.fault != .split) {
            if (pt != 0 or !moe.plansItself(l, self.rows, geo.slots)) try kit.router.route(s, self.pk, self.rows * geo.slots, geo.experts + 1, rt, self.plan);
            try kit.e.run(kit.k, s, l, w, call);
            return s.synchronize();
        }
        try kit.router.route(s, self.pk, self.rows * geo.slots, geo.experts + 1, moe.tile, self.plan);
        const routed = rows * geo.topk;
        const nseg: u32 = if (self.fault == .items) 1 else @intCast(moe.items(rows, geo.slots, geo.experts));
        const xin: fq.Rows = .{ .xq = w.at(.xin), .ldx = fq.rowPitch(l.dims), .amax = w.at(.amax_in), .sum = w.at(.sum_in) };
        const xdn: fq.Rows = .{ .xq = w.at(.xdn), .ldx = fq.rowPitch(l.width), .amax = w.at(.amax_dn), .sum = w.at(.sum_dn) };
        try kit.k.produce(s, self.x, l.dims, l.dims, l.gu.rot_in, l.gu.signs, 0, 0, xin, rows, 0);
        const p: moe.PlanArgs = .{ .items = self.plan.items, .counts = self.plan.counts, .members = self.plan.members, .nitems = @intCast(nseg), .slots = @intCast(geo.slots), .experts = @intCast(l.experts), .tok = w.at(.tok), .sidx = w.at(.sidx) };
        try kit.e.table(s, p, moe.side(l.gu, xin, w.at(.hgu), 2 * l.width, w, .segs_gu), moe.side(l.dn, xdn, w.at(.hdn), l.dims, w, .segs_dn));
        try kit.k.decodeTable(s, l.gu.code, w.at(.segs_gu), nseg);
        try kit.e.act(s, w.at(.hgu), 2 * l.width, l.width, w.at(.act), l.width, routed);
        const sidx: u64 = if (self.fault == .signs) 0 else w.at(.sidx);
        try kit.k.produce(s, w.at(.act), l.width, l.width, l.dn.rot_in, l.dn.signs, sidx, l.dn.sstride, xdn, routed, 0);
        try kit.k.decodeTable(s, l.dn.code, w.at(.segs_dn), nseg);
        try kit.e.scatter(s, w.at(.hdn), l.dims, l.dims, self.plan.members, self.pk, l.experts, self.y, geo.dims, if (self.fault == .items) @min(routed, 16) else routed);
        try s.synchronize();
    }

    pub fn count(self: *Case) usize {
        return self.rows * self.geo.slots * self.geo.dims * 4;
    }

    /// Every pair row of the experts alone (fp32 of their bf16 rows), skip slots left at the poison.
    pub fn replaced(self: *Case) ![]const u8 {
        const geo = self.geo;
        const a = self.arena.?.allocator();
        const want = try a.alloc(u32, self.rows * geo.slots * geo.dims);
        @memset(want, 0xFFFFFFFF);
        try mc.alone(self.rig.gpu.gpa, self.kit, &self.layer.?, self.x, self.ph, self.rows, want);
        return std.mem.sliceAsBytes(want);
    }

    pub fn reference(_: *Case, out: []f64, mag: []f64) !void {
        @memset(out, 0);
        @memset(mag, 0);
    }

    /// Gate 1's stated rule: the outputs equal the experts alone, bytes and NaN rows alike.
    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        const got = try self.arena.?.allocator().dupe(u8, try self.rig.outputBytes());
        return if (std.mem.eql(u8, got, try self.replaced())) null else "pair rows differ from the experts alone";
    }
};

/// The experts' cases of `fitq-contract` on one kit (its own stream: the rig's).
pub fn cases(gpu: anytype, kit: *const mc.Kit, out: []Case) void {
    for (entries, out) |f, *x| x.* = .{ .rig = .{ .gpu = gpu, .s = kit.s }, .kit = kit, .fault = f };
}

test "FITQ experts contract: all 8 codes, mix10, unified mixed prefill, split and two controls" {
    try std.testing.expectEqual(@as(usize, 16), entries.len);
    var controls: usize = 0;
    for (entries) |f| controls += @intFromBool(!production(f));
    try std.testing.expectEqual(@as(usize, 2), controls);
    for (entries) |f| try std.testing.expect(spec(f).replaces != null);
    try std.testing.expectEqual(fq.Code.t4, codesOf(.none)[0]);
    try std.testing.expectEqual(fq.Code.t5, codesOf(.none)[1]);
}
