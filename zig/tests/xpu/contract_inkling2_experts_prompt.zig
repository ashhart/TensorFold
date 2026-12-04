//! Inkling 2's XPU experts on prompt windows: rows sorted by expert, nGEN GEMMs, SwiGLU, rows back in pick order.
const std = @import("std");
const core = @import("core");
const X = @import("inkling2_experts_xpu");
const rig_ = @import("contract_rig.zig");
const shim = @import("contract_inkling2_dev.zig");
const model = @import("contract_inkling2_experts_model.zig");
const pipe_k = @import("contract_inkling2_experts_pipe.zig");

const c = core.spec;
const g = core.gates;
const E = X.Experts(shim);
const PX = X.prompt.Prompt(shim);
const Fmt = model.Fmt;

/// The geometries the nGEN images are built for (zig/build/xpu_contract.zig): hidden and expert width.
pub const Geo = enum {
    mini,
    tiny,

    fn dims(geo: Geo) [2]u32 {
        return if (geo == .mini) .{ 2304, 1152 } else .{ 512, 256 };
    }
};

/// What the rows are checked against: the host model of the card's arithmetic, or the decode path row by row.
pub const Mode = enum { reference, decode };
/// A planted build of one GEMM (zig/tools/xpu/ink2_exp_prompt.hpp's ctl): its kernel slot in the images and its fault.
pub const Plant = enum { none, gu_p_c1, gu_p_c2, gu_p_c3, gu_s_c1, gu_s_c2, dn_p_c2, gu_m_c1, dn_m_c1 };
pub const Options = struct { fmt: Fmt, geo: Geo, mode: Mode, plant: Plant = .none };

pub const registrations = [_]Options{
    .{ .fmt = .nvfp4, .geo = .tiny, .mode = .reference },
    .{ .fmt = .mxfp8, .geo = .tiny, .mode = .reference },
    .{ .fmt = .nvfp4, .geo = .mini, .mode = .reference },
    .{ .fmt = .mxfp8, .geo = .mini, .mode = .reference },
    .{ .fmt = .nvfp4, .geo = .tiny, .mode = .decode },
    .{ .fmt = .mxfp8, .geo = .tiny, .mode = .decode },
    .{ .fmt = .nvfp4, .geo = .mini, .mode = .decode },
    .{ .fmt = .mxfp8, .geo = .mini, .mode = .decode },
    .{ .fmt = .nvfp4, .geo = .tiny, .mode = .reference, .plant = .gu_p_c1 },
    .{ .fmt = .nvfp4, .geo = .tiny, .mode = .reference, .plant = .gu_p_c2 },
    .{ .fmt = .nvfp4, .geo = .tiny, .mode = .reference, .plant = .gu_p_c3 },
    .{ .fmt = .nvfp4, .geo = .tiny, .mode = .reference, .plant = .gu_s_c1 },
    .{ .fmt = .nvfp4, .geo = .tiny, .mode = .reference, .plant = .gu_s_c2 },
    .{ .fmt = .nvfp4, .geo = .tiny, .mode = .reference, .plant = .dn_p_c2 },
    .{ .fmt = .mxfp8, .geo = .tiny, .mode = .reference, .plant = .gu_m_c1 },
    .{ .fmt = .mxfp8, .geo = .tiny, .mode = .reference, .plant = .dn_m_c1 },
};

fn sh(rows: usize, geo: Geo) c.Shape {
    const d = geo.dims();
    return .{ .rows = rows, .n = d[0], .k = d[1] };
}

const tiny_served = [_]c.Shape{ sh(200, .tiny), sh(130, .tiny), sh(70, .tiny), sh(9, .tiny), sh(1, .tiny) };
const mini_served = [_]c.Shape{ sh(200, .mini), sh(12, .mini), sh(5, .mini), sh(1, .mini) };
/// The decode path takes at most 8 rows at once: the windows it is compared on.
const tiny_decode = [_]c.Shape{ sh(8, .tiny), sh(3, .tiny), sh(1, .tiny) };
const mini_decode = [_]c.Shape{ sh(8, .mini), sh(2, .mini) };

fn depth(s: c.Shape) usize {
    return s.k / 16 + 32;
}

fn plantName(p: Plant) []const u8 {
    return switch (p) {
        .none => "",
        .gu_p_c1 => "the private gate_up GEMM storing past its expert's last row",
        .gu_p_c2 => "the private gate_up GEMM cutting its bf16 results by truncation",
        .gu_p_c3 => "the private gate_up GEMM with gate and up unrounded",
        .gu_s_c1 => "the shared gate_up GEMM storing past its expert's last row",
        .gu_s_c2 => "the shared gate_up GEMM cutting its bf16 results by truncation",
        .dn_p_c2 => "the private down GEMM cutting its bf16 results by truncation",
        .gu_m_c1 => "the MXFP8 gate_up GEMM storing past its expert's last row",
        .dn_m_c1 => "the MXFP8 down GEMM storing past its expert's last row",
    };
}

/// The image name of GEMM `slot` (0 to 5) for a geometry, or the planted build that replaces it.
fn imageName(buf: []u8, o: Options, slot: usize) []const u8 {
    const names = [_][]const u8{ "gu_p", "dn_p", "gu_s", "dn_s", "gu_m", "dn_m" };
    const planted = switch (o.plant) {
        .none => null,
        .gu_p_c1, .gu_p_c2, .gu_p_c3 => @as(usize, 0),
        .gu_s_c1, .gu_s_c2 => 2,
        .dn_p_c2 => 1,
        .gu_m_c1 => 4,
        .dn_m_c1 => 5,
    };
    if (planted != null and planted.? == slot) {
        const ctl = @tagName(o.plant)[@tagName(o.plant).len - 1];
        return std.fmt.bufPrint(buf, "contract_inkling2_exp_p_tiny_{s}_c{c}", .{ names[slot], ctl }) catch unreachable;
    }
    return std.fmt.bufPrint(buf, "inkling2_exp_p_{s}_{s}", .{ @tagName(o.geo), names[slot] }) catch unreachable;
}

pub const Prompt = struct {
    /// The pipe's rig, which the gates read bytes from; set where the struct stays (kernel).
    rig: *rig_.Rig = undefined,
    p: pipe_k.Pipe,
    o: Options,
    kern: PX.Kernels,
    plan: X.prompt.Plan = undefined,
    label: [260]u8 = undefined,
    d: struct { idx: ?*anyopaque = null, inv: ?*anyopaque = null, sp: ?*anyopaque = null, ss: ?*anyopaque = null, xs: ?*anyopaque = null, act: ?*anyopaque = null, down: ?*anyopaque = null } = .{},

    pub fn init(a: std.mem.Allocator, dev: *rig_.Dev, o: Options) !Prompt {
        var pipe = try pipe_k.Pipe.init(a, dev, .{ .fmt = o.fmt, .mode = if (o.mode == .decode) .one_row else .reference, .window = true });
        errdefer pipe.deinit();
        var images: [PX.image_count][]const u8 = undefined;
        var bufs: [PX.image_count][96]u8 = undefined;
        for (&images, &bufs, 0..) |*im, *b, slot| im.* = rig_.ngenBlob(imageName(b, o, slot));
        const d = o.geo.dims();
        const kern = try PX.Kernels.load(&dev.ctx, images, .{ .hidden = d[0], .inter = d[1], .experts = 12, .topk = 8 });
        return .{ .p = pipe, .o = o, .kern = kern };
    }

    pub fn deinit(self: *Prompt) void {
        self.kern.unload();
        self.p.deinit();
    }

    pub fn kernel(self: *Prompt) g.Kernel {
        self.rig = &self.p.rig;
        const served: []const c.Shape = switch (self.o.geo) {
            .tiny => if (self.o.mode == .decode) &tiny_decode else &tiny_served,
            .mini => if (self.o.mode == .decode) &mini_decode else &mini_served,
        };
        var s: c.Spec = .{ .name = "", .accum = .none, .depth = depth, .ops = 8, .out = .bf16, .served = served };
        s.tiles = .{ .{ .size = 8 }, .{}, .{} };
        s.sums = .{ .f16 = 0, .bf16 = 0, .why = "SwiGLU's output is not a sum" };
        const how = if (self.o.mode == .reference) "against the host model of the card's arithmetic" else "each row against the decode path on it alone";
        if (self.o.mode == .decode) s.replaces = "the decode path on each row alone";
        s.name = std.fmt.bufPrint(&self.label, "{s}{s}{s}inkling2 xpu experts {s} prompt window, {s} geometry: rows sorted by expert, nGEN GEMMs, SwiGLU, back to pick order, {s}", .{
            if (self.o.plant != .none) "control: planted " else "",
            plantName(self.o.plant),
            if (self.o.plant != .none) ": " else "",
            if (self.o.fmt == .nvfp4) "NVFP4" else "MXFP8",
            @tagName(self.o.geo),
            how,
        }) catch "inkling2 xpu experts prompt window";
        return .{ .spec = s, .ctx = self, .vt = &vt, .control = if (self.o.plant != .none) .shapes else null };
    }

    const vt = g.hooks(Prompt);

    pub fn count(self: *Prompt) usize {
        return self.p.count();
    }

    pub fn prepare(self: *Prompt, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const dims = self.o.geo.dims();
        if (shape.n != dims[0] or shape.k != dims[1]) return false;
        if (!try self.p.prepare(shape, fill, seed)) return false;
        const a = self.p.arena.allocator();
        const picks = self.p.picks.len;
        self.plan = try X.prompt.Plan.init(a, picks, 12);
        try X.prompt.plan(a, &self.plan, self.p.picks, 12, self.p.geo.topk, self.o.fmt == .nvfp4);
        const r = &self.p.rig;
        self.d.idx = try r.input(std.mem.sliceAsBytes(self.plan.idx));
        self.d.inv = try r.input(std.mem.sliceAsBytes(self.plan.inv));
        self.d.sp = try r.input(std.mem.sliceAsBytes(self.plan.seg_p[0 .. 3 * @max(self.plan.np, 1)]));
        self.d.ss = try r.input(std.mem.sliceAsBytes(self.plan.seg_s[0 .. 3 * @max(self.plan.ns, 1)]));
        self.d.xs = try r.scratch(picks * self.p.geo.hidden * 2);
        self.d.act = try r.scratch(picks * self.p.geo.inter * 2);
        self.d.down = try r.scratch(picks * self.p.geo.hidden * 2);
        return true;
    }

    pub fn run(self: *Prompt) !void {
        const s = self.p.rig.dev.s;
        const picks: u32 = @intCast(self.p.picks.len);
        try shim.dispatch(self.p.para, s, .{ 64, 1, 1 }, .{ self.p.d.junk, @as(u32, 64) });
        self.p.kern.geometry = self.p.geo;
        self.kern.geometry = self.p.geo;
        try E.gather(&self.p.kern, s, self.p.d.x, self.d.idx, self.d.xs, picks, self.p.geo.hidden);
        const sc: PX.Scratch = .{ .xs = self.d.xs, .act = self.d.act, .down = self.d.down, .seg_p = self.d.sp, .seg_s = self.d.ss };
        try PX.run(&self.kern, s, self.p.layer(), sc, &self.plan, picks);
        try E.gather(&self.p.kern, s, self.d.down, self.d.inv, self.p.d.eo, picks, self.p.geo.hidden);
        try s.synchronize();
    }

    pub fn replaced(self: *Prompt) ![]const u8 {
        return self.p.replaced();
    }

    pub fn check(self: *Prompt, at: g.Gate) !?[]const u8 {
        return self.p.check(at);
    }

    pub fn reference(self: *Prompt, want: []f64, mag: []f64) !void {
        return self.p.reference(want, mag);
    }
};
