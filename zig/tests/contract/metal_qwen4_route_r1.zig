//! Contract cases for Qwen4 Metal rows=1 fused route + gate/up rotation (256/8 and 512/10) and red control.
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const rig = @import("rig.zig");
const r1_cases = @import("metal_qwen4_nax_exl3_r1.zig");

const g = ct.gates;
const spec = ct.spec;
const ExpertDesc = r1_cases.ExpertDesc;

const Mode = enum { production, bad };
pub const count_max = std.enums.values(Mode).len;
const Args = extern struct { rows: u32, hidden: u32, num_experts: u32, top_k: u32, moe_inter: u32, has_shared: u32 };
const hidden_dim: usize = 256;
const route_r1_shapes = [_]spec.Shape{
    .{ .rows = 1, .n = 8, .k = 256 },
    .{ .rows = 1, .n = 10, .k = 512 },
};

fn depthZero(_: spec.Shape) usize {
    return 0;
}

pub const Case = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    mode: Mode,
    fused_pipe: mtl.Pipeline,
    fused_pipe_512: mtl.Pipeline,
    route_ref: mtl.Pipeline,
    rot_ref: mtl.Pipeline,
    shape: spec.Shape = route_r1_shapes[0],
    logits_r: rig.Ref = undefined,
    x_r: rig.Ref = undefined,
    slab_r: rig.Ref = undefined,
    dg_r: rig.Ref = undefined,
    du_r: rig.Ref = undefined,
    picks_f: rig.Ref = undefined,
    weights_f: rig.Ref = undefined,
    xrg_f: rig.Ref = undefined,
    xru_f: rig.Ref = undefined,
    picks_r: rig.Ref = undefined,
    weights_r: rig.Ref = undefined,
    xrg_r: rig.Ref = undefined,
    xru_r: rig.Ref = undefined,
    bkt_r: rig.Ref = undefined,

    pub fn deinit(c: *Case) void {
        c.rig.deinit();
        c.rot_ref.deinit();
        c.route_ref.deinit();
        c.fused_pipe_512.deinit();
        c.fused_pipe.deinit();
    }

    pub fn prepare(c: *Case, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        c.rig.reset();
        c.shape = s;
        const ne = s.k;
        const top_k = s.n;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const logits = try c.a.alloc(u16, ne);
        defer c.a.free(logits);
        for (logits) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 3.0);
        if (fill == .nonfinite) logits[3] = spec.toBf16(std.math.nan(f32));
        const x = try c.a.alloc(u16, hidden_dim);
        defer c.a.free(x);
        for (x) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        const su_bytes = hidden_dim * 2;
        const slab = try c.a.alloc(u8, ne * 2 * su_bytes);
        defer c.a.free(slab);
        for (0..ne * 2 * hidden_dim) |i| {
            const v: f16 = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.5);
            std.mem.writeInt(u16, slab[i * 2 ..][0..2], @bitCast(v), .little);
        }
        c.slab_r = try c.rig.input(slab);
        const base = c.slab_r.buf.gpuAddress() + c.slab_r.off;
        const dg = try c.a.alloc(ExpertDesc, ne);
        defer c.a.free(dg);
        const du = try c.a.alloc(ExpertDesc, ne);
        defer c.a.free(du);
        for (0..ne) |e| {
            const g_off = base + (e * 2) * su_bytes;
            const u_off = base + (e * 2 + 1) * su_bytes;
            dg[e] = .{ .trellis = base, .su = g_off, .sv = g_off, .tile_k_stride = 256, .tile_n_stride = 256 };
            du[e] = .{ .trellis = base, .su = u_off, .sv = u_off, .tile_k_stride = 256, .tile_n_stride = 256 };
        }
        c.logits_r = try c.rig.input(std.mem.sliceAsBytes(logits));
        c.x_r = try c.rig.input(std.mem.sliceAsBytes(x));
        c.dg_r = try c.rig.input(std.mem.sliceAsBytes(dg));
        c.du_r = try c.rig.input(std.mem.sliceAsBytes(du));
        c.picks_f = try c.rig.scratch(top_k * 4);
        c.weights_f = try c.rig.scratch(top_k * 2);
        c.xrg_f = try c.rig.output(top_k * hidden_dim * 2);
        c.xru_f = try c.rig.scratch(top_k * hidden_dim * 2);
        c.picks_r = try c.rig.scratch(top_k * 4);
        c.weights_r = try c.rig.scratch(top_k * 2);
        c.xrg_r = try c.rig.scratch(top_k * hidden_dim * 2);
        c.xru_r = try c.rig.scratch(top_k * hidden_dim * 2);
        c.bkt_r = try c.rig.scratch(top_k * 4 + 16);
        return true;
    }

    pub fn run(c: *Case) !void {
        const ne = c.shape.k;
        const top_k = c.shape.n;
        const args: Args = .{ .rows = 1, .hidden = hidden_dim, .num_experts = @intCast(ne), .top_k = @intCast(top_k), .moe_inter = 128, .has_shared = 1 };
        const pass = c.rig.begin();
        const e = pass.e;
        e.useResource(c.slab_r.buf, mtl.ResourceUsage.read);
        e.setPipeline(if (ne > 256) c.fused_pipe_512 else c.fused_pipe);
        inline for (.{ c.logits_r, c.x_r, c.dg_r, c.du_r, c.picks_f, c.weights_f, c.xrg_f, c.xru_f }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setBytes(std.mem.asBytes(&args), 8);
        e.dispatchGroups(.{ .width = hidden_dim / 128, .height = top_k, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
        e.barrier();
        e.setPipeline(c.route_ref);
        inline for (.{ c.logits_r, c.picks_r, c.weights_r }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setBytes(std.mem.asBytes(&args), 3);
        e.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        e.barrier();
        e.setPipeline(c.rot_ref);
        inline for (.{ c.x_r, c.dg_r, c.du_r, c.picks_r, c.xrg_r, c.xru_r }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setBytes(std.mem.asBytes(&args), 6);
        e.setBuffer(c.bkt_r.buf, c.bkt_r.off, 7);
        e.dispatchGroups(.{ .width = (hidden_dim + 511) / 512, .height = top_k, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        try c.rig.finish(pass);
    }

    pub fn count(c: *Case) usize {
        return c.shape.n * hidden_dim * 2;
    }

    pub fn replaced(c: *Case) ![]const u8 {
        return c.rig.bytes(c.xrg_r, c.count());
    }

    pub fn check(c: *Case, _: g.Gate) !?[]const u8 {
        const top_k = c.shape.n;
        const rot_bytes = top_k * hidden_dim * 2;
        if (!std.mem.eql(u8, c.rig.bytes(c.picks_f, top_k * 4), c.rig.bytes(c.picks_r, top_k * 4)))
            return "route_rot_gu_r1 picks differ from route reference";
        if (!std.mem.eql(u8, c.rig.bytes(c.weights_f, top_k * 2), c.rig.bytes(c.weights_r, top_k * 2)))
            return "route_rot_gu_r1 weights differ from route reference";
        if (!std.mem.eql(u8, c.rig.bytes(c.xrg_f, rot_bytes), c.rig.bytes(c.xrg_r, rot_bytes)))
            return "route_rot_gu_r1 gate rotation differs from rot_gu_in reference";
        if (!std.mem.eql(u8, c.rig.bytes(c.xru_f, rot_bytes), c.rig.bytes(c.xru_r, rot_bytes)))
            return "route_rot_gu_r1 up rotation differs from rot_gu_in reference";
        return null;
    }

    pub fn reference(c: *Case, want: []f64, mag: []f64) !void {
        for (want, mag, c.rig.bytes(c.xrg_r, c.count())) |*w, *m, byte| {
            w.* = @floatFromInt(byte);
            m.* = @floatFromInt(byte);
        }
    }

    fn kernel(c: *Case, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(Case);
        }.v;
        return .{
            .spec = .{
                .name = name,
                .accum = .none,
                .depth = depthZero,
                .out = .raw,
                .replaces = "qwen4_moe_exl3_route + qwen4_moe_exl3_rot_gu_in",
                .nan = .{ .stated = "fused route_rot_gu_r1 preserves route + rot_gu_in bytes including NaN logits" },
                .served = &route_r1_shapes,
            },
            .ctx = c,
            .vt = vt,
            .control = if (c.mode == .bad) .shapes else null,
        };
    }
};

pub fn append(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, slots: *[count_max]Case, made: *usize, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !void {
    inline for (std.enums.values(Mode)) |mode| {
        const label = "metal Qwen4 moe_exl3_route_rot_gu_r1 " ++ @tagName(mode);
        if (only == null or std.mem.indexOf(u8, label, only.?) != null) {
            const base = family.metal_exl3_nax.source;
            const src = if (mode == .production) try a.dupe(u8, base) else blk: {
                const needle = "q4_exl3_route_rot_gu_r1_impl<16u>";
                if (std.mem.indexOf(u8, base, needle) == null) return error.Qwen4ContractSourceChanged;
                break :blk try std.mem.replaceOwned(u8, a, base, needle, "q4_exl3_route_rot_gu_r1_impl<8u>");
            };
            defer a.free(src);
            const flib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
            defer flib.deinit();
            const rlib = try mtl.Library.fromSource(device, base, mtl.CompileOptions.mlx());
            defer rlib.deinit();
            const fused = try mtl.Pipeline.init(device, flib, "qwen4_moe_exl3_route_rot_gu_r1", false);
            errdefer fused.deinit();
            const fused_512 = try mtl.Pipeline.init(device, flib, "qwen4_moe_exl3_route_rot_gu_r1_512", false);
            errdefer fused_512.deinit();
            const route = try mtl.Pipeline.init(device, rlib, "qwen4_moe_exl3_route", false);
            errdefer route.deinit();
            const rot = try mtl.Pipeline.init(device, rlib, "qwen4_moe_exl3_rot_gu_in", false);
            errdefer rot.deinit();
            const c = &slots[made.*];
            c.* = .{
                .a = a,
                .rig = .{ .a = a, .device = device, .queue = queue },
                .mode = mode,
                .fused_pipe = fused,
                .fused_pipe_512 = fused_512,
                .route_ref = route,
                .rot_ref = rot,
            };
            made.* += 1;
            try out.append(a, c.kernel(label));
        }
    }
}
