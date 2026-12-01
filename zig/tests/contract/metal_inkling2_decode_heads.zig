//! Exact one-row global attention against approved main, including a tile-order control.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const attention = @import("tensorfold").inkling2_metal_host.attention;
const plan = attention.planning;
const original = @import("metal_inkling2_attention.zig");
const ref = @import("metal_inkling2_attention_ref.zig");
const rig_ = @import("rig.zig");
const fixture = @import("inkling2_decode_fixture.zig");
const sources = @import("inkling2_metal");
const c = contract.spec;
const g = contract.gates;
const H = ref.H;
const D = ref.D;
const KV = ref.KV;
const shapes = [_]c.Shape{ .{ .rows = 1, .n = H * D, .k = 2048 }, .{ .rows = 1, .n = H * D, .k = 8192 }, .{ .rows = 1, .n = H * D, .k = 16384 }, .{ .rows = 1, .n = H * D, .k = 16385 } };

pub const Probe = struct {
    inner: original.Probe,
    rig: *rig_.Rig,
    baseline_lib: mtl.Library,
    baseline: mtl.Pipeline,
    control: bool,
    base_o: rig_.Ref = undefined,
    base_ml: rig_.Ref = undefined,
    base_out: rig_.Ref = undefined,

    pub fn init(p: *Probe, a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, control: bool) !void {
        const units = device.tensorUnits();
        var inner = try original.Probe.init(a, device, queue, if (units) .prompt_m5_long else .prompt_pre_m5_long, .none);
        errdefer inner.deinit();
        if (inner.base) |*b| b.deinit();
        inner.base = null;
        if (control) {
            const text = try fixture.reorder(a, if (units) sources.prompt_attention else sources.prompt_attention_pre_m5);
            defer a.free(text);
            const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
            errdefer lib.deinit();
            const pipe = try mtl.Pipeline.init(device, lib, "tf_ink2_attn_decode_heads", false);
            inner.main.deinit();
            inner.lib.deinit();
            inner.main = pipe;
            inner.lib = lib;
        } else {
            const pipe = try mtl.Pipeline.init(device, inner.lib, "tf_ink2_attn_decode_heads", false);
            inner.main.deinit();
            inner.main = pipe;
        }
        const text = try std.mem.concat(a, u8, &.{ if (units) "" else "#define TF_SIMD_FRAGS 1\n", @import("kernel_sources").nax, fixture.baseline });
        defer a.free(text);
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const pipe = try mtl.Pipeline.init(device, lib, "tf_ink2_attn_prompt", false);
        p.* = .{ .inner = inner, .rig = undefined, .baseline_lib = lib, .baseline = pipe, .control = control };
        p.rig = &p.inner.rig;
    }
    pub fn deinit(p: *Probe) void {
        p.baseline.deinit();
        p.baseline_lib.deinit();
        p.inner.deinit();
    }
    pub fn prepare(p: *Probe, requested: c.Shape, fill: g.Fill, seed: u64) !bool {
        var shape = requested;
        shape.rows = fixture.gateRows(requested.rows, fill == .nonfinite) orelse return false;
        if ((shape.k != 2048 and shape.k != 8192 and shape.k != 16384 and shape.k != 16385)) return false;
        if (!try p.inner.prepare(shape, fill, seed)) return false;
        if (fill == .random) {
            for (0..H) |h| if (h % 2 == 0) {
                @memset(p.inner.q[h * D ..][0..D], 0);
                @memset(p.inner.rel[h * ref.R ..][0..ref.R], 0);
                p.inner.sink[h] = 0;
                p.inner.gate[h * D] = 0;
            };
            for (p.inner.vc, 0..) |*v, i| if (i % D == 0) {
                const key = i / D % p.inner.layer.ring;
                v.* = if (key < 64) ref.bits(16777216) else if (key < 128) ref.bits(1) else if (key < 192) ref.bits(-16777216) else 0;
            };
            const arrays = [_][]u16{ p.inner.q, p.inner.kc, p.inner.vc, p.inner.rel, p.inner.proj, p.inner.sink, p.inner.gate };
            for (arrays, p.inner.refs[0..7]) |data, dst| @memcpy(p.rig.bytes(dst, data.len * 2), std.mem.sliceAsBytes(data));
        }
        const stride = plan.slotsFor(p.inner.layer, shape.k);
        p.base_o = try p.rig.scratch(H * stride * D * 4);
        p.base_ml = try p.rig.scratch(H * stride * 8);
        p.base_out = try p.rig.scratch(H * D * 2);
        return true;
    }
    fn at(r: rig_.Ref) attention.Ref {
        return .{ .buf = r.buf, .off = r.off };
    }
    pub fn run(p: *Probe) !void {
        const pass = p.rig.begin();
        var k: attention.Kernels = undefined;
        k.prompt_decode = p.inner.main;
        k.prompt = p.inner.main;
        k.merge = p.inner.merge;
        const stride = plan.slotsFor(p.inner.layer, p.inner.shape.k);
        try attention.attend(&k, pass.e, .{ .rows = 1, .last_pos = @intCast(p.inner.shape.k - 1) }, p.inner.layer, stride, 0, .{ .pos = at(p.inner.meta[0]), .seg_of = at(p.inner.meta[1]), .segs = at(p.inner.meta[2]) }, at(p.inner.refs[0]), .{ .k = at(p.inner.refs[1]), .v = at(p.inner.refs[2]) }, at(p.inner.refs[3]), at(p.inner.refs[4]), at(p.inner.po), at(p.inner.pml), at(p.inner.refs[5]), at(p.inner.refs[6]), at(p.inner.out[0]));
        try p.rig.finish(pass);
        if (!p.control) {
            const baseline = try p.replaced();
            if (!std.mem.eql(u8, baseline, p.rig.bytes(p.inner.out[0], H * D * 2))) return error.DecodeOutputBits;
            if (!std.mem.eql(u8, p.rig.bytes(p.base_o, H * stride * D * 4), p.rig.bytes(p.inner.po, H * stride * D * 4))) return error.DecodePartialBits;
            if (!std.mem.eql(u8, p.rig.bytes(p.base_ml, H * stride * 8), p.rig.bytes(p.inner.pml, H * stride * 8))) return error.DecodeSoftmaxBits;
        }
    }
    pub fn replaced(p: *Probe) ![]const u8 {
        const stride = plan.slotsFor(p.inner.layer, p.inner.shape.k);
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.baseline);
        for (p.inner.refs[0..5], 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setBuffer(p.inner.meta[2].buf, p.inner.meta[2].off, 5);
        e.setBuffer(p.base_o.buf, p.base_o.off, 6);
        e.setBuffer(p.base_ml.buf, p.base_ml.off, 7);
        e.setValue(plan.PromptArgs{ .heads = H, .kv_heads = KV, .ring = p.inner.layer.ring, .chunk = plan.global_chunk, .c0 = 0, .chunks = stride, .scale = 1.0 / @sqrt(@as(f32, D)) }, 8);
        e.dispatchGroups(mtl.Size.of(1, KV, stride), mtl.Size.of(256, 1, 1));
        e.barrier();
        ref.encodeMerge(e, p.inner.merge, p.base_o, p.base_ml, p.inner.refs[5], p.inner.refs[6], p.inner.meta[0], p.base_out, p.inner.layer, 1, stride);
        try p.rig.finish(pass);
        return p.rig.bytes(p.base_out, H * D * 2);
    }
    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        return p.inner.reference(want, mag);
    }
    pub fn count(_: *const Probe) usize {
        return H * D;
    }
    const vt = g.hooks(Probe);
    fn depth(shape: c.Shape) usize {
        return D + 4 * shape.k + 64;
    }
    fn definition(control: bool) c.Spec {
        return .{ .name = if (control) "control: metal inkling2 decode heads exact c13f43e3df tf_ink2_attn_decode_heads reordered tile" else "metal inkling2 decode heads exact c13f43e3df tf_ink2_attn_decode_heads", .accum = .none, .depth = depth, .out = .bf16, .served = &shapes, .replaces = "main c13f43e3df prompt attention and unchanged merge", .sums = .{ .f16 = 0, .bf16 = 0, .why = "unchanged prompt FP32 arithmetic; byte-exact replacement, including partial states" } };
    }
    pub fn kernel(p: *Probe) g.Kernel {
        return .{ .spec = definition(p.control), .ctx = p, .vt = &vt, .control = if (p.control) .shapes else null };
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    kernels: *std.ArrayList(g.Kernel),
    probes: std.ArrayList(*Probe) = .empty,
    pub fn collect(s: *Suite, only: ?[]const u8) !void {
        for ([_]bool{ false, true }) |control| {
            if (only != null and std.mem.indexOf(u8, Probe.definition(control).name, only.?) == null) continue;
            const p = try s.a.create(Probe);
            errdefer s.a.destroy(p);
            p.init(s.a, s.device, s.queue, control) catch |err| {
                try s.kernels.append(s.a, .{ .spec = Probe.definition(control), .ctx = undefined, .vt = undefined, .control = if (control) .shapes else null, .init_error = err });
                s.a.destroy(p);
                continue;
            };
            errdefer p.deinit();
            try contract.register(s.a, &s.probes, s.kernels, p, p.kernel());
        }
    }
    pub fn deinit(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
    }
};
