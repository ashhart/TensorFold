//! The retained GLM DSA MLA stages use production wrappers and typed scalar checks inside one guarded composition.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const kn = tf.glm_dsa.kernels;
const contract = @import("contract");
const c = contract.spec;
const g = contract.gates;
const rig_ = @import("rig.zig");
pub const H = 32;
pub const C = 4096;
pub const Kind = enum { prep, absorb, absorb_nax, absorb_m4, attention_nax, attention_m4, uv, fast, short };
pub const names = [_][]const u8{ "glm_mla_prep", "glm_mla_absorb_16", "glm_mla_absorb_nax", "glm_mla_absorb_m4", "glm_mla_attend_nax", "glm_mla_attend_m4", "glm_mla_uv_m4", "glm_mla_attend_8sg", "glm_mla_attend_short" };
pub const Terminal = struct { ref: rig_.Ref, n: usize, elem: c.Elem };
fn depth(_: c.Shape) usize {
    return 4096;
}
pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    kind: Kind,
    bad: bool,
    name: []const u8,
    pipe: ?mtl.Pipeline = null,
    auxiliary: ?mtl.Pipeline = null,
    absorbs: ?[5]mtl.Pipeline = null,
    rows: usize = 0,
    q: rig_.Ref = undefined,
    qb: rig_.Ref = undefined,
    weights: rig_.Ref = undefined,
    table: rig_.Ref = undefined,
    keys: rig_.Ref = undefined,
    cache: rig_.Ref = undefined,
    inv: rig_.Ref = undefined,
    nw: rig_.Ref = undefined,
    wb: rig_.Ref = undefined,
    scratch: rig_.Ref = undefined,
    terminal: [2]Terminal = undefined,
    made: usize = 0,
    pub fn deinit(p: *Probe) void {
        if (p.absorbs) |ps| {
            for (ps) |pipe| pipe.deinit();
        } else if (p.pipe) |pipe| pipe.deinit();
        if (p.auxiliary) |pipe| pipe.deinit();
        p.rig.deinit();
    }
    pub fn kernel(p: *Probe) g.Kernel {
        return .{ .spec = .{ .name = p.name, .accum = .none, .out = .raw, .depth = depth, .served = if (p.kind == .absorb) &.{ .{ .rows = 1, .n = H, .k = 512 }, .{ .rows = 2, .n = H, .k = 512 }, .{ .rows = 4, .n = H, .k = 512 }, .{ .rows = 5, .n = H, .k = 512 }, .{ .rows = 8, .n = H, .k = 512 }, .{ .rows = 16, .n = H, .k = 512 } } else if (p.kind == .fast or p.kind == .short) &.{ .{ .rows = 1, .n = H, .k = 512 }, .{ .rows = 4, .n = H, .k = 512 }, .{ .rows = 16, .n = H, .k = 512 } } else &.{ .{ .rows = 1, .n = H, .k = 512 }, .{ .rows = 4, .n = H, .k = 512 }, .{ .rows = 127, .n = H, .k = 512 }, .{ .rows = 128, .n = H, .k = 512 }, .{ .rows = 129, .n = H, .k = 512 } }, .nan = .{ .stated = "Each typed output class and every finite value follows the stage's independent formula" }, .sums = .{ .why = "Mixed F32/BF16 stage composition; per-stage scalar bounds state its roundings" } }, .ctx = p, .vt = &vt, .control = if (p.bad) .shapes else null };
    }
    const vt = g.hooks(Probe);
    pub fn val(p: *Probe, comptime T: type, b: rig_.Ref, n: usize) []T {
        return @alignCast(std.mem.bytesAsSlice(T, p.rig.bytes(b, n * @sizeOf(T))));
    }
    fn input(p: *Probe, comptime T: type, n: usize, random: std.Random) !rig_.Ref {
        const data = try p.a.alloc(T, n);
        defer p.a.free(data);
        for (data) |*v| {
            const f: f32 = @as(f32, @floatFromInt(random.intRangeAtMost(i8, -8, 8))) / 64;
            v.* = if (T == u16) c.toBf16(f) else f;
        }
        return p.rig.input(std.mem.sliceAsBytes(data));
    }
    fn output(p: *Probe, n: usize, elem: c.Elem) !void {
        p.terminal[p.made] = .{ .ref = try p.rig.output(n * c.size(elem)), .n = n, .elem = elem };
        p.made += 1;
    }
    pub fn attention(p: *const Probe) bool {
        return p.kind == .attention_nax or p.kind == .attention_m4 or p.kind == .fast or p.kind == .short;
    }
    pub fn prepare(p: *Probe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.n != H or s.k != 512) return false;
        p.rig.reset();
        p.rows = s.rows;
        p.made = 0;
        if (p.pipe == null) {
            const nax = p.kind != .prep and p.kind != .absorb and p.kind != .fast and p.kind != .short;
            const text = if (nax) try tf.frags.source(p.rig.device, p.a, sources.glm_dsa_mla_nax) else try p.a.dupe(u8, sources.glm_dsa_mla);
            defer p.a.free(text);
            if (p.kind == .absorb) {
                var ps: [5]mtl.Pipeline = undefined;
                for ([_]usize{ 1, 2, 4, 8, 16 }, &ps) |r, *pipe| {
                    const name = try std.fmt.allocPrint(p.a, "glm_mla_absorb_{d}", .{r});
                    defer p.a.free(name);
                    pipe.* = try rig_.pipeline(p.rig.device, text, name);
                }
                p.absorbs = ps;
                p.pipe = ps[0];
            } else p.pipe = try rig_.pipeline(p.rig.device, text, names[@backingInt(p.kind)]);
            if (p.kind == .absorb_m4 or p.kind == .uv) p.auxiliary = try rig_.pipeline(p.rig.device, text, if (p.kind == .uv) "glm_mla_dequant_uv_bf16" else "glm_mla_dequant_uk_bf16");
        }
        var rng = std.Random.DefaultPrng.init(seed);
        const random = rng.random();
        p.q = try p.input(f32, @max(s.rows * H * 576, s.rows * 2784), random);
        p.qb = try p.input(u16, s.rows * H * 576, random);
        p.cache = try p.input(u16, 2 * C * 576, random);
        p.nw = try p.input(u16, 2048 + 512, random);
        p.inv = try p.input(f32, 32, random);
        for (p.val(f32, p.inv, 32), 0..) |*v, i| v.* = 0.001 / @as(f32, @floatFromInt(i + 1));
        const weight_bytes = (H + 2) * 448 * 512;
        const scale_count = ((H + 2) * 448 + 127) / 128 * 4;
        const raw = try p.a.alloc(u8, weight_bytes + scale_count * 4);
        defer p.a.free(raw);
        for (raw[0..weight_bytes]) |*v| v.* = random.intRangeAtMost(u8, 0x20, 0x40);
        for (0..scale_count) |i| std.mem.writeInt(u32, raw[weight_bytes + i * 4 ..][0..4], @bitCast(@as(f32, 0.03125)), .little);
        p.weights = try p.rig.input(raw);
        const table = try p.a.alloc(kn.Row, s.rows);
        defer p.a.free(table);
        for (table, 0..) |*v, r| v.* = .{ .slot = @intCast(r % 2), .pos = @intCast(if (p.kind == .attention_nax and r % 2 == 1) 2048 + r else 127 + r), .list = @intCast(r * 2048), .nkeys = 129 };
        p.table = try p.rig.input(std.mem.sliceAsBytes(table));
        p.keys = try p.input(f32, s.rows * 2048, random);
        for (p.val(u32, p.keys, s.rows * 2048), 0..) |*v, i| v.* = @intCast(2 * (i % 129));
        if (fill == .nonfinite) {
            p.val(f32, p.q, @max(s.rows * H * 576, s.rows * 2784))[0] = std.math.nan(f32);
            p.val(u16, p.qb, s.rows * H * 576)[0] = 0x7fc0;
        }
        p.wb = try p.rig.scratch(H * 512 * 256 * 2);
        p.scratch = try p.rig.scratch(16);
        switch (p.kind) {
            .prep => {
                try p.output(s.rows * 2048, .f32);
                try p.output(2 * C * 576, .bf16);
            },
            .absorb => {
                try p.output(s.rows * H * 512, .f32);
                try p.output(s.rows * H * 64, .f32);
            },
            .absorb_nax, .absorb_m4 => try p.output(s.rows * H * 576, .bf16),
            .uv => try p.output(s.rows * H * 256, .f32),
            .attention_nax, .attention_m4 => try p.output(s.rows * H * 512, .bf16),
            .fast, .short => try p.output(s.rows * H * 512, .f32),
        }
        return true;
    }
    pub fn args(p: *Probe) kn.MlaArgs {
        return .{ .rows = @intCast(p.rows), .heads = H, .head0 = 1, .slot_keys = C, .proj_stride = 2784, .q_stride = H * 256, .kvb = p.weights.off, .kvb_scale = p.weights.off + (H + 2) * 448 * 512 };
    }
    fn view(b: rig_.Ref) kn.Ref {
        return .{ .buf = b.buf, .off = b.off };
    }
    pub fn run(p: *Probe) !void {
        const pass = p.rig.begin();
        const e = pass.e;
        var pipelines: kn.Pipelines = undefined;
        var out = view(p.terminal[0].ref);
        if (p.bad) out.off += 4;
        var a = p.args();
        switch (p.kind) {
            .prep => {
                pipelines.prep = p.pipe.?;
                a.q_stride = 2048;
                kn.prep(&pipelines, e, view(p.q), view(p.nw), .{ .buf = p.nw.buf, .off = p.nw.off + 2048 * 2 }, view(p.inv), view(p.table), a, out, view(p.terminal[1].ref));
            },
            .absorb => {
                pipelines.absorb = p.absorbs.?;
                kn.absorb(&pipelines, e, view(p.q), p.weights.buf, view(p.table), a, out, view(p.terminal[1].ref), view(p.inv));
            },
            .absorb_nax => {
                pipelines.absorb_nax = p.pipe.?;
                kn.absorbNax(&pipelines, e, view(p.q), p.weights.buf, view(p.table), a, out, view(p.scratch), view(p.inv));
            },
            .absorb_m4 => {
                pipelines.dequant_uk_bf16 = p.auxiliary.?;
                pipelines.absorb_m4 = p.pipe.?;
                kn.dequantUkBf16(&pipelines, e, p.weights.buf, a, view(p.wb));
                e.barrier();
                kn.absorbM4(&pipelines, e, view(p.qb), view(p.wb), view(p.table), a, out, view(p.inv));
            },
            .uv => {
                pipelines.dequant_uv_bf16 = p.auxiliary.?;
                pipelines.uv_m4 = p.pipe.?;
                kn.dequantUvBf16(&pipelines, e, p.weights.buf, a, view(p.wb));
                e.barrier();
                kn.uvM4(&pipelines, e, view(p.qb), view(p.wb), a, out, true);
            },
            .attention_nax => {
                pipelines.attend_nax = p.pipe.?;
                kn.attendNax(&pipelines, e, view(p.qb), view(p.scratch), view(p.table), view(p.keys), view(p.cache), a, out);
            },
            .attention_m4 => {
                pipelines.attend_m4 = p.pipe.?;
                kn.attendM4(&pipelines, e, view(p.qb), view(p.table), view(p.cache), a, out);
            },
            .fast, .short => {
                pipelines.attend_8sg = p.pipe.?;
                pipelines.attend_short = p.pipe.?;
                const rope = kn.Ref{ .buf = p.q.buf, .off = p.q.off + p.rows * H * 512 * 4 };
                if (p.kind == .fast) kn.attendFast(&pipelines, e, view(p.q), rope, view(p.table), view(p.keys), view(p.cache), a, out) else kn.attendShort(&pipelines, e, view(p.q), rope, view(p.table), view(p.keys), view(p.cache), a, out);
            },
        }
        try p.rig.finish(pass);
    }
    pub fn count(p: *Probe) usize {
        var n: usize = 0;
        for (p.terminal[0..p.made]) |t| n += t.n * c.size(t.elem);
        return n;
    }
    pub fn reference(_: *Probe, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }
    pub fn check(p: *Probe, gate: g.Gate) !?[]const u8 {
        return @import("metal_glm_dsa_mla_values.zig").check(p, gate);
    }
};
pub const Suite = struct {
    probes: std.ArrayList(*Probe) = .empty,
    pub fn collect(s: *Suite, a: std.mem.Allocator, d: mtl.Device, q: mtl.Queue, only: ?[]const u8, kernels: *std.ArrayList(g.Kernel)) !void {
        for (std.enums.values(Kind)) |kind| for ([_]bool{ false, true }) |bad| {
            if (!d.tensorUnits() and kind != .prep and kind != .absorb and kind != .fast and kind != .short) continue;
            const name = try std.fmt.allocPrint(a, "{s}glm dsa mla {s}", .{ if (bad) "control: " else "", names[@backingInt(kind)] });
            if (only) |filter| if (std.mem.indexOf(u8, name, filter) == null) {
                a.free(name);
                continue;
            };
            try s.probes.ensureUnusedCapacity(a, 1);
            try kernels.ensureUnusedCapacity(a, 1);
            const p = try a.create(Probe);
            p.* = .{ .a = a, .rig = .{ .a = a, .device = d, .queue = q }, .kind = kind, .bad = bad, .name = name };
            s.probes.appendAssumeCapacity(p);
            kernels.appendAssumeCapacity(p.kernel());
        };
    }
    pub fn deinit(s: *Suite, a: std.mem.Allocator) void {
        for (s.probes.items) |p| {
            a.free(p.name);
            p.deinit();
            a.destroy(p);
        }
        s.probes.deinit(a);
    }
};
