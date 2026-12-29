//! tf_mg_nv4_tail_r16/r32 under the gates: bit-equal to tf_nv4 then tf_mg_post_add_rms, the ticket back at zero.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const mg = @import("muse_glimmer_ops");
const Rig = @import("contract_rig.zig").Rig;
const Profile = @import("contract_entry.zig").Profile;
const m = @import("contract_muse_glimmer_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const nw = hip.nvfp4_wmma;
const quant = core.quant;

/// The two projections the decode round ends a sublayer with: o (32 heads of 128) and down (the FFN width).
pub const Which = enum { o, down };

fn depth(s: c.Shape) usize {
    return s.k + s.n / 256 + 16;
}

fn served(comptime k: usize) [5]c.Shape {
    return .{
        .{ .rows = 1, .n = m.hidden, .k = k },
        .{ .rows = 4, .n = m.hidden, .k = k },
        .{ .rows = 16, .n = m.hidden, .k = k },
        .{ .rows = 17, .n = m.hidden, .k = k },
        .{ .rows = 32, .n = m.hidden, .k = k },
    };
}

const o_full = served(m.q_heads * m.head);
const down_full = served(m.ffn);
const o_smoke = [_]c.Shape{ o_full[0], o_full[2] };
const down_smoke = [_]c.Shape{ down_full[0], down_full[2] };

fn spec(which: Which, profile: Profile, control: bool) c.Spec {
    return .{
        .name = if (control) "control: tf_mg_nv4_tail with the next norm's eps 1.0" else switch (which) {
            .o => "hip Muse Glimmer nv4 tail (o projection)",
            .down => "hip Muse Glimmer nv4 tail (down projection)",
        },
        .replaces = "tf_nv4 (bf16 out) then tf_mg_post_add_rms",
        .nan = .{ .stated = "byte-identical to the two launches it merges, a NaN row beside finite rows" },
        // Replacement contract: tf_nv4 and the post-add norm carry their own sums gates.
        .accum = .none,
        .depth = depth,
        .out = .bf16,
        .in_place = true,
        .served = switch (which) {
            .o => m.pick(profile, &o_smoke, &o_full),
            .down => m.pick(profile, &down_smoke, &down_full),
        },
    };
}

/// Checks whether the 104-WG r16 and 52-WG r32 fused tails stay co-resident on this device's CUs.
pub fn tailOccupancy(r: *const hip.Runtime, ops: *const mg.Ops) struct { bool, bool } {
    var mp: c_int = 0;
    if (r.api.hipDeviceGetAttribute(&mp, .multiprocessor_count, 0) != 0 or mp <= 0) return .{ false, false };
    var b16: c_int = 0;
    const r16_ok = r.api.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&b16, ops.tail_fns[0].handle, 128, 0) == 0 and @as(i64, mp) * b16 >= (mg.tail_width / 16 + 3) / 4;
    var b32: c_int = 0;
    const r32_ok = r.api.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&b32, ops.tail_fns[1].handle, mg.threads, 0) == 0 and @as(i64, mp) * b32 >= (mg.tail_width / 16 + 7) / 8;
    return .{ r16_ok, r32_ok };
}

pub const Tail = struct {
    const vt = g.hooks(Tail);
    rig: Rig,
    ops: *const mg.Ops,
    l: *const hip.Launcher,
    which: Which,
    profile: Profile,
    /// The control's fault: the next norm's eps 1.0 where the merged launches use rms_eps.
    control: bool = false,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    global: f32 = 1,
    want: []const u8 = &.{},
    dev: struct { x: u64 = 0, pack: u64 = 0, h0: u64 = 0, pw: u64 = 0, nw: u64 = 0, ticket: u64 = 0, o: u64 = 0, h: u64 = 0, out: u64 = 0 } = .{},

    pub fn init(a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, ops: *const mg.Ops, l: *const hip.Launcher, which: Which, profile: Profile) Tail {
        return .{ .rig = .{ .a = a, .r = r, .s = s }, .ops = ops, .l = l, .which = which, .profile = profile, .arena = .init(a) };
    }

    pub fn deinit(t: *Tail) void {
        t.rig.deinit();
        t.arena.deinit();
    }

    pub fn kernel(t: *Tail) g.Kernel {
        return .{ .spec = spec(t.which, t.profile, t.control), .ctx = t, .vt = &vt, .control = if (t.control) .shapes else null };
    }

    /// o, h and the next sublayer's x, each (rows, hidden).
    pub fn count(t: *Tail) usize {
        return 3 * t.shape.rows * t.shape.n;
    }

    /// x in [-1, 1) (nonfinite: a NaN in row 1), any code and scale, h the residual, norm weights in [0.5, 1.5).
    pub fn prepare(t: *Tail, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const s = shape;
        if (s.rows == 0 or s.rows > 32 or s.n != mg.tail_width or !nw.fits(s.n, s.k) or !t.l.nvfp4_wmma.wmma12 or !t.ops.gfx12) return false;
        const r16_ok, const r32_ok = tailOccupancy(t.rig.r, t.ops);
        if (if (s.rows <= 16) !r16_ok else !r32_ok) return false;
        t.rig.reset();
        _ = t.arena.reset(.retain_capacity);
        t.shape = s;
        const a = t.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const x = try a.alloc(u16, s.rows * s.k);
        m.randomBf16(rng, x, 1);
        if (fill == .nonfinite and s.rows >= 2) x[s.k + 3] = c.toBf16(std.math.nan(f32));
        const codes = try a.alloc(u8, s.n * s.k / 2);
        rng.bytes(codes);
        const scales = try a.alloc(u8, s.n * (s.k / quant.nvfp4.group));
        for (scales) |*b| b.* = rng.uintLessThan(u8, 0x7f);
        t.global = @floatCast(1 / @sqrt(@as(f64, @floatFromInt(s.k))));
        const h = try a.alloc(u16, s.rows * s.n);
        m.randomBf16(rng, h, 4);
        const w = try a.alloc(f32, 2 * s.n);
        m.randomF32(rng, w, 0.5, 1.5);

        t.dev.x = try t.rig.input(std.mem.sliceAsBytes(x));
        const dc = try t.rig.input(codes);
        const ds = try t.rig.input(scales);
        t.dev.h0 = try t.rig.input(std.mem.sliceAsBytes(h));
        t.dev.pw = try t.rig.input(std.mem.sliceAsBytes(w[0..s.n]));
        t.dev.nw = try t.rig.input(std.mem.sliceAsBytes(w[s.n..]));
        t.dev.pack = try t.rig.scratch(nw.packBytes(s.n, s.k));
        t.dev.ticket = try t.rig.scratch(8);
        const len = s.rows * s.n * 2;
        t.dev.o = try t.rig.output(len);
        t.dev.h = try t.rig.output(len);
        t.dev.out = try t.rig.output(len);
        try t.l.nvfp4_wmma.pack(t.l.r, dc, ds, t.dev.pack, s.n, s.k, t.rig.s.handle);
        t.want = try t.merged(a);
        return true;
    }

    fn part(t: *const Tail, out: u64) nw.Part {
        return .{ .pack = t.dev.pack, .out = out, .global = t.global, .n = t.shape.n, .ldo = t.shape.n };
    }

    /// The launches the tail merges on the prepared inputs, into scratch of their own: o, h, then x.
    fn merged(t: *Tail, a: std.mem.Allocator) ![]const u8 {
        const s = t.shape;
        const len = s.rows * s.n * 2;
        const o = try t.rig.scratch(len);
        const h = try t.rig.scratch(len);
        const out = try t.rig.scratch(len);
        const st = t.rig.s;
        const hb: hip.DeviceBuffer = .{ .r = t.rig.r, .ptr = @ptrFromInt(h), .len = len };
        try hb.copyFromAsync(0, t.dev.h0, len, st);
        try t.l.nvfp4_wmma.go(t.l.r, t.dev.x, s.k, s.rows, s.k, &.{t.part(o)}, .bf16, st.handle);
        try t.ops.postAddRms(st, o, h, t.dev.pw, m.post_eps, t.dev.nw, m.rms_eps, out, s.rows, s.n);
        var all: std.ArrayList(u8) = .empty;
        for ([_]u64{ o, h, out }) |at| try all.appendSlice(a, try t.rig.bytes(at, len));
        return all.items;
    }

    pub fn run(t: *Tail) !void {
        const s = t.shape;
        const len = s.rows * s.n * 2;
        const st = t.rig.s;
        const hb: hip.DeviceBuffer = .{ .r = t.rig.r, .ptr = @ptrFromInt(t.dev.h), .len = len };
        try hb.copyFromAsync(0, t.dev.h0, len, st);
        const neps: f32 = if (t.control) 1.0 else m.rms_eps;
        const ta: mg.TailArgs = .{ .h = t.dev.h, .pw = t.dev.pw, .nw = t.dev.nw, .x = t.dev.out, .ticket = t.dev.ticket, .peps = m.post_eps, .neps = neps };
        try t.ops.projectTail(st, t.dev.x, s.k, s.rows, t.part(t.dev.o), ta);
        try st.synchronize();
    }

    pub fn replaced(t: *Tail) ![]const u8 {
        return t.want;
    }

    /// The merged launches' bytes, a NaN row among finite ones at gate 1, and the ticket back at zero.
    pub fn check(t: *Tail, at: g.Gate) !?[]const u8 {
        const got = try t.rig.outputBytes();
        if (!std.mem.eql(u8, got, t.want)) return "the tail's bytes differ from tf_nv4 then tf_mg_post_add_rms";
        const ticket = try t.rig.bytes(t.dev.ticket, 8);
        if (!std.mem.allEqual(u8, ticket, 0)) return "the arrival ticket is not back at zero after the launch";
        if (at != .nonfinite) return null;
        var nan: usize = 0;
        for (0..t.count()) |i| {
            const hi = std.mem.readInt(u16, got[2 * i ..][0..2], .little);
            if (hi & 0x7f80 == 0x7f80) nan += 1;
        }
        if (nan == 0 or nan == t.count()) return "expected a mix of finite and non-finite outputs";
        return null;
    }

    /// Unused: gates 1 and 3 compare bytes with the merged launches, and the spec declares no sums of its own.
    pub fn reference(_: *Tail, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }
};
