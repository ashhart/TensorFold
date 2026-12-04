//! Inkling 2's XPU image tower under the contract: the case every op shares (its rig, kernels.
const std = @import("std");
const core = @import("core");
const Xv = @import("inkling2_xpu").vision;
const rig_ = @import("contract_rig.zig");
const shim = @import("contract_inkling2_dev.zig");
pub const probe = @import("contract_probe.zig");

pub const c = core.spec;
pub const g = core.gates;
pub const dpas = core.xe2_dpas;
pub const V = Xv.Vision(shim);
pub const Ptr = Xv.Ptr;

pub const Op = enum { gemm, gemm_bf, ln, rope, att, embed, gelu, resid };
/// What gate 3 compares with: the host model of the card's arithmetic; the same op's other path's bytes.
pub const Mode = enum { reference, paths };
/// A planted fault: the image it is built in (contract_inkling2_vision_controls.cl).
pub const Plant = enum { none, kblock, round, sum, score, sign, merge, pos };
pub const Options = struct { op: Op, mode: Mode = .reference, tiny: bool = false, plant: Plant = .none };
pub const Kind = enum { f32, bf16 };

/// Mini's vision_config and the Mini-tiny checkpoint's, as the checkpoints' config.json states them.
pub const mini_cfg: Xv.Cfg = .{ .hidden = 1024, .layers = 23, .heads = 16, .patch = 20, .merge = 2, .grid = 32, .mlp_ratio = 4, .proj_hidden = 4096, .text_hidden = 2304, .eps = 1e-5 };
pub const tiny_cfg: Xv.Cfg = .{ .hidden = 128, .layers = 2, .heads = 2, .patch = 20, .merge = 2, .grid = 32, .mlp_ratio = 4, .proj_hidden = 256, .text_hidden = 256, .eps = 1e-5 };
pub const patch_width = 3 * 20 * 20;

pub const nan_rule = "a NaN or infinity flows through each op as the host model of its fp32 arithmetic does, and the bytes equal " ++
    "the other path's on the planted inputs, NaN payload included";

pub const Case = struct {
    rig: rig_.Rig,
    o: Options,
    geo: Xv.Geometry,
    kern: V.Kernels,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    prng: std.Random.DefaultPrng = undefined,
    in: [12]Ptr = @splat(null),
    out: [4]Ptr = @splat(null),
    alt: [4]Ptr = @splat(null),
    nout: usize = 0,
    len: [4]usize = @splat(0),
    kind: [4]Kind = @splat(.bf16),
    host: [12][]align(8) u8 = @splat(&.{}),
    nhost: usize = 0,
    cat: std.ArrayList(u8) = .empty,
    extra: [4]usize = @splat(0),
    msg: [240]u8 = undefined,

    pub fn init(a: std.mem.Allocator, dev: *rig_.Dev, o: Options) !Case {
        const geo = try Xv.Geometry.fromConfig(if (o.tiny) tiny_cfg else mini_cfg, patch_width);
        const img: rig_.Image = switch (o.plant) {
            .none => .vit,
            .kblock => .vit_kblock,
            .round => .vit_round,
            .sum => .vit_sum,
            .score => .vit_score,
            .sign => .vit_sign,
            .merge => .vit_merge,
            .pos => .vit_pos,
        };
        var kern = try V.Kernels.load(&dev.ctx, rig_.blob(img));
        errdefer kern.unload();
        return .{ .rig = .{ .a = a, .dev = dev }, .o = o, .geo = geo, .kern = kern };
    }

    pub fn deinit(self: *Case) void {
        self.free();
        self.cat.deinit(self.rig.a);
        self.rig.deinit();
        self.kern.unload();
    }

    pub fn free(self: *Case) void {
        for (self.host[0..self.nhost]) |h| self.rig.a.free(h);
        self.nhost = 0;
        self.nout = 0;
    }

    pub fn stream(self: *const Case) @TypeOf(self.rig.dev.s) {
        return self.rig.dev.s;
    }

    /// Host bytes kept for the reference (freed with the case's next prepare), as a typed slice.
    pub fn keep(self: *Case, comptime T: type, n: usize) ![]T {
        const buf = try self.rig.a.alignedAlloc(T, .@"8", n);
        self.host[self.nhost] = @alignCast(std.mem.sliceAsBytes(buf));
        self.nhost += 1;
        return buf;
    }

    pub fn upload(self: *Case, slot: usize, data: anytype) !void {
        self.in[slot] = try self.rig.input(std.mem.sliceAsBytes(data));
    }

    /// An output of `n` elements of `kind`, and its twin in scratch for the other path (poisoned before it runs).
    pub fn output(self: *Case, kind: Kind, n: usize) !void {
        const bytes = n * @as(usize, if (kind == .bf16) 2 else 4);
        self.out[self.nout] = try self.rig.output(bytes);
        self.alt[self.nout] = try self.rig.scratch(bytes);
        self.len[self.nout] = bytes;
        self.kind[self.nout] = kind;
        self.nout += 1;
    }

    pub fn begin(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) void {
        self.free();
        self.rig.reset();
        self.shape = shape;
        self.fill = fill;
        self.prng = std.Random.DefaultPrng.init(seed);
    }

    pub fn rand(self: *Case) std.Random {
        return self.prng.random();
    }

    pub fn fail(self: *Case, comptime fmt: []const u8, args: anytype) ?[]const u8 {
        return std.fmt.bufPrint(&self.msg, fmt, args) catch "a check failed";
    }

    pub const bf32 = probe.bf32;
    pub const toBf = probe.toBf;
    pub const bfr = probe.bfr;
    pub const reduce16 = probe.reduce16;

    pub fn bits(x: f64) u16 {
        return toBf(@floatCast(x));
    }

    /// Element j of `bytes` read as `kind`, as float64.
    pub fn elem(kind: Kind, bytes: []const u8, j: usize) f64 {
        return switch (kind) {
            .f32 => @as(f32, @bitCast(std.mem.readInt(u32, bytes[4 * j ..][0..4], .little))),
            .bf16 => c.fromBf16(std.mem.readInt(u16, bytes[2 * j ..][0..2], .little)),
        };
    }

    /// Slot i against a host model of the card's arithmetic: bit for bit, a zero with its sign, NaN with NaN.
    pub fn exact(self: *Case, out: []const u8, slot: usize, want: []const f64, what: []const u8) ?[]const u8 {
        var off: usize = 0;
        for (self.len[0..slot]) |l| off += l;
        for (want, 0..) |w, j| {
            const got = elem(self.kind[slot], out[off..], j);
            if (std.math.isNan(got) and std.math.isNan(w)) continue;
            if (got != w or std.math.signbit(got) != std.math.signbit(w))
                return self.fail("{s}[{d}] is {e} where the host model of the device's arithmetic gives {e}", .{ what, j, got, w });
        }
        return null;
    }

    pub fn count(self: *const Case) usize {
        var n: usize = 0;
        for (self.len[0..self.nout], self.kind[0..self.nout]) |l, k| n += l / @as(usize, if (k == .bf16) 2 else 4);
        return n;
    }

    pub fn nonFinite(self: *const Case, out: []const u8) usize {
        var n: usize = 0;
        var off: usize = 0;
        for (self.len[0..self.nout], self.kind[0..self.nout]) |l, k| {
            const w: usize = if (k == .bf16) 2 else 4;
            for (0..l / w) |j| if (!std.math.isFinite(elem(k, out[off..], j))) {
                n += 1;
            };
            off += l;
        }
        return n;
    }

    pub fn poison(self: *Case, p: Ptr, n: usize) !void {
        const buf = try self.rig.a.alloc(u8, n);
        defer self.rig.a.free(buf);
        @memset(buf, 0xff);
        try self.rig.put(p, buf);
    }

    /// Every output slot's twin, as the host holds the bytes after the other path wrote them (in slot order).
    pub fn gatherAlt(self: *Case) !void {
        self.cat.clearRetainingCapacity();
        for (self.alt[0..self.nout], self.len[0..self.nout]) |p, l| try self.cat.appendSlice(self.rig.a, try self.rig.bytes(p, l));
    }

    fn ns(comptime op: Op) type {
        return switch (op) {
            .gemm => ops_k.gemm,
            .gemm_bf => ops_k.gemm_bf,
            .ln => ops_k.ln,
            .rope => att_k.rope,
            .att => att_k.att,
            .embed => ops_k.embed,
            .gelu => ops_k.gelu,
            .resid => ops_k.resid,
        };
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.begin(shape, fill, seed);
        switch (self.o.op) {
            inline else => |op| return ns(op).prepare(self),
        }
    }

    pub fn run(self: *Case) !void {
        switch (self.o.op) {
            inline else => |op| try ns(op).launch(self, self.out),
        }
        try self.rig.dev.s.synchronize();
    }

    /// The same op's other path's bytes on the same inputs.
    pub fn replaced(self: *Case) ![]const u8 {
        self.cat.clearRetainingCapacity();
        switch (self.o.op) {
            inline else => |op| try ns(op).apart(self),
        }
        return self.cat.items;
    }

    pub fn reference(_: *Case, _: []f64, _: []f64) !void {
        return error.NoFloat64Arm;
    }

    /// The host model of the card's arithmetic (reference).
    pub fn check(self: *Case, at_: g.Gate) !?[]const u8 {
        if (self.o.mode == .reference) switch (self.o.op) {
            inline else => |op| return ns(op).refCheck(self, at_),
        };
        const out = try self.rig.outputBytes();
        const out_copy = try self.rig.a.dupe(u8, out);
        defer self.rig.a.free(out_copy);
        const want = try self.replaced();
        if (!std.mem.eql(u8, out_copy, want)) return self.fail("bytes differ from the other path's from byte {d}", .{std.mem.indexOfDiff(u8, out_copy, want).?});
        if (at_ == .nonfinite and self.nonFinite(out_copy) == 0) return "the planted values give no non-finite output: no proof";
        return null;
    }
};

const ops_k = @import("contract_inkling2_vision_ops.zig");
const att_k = @import("contract_inkling2_vision_att.zig");
