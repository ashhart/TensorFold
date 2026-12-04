//! Inkling 2's XPU glue under the contract: the case every op shares (its rig, kernels, buffers and the gates' hooks).
const std = @import("std");
const core = @import("core");
const Xg = @import("inkling2_xpu").glue;
const rig_ = @import("contract_rig.zig");
const shim = @import("contract_inkling2_dev.zig");
pub const probe = @import("contract_probe.zig");

pub const ref = core.inkling2_attn_ref;
pub const c = core.spec;
pub const g = core.gates;
pub const G = Xg.Glue(shim);
pub const PP = @import("inkling2_xpu").proj_prompt.Prompt(shim);
pub const Ptr = Xg.Ptr;

pub const Op = enum { embed, mix, conv, keep, router, topk, head, proj, projp };
/// What gate 3 compares with: float64 and bounds; the frozen baseline kernel's bytes; the same op's other path's bytes.
pub const Mode = enum { reference, frozen, paths };
/// A planted fault: the image it is built in (contract_inkling2_glue_controls.cl).
pub const Plant = enum { none, sum, round, recip, tie, slice, fold, math, slices4, trunc, denorm };
pub const Options = struct { op: Op, mode: Mode = .reference, tiny: bool = false, plant: Plant = .none };
pub const Kind = enum { f32, bf16, i32 };
pub const head_vocab = 8208;
pub const head_real = 8000;

pub const nan_rule = "a NaN or infinity flows through each op as float64 does, and the bytes equal the baseline's (or the other " ++
    "path's) on the planted inputs, NaN payload included; a NaN score never wins a pick and a row of NaN scores picks id 0";

pub const Case = struct {
    rig: rig_.Rig,
    o: Options,
    geo: Xg.Geometry,
    kern: G.Kernels,
    base: ?G.Kernels,
    pp: ?PP,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    prng: std.Random.DefaultPrng = undefined,
    in: [12]Ptr = @splat(null),
    out: [6]Ptr = @splat(null),
    alt: [6]Ptr = @splat(null),
    nout: usize = 0,
    len: [6]usize = @splat(0),
    kind: [6]Kind = @splat(.bf16),
    host: [12][]align(8) u8 = @splat(&.{}),
    nhost: usize = 0,
    cat: std.ArrayList(u8) = .empty,
    extra: [4]usize = @splat(0), // an op's own integers (rows of a stream, a kind code)
    msg: [240]u8 = undefined,

    pub fn init(a: std.mem.Allocator, dev: *rig_.Dev, o: Options) !Case {
        var geo = if (o.tiny) Xg.Geometry.compiled_tiny else Xg.Geometry.compiled;
        if (o.op == .head) { // a vocabulary of 8,208 rows (8,000 real: two chunks, a padded tail) keeps the host reference short
            geo.vocab = head_vocab;
            geo.unpadded_vocab = head_real;
        }
        const img: rig_.Image = switch (o.plant) {
            .none, .slices4, .trunc, .denorm => if (o.tiny) .glue2_tiny else .glue2,
            .sum => .c_sum,
            .round => .c_round,
            .recip => .c_recip,
            .tie => .c_tie,
            .slice => .c_slice,
            .fold => .c_fold,
            .math => .c_math,
        };
        var kern = try G.Kernels.load(&dev.ctx, rig_.blob(img), geo);
        errdefer kern.unload();
        const base: ?G.Kernels = if (o.mode == .frozen) try G.Kernels.load(&dev.ctx, rig_.blob(.glue2_up), geo) else null;
        errdefer if (base) |*b| @constCast(b).unload();
        const pp: ?PP = if (o.op != .projp) null else try PP.load(&dev.ctx, rig_.blob(switch (o.plant) {
            .slices4 => .pp_slices,
            .trunc => .pp_trunc,
            .denorm => .pp_denorm,
            else => .pp,
        }));
        return .{ .rig = .{ .a = a, .dev = dev }, .o = o, .geo = geo, .kern = kern, .base = base, .pp = pp };
    }

    pub fn deinit(self: *Case) void {
        self.free();
        self.cat.deinit(self.rig.a);
        self.rig.deinit();
        if (self.pp) |*p| p.unload();
        if (self.base) |*b| b.unload();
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

    /// Two inputs in one allocation, the second right after the first: the pair launch reaches it by a 32-bit distance.
    pub fn uploadPair(self: *Case, slot: usize, a: []const u16, b: []const u16) !void {
        const both = try self.rig.a.alloc(u16, a.len + b.len);
        defer self.rig.a.free(both);
        @memcpy(both[0..a.len], a);
        @memcpy(both[a.len..], b);
        self.in[slot] = try self.rig.input(std.mem.sliceAsBytes(both));
        self.in[slot + 1] = Xg.at(self.in[slot], a.len * 2);
    }

    /// Two outputs of `n` bf16 elements each, in one allocation (and their twins in one), the second after the first.
    pub fn outputPair(self: *Case, n: usize) !void {
        const base = try self.rig.output(4 * n);
        const twin = try self.rig.scratch(4 * n);
        for (0..2) |i| {
            self.out[self.nout] = Xg.at(base, i * 2 * n);
            self.alt[self.nout] = Xg.at(twin, i * 2 * n);
            self.len[self.nout] = 2 * n;
            self.kind[self.nout] = .bf16;
            self.nout += 1;
        }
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

    pub fn bf(h: u16) f64 {
        return ref.bf(h);
    }

    pub fn bits(x: f64) u16 {
        return ref.bits(x);
    }

    pub const bf32 = probe.bf32;
    pub const toBf = probe.toBf;
    pub const bfr = probe.bfr;
    pub const reduce16 = probe.reduce16;

    /// Element j of `bytes` read as `kind`, as float64.
    pub fn elem(kind: Kind, bytes: []const u8, j: usize) f64 {
        return switch (kind) {
            .f32 => @as(f32, @bitCast(std.mem.readInt(u32, bytes[4 * j ..][0..4], .little))),
            .bf16 => c.fromBf16(std.mem.readInt(u16, bytes[2 * j ..][0..2], .little)),
            .i32 => @floatFromInt(std.mem.readInt(i32, bytes[4 * j ..][0..4], .little)),
        };
    }

    /// Output slot i's element j as float64 from the concatenated outputs.
    pub fn at(self: *const Case, out: []const u8, slot: usize, j: usize) f64 {
        var off: usize = 0;
        for (self.len[0..slot]) |l| off += l;
        return elem(self.kind[slot], out[off..], j);
    }

    /// Slot i against float64: classes equal everywhere, and (at shapes) |got - want| within allow[j].
    pub fn compare(self: *Case, out: []const u8, slot: usize, want: []const f64, allow: []const f64, gate: c.Gate, what: []const u8) ?[]const u8 {
        for (want, 0..) |w, j| {
            const got = self.at(out, slot, j);
            if (c.classOf(got) != c.classOf(w)) return self.fail("{s}[{d}] is {e} where float64 gives {e}", .{ what, j, got, w });
            if (gate == .shapes and std.math.isFinite(w) and !(@abs(got - w) <= allow[j]))
                return self.fail("{s}[{d}] is {e} where float64 gives {e}: {d:.2} of its bound {e}", .{ what, j, got, w, @abs(got - w) / allow[j], allow[j] });
        }
        return null;
    }

    /// Slot i against a host model of the card's arithmetic: bit for bit, a zero with its sign, NaN with NaN.
    pub fn exact(self: *Case, out: []const u8, slot: usize, want: []const f64, what: []const u8) ?[]const u8 {
        var off: usize = 0;
        for (self.len[0..slot]) |l| off += l;
        return self.exactBytes(self.kind[slot], out[off..], want, what);
    }

    /// The same for `bytes` of `kind` that are not an output slot (a launch the check made itself).
    pub fn exactBytes(self: *Case, kind: Kind, bytes: []const u8, want: []const f64, what: []const u8) ?[]const u8 {
        for (want, 0..) |w, j| {
            const got = elem(kind, bytes, j);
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
            for (0..l / w) |j| {
                const v: f64 = switch (k) {
                    .f32 => @as(f32, @bitCast(std.mem.readInt(u32, out[off + 4 * j ..][0..4], .little))),
                    .bf16 => c.fromBf16(std.mem.readInt(u16, out[off + 2 * j ..][0..2], .little)),
                    .i32 => 0,
                };
                if (!std.math.isFinite(v)) n += 1;
            }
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

    pub fn zeroed(self: *Case, p: Ptr, n: usize) !void {
        const buf = try self.rig.a.alloc(u8, n);
        defer self.rig.a.free(buf);
        @memset(buf, 0);
        try self.rig.put(p, buf);
    }

    /// Slot i's bytes as the host holds them after the other path wrote its twin (appended to `cat` in slot order).
    pub fn gatherAlt(self: *Case) !void {
        self.cat.clearRetainingCapacity();
        for (self.alt[0..self.nout], self.len[0..self.nout]) |p, l| try self.cat.appendSlice(self.rig.a, try self.rig.bytes(p, l));
    }

    fn ns(comptime op: Op) type {
        return switch (op) {
            .embed => rows_k.embed,
            .mix => rows_k.mix,
            .conv => conv_k.conv,
            .keep => conv_k.keep,
            .router => pick_k.router,
            .topk => pick_k.topk,
            .head => pick_k.head,
            .proj => proj_k.proj,
            .projp => projp_k.projp,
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
            inline else => |op| try ns(op).launch(self, &self.kern, self.out, false),
        }
        try self.rig.dev.s.synchronize();
    }

    /// The baseline's bytes on the same inputs (the frozen kernels), or the other path's (each row or stream apart).
    pub fn replaced(self: *Case) ![]const u8 {
        if (self.base) |*b| {
            for (self.alt[0..self.nout], self.len[0..self.nout]) |p, l| try self.poison(p, l);
            switch (self.o.op) {
                inline else => |op| try ns(op).launch(self, b, self.alt, false),
            }
            try self.rig.dev.s.synchronize();
            try self.gatherAlt();
        } else {
            self.cat.clearRetainingCapacity();
            switch (self.o.op) {
                inline else => |op| try ns(op).apart(self),
            }
        }
        return self.cat.items;
    }

    pub fn reference(_: *Case, _: []f64, _: []f64) !void {
        return error.NoFloat64Arm;
    }

    /// Float64 and bounds (reference); else the baseline's or the other path's bytes, and non-finite outputs planted.
    pub fn check(self: *Case, at_: g.Gate) !?[]const u8 {
        if (self.o.mode == .reference) switch (self.o.op) {
            inline else => |op| return ns(op).refCheck(self, at_),
        };
        const out = try self.rig.outputBytes();
        const out_copy = try self.rig.a.dupe(u8, out);
        defer self.rig.a.free(out_copy);
        const want = try self.replaced();
        if (!std.mem.eql(u8, out_copy, want)) return self.fail("bytes differ from the {s} from byte {d}", .{ if (self.o.mode == .frozen) "baseline's" else "other path's", std.mem.indexOfDiff(u8, out_copy, want).? });
        if (at_ == .nonfinite and self.nonFinite(out_copy) == 0) return "the planted values give no non-finite output: no proof";
        return null;
    }
};

const rows_k = @import("contract_inkling2_glue_rows.zig");
const conv_k = @import("contract_inkling2_glue_conv.zig");
const pick_k = @import("contract_inkling2_glue_pick.zig");
const proj_k = @import("contract_inkling2_glue_proj.zig");
const projp_k = @import("contract_inkling2_glue_projp.zig");
