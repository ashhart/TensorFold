//! Inkling 2's XPU loop under the contract: the case every op shares (its rig, kernels, buffers and the gates' hooks).
const std = @import("std");
const core = @import("core");
const Xl = @import("inkling2_xpu").loop;
const rig_ = @import("contract_rig.zig");
const shim = @import("contract_inkling2_dev.zig");
pub const probe = @import("contract_probe.zig");

pub const ref = core.inkling2_attn_ref;
pub const c = core.spec;
pub const g = core.gates;
pub const L = Xl.Loop(shim);
pub const Ptr = Xl.Ptr;

pub const Op = enum { down, up, msg };
/// What gate 3 compares with: the host model; the frozen baseline's bytes; the other path's; each row alone.
pub const Mode = enum { reference, frozen, paths, rows };
/// A planted fault: the image it is built in (contract_inkling2_loop_controls.cl).
pub const Plant = enum { none, sum, part, block, round, recip, score, state, term, math, cr0 };
/// The kernel an output op runs: by its rows (the product's rule), or the decode one, or the prompt one.
pub const Path = Xl.Path;
pub const Options = struct { op: Op, mode: Mode = .reference, path: Path = .auto, plant: Plant = .none, alone: bool = false };
pub const Kind = enum { f32, bf16 };

pub const nan_rule = "a NaN or infinity flows through each op as the host model of the card's arithmetic does, and the bytes " ++
    "equal the baseline's (or the other path's) on the planted inputs, NaN payload included";

pub const Case = struct {
    rig: rig_.Rig,
    o: Options,
    kern: L.Kernels,
    base: ?L.Kernels,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    prng: std.Random.DefaultPrng = undefined,
    in: [12]Ptr = @splat(null),
    out: [3]Ptr = @splat(null),
    alt: [3]Ptr = @splat(null),
    nout: usize = 0,
    len: [3]usize = @splat(0),
    kind: [3]Kind = @splat(.bf16),
    host: [12][]align(8) u8 = @splat(&.{}),
    nhost: usize = 0,
    cat: std.ArrayList(u8) = .empty,
    extra: [4]usize = @splat(0), // an op's own integers (gates, first gate, layers)
    junk: Ptr = null, // the scratch the work before each run reads and writes
    msg: [240]u8 = undefined,

    pub fn init(a: std.mem.Allocator, dev: *rig_.Dev, o: Options) !Case {
        const img: rig_.Image = switch (o.plant) {
            .none => .loop,
            .sum => .l_sum,
            .part => .l_part,
            .block => .l_block,
            .round => .l_round,
            .recip => .l_recip,
            .score => .l_score,
            .state => .l_state,
            .term => .l_term,
            .math => .l_math,
            .cr0 => .l_cr0,
        };
        const geo: Xl.Geometry = .{ .hidden = Xl.max_hidden };
        var kern = try L.Kernels.load(&dev.ctx, rig_.blob(img), geo);
        errdefer kern.unload();
        const base: ?L.Kernels = if (o.mode == .frozen) try L.Kernels.load(&dev.ctx, rig_.blob(.loop_up), geo) else null;
        return .{ .rig = .{ .a = a, .dev = dev }, .o = o, .kern = kern, .base = base };
    }

    pub fn deinit(self: *Case) void {
        self.free();
        self.cat.deinit(self.rig.a);
        self.rig.deinit();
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

    pub fn rand(self: *Case) std.Random {
        return self.prng.random();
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

    pub fn begin(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !void {
        self.free();
        self.rig.reset();
        self.shape = shape;
        self.fill = fill;
        self.prng = std.Random.DefaultPrng.init(seed);
        self.kern.geometry.hidden = @intCast(shape.n);
        if (self.base) |*b| b.geometry.hidden = @intCast(shape.n);
        // the work before a run: a gate output on junk, whose local memory and registers the run must not inherit
        const hid: usize = shape.n;
        const bytes = 2 * 4 * hid * 64 * 2 + 3 * 8 * hid * 4 + 8 * 64 * 2;
        self.junk = try self.rig.scratch(bytes);
        const noise = try self.rig.a.alloc(f32, bytes / 4);
        defer self.rig.a.free(noise);
        for (noise) |*v| v.* = @floatCast(0.1 * self.prng.random().floatNorm(f64));
        try self.rig.put(self.junk, std.mem.sliceAsBytes(noise));
    }

    /// ink2_gate_out on the junk, queued before a launch: a result must not depend on the kernel that ran before it.
    pub fn parasite(self: *Case, k: *const L.Kernels) !void {
        if (self.o.alone) return; // the one registration that shows the work before a run is what the control needs
        const hid: usize = k.geometry.hidden;
        const fg = 4 * hid * 64 * 2;
        try L.gateUp(k, self.stream(), .{
            .rows = 8,
            .gates = 1,
            .g0 = 0,
            .gin = Xl.at(self.junk, 2 * fg + 3 * 8 * hid * 4),
            .forget = self.junk,
            .gain = Xl.at(self.junk, fg),
            .h = Xl.at(self.junk, 2 * fg),
            .h_stride = 0,
            .m = Xl.at(self.junk, 2 * fg + 8 * hid * 4),
            .out = Xl.at(self.junk, 2 * fg + 2 * 8 * hid * 4),
            .path = .decode,
        });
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
    pub const reduce16 = probe.reduce16;

    /// What the card's `f` makes of each input, built in the loop's module as the kernels are.
    pub fn card(self: *Case, f: enum { exp, rsqrt, tanh, tanh4 }, in: []const f32, out: []f32) !void {
        std.debug.assert(in.len == out.len);
        if (in.len == 0) return;
        const name: [:0]const u8 = switch (f) {
            .exp => "probe_exp",
            .rsqrt => "probe_rsqrt",
            .tanh => "probe_tanh",
            .tanh4 => "probe_tanh4",
        };
        var k = try self.rig.dev.kernel(.probe_loop, name, .{ 16, 1, 1 });
        defer k.deinit();
        const x = try self.rig.scratch(in.len * 4);
        const y = try self.rig.scratch(in.len * 4);
        try self.rig.put(x, std.mem.sliceAsBytes(in));
        const groups: u32 = @intCast((in.len + 15) / 16);
        try self.rig.launch(k, .{ if (f == .tanh4) (groups + 3) / 4 else groups, 1, 1 }, .{ x, y, @as(i32, @intCast(in.len)) });
        @memcpy(std.mem.sliceAsBytes(out), try self.rig.bytes(y, in.len * 4));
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
            for (0..l / @as(usize, if (k == .bf16) 2 else 4)) |j| {
                if (!std.math.isFinite(elem(k, out[off..], j))) n += 1;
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

    /// The twins' bytes as the host holds them after the other path wrote them (appended to `cat` in slot order).
    pub fn gatherAlt(self: *Case) !void {
        self.cat.clearRetainingCapacity();
        for (self.alt[0..self.nout], self.len[0..self.nout]) |p, l| try self.cat.appendSlice(self.rig.a, try self.rig.bytes(p, l));
    }

    fn ns(comptime op: Op) type {
        return switch (op) {
            .down => gates_k.down,
            .up => gates_k.up,
            .msg => msg_k.msg,
        };
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n > Xl.max_hidden or shape.n % 64 != 0) return false;
        try self.begin(shape, fill, seed);
        switch (self.o.op) {
            inline else => |op| return ns(op).prepare(self),
        }
    }

    pub fn run(self: *Case) !void {
        try self.parasite(&self.kern);
        switch (self.o.op) {
            inline else => |op| try ns(op).launch(self, &self.kern, self.out, self.o.path),
        }
        try self.rig.dev.s.synchronize();
    }

    /// The baseline's bytes on the same inputs (the frozen kernels), the other path's, or each row apart.
    pub fn replaced(self: *Case) ![]const u8 {
        switch (self.o.mode) {
            .frozen => {
                for (self.alt[0..self.nout], self.len[0..self.nout]) |p, l| try self.poison(p, l);
                try self.parasite(&self.base.?);
                switch (self.o.op) {
                    inline else => |op| try ns(op).launch(self, &self.base.?, self.alt, self.o.path),
                }
                try self.rig.dev.s.synchronize();
                try self.gatherAlt();
            },
            .paths => {
                for (self.alt[0..self.nout], self.len[0..self.nout]) |p, l| try self.poison(p, l);
                try self.parasite(&self.kern);
                switch (self.o.op) {
                    inline else => |op| try ns(op).other(self, self.alt),
                }
                try self.rig.dev.s.synchronize();
                try self.gatherAlt();
            },
            .rows, .reference => {
                self.cat.clearRetainingCapacity();
                switch (self.o.op) {
                    inline else => |op| try ns(op).apart(self),
                }
            },
        }
        return self.cat.items;
    }

    pub fn reference(_: *Case, _: []f64, _: []f64) !void {
        return error.NoFloat64Arm;
    }

    /// The host model; else the baseline's, the other path's or each row's bytes, with non-finite outputs planted.
    pub fn check(self: *Case, at_: g.Gate) !?[]const u8 {
        if (self.o.mode == .reference) switch (self.o.op) {
            inline else => |op| return ns(op).refCheck(self, at_),
        };
        const out = try self.rig.outputBytes();
        const out_copy = try self.rig.a.dupe(u8, out);
        defer self.rig.a.free(out_copy);
        const want = try self.replaced();
        if (!std.mem.eql(u8, out_copy, want)) {
            const who = switch (self.o.mode) {
                .frozen => "baseline's",
                .paths => "other path's",
                else => "one-row launch's",
            };
            return self.fail("bytes differ from the {s} from byte {d}", .{ who, std.mem.indexOfDiff(u8, out_copy, want).? });
        }
        if (at_ == .nonfinite and self.nonFinite(out_copy) == 0) return "the planted values give no non-finite output: no proof";
        return null;
    }
};

const gates_k = @import("contract_inkling2_loop_gates.zig");
const msg_k = @import("contract_inkling2_loop_msg.zig");
