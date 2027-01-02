//! Numerical and exact-bit contracts for lossless 2-rank HIP P2P IPC collective kernels (p2p_comm.hip).
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const Profile = @import("contract_entry.zig").Profile;

const c = core.contract.spec;
const g = core.contract.gates;

const Kind = enum {
    allgather_small_f32,
    allreduce_small_f32,
    allreduce_small_bf16,
    broadcast_small_f32,
    large_allgather_f32,
    large_allreduce_f32,
};

const Reg = struct { kind: Kind, control: bool = false };

const registrations = [_]Reg{
    .{ .kind = .allgather_small_f32 },
    .{ .kind = .allgather_small_f32, .control = true },
    .{ .kind = .allreduce_small_f32 },
    .{ .kind = .allreduce_small_f32, .control = true },
    .{ .kind = .allreduce_small_bf16 },
    .{ .kind = .broadcast_small_f32 },
    .{ .kind = .large_allgather_f32 },
    .{ .kind = .large_allreduce_f32 },
};

fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

const small_shapes = [_]c.Shape{ sh(1, 512, 1), sh(4, 257, 1) };
const large_shapes = [_]c.Shape{ sh(4, 1024, 1), sh(8, 512, 1) };

fn depth(_: c.Shape) usize {
    return 2;
}

fn name(r: Reg) []const u8 {
    if (r.control) return switch (r.kind) {
        .allgather_small_f32 => "control: tf_p2p_allgather_small reads send shifted by 1 element",
        .allreduce_small_f32 => "control: tf_p2p_allreduce_small reads send shifted by 1 element",
        else => "control: p2p_comm",
    };
    return switch (r.kind) {
        .allgather_small_f32 => "hip p2p_comm tf_p2p_allgather_small (f32 loopback)",
        .allreduce_small_f32 => "hip p2p_comm tf_p2p_allreduce_small (f32 loopback)",
        .allreduce_small_bf16 => "hip p2p_comm tf_p2p_allreduce_small (bf16 loopback)",
        .broadcast_small_f32 => "hip p2p_comm tf_p2p_broadcast_small (f32 loopback)",
        .large_allgather_f32 => "hip p2p_comm push/sync/pull large allgather (f32 loopback)",
        .large_allreduce_f32 => "hip p2p_comm push/sync/reduce large allreduce (f32 loopback)",
    };
}

fn specOf(r: Reg) c.Spec {
    const tiles: [3]c.Tile = .{ .{ .size = 1 }, .{ .size = 256, .step = 1, .min = 1 }, .{ .size = 1 } };
    return switch (r.kind) {
        .allgather_small_f32 => .{ .name = name(r), .accum = .none, .depth = depth, .out = .f32, .tiles = tiles, .served = &small_shapes },
        .allreduce_small_f32 => .{ .name = name(r), .accum = .none, .depth = depth, .out = .f32, .tiles = tiles, .served = &small_shapes },
        .allreduce_small_bf16 => .{ .name = name(r), .accum = .none, .depth = depth, .out = .bf16, .tiles = tiles, .served = &small_shapes },
        .broadcast_small_f32 => .{ .name = name(r), .accum = .none, .depth = depth, .out = .f32, .tiles = tiles, .served = &small_shapes },
        .large_allgather_f32 => .{ .name = name(r), .accum = .none, .depth = depth, .out = .f32, .tiles = tiles, .served = &large_shapes },
        .large_allreduce_f32 => .{ .name = name(r), .accum = .none, .depth = depth, .out = .f32, .tiles = tiles, .served = &large_shapes },
    };
}

const Fns = struct {
    allgather_small: hip.Function,
    allreduce_small: hip.Function,
    broadcast_small: hip.Function,
    push_bytes: hip.Function,
    sync_epoch: hip.Function,
    pull_bytes: hip.Function,
    reduce_large: hip.Function,
};

const Case = struct {
    rig: rig_.Rig,
    fns: Fns,
    reg: Reg,
    shape: c.Shape = undefined,
    in_f32: []f32 = &.{},
    in_u16: []u16 = &.{},
    d_send: u64 = 0,
    d_recv_slot: u64 = 0,
    d_flag: u64 = 0,
    out: u64 = 0,
    slot_bytes: usize = 0,

    fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, fns: Fns, reg: Reg) Case {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .fns = fns, .reg = reg };
    }

    fn deinit(self: *Case) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Case) void {
        self.rig.a.free(self.in_f32);
        self.rig.a.free(self.in_u16);
        self.in_f32 = &.{};
        self.in_u16 = &.{};
    }

    fn kernel(self: *Case) g.Kernel {
        return .{ .spec = specOf(self.reg), .ctx = self, .vt = &vt, .control = if (self.reg.control) .shapes else null };
    }

    const vt = g.hooks(Case);

    fn nElems(self: *const Case) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn count(self: *Case) usize {
        return switch (self.reg.kind) {
            .allgather_small_f32, .large_allgather_f32 => 2 * self.nElems(),
            else => self.nElems(),
        };
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        const n = self.nElems();
        const extra: usize = @intFromBool(self.reg.control);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const eb: usize = if (self.reg.kind == .allreduce_small_bf16) 2 else 4;
        if (eb == 2) {
            self.in_u16 = try self.rig.a.alloc(u16, n + extra);
            for (self.in_u16) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 4.0);
            if (fill == .nonfinite and n > 2) {
                self.in_u16[0] = 0x7fc0;
                self.in_u16[1] = 0x7f80;
                self.in_u16[2] = 0xff80;
            }
            self.d_send = try self.rig.input(std.mem.sliceAsBytes(self.in_u16));
        } else {
            self.in_f32 = try self.rig.a.alloc(f32, n + extra);
            for (self.in_f32) |*v| v.* = (rng.float(f32) * 2 - 1) * 4.0;
            if (fill == .nonfinite and n > 2) {
                self.in_f32[0] = std.math.nan(f32);
                self.in_f32[1] = std.math.inf(f32);
                self.in_f32[2] = -std.math.inf(f32);
            }
            self.d_send = try self.rig.input(std.mem.sliceAsBytes(self.in_f32));
        }
        const bytes = n * eb;
        self.slot_bytes = std.mem.alignForward(usize, @max(bytes, 4096), 4096);
        self.d_recv_slot = try self.rig.scratch(2 * self.slot_bytes);
        self.d_flag = try self.rig.scratch(128);
        try hip.runtime.check(self.rig.r.api.hipMemset(@ptrFromInt(self.d_flag), 0, 128));
        self.out = try self.rig.output(self.count() * eb);
        return true;
    }

    pub fn run(self: *Case) !void {
        try hip.runtime.check(self.rig.r.api.hipMemset(@ptrFromInt(self.d_flag), 0, 128));
        const n = self.nElems();
        const eb: usize = if (self.reg.kind == .allreduce_small_bf16) 2 else 4;
        const bytes = n * eb;
        const send = self.d_send + @as(u64, @intFromBool(self.reg.control)) * eb;
        const epoch = self.d_flag + 64;
        const rank: u32 = 0;
        switch (self.reg.kind) {
            .allgather_small_f32 => {
                var a: hip.launch.Args = .{};
                try a.add(send);
                try a.add(self.out);
                try a.add(self.d_recv_slot);
                try a.add(self.d_recv_slot);
                try a.add(self.d_flag);
                try a.add(self.d_flag);
                try a.add(epoch);
                try a.add(rank);
                try a.add(self.slot_bytes);
                try a.add(bytes);
                try hip.launch.launch(self.fns.allgather_small, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, self.rig.s, &a);
            },
            .allreduce_small_f32, .allreduce_small_bf16 => {
                const dtype: c_int = if (self.reg.kind == .allreduce_small_bf16) 9 else 7;
                var a: hip.launch.Args = .{};
                try a.add(send);
                try a.add(self.out);
                try a.add(self.d_recv_slot);
                try a.add(self.d_recv_slot);
                try a.add(self.d_flag);
                try a.add(self.d_flag);
                try a.add(epoch);
                try a.add(rank);
                try a.add(dtype);
                try a.add(self.slot_bytes);
                try a.add(n);
                try a.add(bytes);
                try hip.launch.launch(self.fns.allreduce_small, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, self.rig.s, &a);
            },
            .broadcast_small_f32 => {
                var a: hip.launch.Args = .{};
                try a.add(send);
                try a.add(self.out);
                try a.add(self.d_recv_slot);
                try a.add(self.d_recv_slot);
                try a.add(self.d_flag);
                try a.add(self.d_flag);
                try a.add(epoch);
                try a.add(rank);
                try a.add(@as(u32, 0));
                try a.add(self.slot_bytes);
                try a.add(bytes);
                try hip.launch.launch(self.fns.broadcast_small, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, self.rig.s, &a);
            },
            .large_allgather_f32 => {
                const blocks: u32 = @intCast(@max(@as(usize, 1), @min((bytes + 4095) / 4096, 64)));
                var a1: hip.launch.Args = .{};
                try a1.add(send);
                try a1.add(self.d_recv_slot);
                try a1.add(self.out);
                try a1.add(epoch);
                try a1.add(self.slot_bytes);
                try a1.add(bytes);
                try hip.launch.launch(self.fns.push_bytes, .{ .grid = .{ .x = blocks }, .block = .{ .x = 256 } }, self.rig.s, &a1);
                var a2: hip.launch.Args = .{};
                try a2.add(self.d_flag);
                try a2.add(self.d_flag);
                try a2.add(epoch);
                try hip.launch.launch(self.fns.sync_epoch, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 } }, self.rig.s, &a2);
                var a3: hip.launch.Args = .{};
                try a3.add(self.d_recv_slot);
                try a3.add(self.out + bytes);
                try a3.add(epoch);
                try a3.add(self.slot_bytes);
                try a3.add(bytes);
                try hip.launch.launch(self.fns.pull_bytes, .{ .grid = .{ .x = blocks }, .block = .{ .x = 256 } }, self.rig.s, &a3);
            },
            .large_allreduce_f32 => {
                const blocks: u32 = @intCast(@max(@as(usize, 1), @min((bytes + 4095) / 4096, 64)));
                var a1: hip.launch.Args = .{};
                try a1.add(send);
                try a1.add(self.d_recv_slot);
                try a1.add(@as(u64, 0));
                try a1.add(epoch);
                try a1.add(self.slot_bytes);
                try a1.add(bytes);
                try hip.launch.launch(self.fns.push_bytes, .{ .grid = .{ .x = blocks }, .block = .{ .x = 256 } }, self.rig.s, &a1);
                var a2: hip.launch.Args = .{};
                try a2.add(self.d_flag);
                try a2.add(self.d_flag);
                try a2.add(epoch);
                try hip.launch.launch(self.fns.sync_epoch, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 } }, self.rig.s, &a2);
                var a3: hip.launch.Args = .{};
                try a3.add(send);
                try a3.add(self.d_recv_slot);
                try a3.add(self.out);
                try a3.add(epoch);
                try a3.add(rank);
                try a3.add(@as(c_int, 7));
                try a3.add(self.slot_bytes);
                try a3.add(n);
                try hip.launch.launch(self.fns.reduce_large, .{ .grid = .{ .x = blocks }, .block = .{ .x = 256 } }, self.rig.s, &a3);
            },
        }
        try self.rig.s.synchronize();
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        const n = self.nElems();
        switch (self.reg.kind) {
            .allgather_small_f32, .large_allgather_f32 => {
                for (0..n) |i| {
                    const v: f64 = self.in_f32[i];
                    want[i] = v;
                    want[n + i] = v;
                    mag[i] = @abs(v);
                    mag[n + i] = @abs(v);
                }
            },
            .broadcast_small_f32 => {
                for (0..n) |i| {
                    const v: f64 = self.in_f32[i];
                    want[i] = v;
                    mag[i] = @abs(v);
                }
            },
            .allreduce_small_f32, .large_allreduce_f32 => {
                for (0..n) |i| {
                    const v: f64 = self.in_f32[i];
                    want[i] = v + v;
                    mag[i] = 2.0 * @abs(v);
                }
            },
            .allreduce_small_bf16 => {
                for (0..n) |i| {
                    const v = c.fromBf16(self.in_u16[i]);
                    want[i] = v + v;
                    mag[i] = 2.0 * @abs(v);
                }
            },
        }
    }
};

pub fn run(a: std.mem.Allocator, _: std.Io, _: Profile) anyerror!g.Tally {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var s = try hip.Stream.init(&r);
    defer s.deinit();
    var mod = try hip.Module.load(&r, hip.kernels.images[@backingInt(hip.kernels.Group.p2p_comm)]);
    defer mod.unload();
    const fns: Fns = .{
        .allgather_small = try mod.function("tf_p2p_allgather_small"),
        .allreduce_small = try mod.function("tf_p2p_allreduce_small"),
        .broadcast_small = try mod.function("tf_p2p_broadcast_small"),
        .push_bytes = try mod.function("tf_p2p_push_bytes"),
        .sync_epoch = try mod.function("tf_p2p_sync_epoch"),
        .pull_bytes = try mod.function("tf_p2p_pull_bytes"),
        .reduce_large = try mod.function("tf_p2p_reduce_large"),
    };
    var cases: [registrations.len]Case = undefined;
    for (&cases, registrations) |*m, reg| m.* = .init(a, &r, s, fns, reg);
    defer for (&cases) |*m| m.deinit();
    var kernels: [registrations.len]g.Kernel = undefined;
    for (&cases, &kernels) |*m, *k| k.* = m.kernel();
    var tally: g.Tally = .{};
    try g.runAll(a, &kernels, 0x7032, &tally);
    return tally;
}
