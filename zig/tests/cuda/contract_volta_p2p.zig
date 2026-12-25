//! Volta (sm_70) CUDA IPC P2P contract: tf_p2p_gather and tf_p2p_sum_f32 at world 2 and 4, with planted controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const p2p = cuda.p2p_collective;

pub const Kind = enum { gather, sum_f32, sum_f32_disjoint };

pub const Entry = struct {
    kind: Kind,
    world: u32,
    rank: u32,
    bad_peer: bool = false,
    name: []const u8,
};

fn noSums(_: c.Shape) usize {
    return 0;
}

fn sumDepth(s: c.Shape) usize {
    return if (s.k > 1) s.k - 1 else 1;
}

fn servedFor(comptime world: u32) [4]c.Shape {
    return .{
        .{ .rows = 1, .n = 640, .k = world }, // 2.5 KiB -> 1 CTA
        .{ .rows = 11, .n = 640, .k = world }, // 27.5 KiB -> 2 CTAs
        .{ .rows = 11, .n = 2560, .k = world }, // 110 KiB -> 4 CTAs
        .{ .rows = 44, .n = 2560, .k = world }, // 440 KiB -> 8 CTAs
    };
}

const served_w2 = servedFor(2);
const served_w4 = servedFor(4);

fn makeSpec(entry: Entry) c.Spec {
    const served: []const c.Shape = if (entry.world == 2) &served_w2 else &served_w4;
    const tiles = [3]c.Tile{ .{ .size = 11, .step = 1, .min = 1 }, .{ .size = 640, .step = 4, .min = 4 }, .{} };
    return switch (entry.kind) {
        .gather => .{
            .name = entry.name,
            .accum = .none,
            .depth = noSums,
            .out = .raw,
            .nan = .{ .stated = "every gathered shard byte equals its rank input, non-finite payloads included" },
            .replaces = "NCCL all-gather across 2 or 4 Volta ranks",
            .tiles = tiles,
            .served = served,
        },
        .sum_f32 => .{
            .name = entry.name,
            .accum = .f32,
            .depth = sumDepth,
            .out = .f32,
            .in_place = true,
            .replaces = if (entry.world == 2)
                "NCCL TP2 FP32 all-reduce sum (one IEEE fp32 add of rank 0 and rank 1)"
            else
                "ascending-rank FP32 reduction (((r0 + r1) + r2) + r3)",
            .tiles = tiles,
            .served = served,
            .sums = .{ .exact = true, .why = "2^20 and 1024 - 2^20 sum exactly in fp32 across all ranks; fp16 overflows and bf16 drops low bits" },
        },
        .sum_f32_disjoint => .{
            .name = entry.name,
            .accum = .none,
            .depth = noSums,
            .out = .f32,
            .in_place = true,
            .replaces = "NCCL TP4 FP32 all-reduce on disjoint-owner MoE shards (one non-zero rank per element, peers +0.0f)",
            .tiles = tiles,
            .served = served,
        },
    };
}

const Core = struct {
    func: cuda.Function,
    entry: Entry,
    seq: u32 = 0,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    parts: []f32 = &.{},
    oracle: []f32 = &.{},
    dp: u64 = 0,
    in_dev: u64 = 0,
    out_dev: u64 = 0,
    inbox: [p2p.max_world]u64 = @splat(0),
    state_dev: u64 = 0,
    ctrl_dev: u64 = 0,
    slot_bytes: usize = 0,
    flags_off: usize = 0,
    inbox_bytes: usize = 0,

    fn deinit(self: *Core, rig: *rig_.Rig) void {
        rig.s.synchronize() catch {};
        if (self.arena) |*a| a.deinit();
        rig.deinit();
    }

    fn elems(self: *const Core) usize {
        return self.shape.rows * self.shape.n;
    }

    fn prepare(self: *Core, rig: *rig_.Rig, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const world: usize = self.entry.world;
        if (shape.rows == 0 or shape.n == 0 or shape.n % 4 != 0 or shape.k != world) return false;
        const bytes = shape.rows * shape.n * 4;
        if (bytes > p2p.default_max_bytes) return false;
        rig.s.synchronize() catch {};
        self.seq = 0;
        rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = .init(rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.shape = shape;
        const n = self.elems();
        self.parts = try a.alloc(f32, world * n);
        var prng = std.Random.DefaultPrng.init(seed ^ (@as(u64, self.entry.world) << 8) ^ self.entry.rank);
        const rng = prng.random();
        for (self.parts) |*v| v.* = rng.float(f32) * 4 - 2;
        if (self.entry.kind == .sum_f32_disjoint) {
            @memset(self.parts, 0.0);
            for (0..n) |i| {
                const owner = i % world;
                self.parts[owner * n + i] = rng.float(f32) * 4 - 2;
            }
            if (n > 3) {
                self.parts[(1 % world) * n + 1] = -0.0;
                self.parts[(2 % world) * n + 2] = @bitCast(@as(u32, 0x00010000));
            }
            if (fill == .nonfinite) {
                for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }, 0..) |v, i| {
                    if (i * 4 < n) self.parts[(i * 4 % world) * n + i * 4] = v;
                    if (i * 4 + 1 < n) self.parts[((i * 4 + 1) % world) * n + i * 4 + 1] = v;
                }
            }
        } else {
            if (fill == .stress) {
                @memset(self.parts[0..n], 1048576);
                @memset(self.parts[n .. 2 * n], -1047552);
                if (world == 4) {
                    @memset(self.parts[2 * n .. 3 * n], 0.5);
                    @memset(self.parts[3 * n .. 4 * n], 0.25);
                }
            } else if (n > 3) {
                self.parts[1] = -0.0;
                for (1..world) |r| self.parts[r * n + 1] = 0.0;
                self.parts[2] = @bitCast(@as(u32, 0x00010000));
                for (1..world) |r| self.parts[r * n + 2] = 0.0;
            }
            if (fill == .nonfinite) {
                for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }, 0..) |v, i| {
                    if (i * 4 < n) self.parts[i * 4] = v;
                    if (i * 4 + 1 < n) self.parts[self.entry.rank * n + i * 4 + 1] = v;
                }
            }
        }
        if (self.entry.kind == .sum_f32 or self.entry.kind == .sum_f32_disjoint) {
            self.oracle = try a.alloc(f32, n);
            for (self.oracle, 0..) |*o, i| {
                var acc: f32 = self.parts[i];
                for (1..world) |r| acc = acc + self.parts[r * n + i];
                o.* = acc;
            }
        }
        self.dp = try rig.input(std.mem.sliceAsBytes(self.parts));
        self.slot_bytes = p2p.alignSlot(bytes);
        self.flags_off = p2p.flagsOffset(world, self.slot_bytes);
        self.inbox_bytes = p2p.inboxBytes(world, self.slot_bytes);
        self.inbox = @splat(0);
        const d = rig.gpu.d;
        const sh = rig.s.handle;
        for (0..world) |r| {
            self.inbox[r] = try rig.scratch(self.inbox_bytes);
            try d.check(d.api.cuMemsetD8Async(self.inbox[r], 0, self.inbox_bytes, sh), "cuMemsetD8Async (p2p inbox)");
        }
        self.state_dev = try rig.scratch(16);
        try d.check(d.api.cuMemsetD8Async(self.state_dev, 0, 16, sh), "cuMemsetD8Async (p2p state)");
        self.ctrl_dev = try rig.scratch(32);
        try d.check(d.api.cuMemsetD8Async(self.ctrl_dev, 0, 32, sh), "cuMemsetD8Async (p2p ctrl)");
        if (self.entry.kind == .gather) {
            self.in_dev = try rig.scratch(bytes);
            self.out_dev = try rig.output(world * bytes);
        } else {
            self.out_dev = try rig.output(bytes);
            self.in_dev = self.out_dev;
        }
        return true;
    }

    fn run(self: *Core, rig: *rig_.Rig) !void {
        const world: usize = self.entry.world;
        const rank: usize = self.entry.rank;
        const peers = world - 1;
        const n = self.elems();
        const bytes = n * 4;
        const blocks = p2p.blocksFor(bytes);
        var next: u32 = self.seq +% 1;
        if (next == 0) next = 2;
        const slot: usize = next & 1;
        const d = rig.gpu.d;
        const sh = rig.s.handle;

        try d.check(d.api.cuMemcpyDtoDAsync_v2(self.in_dev, self.dp + rank * bytes, bytes, sh), "cuMemcpyDtoDAsync (own)");
        var flag_buf: [p2p.max_blocks * (p2p.flag_stride / 4)]u32 = @splat(0);
        for (0..blocks) |b| flag_buf[b * (p2p.flag_stride / 4)] = next;
        for (0..world) |r| {
            if (r == rank) continue;
            const p_from_r = if (r < rank) r else r - 1;
            const src_r = if (self.entry.bad_peer and p_from_r == 0) rank else r;
            const dst_data = self.inbox[rank] + (slot * peers + p_from_r) * self.slot_bytes;
            try d.check(d.api.cuMemcpyDtoDAsync_v2(dst_data, self.dp + src_r * bytes, bytes, sh), "cuMemcpyDtoDAsync (peer)");
            const dst_flags = self.inbox[rank] + self.flags_off + (slot * peers + p_from_r) * p2p.max_blocks * p2p.flag_stride;
            try d.check(d.api.cuMemcpyHtoDAsync_v2(dst_flags, &flag_buf, flag_buf.len * 4, sh), "cuMemcpyHtoDAsync (flags)");
        }

        const ka: p2p.KernelArgs = .{
            .in = self.in_dev,
            .out = self.out_dev,
            .inbox = self.inbox,
            .state = self.state_dev,
            .ctrl = self.ctrl_dev,
            .slot_bytes = self.slot_bytes,
            .flags_off = self.flags_off,
            .timeout_ns = 5 * std.time.ns_per_s,
            .packs = @intCast(bytes / 16),
            .rank = self.entry.rank,
            .world = self.entry.world,
        };
        var args: cuda.Args = .{};
        args.add(ka);
        try cuda.launch.launch(self.func, .{
            .grid = .{ .x = blocks, .y = 1, .z = 1 },
            .block = .{ .x = p2p.threads, .y = 1, .z = 1 },
        }, rig.s, &args);
        try rig.s.synchronize();

        var ctrl: [8]u32 = undefined;
        try d.check(d.api.cuMemcpyDtoH_v2(&ctrl, self.ctrl_dev, @sizeOf(@TypeOf(ctrl))), "cuMemcpyDtoH (ctrl)");
        try check.expect(ctrl[1] == 0, "p2p kernel failed (why={d}, peer={d}, seq={d}, seen={d})", .{ ctrl[5], ctrl[4], ctrl[2], ctrl[3] });

        if (self.seq == 0 and !self.entry.bad_peer) {
            const want_own = std.mem.sliceAsBytes(self.parts[rank * n ..][0..n]);
            var seen_flags: [p2p.max_blocks * (p2p.flag_stride / 4)]u32 = @splat(0);
            for (0..world) |r| {
                if (r == rank) continue;
                const p_in_r = if (rank < r) rank else rank - 1;
                const pushed = try rig.bytes(self.inbox[r] + (slot * peers + p_in_r) * self.slot_bytes, bytes);
                try check.expect(std.mem.eql(u8, pushed, want_own), "p2p outgoing push mismatch for peer {d}", .{r});
                const peer_flags = self.inbox[r] + self.flags_off + (slot * peers + p_in_r) * p2p.max_blocks * p2p.flag_stride;
                try d.check(d.api.cuMemcpyDtoH_v2(&seen_flags, peer_flags, seen_flags.len * 4), "cuMemcpyDtoH (peer flags)");
                for (0..blocks) |b| {
                    try check.expect(seen_flags[b * (p2p.flag_stride / 4)] == next, "p2p outgoing release flag mismatch peer={d} blk={d}", .{ r, b });
                }
            }
        }
        self.seq = next;
    }
};

const GatherCase = struct {
    rig: rig_.Rig,
    core: Core,
    msg: [160]u8 = undefined,
    const vt = g.hooks(GatherCase);

    pub fn kernel(self: *GatherCase) g.Kernel {
        return .{ .spec = makeSpec(self.core.entry), .ctx = self, .vt = &vt, .control = if (self.core.entry.bad_peer) .shapes else null };
    }
    pub fn deinit(self: *GatherCase) void {
        self.core.deinit(&self.rig);
    }
    pub fn count(self: *const GatherCase) usize {
        return @as(usize, self.core.entry.world) * self.core.elems() * 4;
    }
    pub fn prepare(self: *GatherCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        return self.core.prepare(&self.rig, shape, fill, seed);
    }
    pub fn run(self: *GatherCase) !void {
        return self.core.run(&self.rig);
    }
    pub fn replaced(self: *GatherCase) ![]const u8 {
        return std.mem.sliceAsBytes(self.core.parts);
    }
    pub fn reference(_: *GatherCase, _: []f64, _: []f64) !void {}
    pub fn check(self: *GatherCase, gate: g.Gate) !?[]const u8 {
        _ = gate;
        const got = try self.rig.outputBytes();
        const want = std.mem.sliceAsBytes(self.core.parts);
        if (std.mem.eql(u8, got, want)) return null;
        return try std.fmt.bufPrint(&self.msg, "gathered bytes differ from rank shards from byte {d}", .{std.mem.indexOfDiff(u8, got, want).?});
    }
};

const SumCase = struct {
    rig: rig_.Rig,
    core: Core,
    const vt = g.hooks(SumCase);

    pub fn kernel(self: *SumCase) g.Kernel {
        return .{ .spec = makeSpec(self.core.entry), .ctx = self, .vt = &vt, .control = if (self.core.entry.bad_peer) .shapes else null };
    }
    pub fn deinit(self: *SumCase) void {
        self.core.deinit(&self.rig);
    }
    pub fn count(self: *const SumCase) usize {
        return self.core.elems();
    }
    pub fn prepare(self: *SumCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        return self.core.prepare(&self.rig, shape, fill, seed);
    }
    pub fn run(self: *SumCase) !void {
        return self.core.run(&self.rig);
    }
    pub fn replaced(self: *SumCase) ![]const u8 {
        return std.mem.sliceAsBytes(self.core.oracle);
    }
    pub fn reference(self: *SumCase, want: []f64, mag: []f64) !void {
        const world: usize = self.core.entry.world;
        const n = self.core.elems();
        for (want, mag, 0..) |*w, *m, i| {
            var s: f64 = 0;
            var a_sum: f64 = 0;
            for (0..world) |r| {
                const v: f64 = self.core.parts[r * n + i];
                s += v;
                a_sum += @abs(v);
            }
            w.* = s;
            m.* = a_sum;
        }
    }
    pub fn simulate(self: *SumCase, acc: c.Accum, order: g.Order, out: []f64) !void {
        const world: usize = self.core.entry.world;
        const n = self.core.elems();
        var terms: [p2p.max_world]f64 = undefined;
        for (out, 0..) |*w, i| {
            for (0..world) |r| terms[r] = self.core.parts[r * n + i];
            w.* = core.contract.rows.sumIn(acc, order, terms[0..world]);
        }
    }
};

const gather_entries = [_]Entry{
    .{ .kind = .gather, .world = 2, .rank = 0, .name = "volta p2p tf_p2p_gather world 2 rank 0" },
    .{ .kind = .gather, .world = 2, .rank = 1, .name = "volta p2p tf_p2p_gather world 2 rank 1" },
    .{ .kind = .gather, .world = 4, .rank = 0, .name = "volta p2p tf_p2p_gather world 4 rank 0" },
    .{ .kind = .gather, .world = 4, .rank = 2, .name = "volta p2p tf_p2p_gather world 4 rank 2" },
    .{ .kind = .gather, .world = 2, .rank = 1, .bad_peer = true, .name = "control: volta p2p tf_p2p_gather world 2 rank 1: own shard in peer slot" },
    .{ .kind = .gather, .world = 4, .rank = 2, .bad_peer = true, .name = "control: volta p2p tf_p2p_gather world 4 rank 2: own shard in peer slot" },
};

const sum_entries = [_]Entry{
    .{ .kind = .sum_f32, .world = 2, .rank = 1, .name = "volta p2p tf_p2p_sum_f32 world 2 rank 1" },
    .{ .kind = .sum_f32_disjoint, .world = 4, .rank = 2, .name = "volta p2p tf_p2p_sum_f32 disjoint MoE world 4 rank 2" },
    .{ .kind = .sum_f32, .world = 4, .rank = 2, .name = "volta p2p tf_p2p_sum_f32 ascending world 4 rank 2" },
    .{ .kind = .sum_f32, .world = 2, .rank = 1, .bad_peer = true, .name = "control: volta p2p tf_p2p_sum_f32 world 2 rank 1: own shard twice" },
    .{ .kind = .sum_f32_disjoint, .world = 4, .rank = 2, .bad_peer = true, .name = "control: volta p2p tf_p2p_sum_f32 disjoint world 4 rank 2: own shard in peer slot" },
    .{ .kind = .sum_f32, .world = 4, .rank = 2, .bad_peer = true, .name = "control: volta p2p tf_p2p_sum_f32 ascending world 4 rank 2: own shard in peer slot" },
};

pub const Group = struct {
    a: std.mem.Allocator,
    mod: cuda.Module,
    gathers: [gather_entries.len]GatherCase,
    sums: [sum_entries.len]SumCase,

    pub fn create(a: std.mem.Allocator, gpu: check.Gpu, stream: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !*Group {
        const self = try a.create(Group);
        errdefer a.destroy(self);
        self.a = a;
        self.mod = try cuda.Module.load(gpu.d, cuda.kernels.p2p_collective);
        errdefer self.mod.unload();
        const gather_fn = try self.mod.function("tf_p2p_gather");
        const sum_fn = try self.mod.function("tf_p2p_sum_f32");
        for (&self.gathers, gather_entries) |*x, e| x.* = .{ .rig = .{ .gpu = gpu, .s = stream }, .core = .{ .func = gather_fn, .entry = e } };
        for (&self.sums, sum_entries) |*x, e| x.* = .{ .rig = .{ .gpu = gpu, .s = stream }, .core = .{ .func = sum_fn, .entry = e } };
        errdefer {
            for (&self.gathers) |*x| x.deinit();
            for (&self.sums) |*x| x.deinit();
        }
        for (&self.gathers) |*x| try kernels.append(a, x.kernel());
        for (&self.sums) |*x| try kernels.append(a, x.kernel());
        return self;
    }

    pub fn destroy(self: *Group) void {
        for (&self.gathers) |*x| x.deinit();
        for (&self.sums) |*x| x.deinit();
        self.mod.unload();
        self.a.destroy(self);
    }
};
