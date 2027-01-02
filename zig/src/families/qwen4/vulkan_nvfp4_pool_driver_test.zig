//! The Vulkan NVFP4 expert pool end to end without a GPU: its outputs against the checkpoint's own bytes.
const std = @import("std");
const vk = @import("vulkan");
const core = @import("core");
const fsr = @import("fsr");
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");
const catalog = @import("expert_catalog.zig");
const host = @import("expert_pool.zig");
const pool = @import("vulkan_nvfp4_pool.zig");
const fake = @import("vulkan_fake_driver.zig");
const fixture = @import("reader_fixture.zig");
const ultra = @import("vulkan_nvfp4_pool_test.zig").qwen4UltraConfig;
const Hc = @import("vulkan_hc.zig").Kernels;
const Storage = @import("vulkan_storage.zig").Backend;
const Scratch = @import("arena.zig").Arena(Storage);
const Reader = @import("reader.zig").Reader;
const nvfp4 = vk.qwen4_nvfp4;
const wide = nvfp4.widenBf16;
const narrow = nvfp4.narrowBf16;
const t = std.testing;

const layers = 2;
const experts = 256;
const top = 8;
const hidden = 128;
const intermediate = 32;
const one = 3 * hidden * intermediate / 2 + 3 * hidden * intermediate / 16;

const kernels = [_]fake.Kernel{
    .{ .writes = 0b110, .run = routeKernel },
    .{ .writes = 1 << 4, .run = mixKernel },
    .{ .writes = 1 << 6, .run = expertKernel },
    .{ .writes = 1 << 2, .run = swigluKernel },
};
const shaders: pool.Shaders = .{ .route = fake.image(0, 32), .mix = fake.image(1, 128), .nvfp4_experts = fake.image(2, 128) };

fn routeKernel(v: []const fake.View, p: *const [32]u32, groups: [3]u32) !void {
    route(@min(p[0], groups[0] * 32), v[0].at(u16, p[2]), v[1].at(i32, p[3]), v[2].at(u16, p[4]));
}
fn mixKernel(v: []const fake.View, p: *const [32]u32, groups: [3]u32) !void {
    if (groups[0] * 128 != hidden) return error.MixGroups;
    mix(@min(p[0], groups[1]), v[0].at(u16, p[2]), v[1].at(u16, p[3]), v[2].at(u16, p[4]), v[3].at(u16, p[5]), v[4].at(u16, p[6]));
}
/// The shader writes zeros for an expert without a slot; the pool must never let that happen.
fn expertKernel(v: []const fake.View, push: *const [32]u32, groups: [3]u32) !void {
    const p = std.mem.bytesToValue(nvfp4.Params, std.mem.sliceAsBytes(push[0..16]));
    const scales = v[3].at(f32, p.gs_offset);
    const limits: nvfp4.Limits = .{ .pool_slots = @intCast(scales.len), .map_len = experts };
    const ids = v[4].at(u32, p.ids_offset);
    const map = v[5].at(u32, p.map_offset);
    for (ids[0..p.slots]) |id| if (map[id] == nvfp4.unmapped_slot) return error.ExpertNotResident;
    if (!std.meta.eql(groups, (try p.plan(limits)).groups)) return error.ExpertGroups;
    try nvfp4.reference(v[0].at(u16, p.x_offset), v[1].at(u32, p.w_offset), v[2].at(u16, p.s_offset), scales, ids, map, v[6].at(u16, p.out_offset), p, limits);
}
fn swigluKernel(v: []const fake.View, p: *const [32]u32, groups: [3]u32) !void {
    if (groups[0] * 256 < p[1]) return error.SwigluGroups;
    const n = @min(p[0], groups[1]) * p[1];
    swiglu(v[0].at(u16, p[5])[0..n], v[1].at(u16, p[6])[0..n], v[2].at(u16, p[7])[0..n]);
}

fn route(rows: usize, logits: []const u16, picks: []i32, weights: []u16) void {
    for (0..rows) |r| {
        const row = logits[r * experts ..][0..experts];
        var used: [experts]bool = @splat(false);
        var parts: [top]f32 = undefined;
        var sum: f32 = 0;
        for (&parts, picks[r * top ..][0..top]) |*part, *pick| {
            var best: ?usize = null;
            for (row, 0..) |bits, i| if (!used[i] and (best == null or wide(bits) > wide(row[best.?]))) {
                best = i;
            };
            used[best.?] = true;
            pick.* = @intCast(best.?);
            part.* = @exp(wide(row[best.?]));
            sum += part.*;
        }
        for (parts, weights[r * top ..][0..top]) |part, *weight| weight.* = narrow(part / sum);
    }
}
fn swiglu(gate: []const u16, up: []const u16, out: []u16) void {
    for (gate, up, out) |g, u, *o| o.* = narrow(wide(g) / (1 + @exp(-wide(g))) * wide(u));
}
fn mix(rows: usize, down: []const u16, weights: []const u16, shared: []const u16, gate: []const u16, out: []u16) void {
    for (0..rows) |r| for (0..hidden) |col| {
        var sum: f32 = wide(shared[r * hidden + col]) * wide(gate[r]);
        for (0..top) |j| sum += wide(down[(r * top + j) * hidden + col]) * wide(weights[r * top + j]);
        out[r * hidden + col] = narrow(sum);
    };
}

/// A checkpoint of routed experts alone, a shard for each layer.
const Files = struct {
    arena: std.heap.ArenaAllocator,
    tmp: t.TmpDir,
    reader: Reader,
    config: cfg.Config,

    fn init() !*Files {
        if (comptime !core.safetensors.File.Lazy.supported or !fsr.file.supported) return error.SkipZigTest;
        const f = try t.allocator.create(Files);
        errdefer t.allocator.destroy(f);
        f.arena = .init(t.allocator);
        errdefer f.arena.deinit();
        f.tmp = t.tmpDir(.{});
        errdefer f.tmp.cleanup();
        const a = f.arena.allocator();
        var random = std.Random.DefaultPrng.init(0x35b);
        for (0..layers) |layer| {
            var items: std.ArrayList(fixture.Item) = .empty;
            for (0..experts) |expert| for ([_][]const u8{ "weight", "weight_scale", "weight_scale_2" }, [_][]const u8{ "U8", "F8_E4M3", "F32" }, 0..) |suffix, dtype, part| {
                for (0..3) |p| {
                    const cols: usize = if (p == 2) intermediate else hidden;
                    var item: fixture.Item = .{ .name = try nameOf(a, layer, expert, p, suffix), .shape = .{ .rank = 2 }, .dtype = dtype, .bytes = undefined };
                    item.shape.dims[0..2].* = .{ hidden * intermediate / cols, cols / if (part == 0) @as(usize, 2) else 16 };
                    const bytes = try a.alloc(u8, if (part == 2) 4 else item.shape.dims[0] * item.shape.dims[1]);
                    random.random().bytes(bytes);
                    if (part == 1) for (bytes) |*b| {
                        b.* = 0x28 + b.* % 16; // finite and near one
                    };
                    if (part == 2) {
                        item.shape = .{ .rank = 0 };
                        std.mem.writeInt(u32, bytes[0..4], @bitCast(0.01 + 0.01 * random.random().float(f32)), .little);
                    }
                    item.bytes = bytes;
                    try items.append(a, item);
                }
            };
            const name = try std.fmt.allocPrint(a, "model-{d:0>5}-of-{d:0>5}.safetensors", .{ layer + 1, layers });
            try f.tmp.dir.writeFile(t.io, .{ .sub_path = name, .data = try fixture.image(a, items.items, null) });
        }
        var ck = try core.Checkpoint.openModelLazy(t.allocator, t.io, try f.tmp.dir.realPathFileAlloc(t.io, ".", a));
        errdefer ck.close();
        for (ck.files.items) |shard| try fsr.direct_test_support.needDirect(shard.path);
        f.reader = .{ .a = t.allocator, .checkpoint = ck, .lazy = true, .header = .empty, .namespace = .causal, .stats = .{ .routed = .nvfp4 } };
        f.config = ultra();
        f.config.layers = layers;
        f.config.hidden = hidden;
        f.config.intermediate = intermediate;
        return f;
    }
    fn deinit(f: *Files) void {
        f.reader.checkpoint.close();
        f.tmp.cleanup();
        f.arena.deinit();
        t.allocator.destroy(f);
    }
    fn nameOf(a: std.mem.Allocator, layer: usize, expert: usize, p: usize, suffix: []const u8) ![]const u8 {
        return std.fmt.allocPrint(a, "model.layers.{d}.mlp.experts.{d}.{s}.{s}", .{ layer, expert, catalog.projections[p], suffix });
    }
};

/// One step's random inputs.
const Inputs = struct {
    x: []u16,
    shared: []u16,
    gate: []u16,
    logits: []u16,

    fn init(a: std.mem.Allocator, seed: u64, rows: usize) !Inputs {
        const in: Inputs = .{ .x = try a.alloc(u16, rows * hidden), .shared = try a.alloc(u16, rows * hidden), .gate = try a.alloc(u16, rows), .logits = try a.alloc(u16, layers * rows * experts) };
        var random = std.Random.DefaultPrng.init(seed);
        for ([_][]u16{ in.x, in.shared, in.gate, in.logits }) |values| for (values) |*v| {
            v.* = narrow(random.random().floatNorm(f32));
        };
        return in;
    }
};

/// Every layer from the checkpoint's tensors, one expert at a time, without the pool.
fn expected(a: std.mem.Allocator, f: *Files, in: Inputs, rows: usize) ![]u16 {
    const x = try a.dupe(u16, in.x);
    const y = try a.alloc(u16, x.len);
    const picks = try a.alloc(i32, rows * top);
    const weights = try a.alloc(u16, rows * top);
    const down = try a.alloc(u16, rows * top * hidden);
    for (0..layers) |layer| {
        route(rows, in.logits[layer * rows * experts ..], picks, weights);
        for (picks, 0..) |pick, slot| {
            var halves: [2][intermediate]u16 = undefined;
            var acts: [intermediate]u16 = undefined;
            for (0..3) |p| {
                if (p == 2) swiglu(&halves[0], &halves[1], &acts);
                const cols: u32 = if (p == 2) intermediate else hidden;
                const n = hidden * intermediate / cols;
                var codes: [hidden * intermediate / 8]u32 = undefined;
                var scales: [hidden * intermediate / 32]u16 = undefined;
                var scale: [1]f32 = undefined;
                for ([_][]u8{ std.mem.sliceAsBytes(&codes), std.mem.sliceAsBytes(&scales), std.mem.sliceAsBytes(&scale) }, [_][]const u8{ "weight", "weight_scale", "weight_scale_2" }) |bytes, suffix|
                    try f.reader.checkpoint.readAt(try Files.nameOf(a, layer, @intCast(pick), p, suffix), 0, bytes);
                const from: []const u16 = if (p == 2) &acts else x[slot / top * hidden ..][0..hidden];
                const to: []u16 = if (p == 2) down[slot * hidden ..][0..hidden] else &halves[p];
                try nvfp4.reference(from, &codes, &scales, &scale, &.{0}, null, to, .{ .slots = 1, .n = n, .k = cols, .flags = nvfp4.flag_use_gs_buf, .w_stride_words = codes.len, .s_stride_halfs = scales.len }, .{ .pool_slots = 1 });
            }
        }
        mix(rows, down, weights, in.shared, in.gate, y);
        @memcpy(x, y);
    }
    return y;
}

/// The pool under test with the storage, activation kernels and scratch it borrows.
const Rig = struct {
    device: vk.Device,
    commands: vk.Commands,
    storage: Storage,
    hc: Hc,
    scratch: Scratch,
    pool: pool.Experts,

    const Case = struct { rows: usize, slots: usize, alignment: u64 = 64, coherent: bool = false };
    /// The memories made before the pool's own.
    const borrowed = 2;

    fn init(f: *Files, case: Case) !*Rig {
        const g = try t.allocator.create(Rig);
        errdefer t.allocator.destroy(g);
        g.device = fake.device(case.alignment, case.coherent);
        g.commands = try vk.Commands.init(&g.device);
        errdefer g.commands.deinit();
        g.storage = .{ .dev = &g.device, .commands = &g.commands, .staging = try vk.Buffer.init(&g.device, .staging, 4096), .timeout_ns = 1 };
        errdefer g.storage.staging.deinit();
        g.scratch = try Scratch.open(&g.storage, 1 << 20, 1 << 20);
        errdefer g.scratch.releaseDrained();
        g.hc = try Hc.init(&g.storage, .{ .hidden = 2048, .streams = 4 }, true, .initFill(fake.image(3, 256)));
        errdefer g.hc.deinitDrained();
        var p: cfg.Problem = .{};
        g.pool = try pool.Experts.load(t.allocator, &f.reader, &g.storage, &f.config, case.rows, case.slots * one, shaders, &p);
        return g;
    }
    fn deinit(g: *Rig) void {
        g.pool.deinitDrained();
        g.hc.deinitDrained();
        g.scratch.releaseDrained();
        g.storage.staging.deinit();
        g.commands.deinit();
        t.allocator.destroy(g);
    }
    fn put(g: *Rig, width: usize, values: []const u16) !Scratch.Tensor {
        const to = try g.scratch.take(values.len / width, width, .bf16);
        try vk.upload(&g.commands, to.buffer, to.offset, g.storage.staging, std.mem.sliceAsBytes(values), 1);
        return to;
    }
    /// Every layer in turn, each reading the one before, submitted only where the pool itself submits.
    fn step(g: *Rig, a: std.mem.Allocator, in: Inputs, rows: usize) ![]u16 {
        try g.scratch.rewind(0);
        var x = try g.put(hidden, in.x);
        const shared = try g.put(hidden, in.shared);
        const gate = try g.put(1, in.gate);
        const logits = try g.put(experts, in.logits);
        for (0..layers) |layer| {
            const picks = try g.scratch.take(rows, top, .i32);
            const weights = try g.scratch.take(rows, top, .bf16);
            const acts = try g.scratch.take(rows, top * intermediate, .bf16);
            const down = try g.scratch.take(rows, top * hidden, .bf16);
            const y = try g.scratch.take(rows, hidden, .bf16);
            try g.pool.forward(&g.hc, layer, x, try logits.subRows(layer * rows, rows), gate, shared, picks, weights, acts, down, y);
            x = y;
        }
        const out = try a.alloc(u16, rows * hidden);
        try vk.download(&g.commands, x.buffer, x.offset, g.storage.staging, std.mem.sliceAsBytes(out), 1);
        return out;
    }
    fn check(g: *Rig, f: *Files, seed: u64, rows: usize) !void {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const in = try Inputs.init(arena.allocator(), seed, rows);
        const got = g.step(arena.allocator(), in, rows) catch |err| return fake.failure orelse err;
        if (fake.failure) |err| return err;
        try t.expectEqualSlices(u16, try expected(arena.allocator(), f, in, rows), got);
    }
};

/// A debug build keeps several pipelines of 200 KB in one frame, more than a main thread's stack holds.
fn onLargeStack(comptime case: fn (f: *Files) anyerror!void) !void {
    const Run = struct {
        var result: anyerror!void = {};
        fn run() void {
            result = all();
        }
        fn all() !void {
            const f = try Files.init();
            defer f.deinit();
            fake.reset(&kernels);
            defer fake.deinit();
            try case(f);
            if (fake.failure) |err| return err;
            try t.expectEqual(0, fake.live);
        }
    };
    (try std.Thread.spawn(.{ .stack_size = 64 << 20 }, Run.run, .{})).join();
    return Run.result;
}

test "Vulkan NVFP4 pool forward equals the checkpoint's experts at the smallest and at larger limits" {
    try onLargeStack(struct {
        fn case(f: *Files) !void {
            for ([_]Rig.Case{
                .{ .rows = 1, .slots = 8, .alignment = 256 },
                .{ .rows = 4, .slots = 35 },
                .{ .rows = 4, .slots = layers * experts, .coherent = true },
                .{ .rows = 16, .slots = 128, .alignment = 256, .coherent = true },
            }) |c| {
                const g = try Rig.init(f, c);
                defer g.deinit();
                try t.expectEqual(c.slots * one, g.pool.limit_bytes);
                // a narrower pass leaves its experts behind for the wide one after it
                for ([_]usize{ c.rows, 1, c.rows }, 0..) |rows, seed| try g.check(f, seed, rows);
            }
        }
    }.case);
}

test "Vulkan NVFP4 pool forward refuses a wider pass, and a failed read leaves no stale expert" {
    try onLargeStack(struct {
        fn case(f: *Files) !void {
            const g = try Rig.init(f, .{ .rows = 2, .slots = 20 });
            defer g.deinit();
            try t.expectError(error.Qwen4RouterShape, g.check(f, 0, 3));
            try g.check(f, 0, 2);
            // the last layer's shard on a write-only descriptor: its size is right and every read of it fails
            const shard = &@constCast(g.pool.pool.source.files)[layers - 1];
            var broken = std.c.open(f.reader.checkpoint.files.items[layers - 1].path, .{ .ACCMODE = .WRONLY });
            try t.expect(broken >= 0);
            defer _ = std.c.close(broken);
            std.mem.swap(std.c.fd_t, &shard.fd, &broken);
            const failed = g.check(f, 1, 2);
            std.mem.swap(std.c.fd_t, &shard.fd, &broken);
            try t.expectError(error.ReadFailed, failed);
            for ([_]u64{ 1, 0 }) |seed| try g.check(f, seed, 2);
        }
    }.case);
}

test "Vulkan NVFP4 pool load frees everything it made when any of its buffers is refused" {
    try onLargeStack(struct {
        fn case(f: *Files) !void {
            const own = 6; // the kernels' placeholder, two slabs, the map, the scales and the halves
            for (0..own) |granted| {
                fake.room = Rig.borrowed + granted;
                try t.expectError(error.OutOfMemory, Rig.init(f, .{ .rows = 1, .slots = 8 }));
                try t.expectEqual(0, fake.live);
            }
            fake.room = Rig.borrowed + own;
            (try Rig.init(f, .{ .rows = 1, .slots = 8 })).deinit();
        }
    }.case);
}

test "Vulkan NVFP4 pool charges its gate and up halves and sizes the map and scales for every key and slot" {
    const c = ultra();
    var p: cfg.Problem = .{};
    const shape = try pool.shapeOf(&c, 8);
    const limit = 100 * 1_769_472;
    const plan = try host.Plan.of(shape, limit);
    const halves = 2 * 8 * 8 * 512 * 2; // gate and up, 8 rows of 8 picks, 512 BF16 values each
    try t.expectEqual(try plan.charged() + halves, try pool.bytes(&c, 8, limit, &p));
    try t.expectEqual([5]usize{ 100 * 1_572_864, 100 * 196_608, 40 * 256 * 4, 100 * 3 * 4, halves }, try pool.bufferSizes(shape, plan));
}

test "Vulkan NVFP4 pool limit is off when unset, refuses cascades and packed experts, and follows the budget" {
    const c = ultra();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    var reader: Reader = undefined; // only its tensor counts are read
    reader.stats = .{ .routed = .nvfp4 };
    const Ask = struct {
        r: *const Reader,
        c: *const cfg.Config,
        dir: []const u8,
        fn limit(q: @This(), bytes: u64, budget: u64, others: bool, cascade: bool, p: *cfg.Problem) !u64 {
            const o: admission.Options = .{ .capacity = 4096, .window = 1, .budget = budget, .expert_cache_bytes = bytes };
            return pool.expertPoolLimit(q.r, q.c, t.io, q.dir, others, cascade, 5_600_000_000, 1 << 30, o, .{}, p);
        }
    };
    const ask: Ask = .{ .r = &reader, .c = &c, .dir = dir };
    const budget = 13 << 29; // 6.5 GiB: the slack stays below one slab's 1 GiB
    const auto = std.math.maxInt(u64);
    const valid = try pool.least(&c, 1);
    var p: cfg.Problem = .{};
    try t.expectEqual(0, try ask.limit(0, budget, true, true, &p));
    try t.expectError(error.ExpertPoolTooSmall, ask.limit(12345, budget, false, false, &p));
    try t.expectEqual(valid, try ask.limit(valid, budget, false, false, &p));
    try t.expectError(error.UnsupportedQwen4, ask.limit(valid, budget, false, true, &p));
    try t.expectEqualStrings("expert_cache_bytes: hc_cascade routes outside the NVFP4 expert pool", p.name());
    const refusal = "expert_cache_bytes: this folder serves packed experts, which have no byte limit";
    p = .{};
    try t.expectError(error.UnsupportedQwen4, ask.limit(valid, budget, true, false, &p));
    try t.expectEqualStrings(refusal, p.name());
    // every further byte of budget goes to the experts, and a budget too small still asks for one pass's
    const slack = try ask.limit(auto, budget, false, false, &p);
    try t.expect(slack > valid);
    try t.expectEqual(slack + (100 << 20), try ask.limit(auto, budget + (100 << 20), false, false, &p));
    try t.expectEqual(valid, try ask.limit(auto, 1 << 30, false, false, &p));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L00.tffp5", .data = "" });
    p = .{};
    try t.expectError(error.UnsupportedQwen4, ask.limit(valid, budget, false, false, &p));
    try t.expectEqualStrings(refusal, p.name());
    reader.stats.routed = .fp8_block128;
    try t.expectEqual(0, try ask.limit(valid, budget, true, true, &p));
}
