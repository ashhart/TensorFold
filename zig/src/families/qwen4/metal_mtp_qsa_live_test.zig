//! Live production-caller tests for the Metal MTP drafter chain and adaptive QSA serving dispatch.
const std = @import("std");
const t = std.testing;
const L = @import("core").lanes;
const cfg = @import("config.zig");
const mtp_chain = @import("metal_mtp_chain.zig");
const splitk = @import("metal_qsa_splitk.zig");
const attn = @import("metal_attention.zig");
const qsa = @import("cuda_attention.zig");
const coupled = @import("metal_coupled_verify.zig");

const ServeMetal = struct {
    pub const CompileOptions = struct {
        pub fn mlx() CompileOptions {
            return .{};
        }
    };
    pub const Size = struct {
        w: usize,
        h: usize,
        d: usize,
        pub fn of(w: usize, h: usize, d: usize) Size {
            return .{ .w = w, .h = h, .d = d };
        }
    };
    pub const ResourceOptions = struct {
        pub const shared: usize = 0;
    };
    pub const Dispatch = struct { pipe_id: u32, gx: usize, gy: usize, gz: usize, tx: usize };
    pub const Device = struct {
        id: usize = 1,
        dev_name: []const u8 = "Apple M5 Max",
        cores: u32 = 0,
        fail_pipe: ?[]const u8 = null,
        live_libs: *usize,
        live_pipes: *usize,
        pub fn name(d: Device) []const u8 {
            return d.dev_name;
        }
        pub fn gpuCores(d: Device) u32 {
            return d.cores;
        }
    };
    pub const Buffer = struct {
        owner: usize = 1,
        addr: u64,
        size: usize,
        pub fn deviceId(b: Buffer) usize {
            return b.owner;
        }
        pub fn length(b: Buffer) usize {
            return b.size;
        }
        pub fn gpuAddress(b: Buffer) u64 {
            return b.addr;
        }
    };
    pub const Queue = struct {
        owner: usize = 1,
        pub fn deviceId(q: Queue) usize {
            return q.owner;
        }
    };
    pub const Library = struct {
        live: *usize,
        pub fn fromSource(dev: Device, src: []const u8, _: CompileOptions) !Library {
            if (src.len == 0) return error.EmptySource;
            dev.live_libs.* += 1;
            return .{ .live = dev.live_libs };
        }
        pub fn deinit(l: Library) void {
            l.live.* -= 1;
        }
    };
    pub const Pipeline = struct {
        id: u32,
        live: *usize,
        pub fn init(dev: Device, _: Library, name: []const u8, _: bool) !Pipeline {
            if (dev.fail_pipe) |bad| if (std.mem.eql(u8, bad, name)) return error.MockPipeFail;
            dev.live_pipes.* += 1;
            const id: u32 = if (std.mem.eql(u8, name, splitk.parts_name)) 10 else if (std.mem.eql(u8, name, splitk.merge_name)) 11 else if (std.mem.eql(u8, name, "qwen4_attn_parts")) 4 else if (std.mem.eql(u8, name, "qwen4_attn_merge")) 5 else 1;
            return .{ .id = id, .live = dev.live_pipes };
        }
        pub fn deinit(p: Pipeline) void {
            p.live.* -= 1;
        }
        pub fn maxThreads(_: Pipeline) usize {
            return 1024;
        }
        pub fn simdWidth(_: Pipeline) usize {
            return 32;
        }
    };
    pub const ComputeEncoder = struct {
        log: *std.ArrayList(Dispatch),
        alloc: std.mem.Allocator,
        cur_pipe: *u32,
        pub fn setPipeline(e: ComputeEncoder, p: Pipeline) void {
            e.cur_pipe.* = p.id;
        }
        pub fn setBuffer(_: ComputeEncoder, _: Buffer, _: usize, _: usize) void {}
        pub fn setBytes(_: ComputeEncoder, _: []const u8, _: usize) void {}
        pub fn dispatchGroups(e: ComputeEncoder, grid: Size, tg: Size) void {
            e.log.append(e.alloc, .{ .pipe_id = e.cur_pipe.*, .gx = grid.w, .gy = grid.h, .gz = grid.d, .tx = tg.w }) catch unreachable;
        }
        pub fn barrier(_: ComputeEncoder) void {}
    };
    pub const Session = struct {
        queue: Queue = .{},
        log: *std.ArrayList(Dispatch),
        alloc: std.mem.Allocator,
        cur_pipe: u32 = 0,
        pub fn encoder(s: *Session) !ComputeEncoder {
            return .{ .log = s.log, .alloc = s.alloc, .cur_pipe = &s.cur_pipe };
        }
        pub fn copy(_: *Session, _: Buffer, _: usize, _: Buffer, _: usize, _: usize) !void {}
    };
};

test "Qwen4 live QSA serving path: sizesWithAdapt and Kernels.encodeFast reach 32/64 dispatches by device profile" {
    const g: qsa.Geometry = .{ .heads = 16, .kv = 2, .index_heads = 4, .index_dim = 128, .rotary = 64, .ratio = 4, .top = 512 };
    // Default OFF keeps 16-part allocation; opt-in ON allocates 128 canonical slots for rows<=16 and safe prefill.
    for ([_]usize{ 1, 8, 16, 32, 128 }) |rows| {
        const p: qsa.Call = .{ .rows = rows, .start = 2048, .capacity = 4096, .eps = 1e-6 };
        const z_default = try attn.sizes(g, p);
        const z_off = try attn.sizesWithAdapt(g, p, false);
        const z_16 = try attn.sizesForParts(g, p, 16);
        try t.expectEqualDeep(z_16, z_default);
        try t.expectEqualDeep(z_16, z_off);
        const z_on = try attn.sizesWithAdapt(g, p, true);
        const want_slots = @max(rows * 16, @as(usize, @min(rows, 16)) * 128);
        try t.expectEqual(want_slots * g.heads * 256 * 4, z_on.bytes[15]);
        try t.expectEqual(want_slots * g.heads * 2 * 4, z_on.bytes[16]);
    }

    const K = attn.Kernels(ServeMetal);
    const cases = [_]struct { dev: []const u8, cores: u32, rows: usize, start: usize, adapt: bool, want_pipe: u32, want_merge: u32, want_gz: usize, want_tx: usize }{
        .{ .dev = "Apple M5 Max", .cores = 40, .rows = 1, .start = 2049, .adapt = false, .want_pipe = 4, .want_merge = 5, .want_gz = 16, .want_tx = 256 },
        .{ .dev = "Apple M3 Max", .cores = 30, .rows = 1, .start = 2049, .adapt = true, .want_pipe = 10, .want_merge = 11, .want_gz = 32, .want_tx = 128 },
        .{ .dev = "Apple M4 Max", .cores = 32, .rows = 1, .start = 2049, .adapt = true, .want_pipe = 10, .want_merge = 11, .want_gz = 64, .want_tx = 64 },
        .{ .dev = "Apple M5 Max", .cores = 40, .rows = 1, .start = 600, .adapt = true, .want_pipe = 10, .want_merge = 11, .want_gz = 32, .want_tx = 128 },
        .{ .dev = "Apple M5 Max", .cores = 0, .rows = 1, .start = 2049, .adapt = true, .want_pipe = 10, .want_merge = 11, .want_gz = 64, .want_tx = 64 },
        .{ .dev = "Apple M3 Pro", .cores = 18, .rows = 1, .start = 2049, .adapt = true, .want_pipe = 10, .want_merge = 11, .want_gz = 32, .want_tx = 128 },
        .{ .dev = "Apple M5 Ultra", .cores = 80, .rows = 16, .start = 2049, .adapt = true, .want_pipe = 10, .want_merge = 11, .want_gz = 64, .want_tx = 64 },
        .{ .dev = "Unknown GPU", .cores = 0, .rows = 1, .start = 2049, .adapt = true, .want_pipe = 4, .want_merge = 5, .want_gz = 16, .want_tx = 256 },
    };
    for (cases) |c| {
        var libs: usize = 0;
        var pipes_live: usize = 0;
        var k = try K.load(t.allocator, .{ .dev_name = c.dev, .cores = c.cores, .live_libs = &libs, .live_pipes = &pipes_live }, g);
        defer {
            k.deinit();
            std.debug.assert(pipes_live == 0 and libs == 0);
        }
        try t.expectEqual(@as(u32, 0), k.gpu_profile.gpu_cores);
        if (c.adapt) try k.loadSplitkAdapt();
        const p: qsa.Call = .{ .rows = c.rows, .start = c.start, .capacity = 4096, .eps = 1e-6 };
        const z = try attn.sizesWithAdapt(g, p, c.adapt);
        var views: [18]K.View = undefined;
        for (&views, z.bytes, 0..) |*vw, n, i| {
            const addr = (@as(u64, i) + 1) * 0x1000_0000;
            vw.* = .{ .buffer = .{ .addr = addr, .size = n }, .len = n };
        }
        var log: std.ArrayList(ServeMetal.Dispatch) = .empty;
        defer log.deinit(t.allocator);
        var session: ServeMetal.Session = .{ .log = &log, .alloc = t.allocator };
        try k.encodeFast(&session, p, views, null, null, null, 0, false);
        var saw_parts = false;
        var saw_merge = false;
        for (log.items) |d| {
            if (d.pipe_id == c.want_pipe) {
                saw_parts = true;
                try t.expectEqual(c.want_gz, d.gz);
                try t.expectEqual(c.want_tx, d.tx);
            }
            if (d.pipe_id == c.want_merge) saw_merge = true;
        }
        try t.expect(saw_parts and saw_merge);
    }
}

const LiveChainMetal = struct {
    pub const CompileOptions = struct {
        pub fn mlx() CompileOptions {
            return .{};
        }
    };
    pub const Size = struct {
        w: usize,
        h: usize,
        d: usize,
        pub fn of(w: usize, h: usize, d: usize) Size {
            return .{ .w = w, .h = h, .d = d };
        }
    };
    pub const Buffer = struct {
        slice: []align(16) u8,
        pub fn gpuAddress(b: Buffer) u64 {
            return @intFromPtr(b.slice.ptr);
        }
        pub fn length(b: Buffer) usize {
            return b.slice.len;
        }
    };
    pub const Device = struct {
        fail_pipe: ?[]const u8 = null,
        live_libs: *usize,
        live_pipes: *usize,
    };
    pub const Library = struct {
        live: *usize,
        pub fn fromSource(dev: Device, src: []const u8, _: CompileOptions) !Library {
            if (src.len == 0) return error.EmptySource;
            dev.live_libs.* += 1;
            return .{ .live = dev.live_libs };
        }
        pub fn deinit(l: Library) void {
            l.live.* -= 1;
        }
    };
    pub const Pipeline = struct {
        id: u32,
        live: *usize,
        pub fn init(dev: Device, _: Library, name: []const u8, _: bool) !Pipeline {
            if (dev.fail_pipe) |bad| if (std.mem.eql(u8, bad, name)) return error.MockPipeFail;
            dev.live_pipes.* += 1;
            const id: u32 = if (std.mem.eql(u8, name, mtp_chain.route_name)) 1 else if (std.mem.eql(u8, name, mtp_chain.gu_swiglu_name)) 2 else if (std.mem.eql(u8, name, mtp_chain.down_combine_name)) 3 else if (std.mem.eql(u8, name, mtp_chain.embed_indirect_name)) 4 else 99;
            return .{ .id = id, .live = dev.live_pipes };
        }
        pub fn deinit(p: Pipeline) void {
            p.live.* -= 1;
        }
        pub fn simdWidth(_: Pipeline) usize {
            return 32;
        }
        pub fn maxThreads(_: Pipeline) usize {
            return 1024;
        }
    };
    pub const Counts = struct { route: usize = 0, gu: usize = 0, down: usize = 0, embed: usize = 0, barriers: usize = 0 };
    pub const ComputeEncoder = struct {
        counts: *Counts,
        cur_pipe: *u32,
        status_buf: *?Buffer,
        status_off: *usize,
        inject_status: u32,
        pub fn setPipeline(e: ComputeEncoder, p: Pipeline) void {
            e.cur_pipe.* = p.id;
        }
        pub fn setBuffer(e: ComputeEncoder, b: Buffer, off: usize, slot: usize) void {
            const is_status = (e.cur_pipe.* == 1 and slot == 3) or (e.cur_pipe.* == 2 and slot == 4) or (e.cur_pipe.* == 3 and slot == 9) or (e.cur_pipe.* == 4 and slot == 7);
            if (is_status) {
                e.status_buf.* = b;
                e.status_off.* = off;
            }
        }
        pub fn setBytes(_: ComputeEncoder, _: []const u8, _: usize) void {}
        pub fn dispatchGroups(e: ComputeEncoder, _: Size, _: Size) void {
            switch (e.cur_pipe.*) {
                1 => e.counts.route += 1,
                2 => e.counts.gu += 1,
                3 => e.counts.down += 1,
                4 => e.counts.embed += 1,
                else => {},
            }
            if (e.inject_status != 0) if (e.status_buf.*) |sb| {
                const cur = std.mem.readInt(u32, sb.slice[e.status_off.*..][0..4], .little);
                std.mem.writeInt(u32, sb.slice[e.status_off.*..][0..4], cur | e.inject_status, .little);
            };
        }
        pub fn barrier(e: ComputeEncoder) void {
            e.counts.barriers += 1;
        }
    };
};

const LiveBackend = struct {
    pub const Metal = LiveChainMetal;
    pub const Buffer = LiveChainMetal.Buffer;
    device: LiveChainMetal.Device,
    held: usize = 0,
    allocs: usize = 0,
    fail_alloc: usize = 0,
    reads: usize = 0,
    read_bytes: usize = 0,
    writes: usize = 0,
    pub fn allocationBytes(n: usize) !u64 {
        return n;
    }
    pub fn allocate(b: *LiveBackend, n: usize) !Buffer {
        if (b.fail_alloc == b.allocs + 1) return error.PlantedAllocation;
        const out = try t.allocator.alignedAlloc(u8, .@"16", n);
        @memset(out, 0);
        b.held += n;
        b.allocs += 1;
        return .{ .slice = out };
    }
    pub fn upload(b: *LiveBackend, bytes: []const u8) !Buffer {
        const out = try b.allocate(bytes.len);
        @memcpy(out.slice, bytes);
        return out;
    }
    pub fn release(b: *LiveBackend, buf: Buffer) void {
        b.held -= buf.slice.len;
        t.allocator.free(buf.slice);
    }
    pub fn drain(_: *LiveBackend) !void {}
    pub fn zero(_: *LiveBackend, to: Buffer, off: usize, n: usize) !void {
        @memset(to.slice[off..][0..n], 0);
    }
    pub fn copy(_: *LiveBackend, to: Buffer, to_off: usize, from: Buffer, from_off: usize, n: usize) !void {
        @memcpy(to.slice[to_off..][0..n], from.slice[from_off..][0..n]);
    }
    pub fn read(b: *LiveBackend, from: Buffer, off: usize, out: []u8) !void {
        b.reads += 1;
        b.read_bytes += out.len;
        @memcpy(out, from.slice[off..][0..out.len]);
    }
    pub fn write(b: *LiveBackend, to: Buffer, off: usize, bytes: []const u8) !void {
        b.writes += 1;
        @memcpy(to.slice[off..][0..bytes.len], bytes);
    }
};

const LiveGpu = struct {
    pub const Metal = LiveChainMetal;
    pub const Storage = LiveBackend;
    pub const kind: @import("native_admission.zig").Backend = .metal;
    pub const projection_rows = @import("core").weight_only.max_rows;
    const Model = @import("model.zig").Model(LiveBackend);
    const Arena = @import("arena.zig").Arena(LiveBackend);
    const Tensor = Arena.Tensor;
    b: *LiveBackend,
    begins: usize = 0,
    submits: usize = 0,
    discards: usize = 0,
    argmax_calls: usize = 0,
    cur_pipe: u32 = 0,
    status_buf: ?LiveChainMetal.Buffer = null,
    status_off: usize = 0,
    counts: LiveChainMetal.Counts = .{},
    inject_status: u32 = 0,
    inject_token_oob_step: ?usize = null,
    pub fn deinitDrained(_: *LiveGpu) void {}
    pub fn begin(g: *LiveGpu) !void {
        g.begins += 1;
    }
    pub fn submit(g: *LiveGpu) !void {
        g.submits += 1;
    }
    pub fn discard(g: *LiveGpu) void {
        g.discards += 1;
    }
    pub fn encoder(g: *LiveGpu) !LiveChainMetal.ComputeEncoder {
        return .{ .counts = &g.counts, .cur_pipe = &g.cur_pipe, .status_buf = &g.status_buf, .status_off = &g.status_off, .inject_status = g.inject_status };
    }
    pub fn supportsFusedArgmax(_: *const LiveGpu, _: Model.Matrix) bool {
        return true;
    }
    pub fn projectArgmax(g: *LiveGpu, _: *Arena, _: Model.Matrix, _: Tensor, out_buf: LiveChainMetal.Buffer, out_off: usize) !void {
        const step = g.argmax_calls;
        g.argmax_calls += 1;
        const tok: u32 = if (g.inject_token_oob_step) |bad| (if (bad == step) 0xffff_ffff else @intCast((step + 3) % 16)) else @intCast((step + 3) % 16);
        std.mem.writeInt(u32, out_buf.slice[out_off..][0..4], tok, .little);
    }
    pub fn project(_: *LiveGpu, _: Model.Matrix, _: Tensor, y: Tensor) !void {
        @memset(y.buffer.slice[y.offset..][0..try y.bytes()], 0);
    }
    pub fn hcNorm(_: *LiveGpu, _: Model.Norm, _: Tensor, _: Tensor, y: Tensor, _: f32) !void {
        @memset(y.buffer.slice[y.offset..][0..try y.bytes()], 0);
    }
    pub fn hcActivation(_: *LiveGpu, _: Tensor, y: Tensor, _: usize, _: bool) !void {
        @memset(y.buffer.slice[y.offset..][0..try y.bytes()], 0);
    }
    pub fn hcMix(_: *LiveGpu, _: Tensor, _: Tensor, y: Tensor, _: Tensor) !void {
        @memset(y.buffer.slice[y.offset..][0..try y.bytes()], 0);
    }
    pub fn writeback(_: *LiveGpu, _: Tensor, _: Tensor, _: Tensor, _: Tensor) !void {}
    pub fn swiglu(_: *LiveGpu, _: Tensor, _: Tensor, y: Tensor) !void {
        @memset(y.buffer.slice[y.offset..][0..try y.bytes()], 0);
    }
    pub fn delta(_: *LiveGpu, _: Model.Linear, _: anytype, _: usize, _: Tensor, y: Tensor, _: Tensor) !void {
        @memset(y.buffer.slice[y.offset..][0..try y.bytes()], 0);
    }
    pub fn indexed(_: *LiveGpu, _: *Arena, _: Model.Indexed, _: anytype, _: usize, _: Tensor, y: Tensor) !void {
        @memset(y.buffer.slice[y.offset..][0..try y.bytes()], 0);
    }
    pub fn ple(_: *LiveGpu, _: *Arena, _: Model.Ple, _: anytype, _: usize, _: Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor) !void {}
    pub fn usesTfp6(_: std.mem.Allocator, _: std.Io, _: []const u8) bool {
        return true;
    }
    pub fn tfp6Bytes(_: anytype, _: std.mem.Allocator, _: std.Io, _: []const u8, _: *const cfg.Config, _: usize, _: *cfg.Problem) !usize {
        return 0;
    }
    pub fn loadTfp6(_: *LiveGpu, _: std.mem.Allocator, _: std.Io, _: []const u8, _: usize, _: usize, _: *cfg.Problem) !void {}
    pub fn sharedExpertForward(_: *LiveGpu, _: usize, _: Tensor, _: Tensor, out: Tensor) !void {
        @memset(out.buffer.slice[out.offset..][0..try out.bytes()], 0);
    }
    pub fn expertsForward(_: *LiveGpu, _: usize, _: Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor, y: Tensor) !void {
        @memset(y.buffer.slice[y.offset..][0..try y.bytes()], 0);
    }
};

const LiveLoader = struct {
    pub fn load(_: LiveLoader, _: std.mem.Allocator, b: *LiveBackend, _: *const cfg.Config, _: *cfg.Problem) !LiveGpu {
        return .{ .b = b };
    }
};

const LiveDrawer = struct {
    rows: usize = 16,
    pub const bytes = struct {
        pub fn measure(_: usize, _: usize) !usize {
            return 0;
        }
    };
    pub fn deinitDrained(_: *LiveDrawer) void {}
    pub fn draw(_: *LiveDrawer, _: anytype, _: usize, _: []const u64, _: ?L.Sampling, _: []const u32) !void {}
    pub fn read(_: *LiveDrawer, _: usize, out: []u32) !void {
        @memset(out, 0);
    }
};

test "Qwen4 live Metal mtp_drafter chain: 1-CB 0-sync 80-B drain, fault rejection, and errdefer cleanup" {
    const E = @import("engine.zig").Engine(LiveGpu);
    const A = @import("lanes_adapter.zig").Adapter(E, LiveDrawer, L);
    const M = @import("mtp_drafter.zig").Drafter(E, A, L);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const text = try @import("mtp_fixture.zig").native(arena.allocator(), "\"mtp_num_hidden_layers\": 1");
    var p: cfg.Problem = .{};
    var parsed = try cfg.parse(t.allocator, text, &p);
    defer parsed.deinit();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = text });
    try @import("reader_fixture.zig").writeRouted(tmp.dir, t.io, arena.allocator(), &parsed, true);
    const pack_path = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}", .{tmp.sub_path});

    var libs: usize = 0;
    var pipes_live: usize = 0;
    var b: LiveBackend = .{ .device = .{ .live_libs = &libs, .live_pipes = &pipes_live } };
    const e = try E.open(t.allocator, t.io, pack_path, &b, .{ .capacity = 64, .window = 8, .streams = 1, .budget = std.math.maxInt(u64) }, &p, LiveLoader{});
    defer {
        e.close() catch unreachable;
        std.debug.assert(b.held == 0 and pipes_live == 0 and libs == 0);
    }
    var drawer: LiveDrawer = .{};
    var adapter = try A.init(t.allocator, e, &drawer);
    defer adapter.deinitDrained();
    const head = try M.load(t.allocator, e, &adapter, 7, e.o.window, std.math.maxInt(u64), &p);
    defer head.deinitDrained();

    // Error-path cleanup: pipeline failure leaves 0 leaked libs, pipes, or device bytes.
    const held_before = b.held;
    b.device.fail_pipe = mtp_chain.embed_indirect_name;
    try t.expectError(error.MockPipeFail, head.enableGpuChain(std.math.maxInt(u64)));
    try t.expectEqual(@as(usize, 0), libs);
    try t.expectEqual(@as(usize, 0), pipes_live);
    try t.expectEqual(held_before, b.held);
    b.device.fail_pipe = null;

    try t.expectEqual(@as(usize, 0), pipes_live);
    const target = adapter.backend();
    const dv = head.drafter();
    try target.vtable.prepare_features.?(target.ptr, dv.vtable.taps(dv.ptr));
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6 };
    var stream = try L.Stream.init(t.allocator, .{ .id = "s", .prompt = &prompt, .max_new = 8, .drafts = true });
    defer stream.deinit(t.allocator);
    while (!try target.vtable.prefill_step.?(target.ptr, &stream, 0)) {}
    defer target.release(&stream);
    try dv.vtable.open(dv.ptr, &stream);

    for ([_]u32{ 1, 4, 7 }) |depth| {
        try head.lanes[0].state.reset();
        const feat = try target.features(&stream, dv.vtable.taps(dv.ptr), 0, 1);
        try dv.vtable.absorb(dv.ptr, &.{.{ .stream = &stream, .features = feat, .start = 0, .follow = &.{1}, .prompt = false, .propose = true }});
        e.gpu.begins = 0;
        e.gpu.submits = 0;
        e.gpu.argmax_calls = 0;
        e.gpu.counts = .{};
        b.reads = 0;
        b.read_bytes = 0;
        b.writes = 0;
        try dv.vtable.hold(dv.ptr, &.{.{ .stream = &stream, .pending = 1, .position = 6, .depth = depth }});
        // Recorded live-caller session counters: 1 CB, 0 intermediate syncs/uploads, 1 80-byte VerifyResult drain.
        try t.expectEqual(@as(usize, 4), pipes_live);
        try t.expectEqual(@as(usize, 1), e.gpu.begins);
        try t.expectEqual(@as(usize, 1), e.gpu.submits);
        try t.expectEqual(@as(usize, 1), b.reads);
        try t.expectEqual(@as(usize, 80), b.read_bytes);
        try t.expectEqual(@as(usize, 0), b.writes);
        try t.expectEqual(@as(usize, depth), e.gpu.argmax_calls);
        try t.expectEqual(@as(usize, depth - 1), e.gpu.counts.embed);
        try t.expectEqual(@as(usize, depth - 1), e.gpu.counts.route);
        try t.expectEqual(@as(usize, depth - 1), e.gpu.counts.gu);
        try t.expectEqual(@as(usize, depth - 1), e.gpu.counts.down);
        var out_toks: [7]u32 = undefined;
        try dv.vtable.held(dv.ptr, &.{&stream}, &.{out_toks[0..depth]});
        for (0..depth) |j| try t.expectEqual(@as(u32, @intCast((j + 3) % 16)), out_toks[j]);
    }

    // Live atomic fault status rejection through Drafter.hold poisons the lane and returns the named error.
    for ([_]struct { bit: u32, err: anyerror }{
        .{ .bit = mtp_chain.fault_token_oob, .err = error.MtpTokenOutOfBounds },
        .{ .bit = mtp_chain.fault_expert_oob, .err = error.MtpExpertIndexOutOfBounds },
        .{ .bit = mtp_chain.fault_nonfinite, .err = error.MtpNonFiniteValue },
        .{ .bit = mtp_chain.fault_bad_shape, .err = error.MtpInvalidShape },
    }) |fcase| {
        try head.lanes[0].state.reset();
        const feat = try target.features(&stream, dv.vtable.taps(dv.ptr), 0, 1);
        try dv.vtable.absorb(dv.ptr, &.{.{ .stream = &stream, .features = feat, .start = 0, .follow = &.{1}, .prompt = false, .propose = true }});
        e.gpu.inject_status = fcase.bit;
        e.gpu.argmax_calls = 0;
        try t.expectError(fcase.err, dv.vtable.hold(dv.ptr, &.{.{ .stream = &stream, .pending = 1, .position = 6, .depth = 4 }}));
        e.gpu.inject_status = 0;
        try t.expect(!head.lanes[0].absorbed);
        try t.expectEqual(@as(u32, 0), head.lanes[0].count);
    }

    // OOB token returned in VerifyResult with status==0 is still rejected fail-closed and poisons the lane.
    try head.lanes[0].state.reset();
    const feat_oob = try target.features(&stream, dv.vtable.taps(dv.ptr), 0, 1);
    try dv.vtable.absorb(dv.ptr, &.{.{ .stream = &stream, .features = feat_oob, .start = 0, .follow = &.{1}, .prompt = false, .propose = true }});
    e.gpu.inject_token_oob_step = 2;
    e.gpu.argmax_calls = 0;
    try t.expectError(error.MtpTokenOutOfBounds, dv.vtable.hold(dv.ptr, &.{.{ .stream = &stream, .pending = 1, .position = 6, .depth = 4 }}));
    e.gpu.inject_token_oob_step = null;
    try t.expect(!head.lanes[0].absorbed);
    try t.expectEqual(@as(u32, 0), head.lanes[0].count);
}
