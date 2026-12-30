//! The real TFP6 owner reads process settings and validates a synthetic shard before recording its launches.
const std = @import("std");
const t = std.testing;
const sys = @import("sys");
const storage = @import("recording");
const cfg = @import("src/families/qwen4/config.zig");
const format = @import("core").tfq6_format;
const runtime = @import("src/families/qwen4/metal_tfq6.zig");
const tight_name = "TF_QWEN4_TFP6_TIGHT_TILES";
const blocks_name = "TF_QWEN4_EXPERT_BLOCKS";
const check_name = "TF_QWEN4_EXPERT_BLOCKS_CHECK";
var operations: std.crypto.hash.sha2.Sha256 = undefined;

fn op(tag: u8, index: usize) void {
    operations.update(&.{tag});
    operations.update(std.mem.asBytes(&index));
}

const M = struct {
    pub const Buffer = storage.Buffer;
    pub const Size = storage.Size;
    pub const types = storage.types;
    pub const ResourceOptions = storage.ResourceOptions;
    pub const Queue = struct { id: storage.objc.Id };
    pub const CommandSession = Session;
    pub const objc = struct {
        pub const Id = storage.objc.Id;
        pub fn msg(comptime R: type, id: Id, comptime selector: [:0]const u8, _: anytype) R {
            std.debug.assert(R == Id and std.mem.eql(u8, selector, "device"));
            return id;
        }
    };
    pub const Device = struct {
        inner: storage.Device,
        id: storage.objc.Id,
        tensor_units: bool,
        pub fn tensorUnits(d: Device) bool {
            return d.tensor_units;
        }
        pub fn buffer(d: Device, n: usize, options: usize) !Buffer {
            return d.inner.buffer(n, options);
        }
        pub fn bufferNoCopy(d: Device, ptr: *anyopaque, n: usize, options: usize) !Buffer {
            return d.inner.bufferNoCopy(ptr, n, options);
        }
    };
    pub const CompileOptions = struct {
        language: usize = 0,
        pub fn mlx() @This() {
            return .{ .language = types.languageVersion(4, 0) };
        }
    };
    pub const Library = struct {
        pub fn fromSource(_: Device, _: []const u8, _: CompileOptions) !Library {
            return .{};
        }
        pub const fromSourceNoLog = fromSource;
        pub fn deinit(_: Library) void {}
    };
    pub const Pipeline = struct {
        id: storage.objc.Id,
        pub fn init(_: Device, _: Library, name: []const u8, _: bool) !Pipeline {
            const names = [_][]const u8{ "tfq6_moe_bucket_tokens", "q4_tfq6_shared_tiles", "tfq6_moe_gu_swiglu_batched_a8", "tfq6_moe_down_batched_a8_bf16", "q4_route", "q4_mix", "q4_route_group", "tfq6_block_quant", "tfq6_block_dot", "tfq6_block_gate_up", "tfq6_block_down", "q4_check_keep", "q4_check_count" };
            for (names, 0..) |known, i| if (std.mem.eql(u8, name, known)) return .{ .id = @ptrFromInt(i + 1) };
            return error.UnknownRecordingPipeline;
        }
        pub const initOptional = init;
        pub fn maxThreads(_: Pipeline) usize {
            return 1024;
        }
        pub fn simdWidth(_: Pipeline) usize {
            return 32;
        }
        pub fn deinit(_: Pipeline) void {}
    };
    pub const ComputeEncoder = struct {
        inner: storage.ComputeEncoder,
        pub fn setPipeline(e: @This(), p: Pipeline) void {
            op('p', 0);
            e.inner.setPipeline(.{ .id = p.id });
        }
        pub fn setBuffer(e: @This(), b: Buffer, at: usize, index: usize) void {
            op('b', index);
            e.inner.setBuffer(b, at, index);
        }
        pub fn setBytes(e: @This(), bytes: []const u8, index: usize) void {
            op('v', index);
            e.inner.setBytes(bytes, index);
        }
        pub fn dispatchGroups(e: @This(), grid: Size, threads: Size) void {
            op('g', 0);
            e.inner.dispatchGroups(grid, threads);
        }
        pub fn dispatchThreads(e: @This(), grid: Size, threads: Size) void {
            op('t', 0);
            e.inner.dispatchThreads(grid, threads);
        }
        pub fn barrier(e: @This()) void {
            op('f', 0);
            e.inner.barrier();
        }
    };
};
const Ex = runtime.Experts(M);
const Backend = @import("src/families/qwen4/metal_storage.zig").Backend(M);
const Tensor = @import("src/families/qwen4/arena.zig").Arena(struct {
    pub const Buffer = M.Buffer;
}).Tensor;
const Session = struct {
    record: *storage.Record,
    queue: M.Queue,
    pub fn encoder(s: *@This()) !M.ComputeEncoder {
        op('e', 0);
        return .{ .inner = .{ .record = s.record } };
    }
};
const Trace = struct { passes: [8]storage.Pass, operations: [32]u8 };

const Environment = struct {
    name: [:0]const u8,
    saved: ?[:0]u8,
    fn keep(name: [:0]const u8) !Environment {
        return .{ .name = name, .saved = if (sys.environment.rawText(name)) |v| try t.allocator.dupeSentinel(u8, v, 0) else null };
    }
    fn set(e: Environment, value: ?[:0]const u8) !void {
        try t.expectEqual(@as(c_int, 0), if (value) |v| sys.env.setenv(e.name, v, 1) else sys.env.unsetenv(e.name));
    }
    fn restore(e: Environment) void {
        if (e.saved) |v| {
            _ = sys.env.setenv(e.name, v, 1);
            t.allocator.free(v);
        } else _ = sys.env.unsetenv(e.name);
    }
};

fn shard() ![]u8 {
    const count = 257 * 3;
    const scales: usize = @intCast(format.alignUp16k(64 + count * @sizeOf(format.Tfp6TensorMeta)));
    const vectors = scales + format.align_16k;
    const words = vectors + format.align_16k;
    const wc = try format.tensorU32Words(128, 128, 6);
    const bytes = try t.allocator.alloc(u8, @intCast(format.alignUp16k(words + wc * 4)));
    errdefer t.allocator.free(bytes);
    @memset(bytes, 0);
    const header: format.Tfp6Header = .{ .magic = format.magic_tfp6, .version = format.format_version, .num_tensors = count, .flags = format.flag_a8_hadamard, .off_meta = 64, .off_scales = scales, .off_su_sv = vectors, .off_weights = words, .total_scale_halfs = 1, .total_weight_words = wc };
    @memcpy(bytes[0..64], std.mem.asBytes(&header));
    const hash = std.hash.XxHash64.hash(0, bytes[words..][0..@intCast(wc * 4)]);
    const metas = std.mem.bytesAsSlice(format.Tfp6TensorMeta, bytes[64..][0 .. count * @sizeOf(format.Tfp6TensorMeta)]);
    for (metas, 0..) |*m, i| {
        const suffix = ([_][]const u8{ "gate", "up", "down" })[i % 3];
        _ = if (i < 256 * 3) try std.fmt.bufPrint(&m.name, "e{d:0>3}.{s}", .{ i / 3, suffix }) else try std.fmt.bufPrint(&m.name, "shared.{s}", .{suffix});
        m.r = 128;
        m.c = 128;
        m.rate_x2 = 6;
        m.flags = format.flag_a8_hadamard | format.flag_has_su | format.flag_has_sv;
        m.sv_off = 128;
        m.word_count = wc;
        m.weight_xxh64 = hash;
    }
    _ = try format.validateTfp6Shard(bytes);
    return bytes;
}

fn tensor(r: *storage.Record, rows: usize, width: usize, kind: @import("src/families/qwen4/arena.zig").Kind) !Tensor {
    const bytes = rows * width * kind.bytes();
    return .{ .buffer = try r.device().buffer(bytes + 64, 0), .offset = 64, .rows = rows, .width = width, .kind = kind, .allocation_bytes = bytes };
}

fn emit(r: *storage.Record, ex: *Ex, rows: usize) !Trace {
    operations = .init(.{});
    var session: Session = .{ .record = r, .queue = .{ .id = @ptrCast(r) } };
    var g = struct {
        c: struct { hidden: usize = 128, intermediate: usize = 128 } = .{},
        backend: struct { commands: ?*Session },
    }{ .backend = .{ .commands = &session } };
    const x = try tensor(r, rows, 128, .bf16);
    const logits = try tensor(r, rows, 256, .bf16);
    const gate = try tensor(r, rows, 1, .bf16);
    const shared = try tensor(r, rows, 128, .bf16);
    const shared_act = try tensor(r, rows, 128, .bf16);
    const picks = try tensor(r, rows, 8, .i32);
    const weights = try tensor(r, rows, 8, .bf16);
    const acts = try tensor(r, rows, 8 * 128, .bf16);
    const expert_out = try tensor(r, rows, 8 * 128, .bf16);
    const y = try tensor(r, rows, 128, .bf16);
    r.pass_count = 0;
    try ex.shared(&g, 0, x, shared_act, shared);
    try ex.forward(&g, 0, x, logits, gate, shared, picks, weights, acts, expert_out, y);
    try t.expectEqual(@as(usize, 8), r.pass_count);
    var trace: Trace = .{ .passes = r.passes[0..8].*, .operations = operations.finalResult() };
    for (&trace.passes) |*pass| {
        pass.output = null;
        for (&pass.buffers) |*b| if (b.buffer) |buf| {
            b.id = for (r.allocations.items, 0..) |allocation, i| {
                if (allocation == buf.id) break i + 1;
            } else unreachable;
            b.offset = buf.length();
            b.buffer = null;
        };
    }
    return trace;
}

test "Qwen4 TFP6 load: real settings reach the owner and only empty projection groups disappear" {
    const tight = try Environment.keep(tight_name);
    defer tight.restore();
    const blocks = try Environment.keep(blocks_name);
    defer blocks.restore();
    const check = try Environment.keep(check_name);
    defer check.restore();
    try check.set(null);
    const bytes = try shard();
    defer t.allocator.free(bytes);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L00.tffp6", .data = bytes });
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("src/families/qwen4/fixtures/tfq-v2b-config.json"), &problem);
    defer c.deinit();
    c.layers = 1;
    c.hidden = 128;
    c.intermediate = 128;
    for ([_]bool{ false, true }) |tensor_units| for ([_]bool{ false, true }) |expert_blocks| {
        try blocks.set(if (expert_blocks) "1" else "0");
        for ([_]usize{ 1, 2, 4, 8, 16, 17, 32, 128 }) |rows| {
            var baseline: Trace = undefined;
            for ([_]?[:0]const u8{ null, "0", "1" }, 0..) |raw, index| {
                try tight.set(raw);
                var r: storage.Record = .{ .gpa = t.allocator, .record_passes = true };
                defer r.deinit();
                var backend: Backend = .{ .device = .{ .inner = r.device(), .id = @ptrCast(&r), .tensor_units = tensor_units }, .queue = .{ .id = @ptrCast(&r) } };
                var gpu = .{ .c = &c, .backend = &backend };
                if (expert_blocks and !tensor_units) {
                    try t.expectError(error.InvalidEnvironment, Ex.load(t.allocator, t.io, dir, &gpu, rows, 1 << 24, &problem));
                    continue;
                }
                var ex = try Ex.load(t.allocator, t.io, dir, &gpu, rows, 1 << 24, &problem);
                defer ex.deinit();
                const expected = index == 2 and !expert_blocks;
                try t.expectEqual(expected, ex.tight_tiles);
                try t.expectEqual(@as(usize, 1), ex.layers.len);
                try t.expectEqual(expert_blocks, ex.blocks != null);
                try t.expect(ex.route_group == null);
                if (ex.blocks != null) continue;
                const trace = try emit(&r, &ex, rows);
                const route = trace.passes[3];
                try t.expect(route.direct);
                try t.expectEqual(@as(usize, 32), route.threads.width);
                try t.expectEqual(rows * 32, route.grid.width);
                const capacity = (rows * 8 + 15) / 16 + 256;
                const groups = if (expected and rows <= 16) rows * 8 else capacity;
                for ([_]usize{ 5, 6 }) |i| try t.expectEqual(groups, trace.passes[i].grid.width);
                if (index == 0) baseline = trace;
                var changed = baseline;
                for ([_]usize{ 5, 6 }) |i| changed.passes[i].grid.width = groups;
                try t.expectEqualDeep(changed, trace);
            }
        }
    };
}
