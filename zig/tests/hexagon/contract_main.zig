//! Gemma embedding scale on Hexagon: both variants use the same DSP, input words and scale.
const std = @import("std");
const contract = @import("core").contract;
const gates = contract.gates;
const spec = contract.spec;
const rows = @import("checkpoint_rows.zig");
const rms = @import("rms_fixture.zig");
const qproj = @import("qproj_fixture.zig");
const kv_cache = @import("kv_cache_fixture.zig");
const qk_rope = @import("qk_rope_fixture.zig");
const swiglu = @import("swiglu_fixture.zig");
const gqa_attn = @import("gqa_attn_fixture.zig");
const Checkpoint = @import("gemma_gguf").Checkpoint;
const embeddings = @import("gemma_embeddings");

const Variant = enum(c_int) { serial, grouped };
const Fault = enum(c_int) { none, tail_bit, drop_nan, guard };
const Apply = *const fn (u64, [*]const f32, [*]f32, c_int, f32, Variant, Fault) callconv(.c) c_int;
const integrity_failure = 0x54460003;

const served = [_]spec.Shape{
    .{ .rows = 1, .n = 256, .k = 1 },
    .{ .rows = 1, .n = 2560, .k = 1 },
    .{ .rows = 2, .n = 2560, .k = 1 },
};
const capacity = 5120;
const canary: u32 = 0x7fa55aa5;

const Buffers = struct {
    src: [capacity]f32 = undefined,
    dst: [capacity + 2]f32 = undefined,
    serial: [capacity]f32 = undefined,
    len: usize = 0,
    dsp_intact: bool = true,

    pub fn inputBytes(b: *Buffers) []const u8 {
        return std.mem.sliceAsBytes(b.src[0..b.len]);
    }
    pub fn outputBytes(b: *Buffers) []const u8 {
        return std.mem.sliceAsBytes(b.dst[1..][0..b.len]);
    }
    pub fn intact(b: *Buffers) bool {
        return b.dsp_intact and @as(u32, @bitCast(b.dst[0])) == canary and
            @as(u32, @bitCast(b.dst[b.len + 1])) == canary;
    }
    pub fn overlap(b: *Buffers) bool {
        const input = b.inputBytes();
        const output = b.outputBytes();
        return @intFromPtr(input.ptr) < @intFromPtr(output.ptr) + output.len and
            @intFromPtr(output.ptr) < @intFromPtr(input.ptr) + input.len;
    }
};

const Probe = struct {
    rig: *Buffers,
    apply: Apply,
    handle: u64,
    variant: Variant,
    fault: Fault = .none,
    scale: f32 = 0,

    pub fn prepare(p: *Probe, shape: spec.Shape, fill: gates.Fill, seed: u64) !bool {
        const b = p.rig;
        if (shape.rows == 0 or shape.n == 0 or shape.k != 1 or shape.rows > capacity / shape.n) return false;
        b.len = shape.rows * shape.n;
        b.dsp_intact = true;
        @memset(b.dst[0 .. b.len + 2], @as(f32, @bitCast(canary)));
        // Gemma 4 rounds sqrt(hidden_size) to bf16 before scaling embeddings.
        p.scale = if (shape.n == 256) 16 else 50.5;
        var rng = std.Random.DefaultPrng.init(seed);
        const random = rng.random();
        for (b.src[0..b.len]) |*v| v.* = random.float(f32) * 2 - 1;
        b.src[b.len - 1] = -0.0;
        if (fill == .nonfinite) {
            b.src[0] = std.math.nan(f32);
            b.src[1] = std.math.inf(f32);
            b.src[2] = -std.math.inf(f32);
        }
        return true;
    }
    pub fn count(p: *Probe) usize {
        return p.rig.len;
    }
    fn dispatch(p: *Probe, variant: Variant, fault: Fault, dst: [*]f32) !void {
        const b = p.rig;
        const status = p.apply(p.handle, &b.src, dst, @intCast(b.len), p.scale, variant, fault);
        if (status == integrity_failure and fault == .guard) {
            b.dsp_intact = false;
            return;
        }
        if (status != 0) {
            std.debug.print("Hexagon RPC returned 0x{x}\n", .{@as(u32, @bitCast(status))});
            return error.DeviceCallFailed;
        }
    }
    pub fn run(p: *Probe) !void {
        try p.dispatch(p.variant, p.fault, p.rig.dst[1..].ptr);
    }
    pub fn replaced(p: *Probe) ![]const u8 {
        try p.dispatch(.serial, .none, &p.rig.serial);
        return std.mem.sliceAsBytes(p.rig.serial[0..p.rig.len]);
    }
    pub fn reference(p: *Probe, want: []f64, magnitude: []f64) !void {
        for (p.rig.src[0..p.rig.len], want, magnitude) |x, *w, *m| {
            w.* = @as(f64, x) * @as(f64, p.scale);
            m.* = @abs(w.*);
        }
    }
    fn depth(_: spec.Shape) usize {
        return 1;
    }
    const vtable = gates.hooks(Probe);

    fn kernel(p: *Probe, name: []const u8, control: ?spec.Gate) gates.Kernel {
        return .{
            .spec = .{
                .name = name,
                .accum = .none,
                .depth = depth,
                .out = .f32,
                .served = &served,
                .tiles = .{ .{}, .{ .size = 4 }, .{} },
                .replaces = if (p.variant == .grouped) "hexagon_scale_serial" else null,
            },
            .ctx = p,
            .vt = &vtable,
            .input_group = "gemma4_embedding_scale",
            .control = control,
        };
    }
};

pub fn main(init: std.process.Init) !u8 {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const model = args.len >= 5 and std.mem.eql(u8, args[2], "--embedding-rows");
    const norm = args.len == 9 and std.mem.eql(u8, args[2], "--rms");
    const project = if (args.len == 9) qproj.Mode.parse(args[2]) else null;
    const prepare_qk = args.len == 11 and std.mem.eql(u8, args[2], "--qk-rope");
    const check_cache = args.len == 7 and std.mem.eql(u8, args[2], "--kv-cache");
    const check_swiglu = args.len == 8 and std.mem.eql(u8, args[2], "--swiglu");
    const check_attn = args.len == 10 and std.mem.eql(u8, args[2], "--gqa-attn");
    if (args.len != 2 and !model and !norm and project == null and !prepare_qk and !check_cache and
        !check_swiglu and !check_attn)
    {
        std.debug.print(
            \\usage: tf-hexagon-contract PROVIDER [--embedding-rows CHECKPOINT TOKEN_ID ...
            \\    | --rms INPUT WEIGHTS ROWS VARIANT REPEATS OUTPUT
            \\    | --qproj INPUT WEIGHTS ROWS VARIANT REPEATS OUTPUT
            \\    | --kvproj INPUT WEIGHTS ROWS VARIANT REPEATS OUTPUT
            \\    | --qk-rope INPUT WEIGHTS HEADS FIRST_POSITION ROWS VARIANT REPEATS OUTPUT
            \\    | --kv-cache ROTATED_KEYS PROJECTED_VALUES VARIANT OUTPUT
            \\    | --swiglu GATE UP VARIANT REPEATS OUTPUT
            \\    | --gqa-attn QUERY KEYS VALUES ROWS VARIANT REPEATS OUTPUT]
            \\
        , .{});
        return 2;
    }
    var checkpoint: ?Checkpoint = null;
    defer if (checkpoint) |*f| f.close(init.io);
    var ids: []const u32 = &.{};
    var tables: [2]embeddings.Table = undefined;
    if (model) {
        var err = std.Io.File.stderr().writerStreaming(init.io, &.{});
        checkpoint = try Checkpoint.open(init.gpa, init.io, args[3], &err.interface) orelse return 2;
        tables = try embeddings.tables(checkpoint.?.document());
        ids = try rows.tokenIds(init.arena.allocator(), tables, args[4..]);
    }
    var fixture = if (norm) try rms.Fixture.load(init.arena.allocator(), init.io, args[3..]) else null;
    var projection = if (project) |mode| try qproj.Fixture.load(init.arena.allocator(), init.io, mode, args[3..]) else null;
    var query_key = if (prepare_qk) try qk_rope.Fixture.load(init.arena.allocator(), init.io, args[3..]) else null;
    var cache = if (check_cache) try kv_cache.Fixture.load(init.arena.allocator(), init.io, args[3..]) else null;
    var gate_up = if (check_swiglu) try swiglu.Fixture.load(init.arena.allocator(), init.io, args[3..]) else null;
    var attention = if (check_attn) try gqa_attn.Fixture.load(init.arena.allocator(), init.io, args[3..]) else null;
    var lib = try std.DynLib.open(args[1]);
    defer lib.close();
    const open = lib.lookup(*const fn (*u64) callconv(.c) c_int, "tf_scale_open") orelse return error.MissingOpen;
    const apply = if (!norm and project == null and !prepare_qk and !check_cache and !check_swiglu and !check_attn) lib.lookup(Apply, "tf_scale_contract_run") orelse return error.MissingRun else null;
    const apply_rms = if (norm) lib.lookup(rms.Apply, "tf_rms_contract_run") orelse return error.MissingRmsRun else null;
    const apply_qproj = if (project) |mode| try mode.lookup(&lib) else null;
    const apply_qk = if (prepare_qk) lib.lookup(qk_rope.Apply, "tf_qk_rope_contract_run") orelse return error.MissingQkRopeRun else null;
    const apply_cache = if (check_cache) lib.lookup(kv_cache.Apply, "tf_kv_cache_contract_run") orelse return error.MissingKvCacheRun else null;
    const apply_swiglu = if (check_swiglu) lib.lookup(swiglu.Apply, "tf_swiglu_contract_run") orelse return error.MissingSwigluRun else null;
    const apply_attn = if (check_attn) lib.lookup(gqa_attn.Apply, "tf_gqa_attn_contract_run") orelse return error.MissingGqaAttnRun else null;
    const close = lib.lookup(*const fn (u64) callconv(.c) c_int, "tf_scale_close") orelse return error.MissingClose;
    var handle: u64 = undefined;
    const status = open(&handle);
    if (status != 0) {
        std.debug.print("Hexagon open returned 0x{x}\n", .{@as(u32, @bitCast(status))});
        return error.DeviceOpenFailed;
    }
    const result = if (fixture) |*f|
        f.run(handle, apply_rms.?)
    else if (projection) |*f|
        f.run(handle, apply_qproj.?)
    else if (query_key) |*f|
        f.run(handle, apply_qk.?)
    else if (cache) |*f|
        f.run(handle, apply_cache.?)
    else if (gate_up) |*f|
        f.run(handle, apply_swiglu.?)
    else if (attention) |*f|
        f.run(handle, apply_attn.?)
    else if (model)
        rows.run(init.gpa, init.io, tables, ids, handle, apply.?)
    else
        runContract(init.gpa, handle, apply.?);
    const closed = close(handle);
    const verdict = try result;
    if (closed != 0) return error.DeviceCloseFailed;
    if (fixture) |*f| try f.save(init.io);
    if (projection) |*f| try f.save(init.io);
    if (query_key) |*f| try f.save(init.io);
    if (cache) |*f| try f.save(init.io);
    if (gate_up) |*f| try f.save(init.io);
    if (attention) |*f| try f.save(init.io);
    return verdict;
}

fn runContract(a: std.mem.Allocator, handle: u64, apply: Apply) !u8 {
    var buffers: Buffers = .{};
    var serial: Probe = .{ .rig = &buffers, .apply = apply, .handle = handle, .variant = .serial };
    var grouped = serial;
    grouped.variant = .grouped;
    var tail = grouped;
    tail.fault = .tail_bit;
    var bad_nan = grouped;
    bad_nan.fault = .drop_nan;
    var guard = grouped;
    guard.fault = .guard;
    const kernels = [_]gates.Kernel{
        serial.kernel("hexagon_scale_serial", null),
        grouped.kernel("hexagon_scale_grouped", null),
        bad_nan.kernel("hexagon_scale_drop_nan", .nonfinite),
        guard.kernel("hexagon_scale_guard_write", .repeat),
        tail.kernel("hexagon_scale_tail_bit", .shapes),
    };
    var tally: gates.Tally = .{};
    try gates.runAll(a, &kernels, 5275, &tally);
    if (!@import("builtin").is_test) std.debug.print("SUMMARY Hexagon scale: {d}/{d} kernel registrations passed, {d}/{d} planted faults caught\n", .{
        tally.passed, tally.kernels, tally.caught, tally.controls,
    });
    return if (tally.problems() == 0) 0 else 1;
}

extern fn tf_scale_contract_call(input: [*]const f32, output: [*]f32, count: c_int, scale: f32, variant: Variant, fault: Fault) c_int;

fn hostApply(_: u64, src: [*]const f32, dst: [*]f32, n: c_int, scale: f32, variant: Variant, fault: Fault) callconv(.c) c_int {
    return tf_scale_contract_call(src, dst, n, scale, variant, fault);
}

fn hostIgnoresFaults(h: u64, src: [*]const f32, dst: [*]f32, n: c_int, scale: f32, variant: Variant, _: Fault) callconv(.c) c_int {
    return hostApply(h, src, dst, n, scale, variant, .none);
}

test "Hexagon scale gates catch each fault and reject a run that misses them" {
    const previous = gates.quiet;
    gates.quiet = true;
    defer gates.quiet = previous;
    try std.testing.expectEqual(@as(u8, 0), try runContract(std.testing.allocator, 0, hostApply));
    try std.testing.expectEqual(@as(u8, 1), try runContract(std.testing.allocator, 0, hostIgnoresFaults));
}

test {
    _ = rows;
    _ = rms;
    _ = qproj;
    _ = qk_rope;
    _ = swiglu;
    _ = gqa_attn;
}
