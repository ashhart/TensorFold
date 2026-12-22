//! The real FITQ kit owner through late startup failures, and the storage plan admission and Kit.init share.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const Kit = @import("cuda_fitq_weights.zig").Kit;
const storage = @import("cuda_fitq_storage.zig");
const host_embed = @import("cuda_host_embed.zig");
const tail = @import("cuda_engine_tail.zig");
const t = std.testing;
const fq = cuda.fitq;
const Record = core.fitq.Record;

const Fake = struct {
    var phase: usize = 0;
    var device: usize = 0;
    var host: usize = 0;
    var host_calls: usize = 0;
    var unloaded: usize = 0;
    var next: u64 = 0x10000;
    fn alloc(out: *u64, _: usize) callconv(.c) cuda.abi.Result {
        if (phase == 1) return cuda.abi.error_not_ready;
        next += 0x10000;
        out.* = next;
        device += 1;
        return 0;
    }
    fn free(_: u64) callconv(.c) cuda.abi.Result {
        device -= 1;
        return 0;
    }
    fn hostAlloc(out: *?*anyopaque, _: usize, _: c_uint) callconv(.c) cuda.abi.Result {
        host_calls += 1;
        if (phase == 2 or (phase == 3 and host_calls == 2)) return cuda.abi.error_not_ready;
        next += 0x10000;
        out.* = @ptrFromInt(next);
        host += 1;
        return 0;
    }
    fn hostFree(_: ?*anyopaque) callconv(.c) cuda.abi.Result {
        host -= 1;
        return 0;
    }
    fn unload(_: cuda.abi.Module) callconv(.c) cuda.abi.Result {
        unloaded += 1;
        return 0;
    }
    fn wait(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return if (phase == 4) cuda.abi.error_not_ready else 0;
    }
};

const Engine = struct {
    gpa: std.mem.Allocator = t.allocator,
    d: *cuda.Driver,
    kit: ?*@import("cuda_exl3_weights.zig").Kit = null,
    fitq: ?*Kit,
    stream: cuda.Stream,
    g: struct { vocab: usize = 8 } = .{},
    verify_rows: usize = 2,
    tables: cuda.DeviceBuffer = undefined,
    staged: cuda.HostBuffer = undefined,
    host_logits: cuda.HostBuffer = undefined,
    pub fn finishWarm(_: *@This(), _: std.Io, _: i96) !void {
        return error.InjectedWarmFailure;
    }
    pub fn stateEntries(_: *const @This()) usize {
        return 0; // the tables' state entries (#2620): none in this fixture
    }
};

/// A loaded kit as Kit.init leaves it: six modules, the packed buffer and the dense kit's work buffer.
fn loadedKit(d: *cuda.Driver) !*Kit {
    const k = try t.allocator.create(Kit);
    const module: cuda.Module = .{ .d = d, .handle = @ptrFromInt(16) };
    k.* = .{ .kernels = undefined, .dense = .{ .gpa = t.allocator, .d = d, .cap = 16 }, .buf = try cuda.DeviceBuffer.alloc(d, 512), .b16 = undefined, .cap = 16 };
    k.dense.work = try cuda.DeviceBuffer.alloc(d, 256);
    inline for (.{ "load_mod", "rot_mod", "dec_mod", "pre_mod" }) |name| @field(k.kernels, name) = module;
    k.kernels.fused.mod = module;
    k.kernels.p5k.rfk.sk = null;
    k.b16.mod = module;
    return k;
}

test "FITQ late init: table, pinned, logits, wait and warm failures release the real kit once" {
    for (1..6) |phase| {
        var d: cuda.Driver = undefined;
        d.api.cuMemAlloc_v2 = Fake.alloc;
        d.api.cuMemFree_v2 = Fake.free;
        d.api.cuMemHostAlloc = Fake.hostAlloc;
        d.api.cuMemFreeHost = Fake.hostFree;
        d.api.cuModuleUnload = Fake.unload;
        d.api.cuStreamSynchronize = Fake.wait;
        Fake.phase = 0;
        Fake.host_calls = 0;
        Fake.unloaded = 0;
        const k = try loadedKit(&d);
        var e: Engine = .{ .d = &d, .fitq = k, .stream = .{ .d = &d, .handle = null } };
        Fake.phase = phase;
        if (tail.finish(&e, t.io, 0)) |_| return error.ExpectedLateFailure else |_| {}
        const released = Fake.unloaded;
        // Rescue the kit before asserting, so a run without the owner does not leak its own fixture.
        if (released == 0) k.deinit(t.allocator);
        try t.expectEqual(@as(usize, 6), released);
        try t.expect(e.fitq == null);
        // The constructor's outer guard runs next on the same failure and must not release it again.
        tail.releaseFitq(&e);
        try t.expectEqual(@as(usize, 6), Fake.unloaded);
        try t.expectEqual(@as(usize, 0), Fake.device);
        try t.expectEqual(@as(usize, 0), Fake.host);
    }
}

test "FITQ late init: the constructor guard alone releases a kit loaded before a looped adapter failure" {
    var d: cuda.Driver = undefined;
    d.api.cuMemAlloc_v2 = Fake.alloc;
    d.api.cuMemFree_v2 = Fake.free;
    d.api.cuModuleUnload = Fake.unload;
    Fake.phase = 0;
    Fake.unloaded = 0;
    var e: Engine = .{ .d = &d, .fitq = try loadedKit(&d), .stream = .{ .d = &d, .handle = null } };
    tail.releaseFitq(&e);
    try t.expectEqual(@as(usize, 6), Fake.unloaded);
    try t.expectEqual(@as(usize, 0), Fake.device);
    try t.expect(e.fitq == null);
}

fn shape(n: usize, k: usize) @FieldType(Record, "shape") {
    var s: @FieldType(Record, "shape") = @splat(0);
    s[0] = n;
    s[1] = k;
    return s;
}

var bytes: [1 << 19]u8 = @splat(7);

fn matrix(name: []const u8, code: ?core.fitq.Code, n: usize, k: usize, rot_out: usize) Record {
    const kind: core.fitq.Kind = if (code == null) .plain8 else .@"packed";
    var r: Record = .{ .name = name, .kind = kind, .layer = 0, .role = "", .rank = 2, .shape = shape(n, k), .code = code, .rot_in = 256, .rot_out = rot_out };
    r.parts.s_row = bytes[0 .. 4 * n];
    if (rot_out > 1) r.parts.out_signs = bytes[0 .. n / 8];
    if (code == null) r.parts.u8 = bytes[0 .. n * k] else r.parts.streams = bytes[0 .. n * k / 2];
    return r;
}

/// Served packed (u4v and not), plain8, signs, plus a drafting-block and an exact record the kit skips.
fn records() [6]Record {
    var signs: Record = .{ .name = "model.layers.0.signs", .kind = .signs, .layer = 0, .role = "", .rank = 1, .shape = shape(512, 0) };
    signs.parts.bits = bytes[0..512];
    const exact: Record = .{ .name = "model.norm.weight", .kind = .exact, .layer = 0, .role = "", .rank = 1, .shape = shape(512, 0) };
    return .{
        matrix("model.layers.0.mlp.down_proj.weight", .t4, 256, 512, 2),
        matrix("model.layers.0.mlp.gate_proj.weight", .t3, 512, 256, 1),
        matrix("lm_head.weight", null, 128, 256, 1),
        matrix("mtp.layers.0.mlp.up_proj.weight", .t4, 1024, 512, 1),
        signs,
        exact,
    };
}

fn up(n: usize, a: usize) usize {
    return (n + a - 1) / a * a;
}

test "FITQ storage: the plan charges every served matrix, scale, sign and row sum and the largest staging" {
    const recs = records();
    const p = try storage.Plan.of(.{ .records = &recs }, 16, 132);
    try t.expectEqual(@as(usize, 3), p.count);
    const down = up(try fq.layout(.t4, 256, 512), 256) + up(1024, 16) + 16 + up(32, 16) + 16 + up(256 * 4, 16) + 16;
    const gate = up(try fq.layout(.t3, 512, 256), 256) + up(2048, 16) + 16;
    const head = up(try fq.layout(.plain8, 128, 256), 256) + up(512, 16) + 16;
    try t.expectEqual(up(256 + down + gate + head + up(512, 16) + 16, 256), p.buf);
    try t.expectEqual(up(256 * 512 / 2, 256), p.staging); // the drafting block's larger stream is not staged
    try t.expectEqual(@as(usize, 512), p.ones);
    try t.expect(p.work >= 256);
    const none = [_]Record{recs[3]};
    try t.expectError(error.MissingFitq, storage.Plan.of(.{ .records = &none }, 16, 132));
}

const Dense = struct {
    var allocated: usize = 0;
    var live: usize = 0;
    var next: u64 = 0x100000;
    fn alloc(out: *u64, n: usize) callconv(.c) cuda.abi.Result {
        allocated += n;
        live += 1;
        next += up(n, 1 << 20) + (1 << 20);
        out.* = next;
        return 0;
    }
    fn free(_: u64) callconv(.c) cuda.abi.Result {
        live -= 1;
        return 0;
    }
    fn fill(_: u64, _: u8, _: usize) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn upload(_: u64, _: ?*const anyopaque, _: usize) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
};

test "FITQ storage: the work bound covers the real dense kit's work and promptOnce bytes" {
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuMemAlloc_v2 = Dense.alloc;
    d.api.cuMemFree_v2 = Dense.free;
    d.api.cuMemsetD8_v2 = Dense.fill;
    d.api.cuMemcpyHtoD_v2 = Dense.upload;
    d.api.cuStreamSynchronize = Dense.sync;
    const recs = records();
    for ([_]u32{ 2, 8, 132 }) |sms| for ([_]usize{ 1, 16, 384, 4096 }) |rows| {
        const p = try storage.Plan.of(.{ .records = &recs }, rows, sms);
        var kernels: fq.Kernels = undefined;
        kernels.sms = sms;
        var calls: [3]fq.dense.Call = undefined;
        var i: usize = 0;
        for (&recs) |*r| {
            if (!storage.served(r)) continue;
            const m: fq.host.Matrix = .{ .code = try storage.recordCode(r), .w = 0x4000000 + i * 0x100000, .n = @intCast(r.shape[0]), .k = @intCast(r.shape[1]), .srow = 0x8000000 + i * 0x10000, .osign = if (r.rot_out > 1) 0xc000000 + i * 0x1000 else 0, .rot_in = 256, .rot_out = @intCast(r.rot_out), .unit = 0.5 };
            calls[i] = try fq.dense.Call.of(.{ .m = m }, 16, m.n);
            i += 1;
        }
        Dense.allocated = 0;
        var kit = try fq.dense.Kit.init(t.allocator, &d, &kernels, storage.cap(rows), calls[0..i]);
        defer kit.deinit();
        try t.expect(Dense.allocated > 0);
        try t.expect(Dense.allocated <= p.work);
    };
    try t.expectEqual(@as(usize, 0), Dense.live);
}

test "FITQ storage: a tight discrete card maps the embedding once the kit is charged" {
    const recs = records();
    const p = try storage.Plan.of(.{ .records = &recs }, 16, 132);
    const arena: u64 = 6 << 30;
    const overhead: u64 = 96 << 20;
    const later: u64 = 1 << 20;
    const before = arena + overhead + later;
    const room = before + p.kept() / 2;
    try t.expect(!host_embed.shouldMap(false, .auto, room, before));
    try t.expect(host_embed.shouldMap(false, .auto, room, p.required(arena, overhead, later)));
    try t.expectEqual(arena + overhead + p.kept() + p.staging + p.ones, p.required(arena, overhead, 0));
    try t.expectEqual(arena + overhead + p.kept() + (1 << 30), p.required(arena, overhead, 1 << 30));
}
