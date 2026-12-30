//! The real non-expert mul1 projection calls at the CUDA driver boundary, including graph-safe scratch ownership.
const std = @import("std");
const cuda = @import("cuda");
const Runtime = @import("cuda_mul1.zig").Runtime;
const projection = @import("cuda_proj.zig");
const glue = @import("cuda_glue.zig");
const t = std.testing;

const Record = struct {
    var next: u64 = 0x10000000;
    var allocs: usize = 0;
    var frees: usize = 0;
    var fills: usize = 0;
    var copies: usize = 0;
    var launches: usize = 0;
    var copied: [16]cuda.abi.Memcpy2D = undefined;
    var elements: usize = 0;
    var stream: cuda.abi.Stream = null;

    fn alloc(p: *u64, n: usize) callconv(.c) c_int {
        p.* = next;
        next += n + 4096;
        allocs += 1;
        return 0;
    }
    fn free(_: u64) callconv(.c) c_int {
        frees += 1;
        return 0;
    }
    fn fill(_: u64, _: u8, _: usize, _: cuda.abi.Stream) callconv(.c) c_int {
        fills += 1;
        return 0;
    }
    fn copy(p: *const cuda.abi.Memcpy2D, s: cuda.abi.Stream) callconv(.c) c_int {
        if (s != stream or p.width > p.src_pitch or p.width > p.dst_pitch or p.height > 128) return 1;
        copied[copies] = p.*;
        copies += 1;
        return 0;
    }
    fn arg(comptime T: type, args: ?[*]?*anyopaque, i: usize) T {
        return @as(*const T, @ptrCast(@alignCast(args.?[i].?))).*;
    }
    fn launch(f: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, s: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) c_int {
        if (s != stream) return 1;
        if (@intFromPtr(f) == 2) {
            const m = arg(i32, args, 12);
            const n = arg(i32, args, 10);
            if (m < 1 or m > 128) return 1;
            elements += @intCast(m * n);
        }
        launches += 1;
        return 0;
    }
    fn function(d: *cuda.Driver, id: usize) cuda.Function {
        return .{ .d = d, .handle = @ptrFromInt(id) };
    }
};

fn weight(k: u32, n: u32, halves: u32) cuda.exl3.Weight {
    const st = cuda.exl3.strides(k, n, halves, false);
    return .{ .trellis = 10, .suh = 11, .svh = 12, .k = k, .n = n, .halves = halves, .codebook = .mul1, .stride_k = st.k, .stride_nb = st.nb };
}

fn driver() cuda.Driver {
    Record.next = 0x10000000;
    Record.allocs = 0;
    Record.frees = 0;
    Record.fills = 0;
    var d: cuda.Driver = undefined;
    d.api.cuMemAlloc_v2 = Record.alloc;
    d.api.cuMemFree_v2 = Record.free;
    d.api.cuMemsetD8Async = Record.fill;
    d.api.cuMemcpy2DAsync_v2 = Record.copy;
    d.api.cuLaunchKernel = Record.launch;
    return d;
}

fn runtime(d: *cuda.Driver) Runtime {
    var r: Runtime = .{ .dense = .{ .d = d, .lin = undefined }, .owns_module = false };
    r.dense.lin.pdl = false;
    r.dense.lin.midm = false;
    r.dense.lin.rot_in = Record.function(d, 1);
    for (&r.dense.lin.fns) |*f| f.* = Record.function(d, 2);
    r.dense.lin.rot_group = Record.function(d, 3);
    for (&r.dense.lin.group) |*g| for (g) |*f| {
        f.* = Record.function(d, 4);
    };
    return r;
}

test "GLM EXL3: mul1 composed prompt and decode calls preserve all rows without allocations" {
    var d = driver();
    const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x51) };
    Record.stream = s.handle;
    var r = runtime(&d);
    defer r.deinit();
    const pair = [_]cuda.exl3.Weight{ weight(4096, 1536, 8), weight(4096, 512, 10) };
    for (pair) |w| try r.reserve(s, w);
    const before = Record.allocs;
    var set: glue.Set = .{ .glue = undefined, .mul1 = &r };
    for ([_]usize{ 1, 17, 127, 128, 129, 257 }) |rows| for ([_]bool{ false, true }) |wide| for ([_]bool{ false, true }) |prompt| {
        set.prompt = prompt;
        Record.elements = 0;
        Record.copies = 0;
        Record.launches = 0;
        try projection.matmul(set, s, .{ .exl3_pair = pair }, 0x1000, 4104, 0x2000, 0, rows, 2048, 4096, wide);
        try t.expectEqual(rows * 2048, Record.elements);
        try t.expectEqual(4 * (std.math.divCeil(usize, rows, 128) catch unreachable), Record.copies);
        try t.expectEqual(4 * (std.math.divCeil(usize, rows, 128) catch unreachable), Record.launches);
        const chunks = std.math.divCeil(usize, rows, 128) catch unreachable;
        const elem: usize = if (wide) 4 else 2;
        for (pair, 0..) |w, part| for (0..chunks) |chunk| {
            const input_copy = Record.copied[(part * chunks + chunk) * 2];
            const output_copy = Record.copied[(part * chunks + chunk) * 2 + 1];
            try t.expectEqual(@as(u64, 0x1000) + chunk * 128 * 4104 * 2, input_copy.src);
            try t.expectEqual(r.input.?.ptr, input_copy.dst);
            try t.expectEqual(@as(usize, 4096 * 2), input_copy.width);
            try t.expectEqual(@as(u64, 0x2000) + (part * 1536 + chunk * 128 * 2048) * elem, output_copy.dst);
            try t.expectEqual(@as(usize, w.n) * elem, output_copy.width);
            try t.expectEqual(@as(usize, 2048) * elem, output_copy.dst_pitch);
            try t.expectEqual(@min(rows - chunk * 128, 128), output_copy.height);
        };
        try t.expectEqual(before, Record.allocs);
    };
    try t.expectError(error.RowStride, r.run(s, pair[0], 0, 4095, 0, 1536, 1, false, false));
    try t.expectError(error.ShapeMismatch, projection.matmul(set, s, .{ .exl3_pair = pair }, 0, 4096, 0, 0, 1, 2047, 4096, false));
}

test "GLM FITQ: gate and up run as one launch to 16 rows with their scratch; an EXL3 pair always runs apart" {
    var d = driver();
    const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x51) };
    Record.stream = s.handle;
    const fitq = cuda.exl3.fitq;
    const Case = struct { halves: u32 = fitq + 8, rows: usize, reserved: bool = true, launches: usize, copies: usize };
    for ([_]Case{
        .{ .rows = 1, .reserved = false, .launches = 4, .copies = 2 },
        .{ .rows = 1, .launches = 2, .copies = 0 },
        .{ .rows = 16, .launches = 2, .copies = 2 },
        .{ .rows = 17, .launches = 4, .copies = 2 },
        .{ .rows = 1, .halves = 8, .launches = 4, .copies = 2 },
    }) |c| {
        var r = runtime(&d);
        defer r.deinit();
        var one = weight(6144, 2048, c.halves);
        if (c.halves > fitq) {
            const code = @import("core").fitq.v2.codes.Code.fq4;
            var r4: @import("cuda_fitq_load.zig").Record = .{ .name = "w", .kind = .@"packed", .layer = 0, .role = "mlp", .rank = 2, .shape = @splat(1), .code2 = code, .unit = code.spec().unit32(), .rot_in = 128, .rot_out = 128 };
            r4.shape[0], r4.shape[1] = .{ 2048, 6144 };
            one = try cuda.exl3.fitq2_tiles.weight(&r4, .{ .trellis = .{ .ptr = 4096, .bytes = 6144 * 2048 / 2 }, .suh = .{ .ptr = 1 << 30, .bytes = 6144 * 2 }, .svh = .{ .ptr = 1 << 31, .bytes = 2048 * 4 }, .k = 6144, .n = 2048 });
        }
        const pair = [_]cuda.exl3.Weight{ one, one };
        for (pair) |w| try r.reserve(s, w);
        if (c.reserved) try r.reservePair(s, pair);
        const set: glue.Set = .{ .glue = undefined, .mul1 = &r };
        const before = Record.allocs;
        Record.copies = 0;
        Record.launches = 0;
        try projection.matmul(set, s, .{ .exl3_pair = pair }, 0x1000, 6144, 0x2000, 0, c.rows, 4096, 6144, false);
        try t.expectEqual(c.launches, Record.launches);
        try t.expectEqual(c.copies, Record.copies);
        try t.expectEqual(before, Record.allocs);
        if (c.copies > 0) {
            const last = Record.copied[Record.copies - 1];
            try t.expectEqual(@as(u64, 0x2000 + 2048 * 2), last.dst);
            try t.expectEqual(@as(usize, 2048 * 2), last.width);
            try t.expectEqual(c.rows, last.height);
        }
    }
}

test "GLM EXL3: mul1 shared side scratch and counters are private and fully released" {
    var d = driver();
    const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x51) };
    var r = runtime(&d);
    try r.reserve(s, weight(4096, 2048, 8));
    var other = try r.clone(.{ .d = &d, .handle = @ptrFromInt(0x52) });
    try t.expect(r.input.?.ptr != other.input.?.ptr and r.output.?.ptr != other.output.?.ptr);
    inline for (.{ "xh", "z", "counters" }) |field| {
        try t.expect(@field(r.dense, field).?.ptr != @field(other.dense, field).?.ptr);
        try t.expectEqual(@field(r.dense, field).?.len, @field(other.dense, field).?.len);
    }
    try t.expectEqual(@as(usize, 2), Record.fills);
    other.deinit();
    r.deinit();
    try t.expectEqual(Record.allocs, Record.frees);
}
