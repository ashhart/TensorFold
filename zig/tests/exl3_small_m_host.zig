//! Host execution of actual Metal row bodies; device compilation and resource checks remain separate.
const std = @import("std");
const ex = @import("exl3_projection");
const fmt = ex.format;
extern fn tf_exl3_small_m_cpu(x: [*]const f16, w: [*]const i16, y: [*]f32, args: *const ex.Args, mode: c_int, control: c_int) u64;
const guard: u32 = 0xa5b6c7d8;

fn fixture(rows: usize, halves: u8, book: fmt.Codebook, parent: bool, stress: bool, control: c_int) !bool {
    return specialFixture(rows, halves, book, parent, stress, control, false);
}
fn specialFixture(rows: usize, halves: u8, book: fmt.Codebook, parent: bool, stress: bool, control: c_int, nonfinite: bool) !bool {
    const a = std.testing.allocator;
    const k: usize = 128;
    const n: usize = 128;
    const tiles_n: usize = if (parent) 16 else 8;
    const tn0: usize = if (parent) 3 else 0;
    const width = fmt.Width{ .halves = halves };
    const words = width.tileWords();
    const w = try a.alloc(i16, k / 16 * tiles_n * words);
    defer a.free(w);
    var random = std.Random.DefaultPrng.init(0x524f5752);
    for (w) |*v| v.* = random.random().int(i16);
    if (stress) for (1..k / 16) |tk| @memcpy(w[tk * tiles_n * words ..][0 .. tiles_n * words], w[0 .. tiles_n * words]);
    const x = try a.alloc(f16, rows * k);
    defer a.free(x);
    for (x, 0..) |*v, i| v.* = if (stress) (if (i % k == 0) 4096 else if (i % k == 48) -4096 else 0x1p-12) else @as(f16, @floatFromInt(@as(i32, @intCast(i % 97)) - 48)) / 32;
    if (nonfinite) {
        x[3] = std.math.nan(f16);
        x[k + 5] = std.math.inf(f16);
        x[k + 9] = -std.math.inf(f16);
    }
    const input_hash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(x));
    const weight_hash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(w));
    const solo = try a.alloc(f32, rows * n + 32);
    defer a.free(solo);
    const got = try a.alloc(f32, solo.len);
    defer a.free(got);
    @memset(std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(solo)), guard);
    @memset(std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(got)), guard);
    const args: ex.Args = .{ .k = k, .n = n, .rows = @intCast(rows), .halves = halves, .codebook = @backingInt(book), .su_signs = 0, .sv_signs = 0, .has_bias = 0, .output_f32 = 1, .input_ids = 0, .output_ids = 0, .routed = 0, .expert_id = 0, .repeat = 1, .indexed = 0, .experts = 0, .x_stride = k, .y_stride = n, .tile_k_stride = tiles_n * words * 2, .tile_n_stride = words * 2 };
    const solo_decodes = tf_exl3_small_m_cpu(x.ptr, w.ptr + tn0 * words, solo.ptr, &args, 0, 0);
    const shared_decodes = tf_exl3_small_m_cpu(x.ptr, w.ptr + tn0 * words, got.ptr, &args, 1, control);
    try std.testing.expectEqual(rows * n * k, solo_decodes);
    try std.testing.expectEqual(n * k, shared_decodes);
    var reference: [n]f32 = undefined;
    if (!nonfinite) for (0..rows) |row| {
        ex.row_ref.dot(width, book, w, tiles_n, x[row * k ..][0..k], tn0, &reference);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&reference), std.mem.sliceAsBytes(solo[row * n ..][0..n]));
    };
    for (got[rows * n ..]) |v| try std.testing.expectEqual(guard, @as(u32, @bitCast(v)));
    try std.testing.expectEqual(input_hash, std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(x)));
    try std.testing.expectEqual(weight_hash, std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(w)));
    return std.mem.eql(u8, std.mem.sliceAsBytes(solo), std.mem.sliceAsBytes(got));
}

test "small-M actual shader bodies match every solo row and independent scalar decoder" {
    for (2..33) |rows| try std.testing.expect(try fixture(rows, 6, .mul1, rows % 2 != 0, false, 0));
    for ([_]usize{ 17, 31, 32 }) |rows| for (2..17) |halves| {
        if (halves % 2 != 0 and halves > 7) continue;
        const books: []const fmt.Codebook = if (halves % 2 != 0) &.{.mul1} else &.{ .mul1, .mcg, .inst3 };
        for (books) |book| try std.testing.expect(try fixture(rows, @intCast(halves), book, true, false, 0));
    };
}

test "small-M live TwoSum and missing final row controls are detected" {
    for (0..3) |_| try std.testing.expect(try fixture(31, 8, .mcg, true, true, 0));
    try std.testing.expect(!try fixture(31, 8, .mcg, true, true, 1));
    try std.testing.expect(!try fixture(31, 8, .mcg, true, true, 2));
}

test "small-M default selection and bounded opt-in geometry" {
    var p: ex.Pipelines = undefined;
    p.rows = @as(@TypeOf(p.rows.?), undefined);
    p.small_rows = null;
    p.gpu_cores = 0;
    for (1..40) |rows| try std.testing.expectEqual(rows == 2, p.takesRows(8192, rows));
    p.small_rows = .{ .id = @ptrFromInt(0x4000) };
    for (1..40) |rows| try std.testing.expectEqual(rows >= 2 and rows <= 32, p.takesRows(8192, rows));
    for (2..33) |rows| {
        const group = ex.groups.group(rows);
        const grid = group.groups(128, rows);
        try std.testing.expectEqual(@as(usize, 1), grid.height);
        try std.testing.expectEqual(@as(usize, 32), grid.width * 32 / group.q / 4);
    }
    try std.testing.expectError(error.InvalidEnvironment, ex.small_m.enabled(""));
}

test "small-M non-finite row bits match solo M=1 at every tail" {
    for (2..33) |rows| try std.testing.expect(try specialFixture(rows, 6, .mul1, true, false, 0, true));
}
