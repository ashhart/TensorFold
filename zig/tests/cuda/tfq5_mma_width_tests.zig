//! TFQ5 MMA MoE width check: every row of every pass width and BM gives its one-row pass's bytes, with a red control.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");

const fmt = cuda.tfq3_format.tfq5;
const prompt = cuda.tfq5_prompt;

const dims: u32 = 2048; // Qwen4-35B-A3B's expert geometry, 8 routed picks and the shared slot a row
const inter: u32 = 512;
const experts: u32 = 32;
const top_k: u32 = 8;
const slots: u32 = 9;
const max_rows: usize = 2100;
const row_bytes: usize = slots * dims * 4;
/// Pass widths: decode, MTP verify windows, resumed tails and prompt chunks, each over its own window of rows.
const widths = [_]usize{ 1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 31, 33, 48, 63, 64, 65, 100, 256, 257, 700, 1024, 2048, 2100 };

const Rig = struct {
    gpu: check.Gpu,
    s: cuda.Stream,
    fns: prompt.Grouped,
    router: cuda.grouped.Router,
    plan: cuda.grouped.Plan,
    layer: cuda.tfq5.MoeLayer,
    x: u64,
    picks: u64,
    scratch: cuda.DeviceBuffer,
    out: cuda.DeviceBuffer,

    /// `rows` rows from `first` in one pass at `tile` (null: the per-pair bytes) into out from row 0.
    fn pass(r: *Rig, first: usize, rows: usize, tile: ?prompt.Tile) !void {
        const p: prompt.Pass = .{ .x = r.x + first * dims * 2, .x_stride = dims, .picks = r.picks + first * slots * 4, .pick_stride = slots, .ey = r.out.ptr, .out_slot_stride = slots, .rows = rows, .top_k = top_k, .mode = .swiglu_plain, .in_f32 = false, .out_f32 = true, .mma = tile };
        try prompt.launch(r.fns, r.router, r.plan, r.s, r.layer, p, r.scratch.ptr, r.scratch.len);
    }

    /// Rows of out byte-equal to `solo`'s rows from `first`; the out bytes of skipped slots stay 0x5a in both.
    fn equalRows(r: *Rig, solo: []const u8, first: usize, rows: usize, got: []u8) !usize {
        try r.s.synchronize();
        try r.out.download(0, got[0 .. rows * row_bytes]);
        var same: usize = 0;
        for (0..rows) |i| same += @intFromBool(std.mem.eql(u8, got[i * row_bytes ..][0..row_bytes], solo[(first + i) * row_bytes ..][0..row_bytes]));
        return same;
    }
};

/// Experts at all eight rates, bf16 rows, eight distinct picks a row skewed to a few experts so items fill.
fn layerData(a: std.mem.Allocator, words: *std.ArrayList(u32), scales: *std.ArrayList(u16), su_sv: *std.ArrayList(u16), metas: []fmt.ExpertMeta, x: []u16, picks: []i32) !void {
    var prng = std.Random.DefaultPrng.init(0x7f5_3d17);
    const rng = prng.random();
    for (metas, 0..) |*m, e| {
        m.* = std.mem.zeroes(fmt.ExpertMeta);
        const r = [3]u32{ 3 + @as(u32, @intCast(e % 8)), 3 + @as(u32, @intCast((e + 3) % 8)), 3 + @as(u32, @intCast((e + 5) % 8)) };
        m.gate_rate_x2 = r[0];
        m.up_rate_x2 = r[1];
        m.down_rate_x2 = r[2];
        const shapes = [3][2]u32{ .{ inter, dims }, .{ inter, dims }, .{ dims, inter } };
        var offs: [3]u64 = undefined;
        var sc: [3]u32 = undefined;
        for (shapes, r, 0..) |sh, rate, j| {
            offs[j] = words.items.len;
            sc[j] = @intCast(scales.items.len);
            for (0..@as(usize, @intCast(try fmt.tensorU32Words(sh[0], sh[1], rate)))) |_| try words.append(a, rng.int(u32));
            for (0..@as(usize, @intCast(fmt.matScales(sh[0], sh[1])))) |_| try scales.append(a, @bitCast(@as(f16, @floatCast(0.01 + rng.float(f32) * 0.05))));
        }
        m.gate_word_off = offs[0];
        m.up_word_off = offs[1];
        m.down_word_off = offs[2];
        m.gate_sc_off = sc[0];
        m.up_sc_off = sc[1];
        m.down_sc_off = sc[2];
        const v: u32 = @intCast(su_sv.items.len);
        for (0..3 * (dims + inter)) |_| try su_sv.append(a, if (rng.boolean()) 0x3c00 else 0xbc00);
        m.gate_su_off = v;
        m.gate_sv_off = v + dims;
        m.up_su_off = v + dims + inter;
        m.up_sv_off = v + 2 * dims + inter;
        m.down_su_off = v + 2 * dims + 2 * inter;
        m.down_sv_off = v + 2 * dims + 3 * inter;
        m.flags = if (e % 4 == 3) 0x2A else 0x3F;
    }
    for (x) |*v| v.* = @intCast(@as(u32, @bitCast((rng.float(f32) * 2 - 1) * 0.8)) >> 16);
    for (0..max_rows) |row| {
        var used: u64 = 0;
        for (0..top_k) |s| {
            var e = if (rng.uintLessThan(u32, 3) == 0) rng.uintLessThan(u32, 4) else rng.uintLessThan(u32, experts);
            while (used & (@as(u64, 1) << @intCast(e)) != 0) e = (e + 1) % experts;
            used |= @as(u64, 1) << @intCast(e);
            picks[row * slots + s] = @intCast(e);
        }
        picks[row * slots + top_k] = experts;
    }
}

pub fn run(gpu: check.Gpu, mod: cuda.Module, tables: cuda.tfq5.UploadedTables, s: cuda.Stream) !void {
    const a = gpu.gpa;
    var words: std.ArrayList(u32) = .empty;
    defer words.deinit(a);
    var scales: std.ArrayList(u16) = .empty;
    defer scales.deinit(a);
    var su_sv: std.ArrayList(u16) = .empty;
    defer su_sv.deinit(a);
    var metas: [experts]fmt.ExpertMeta = undefined;
    const x = try a.alloc(u16, max_rows * dims);
    defer a.free(x);
    const picks = try a.alloc(i32, max_rows * slots);
    defer a.free(picks);
    try layerData(a, &words, &scales, &su_sv, &metas, x, picks);

    var exp_mod = try cuda.Module.load(gpu.d, cuda.kernels.experts);
    defer exp_mod.unload();
    var bufs: [11]cuda.DeviceBuffer = undefined;
    var held: usize = 0;
    defer for (bufs[0..held]) |*b| b.free();
    const pairs = max_rows * slots;
    const nblk = (pairs + cuda.grouped.small - 1) / cuda.grouped.small;
    for ([_][]const u8{ std.mem.sliceAsBytes(words.items), std.mem.sliceAsBytes(scales.items), std.mem.sliceAsBytes(su_sv.items), std.mem.asBytes(&metas), std.mem.sliceAsBytes(x), std.mem.sliceAsBytes(picks) }) |h| {
        bufs[held] = try cuda.DeviceBuffer.fromHost(gpu.d, h);
        held += 1;
    }
    for ([_]usize{ pairs * 4, cuda.grouped.maxItems(pairs, experts, prompt.tile) * 12, 8, pairs * 4, nblk * (experts + 1) * 4 }) |n| {
        bufs[held] = try cuda.DeviceBuffer.alloc(gpu.d, n);
        held += 1;
    }
    var scratch = try cuda.DeviceBuffer.alloc(gpu.d, max_rows * top_k * prompt.pairFloats(inter) * 4);
    defer scratch.free();
    var out = try cuda.DeviceBuffer.alloc(gpu.d, max_rows * row_bytes);
    defer out.free();
    var r: Rig = .{
        .gpu = gpu,
        .s = s,
        .fns = try prompt.Grouped.init(mod),
        .router = try cuda.grouped.Router.resolve(exp_mod),
        .plan = .{ .members = bufs[6].ptr, .items = bufs[7].ptr, .counts = bufs[8].ptr, .rank = bufs[9].ptr, .hist = bufs[10].ptr },
        .layer = .{ .words = bufs[0].ptr, .scales = bufs[1].ptr, .su_sv = bufs[2].ptr, .metas = bufs[3].ptr, .lut_fp16 = tables.lutFp16Ptr(), .dims = dims, .inter = inter, .experts = experts },
        .x = bufs[4].ptr,
        .picks = bufs[5].ptr,
        .scratch = scratch,
        .out = out,
    };

    // every row on its own: the decode pass each width's rows must equal
    const solo = try a.alloc(u8, max_rows * row_bytes);
    defer a.free(solo);
    const got = try a.alloc(u8, max_rows * row_bytes);
    defer a.free(got);
    try out.fill8(0x5a, s.handle);
    for (0..max_rows) |row| {
        r.out = .{ .d = out.d, .ptr = out.ptr + row * row_bytes, .len = row_bytes, .borrowed = true };
        try r.pass(row, 1, prompt.mmaTile(true, 1));
    }
    r.out = out;
    try s.synchronize();
    try out.download(0, solo);

    // the served pick (tileFor) at every width, then each BM forced, on windows that start at different rows
    var same: usize = 0;
    var checked: usize = 0;
    for (widths, 0..) |w, i| {
        const first = (i * 37) % (max_rows - w + 1);
        const tiles = [_]?prompt.Tile{ prompt.mmaTile(true, w), .m16, .m32, .m64 };
        for (tiles[0..if (w <= 300 or w >= 2048) 4 else 1]) |t| {
            try out.fill8(0x5a, s.handle);
            try r.pass(first, w, t);
            same += try r.equalRows(solo, first, w, got);
            checked += w;
        }
    }
    try check.expect(same == checked, "TFQ5 MoE MMA width check: {d} of {d} rows equal their one-row pass", .{ same, checked });

    // planted control: the per-pair bytes at 64 rows and under (the old dispatch) must not pass the same check
    var control: usize = 0;
    for ([_]usize{ 1, 8, 64 }) |w| {
        try out.fill8(0x5a, s.handle);
        try r.pass(0, w, null);
        control += w - try r.equalRows(solo, 0, w, got);
    }
    try check.expect(control > 0, "TFQ5 MoE MMA width check control: per-pair rows equal the MMA rows, the check proves nothing", .{});
    check.pass("TFQ5 MoE MMA width check: {d}/{d} rows byte-equal their one-row pass at widths 1..{d}, BM 16/32/64; control red ({d}/73 rows differ)", .{ same, checked, max_rows, control });
}
