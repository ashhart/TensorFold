//! Qwen4's paged score twin through the same independent Cases, and fn_qsa_scores as its byte oracle each launch.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const family = @import("qwen4").family;
const common = family.qsa_scores_contract;
const layout = family.qsa_paged_layout;
const check = @import("check.zig");
/// A stream's page table as the twin reads it: its address, a page's bf16 elements and positions a page holds.
const Pg = extern struct { pt: u64, ps: i64, ptok: c_int };
/// Scores past the last row in each batched buffer: neither kernel may write them.
const tail = 64;
const Backend = struct {
    pub const name = "cuda paged";
    pub const Rig = @import("contract_rig.zig").Rig;
    pub const served: []const core.contract.spec.Shape = &.{ .{ .rows = 1, .n = 129, .k = 128 }, .{ .rows = 128, .n = 129, .k = 128 }, .{ .rows = 8, .n = 513, .k = 128 }, .{ .rows = 1, .n = 4097, .k = 128 } };
    function: cuda.Function,
    plain: cuda.Function,
    input: [3]u64 = undefined,
    table: u64 = undefined,
    wrong: u64 = undefined,
    pooled: u64 = undefined,
    pos0: u64 = undefined,
    output: u64 = undefined,
    /// fn_qsa_scores' per-row scores, then the batched plain, paged and wrong-table scores.
    want: u64 = undefined,
    batch: [3]u64 = undefined,
    pub fn bind(b: *@This(), r: *Rig, f: common.Fixture, control: common.Control) !void {
        if (control != .production) return error.Qwen4ExistingKernelControl;
        const a = r.gpu.gpa;
        // logical page i lives at physical page pages - i (reversed, never page 0): pool page 0 stays unread
        const p = try layout.scatter(a, f.pooled, f.blocks, .reversed);
        defer p.deinit(a);
        const w = try layout.scatter(a, f.pooled, f.blocks, .wrong);
        defer w.deinit(a);
        b.input[0] = try r.input(std.mem.sliceAsBytes(f.query));
        b.input[1] = try r.input(std.mem.sliceAsBytes(p.pool));
        const positions = try a.alloc(i32, f.rows);
        defer a.free(positions);
        @memset(positions, @intCast(f.blocks * 8 - 1));
        b.input[2] = try r.input(std.mem.sliceAsBytes(positions));
        b.table = try r.input(std.mem.sliceAsBytes(p.table));
        b.wrong = try r.input(std.mem.sliceAsBytes(w.table));
        b.pooled = try r.input(std.mem.sliceAsBytes(f.pooled));
        // batched rows from one POS0: the first rows end at or before TOP and store nothing, the last ends at NB
        const start = [_]i32{@intCast(f.blocks * 8 - f.rows)};
        b.pos0 = try r.input(std.mem.sliceAsBytes(&start));
        b.output = try r.output(f.rows * f.blocks * 4);
        b.want = try r.scratch(f.rows * f.blocks * 4);
        for (&b.batch) |*x| x.* = try r.scratch((f.rows * f.blocks + tail) * 4);
    }
    fn scores(r: *Rig, function: cuda.Function, pt: ?u64, ptrs: [4]u64, f: common.Fixture, rows: usize) !void {
        var args: cuda.Args = .{};
        for (ptrs) |ptr| args.add(ptr);
        for ([_]usize{ f.blocks, 4, layout.ratio, 128 }) |n| args.add(@as(c_int, @intCast(n)));
        if (pt) |table| args.add(Pg{ .pt = table, .ps = layout.page_elems, .ptok = layout.ptok });
        try cuda.launch.launch(function, .{ .grid = .{ .x = @intCast(rows), .y = @intCast((f.blocks + 63) / 64) }, .block = .{ .x = 256 } }, r.s, &args);
    }
    /// Poisoned as the rig's outputs are, so a score neither kernel stores compares too.
    fn poison(r: *Rig, ptr: u64, len: usize) !void {
        const buf: cuda.DeviceBuffer = .{ .d = r.gpu.d, .ptr = ptr, .len = len };
        try buf.fill8(0xff, r.s.handle);
    }
    fn same(r: *Rig, x: u64, y: u64, len: usize) !bool {
        const first = try r.gpu.gpa.dupe(u8, try r.bytes(x, len));
        defer r.gpu.gpa.free(first);
        return std.mem.eql(u8, first, try r.bytes(y, len));
    }
    pub fn launch(b: *@This(), r: *Rig, f: common.Fixture, repeat: u32) !void {
        const n = f.rows * f.blocks * 4;
        try poison(r, b.want, n);
        for (0..f.rows) |row| {
            const q = b.input[0] + row * 4 * 128 * 2;
            try scores(r, b.function, b.table, .{ q, b.input[1] + layout.lead * 2, b.input[2] + row * 4, b.output + row * f.blocks * 4 }, f, 1);
            try scores(r, b.plain, null, .{ q, b.pooled, b.input[2] + row * 4, b.want + row * f.blocks * 4 }, f, 1);
        }
        try r.s.synchronize();
        if (!try same(r, b.output, b.want, n)) return error.Qwen4PagedBytesDiffer;
        if (repeat != 0) return;
        const len = (f.rows * f.blocks + tail) * 4;
        for (b.batch) |x| try poison(r, x, len);
        try scores(r, b.plain, null, .{ b.input[0], b.pooled, b.pos0, b.batch[0] }, f, f.rows);
        try scores(r, b.function, b.table, .{ b.input[0], b.input[1] + layout.lead * 2, b.pos0, b.batch[1] }, f, f.rows);
        try scores(r, b.function, b.wrong, .{ b.input[0], b.input[1] + layout.lead * 2, b.pos0, b.batch[2] }, f, f.rows);
        if (!try same(r, b.batch[0], b.batch[1], len)) return error.Qwen4PagedBatchDiffers;
        // a table naming the wrong page must change the stored scores: the twin really reads through the table
        if (try same(r, b.batch[0], b.batch[2], len)) return error.Qwen4PagedWrongPagePassed;
    }
};
pub const Case = common.Case(core.contract, Backend);
pub const Suite = struct {
    module: cuda.Module,
    plain: cuda.Module,
    case: Case,
    stream: cuda.Stream,
    pub fn create(a: std.mem.Allocator, gpu: check.Gpu, stream: cuda.Stream, out: *std.ArrayList(core.contract.gates.Kernel)) !*Suite {
        const s = try a.create(Suite);
        errdefer a.destroy(s);
        var module = try cuda.Module.load(gpu.d, cuda.kernels.qwen4_paged_attn);
        errdefer module.unload();
        var plain = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_attn);
        errdefer plain.unload();
        const function = try module.function("fn_qsa_scores_paged_exact");
        const original = try plain.function("fn_qsa_scores");
        if (try function.attribute(.max_threads_per_block) < 256 or try original.attribute(.max_threads_per_block) < 256) return error.Qwen4AttentionThreads;
        s.* = .{ .module = module, .plain = plain, .stream = stream, .case = .{ .a = a, .rig = .{ .gpu = gpu, .s = stream }, .backend = .{ .function = function, .plain = original } } };
        try out.append(a, s.case.kernel());
        return s;
    }
    pub fn destroy(s: *Suite, a: std.mem.Allocator) void {
        s.stream.synchronize() catch return;
        s.case.deinit();
        s.module.unload();
        s.plain.unload();
        a.destroy(s);
    }
};
