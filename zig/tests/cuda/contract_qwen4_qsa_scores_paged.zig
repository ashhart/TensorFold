//! Qwen4's paged score twin through the same independent Cases: pooled rows scattered over a reversed page table.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const family = @import("qwen4").family;
const common = family.qsa_scores_contract;
const check = @import("check.zig");
/// A stream's page table as the twin reads it: its address, a page's bf16 elements and positions a page holds.
const Pg = extern struct { pt: u64, ps: i64, ptok: c_int };
/// Pooled rows a page holds (ratio 8: 128 positions a page), and the pooled part's start inside each page.
const per = 16;
const lead = 128;
const page_elems = lead + per * 128 + 64;
const Backend = struct {
    pub const name = "cuda paged";
    pub const Rig = @import("contract_rig.zig").Rig;
    pub const served: []const core.contract.spec.Shape = &.{ .{ .rows = 1, .n = 129, .k = 128 }, .{ .rows = 128, .n = 129, .k = 128 }, .{ .rows = 8, .n = 513, .k = 128 }, .{ .rows = 1, .n = 4097, .k = 128 } };
    function: cuda.Function,
    input: [3]u64 = undefined,
    table: u64 = undefined,
    output: u64 = undefined,
    pub fn bind(b: *@This(), r: *Rig, f: common.Fixture, control: common.Control) !void {
        if (control != .production) return error.Qwen4ExistingKernelControl;
        const a = r.gpu.gpa;
        const pages = (f.blocks + per - 1) / per;
        // logical page i lives at physical page pages - i (reversed, never page 0): pool page 0 stays unread
        const pool = try a.alloc(u16, (pages + 1) * page_elems);
        defer a.free(pool);
        @memset(pool, 0x7fc0);
        const table = try a.alloc(i32, pages);
        defer a.free(table);
        for (table, 0..) |*id, i| id.* = @intCast(pages - i);
        for (0..f.blocks) |blk| {
            const at = @as(usize, @intCast(table[blk / per])) * page_elems + lead + (blk % per) * 128;
            @memcpy(pool[at..][0..128], f.pooled[blk * 128 ..][0..128]);
        }
        b.input[0] = try r.input(std.mem.sliceAsBytes(f.query));
        b.input[1] = try r.input(std.mem.sliceAsBytes(pool));
        const positions = try a.alloc(i32, f.rows);
        defer a.free(positions);
        @memset(positions, @intCast(f.blocks * 8 - 1));
        b.input[2] = try r.input(std.mem.sliceAsBytes(positions));
        b.table = try r.input(std.mem.sliceAsBytes(table));
        b.output = try r.output(f.rows * f.blocks * 4);
    }
    pub fn launch(b: *@This(), r: *Rig, f: common.Fixture, _: u32) !void {
        for (0..f.rows) |row| {
            var args: cuda.Args = .{};
            for ([_]u64{ b.input[0] + row * 4 * 128 * 2, b.input[1] + lead * 2, b.input[2] + row * 4, b.output + row * f.blocks * 4 }) |ptr| args.add(ptr);
            for ([_]usize{ f.blocks, 4, 8, 128 }) |n| args.add(@as(c_int, @intCast(n)));
            args.add(Pg{ .pt = b.table, .ps = page_elems, .ptok = per * 8 });
            try cuda.launch.launch(b.function, .{ .grid = .{ .x = 1, .y = @intCast((f.blocks + 63) / 64) }, .block = .{ .x = 256 } }, r.s, &args);
        }
        try r.s.synchronize();
    }
};
pub const Case = common.Case(core.contract, Backend);
pub const Suite = struct {
    module: cuda.Module,
    case: Case,
    stream: cuda.Stream,
    pub fn create(a: std.mem.Allocator, gpu: check.Gpu, stream: cuda.Stream, out: *std.ArrayList(core.contract.gates.Kernel)) !*Suite {
        const s = try a.create(Suite);
        errdefer a.destroy(s);
        var module = try cuda.Module.load(gpu.d, cuda.kernels.qwen4_paged_attn);
        errdefer module.unload();
        const function = try module.function("fn_qsa_scores_paged_exact");
        if (try function.attribute(.max_threads_per_block) < 256) return error.Qwen4AttentionThreads;
        s.* = .{ .module = module, .stream = stream, .case = .{ .a = a, .rig = .{ .gpu = gpu, .s = stream }, .backend = .{ .function = function } } };
        try out.append(a, s.case.kernel());
        return s;
    }
    pub fn destroy(s: *Suite, a: std.mem.Allocator) void {
        s.stream.synchronize() catch return;
        s.case.deinit();
        s.module.unload();
        a.destroy(s);
    }
};
