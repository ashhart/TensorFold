//! TF_FLASHNEXT_QSA_TC_INDEX's tiles through the same independent Cases: production plus four planted controls each.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const family = @import("qwen4").family;
const common = family.qsa_scores_contract;
const layout = family.qsa_paged_layout;
const check = @import("check.zig");
const controls_image = struct {
    pub const bytes align(16) = @embedFile("fatbin_contract_controls").*;
};
const Pg = extern struct { pt: u64, ps: i64, ptok: c_int };
const faults = [4][]const u8{ "nan", "repeat", "tail", "sums" };
/// The launch's RATIO arg: >= the 128 rows a call can hold so complete(r) = blocks for every row.
const rows_arg = 128;

fn Backend(comptime paged: bool) type {
    return struct {
        const Self = @This();
        pub const name = if (paged) "cuda paged tc" else "cuda tc";
        pub const Rig = @import("contract_rig.zig").Rig;
        pub const tiles: [3]core.contract.spec.Tile = .{ .{ .size = 32 }, .{ .size = 32, .min = 129 }, .{} };
        pub const served: []const core.contract.spec.Shape = &.{ .{ .rows = 1, .n = 129, .k = 128 }, .{ .rows = 128, .n = 129, .k = 128 }, .{ .rows = 8, .n = 513, .k = 128 }, .{ .rows = 1, .n = 4097, .k = 128 } };
        production: cuda.Function,
        ctl: [4]cuda.Function,
        function: cuda.Function = undefined,
        control: common.Control = .production,
        input: [3]u64 = undefined,
        table: u64 = undefined,
        wrong_table: u64 = undefined,
        wrong_out: u64 = undefined,
        output: u64 = undefined,
        pub fn bind(b: *Self, r: *Rig, f: common.Fixture, control: common.Control) !void {
            b.control = control;
            b.function = switch (control) {
                .production => b.production,
                .nan => b.ctl[0],
                .repeat => b.ctl[1],
                .tail => b.ctl[2],
                .sums => b.ctl[3],
            };
            b.input[0] = try r.input(std.mem.sliceAsBytes(f.query));
            // one launch's pos0 covers every row: ratio rows_arg, so complete(r) = blocks for all r <= 127
            const pos0 = [_]i32{@intCast(f.blocks * rows_arg - 1)};
            b.input[2] = try r.input(std.mem.sliceAsBytes(&pos0));
            if (paged) {
                const a = r.gpu.gpa;
                const p = try layout.scatter(a, f.pooled, f.blocks, .reversed);
                defer p.deinit(a);
                const w = try layout.scatter(a, f.pooled, f.blocks, .wrong);
                defer w.deinit(a);
                b.input[1] = try r.input(std.mem.sliceAsBytes(p.pool));
                b.table = try r.input(std.mem.sliceAsBytes(p.table));
                b.wrong_table = try r.input(std.mem.sliceAsBytes(w.table));
                b.wrong_out = try r.scratch(f.rows * f.blocks * 4);
            } else {
                b.input[1] = try r.input(std.mem.sliceAsBytes(f.pooled));
            }
            b.output = try r.output(f.rows * f.blocks * 4);
        }
        fn go(b: *Self, r: *Rig, f: common.Fixture, out: u64, table: u64, repeat: u32) !void {
            var args: cuda.Args = .{};
            for ([_]u64{ b.input[0], if (paged) b.input[1] + layout.lead * 2 else b.input[1], b.input[2], out }) |ptr| args.add(ptr);
            for ([_]usize{ f.blocks, rows_arg, 128, f.rows }) |n| args.add(@as(c_int, @intCast(n)));
            if (paged) args.add(Pg{ .pt = table, .ps = layout.page_elems, .ptok = layout.per * rows_arg });
            if (b.control != .production) args.add(@as(c_int, @intCast(repeat)));
            try cuda.launch.launch(b.function, .{ .grid = .{ .x = @intCast((f.rows + 31) / 32), .y = @intCast((f.blocks + 31) / 32) }, .block = .{ .x = 256 } }, r.s, &args);
        }
        fn same(r: *Rig, x: u64, y: u64, len: usize) !bool {
            const first = try r.gpu.gpa.dupe(u8, try r.bytes(x, len));
            defer r.gpu.gpa.free(first);
            return std.mem.eql(u8, first, try r.bytes(y, len));
        }
        pub fn launch(b: *Self, r: *Rig, f: common.Fixture, repeat: u32) !void {
            try b.go(r, f, b.output, b.table, repeat);
            try r.s.synchronize();
            if (!paged or repeat != 0) return;
            const n = f.rows * f.blocks * 4;
            const buf: cuda.DeviceBuffer = .{ .d = r.gpu.d, .ptr = b.wrong_out, .len = n };
            try buf.fill8(0xff, r.s.handle);
            try b.go(r, f, b.wrong_out, b.wrong_table, repeat);
            try r.s.synchronize();
            // equal pooled rows legitimately read equal bytes through the wrong table: the stress fill's own shape
            var identical = true;
            for (1..f.blocks) |blk| identical = identical and std.mem.eql(u16, f.pooled[0..128], f.pooled[blk * 128 ..][0..128]);
            if (!identical and try same(r, b.output, b.wrong_out, n)) return error.Qwen4TcPagedWrongPagePassed;
        }
    };
}

fn SuiteFor(comptime paged: bool) type {
    const B = Backend(paged);
    const CaseT = common.Case(core.contract, B);
    return struct {
        const Self = @This();
        module: cuda.Module,
        ctl_module: cuda.Module,
        cases: [5]CaseT,
        stream: cuda.Stream,
        pub fn create(a: std.mem.Allocator, gpu: check.Gpu, stream: cuda.Stream, out: *std.ArrayList(core.contract.gates.Kernel)) !*Self {
            const s = try a.create(Self);
            errdefer a.destroy(s);
            var module = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_attn);
            errdefer module.unload();
            var ctl_module = try cuda.Module.load(gpu.d, &controls_image.bytes);
            errdefer ctl_module.unload();
            const family_name = if (paged) "fn_qsa_scores_tc_paged" else "fn_qsa_scores_tc";
            const production = try module.function(family_name);
            var ctl: [4]cuda.Function = undefined;
            inline for (faults, &ctl) |fault, *f| {
                f.* = try ctl_module.function(std.fmt.comptimePrint("tf_ctl_qsa_scores_tc{s}_bad_{s}", .{ if (paged) "_paged" else "", fault }));
            }
            if (try production.attribute(.max_threads_per_block) < 256) return error.Qwen4AttentionThreads;
            s.* = .{ .module = module, .ctl_module = ctl_module, .cases = undefined, .stream = stream };
            for ([_]common.Control{ .production, .nan, .repeat, .tail, .sums }, &s.cases) |control, *case| {
                case.* = .{ .a = a, .rig = .{ .gpu = gpu, .s = stream }, .control = control, .backend = .{ .production = production, .ctl = ctl } };
                try out.append(a, case.kernel());
            }
            return s;
        }
        pub fn destroy(s: *Self, a: std.mem.Allocator) void {
            s.stream.synchronize() catch return;
            for (&s.cases) |*case| case.deinit();
            s.module.unload();
            s.ctl_module.unload();
            a.destroy(s);
        }
    };
}

pub const Suite = SuiteFor(false);
pub const PagedSuite = SuiteFor(true);
