//! tf-xpu-nanbeige43_contract-test [--device N] [--only TEXT]: gates 1 to 4, each control red, gate 5 live.
const std = @import("std");
const core = @import("core");
const kit = @import("nanbeige43_contract_kit.zig");
const proj = @import("nanbeige43_contract_proj.zig");
const ops = @import("nanbeige43_contract_ops.zig");

const g = core.contract.gates;
const limits = core.contract.xpu_limits;
const records = core.contract.nanbeige43_xpu_records;
const Mutation = kit.Mutation;

fn ms(io: std.Io) i96 {
    return @divTrunc(std.Io.Clock.awake.now(io).toNanoseconds(), std.time.ns_per_ms);
}

/// Every test on the heap (the gates hold pointers to them): each kernel, then its control.
const Suite = struct {
    a: std.mem.Allocator,
    frees: std.ArrayList(Free) = .empty,

    const Free = struct { ctx: *anyopaque, f: *const fn (std.mem.Allocator, *anyopaque) void };

    fn add(s: *Suite, comptime T: type, out: *std.ArrayList(g.Kernel), only: ?[]const u8, value: T) !void {
        const x = try s.a.create(T);
        x.* = value;
        try s.frees.append(s.a, .{ .ctx = x, .f = struct {
            fn f(a: std.mem.Allocator, p: *anyopaque) void {
                const t: *T = @ptrCast(@alignCast(p));
                t.deinit();
                a.destroy(t);
            }
        }.f });
        const k = x.kernel();
        if (only == null or std.mem.indexOf(u8, k.spec.name, only.?) != null) try out.append(s.a, k);
    }

    fn deinit(s: *Suite) void {
        for (s.frees.items) |e| e.f(s.a, e.ctx);
        s.frees.deinit(s.a);
    }
};

fn collect(s: *Suite, dev: *kit.Dev, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !void {
    const a = s.a;
    // the window kernels against float64, each format's controls; the one-row kernels against their bits
    const window = [_]struct { proj.Fmt, []const Mutation }{
        .{ .w4, &.{ .none, .w4_zero_nibble, .w4_code_offset } },
        .{ .w8, &.{ .none, .w8_unsigned } },
        .{ .head, &.{ .none, .head_pairs_swapped } },
    };
    for (window) |w| for (w[1]) |m| try s.add(proj.Proj, out, only, try proj.Proj.init(a, dev, m, w[0]));
    for ([_]proj.Fmt{ .w4, .w8, .head }) |f| for ([_]Mutation{ .none, .mv_blocks_reversed }) |m| try s.add(proj.Proj, out, only, try proj.Proj.initRow(a, dev, m, f));
    for ([_]u32{ 5, 2000 }) |pos0| for ([_]Mutation{ .none, .rope_turns_back, .rope_k_angle_row }) |m| try s.add(ops.Rope, out, only, try ops.Rope.init(a, dev, m, pos0));
    for ([_]Mutation{ .none, .attn_reads_ahead, .attn_wrong_group }) |m| try s.add(ops.Attn, out, only, try ops.Attn.init(a, dev, m));
    for ([_]Mutation{ .none, .rms_no_weight }) |m| try s.add(ops.Rms, out, only, try ops.Rms.init(a, dev, m));
    for ([_]Mutation{ .none, .swiglu_swapped }) |m| try s.add(ops.Swiglu, out, only, try ops.Swiglu.init(a, dev, m));
}

const KernelProps = @import("xpu").ze.KernelProperties;

/// Gate 5 on this card: its properties against the Gen12LP row, each loaded kernel against its record, the control red.
fn live(a: std.mem.Allocator, dev: *kit.Dev) !usize {
    var n: usize = 0;
    const t = limits.gen12lp;
    const p = dev.ctx.gpu.props;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    const device = limits.Device{ .deviceId = p.deviceId, .numEUsPerSubslice = p.numEUsPerSubslice, .numThreadsPerEU = p.numThreadsPerEU, .physicalEUSimdWidth = p.physicalEUSimdWidth, .numSlices = p.numSlices, .numSubslicesPerSlice = p.numSubslicesPerSlice };
    const row = try limits.liveRow(device, t, &out, a);
    n += row;
    std.debug.print("{s} limits live {s}: PCI id 0x{x}, {d} EUs a subslice, {d} threads an EU, SIMD {d}, {d} slices x {d} subslices{s}", .{
        if (row == 0) "PASS" else "FAIL", t.name, device.deviceId, device.numEUsPerSubslice, device.numThreadsPerEU, device.physicalEUSimdWidth, device.numSlices, device.numSubslicesPerSlice, if (out.items.len > 0) ": " else "\n",
    });
    if (out.items.len > 0) std.debug.print("{s}", .{out.items});
    for (records.records) |rec| {
        out.clearRetainingCapacity();
        const img = std.meta.stringToEnum(kit.Image, rec.launch.image) orelse return error.UnknownImage;
        const sym = try a.allocSentinel(u8, rec.launch.symbol.len, 0);
        defer a.free(sym);
        @memcpy(sym, rec.launch.symbol);
        var k = try (try dev.module(img, .none)).kernelAt(sym);
        defer k.deinit();
        var props: KernelProps = .{};
        try dev.ctx.d.check(dev.ctx.d.api.zeKernelGetProperties(k.handle, &props), "zeKernelGetProperties");
        const u = rec.usage;
        const loaded = limits.Loaded{
            .threads = if (props.requiredGroupSize[0] == 0) u.threads else props.requiredGroupSize,
            .sub_group = if (props.requiredSubgroupSize == 0) u.sub_group else props.requiredSubgroupSize,
            .max_sub_group = if (props.maxSubgroupSize == 0) u.sub_group else props.maxSubgroupSize,
            .slm = props.localMemSize,
            .spill = props.spillMemSize,
            .args = props.numKernelArgs,
        };
        const problems = try limits.liveKernel(rec.launch, u, loaded, rec.args, t, &out, a);
        const fits = try limits.fits(rec.launch, t, &out, a);
        n += problems + fits;
        const items = @as(u64, loaded.threads[0]) * loaded.threads[1] * loaded.threads[2];
        std.debug.print("{s} limits live {s}: {d} work-items, sub-group {d} (required {d}, the kernel's most {d}), {d} SLM bytes, " ++
            "{d} spill bytes, {d} private bytes, {d} arguments{s}", .{
            if (problems + fits != 0) "FAIL" else "PASS", rec.launch.name, items,        loaded.sub_group,     props.requiredSubgroupSize,
            props.maxSubgroupSize,                        loaded.slm,      loaded.spill, props.privateMemSize, loaded.args,
            if (out.items.len > 0) ": " else "\n",
        });
        if (out.items.len > 0) std.debug.print("{s}", .{out.items});
    }
    out.clearRetainingCapacity();
    const red = try limits.fits(records.control.launch, t, &out, a);
    if (red == 0) n += 1;
    std.debug.print("{s} limits live {s}: declared only{s}", .{ if (red != 0) "RED " else "MISSED", records.control.launch.name, if (out.items.len > 0) ": " else "\n" });
    if (out.items.len > 0) std.debug.print("{s}", .{out.items});
    return n;
}

pub fn main(init: std.process.Init) !u8 {
    const a = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const usage = "usage: tf-xpu-nanbeige43_contract-test [--device N] [--only TEXT]\n";
    var ordinal: ?u32 = null;
    var only: ?[]const u8 = null;
    var i: usize = 1;
    while (i < args.len) : (i += 2) {
        if (i + 1 >= args.len) {
            std.debug.print(usage, .{});
            return 2;
        }
        if (std.mem.eql(u8, args[i], "--device")) {
            ordinal = std.fmt.parseInt(u32, args[i + 1], 10) catch {
                std.debug.print(usage, .{});
                return 2;
            };
        } else if (std.mem.eql(u8, args[i], "--only")) only = args[i + 1] else {
            std.debug.print(usage, .{});
            return 2;
        }
    }
    var dev: kit.Dev = undefined;
    dev.init(ordinal) catch |e| {
        std.debug.print("FAIL nanbeige43_contract: no card opened ({t})\n", .{e});
        return 1;
    };
    defer dev.deinit();
    var suite: Suite = .{ .a = a };
    defer suite.deinit();
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(a);
    try collect(&suite, &dev, &kernels, only);
    var t: g.Tally = .{};
    const t0 = ms(init.io);
    try g.runAll(a, kernels.items, 0x7437, &t);
    const t1 = ms(init.io);
    const lim = if (only == null) try live(a, &dev) else 0;
    const t2 = ms(init.io);
    const tally = .{ t.kernels, t.passed, t.failed, t.known, t.controls, t.caught, t.missed, lim, t1 - t0, t2 - t1 };
    std.debug.print("SUMMARY {s} 0x{x} {d} kernels: {d} pass gates 1-4, {d} fail, {d} known findings; {d} controls: " ++
        "{d} red as planted, {d} missed; {d} limit problems; gates {d} ms, limits {d} ms\n", .{ limits.gen12lp.name, dev.ctx.gpu.props.deviceId } ++ tally);
    return @intCast(@min(t.problems() + lim, 255));
}
