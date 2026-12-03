//! Focused Ergo contracts using the exact two compiler images supplied on the command line.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const Set = @import("contract_ergo.zig").Set;
const g = core.contract.gates;
const limits = core.contract.limits;
const registry = core.contract.registry;

fn image(init: std.process.Init, path: []const u8) ![]align(16) u8 {
    const data = try std.Io.Dir.cwd().readFileAlloc(init.io, path, init.gpa, .limited(64 * 1024 * 1024));
    defer init.gpa.free(data);
    const aligned = try init.gpa.alignedAlloc(u8, .@"16", data.len);
    @memcpy(aligned, data);
    return aligned;
}

fn usage(a: std.mem.Allocator, ergo: []const u8, tfq: []const u8) !u8 {
    const cubin = core.contract.cubin;
    var cells: usize = 0;
    var caught: usize = 0;
    var problems: usize = 0;
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(a);
    for ([_][]const u8{ ergo, tfq }, [_][]const u8{ "ergo", "tfq5" }) |bytes, image_name| {
        const images = try cubin.images(a, bytes);
        defer cubin.freeImages(a, images);
        for (images) |im| {
            const rel = try cubin.release(a, im.elf) orelse return error.MissingCompilerRelease;
            if (rel.major != 13 or rel.minor != 0) return error.WrongCompilerRelease;
            const target = limits.target(im.sm) orelse return error.UnregisteredSm;
            const at = for (limits.sms, 0..) |sm, i| {
                if (sm.sm == im.sm) break i;
            } else return error.UnregisteredSm;
            const measured = try cubin.kernels(a, im.elf, im.sm);
            defer a.free(measured);
            for (registry.all_cuda) |r| {
                if (!std.mem.startsWith(u8, r.launch.name, "ergo ") or !std.mem.eql(u8, r.launch.image, image_name)) continue;
                const found = for (measured) |k| {
                    if (std.mem.eql(u8, k.name, r.launch.symbol)) break k;
                } else return error.MissingKernel;
                const current = std.meta.eql(r.usage[at], found.usage);
                if (!current) problems += 1;
                problems += try limits.cuda(r.launch, found.usage, target, &text, a);
                var bad = r.launch;
                bad.threads = 1025;
                const red = try limits.cuda(bad, found.usage, target, &text, a);
                if (red == 0) problems += 1 else caught += 1;
                cells += 1;
                std.debug.print("{s} usage sm_{d} {s}: regs {d}, static {d}, bound {d}\n", .{ if (current) "PASS" else "FAIL", im.sm, r.launch.name, found.usage.regs, found.usage.static, found.usage.bound });
            }
        }
    }
    var kernels: usize = 0;
    for (registry.all_cuda) |r| kernels += @intFromBool(std.mem.startsWith(u8, r.launch.name, "ergo "));
    const want = kernels * limits.sms.len; // every Ergo kernel the registry records, at every SM it records
    if (cells != want or caught != want) return error.IncompleteUsageCoverage;
    std.debug.print("SUMMARY ergo_usage cells={d} controls_caught={d} problems={d}\n", .{ cells, caught, problems });
    return if (problems == 0) 0 else 1;
}

pub fn main(init: std.process.Init) !u8 {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const only_usage = args.len == 4 and std.mem.eql(u8, args[1], "--usage");
    if (args.len != 3 and !only_usage) {
        std.debug.print("usage: tf-ergo-contract [--usage] ERGO_FATBIN TFQ_FATBIN\n", .{});
        return 2;
    }
    const first: usize = if (only_usage) 2 else 1;
    const ergo = try image(init, args[first]);
    defer init.gpa.free(ergo);
    const tfq = try image(init, args[first + 1]);
    defer init.gpa.free(tfq);
    if (only_usage) return usage(init.gpa, ergo, tfq);
    var d = try cuda.Driver.open();
    defer d.close();
    var ctx = try cuda.Context.init(&d, 0);
    defer ctx.deinit();
    var stream = try cuda.Stream.init(&d, false);
    defer stream.deinit();
    const gpu: check.Gpu = .{ .d = &d, .ctx = &ctx, .gpa = init.gpa, .io = init.io };
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(init.gpa);
    const set = try init.gpa.create(Set);
    defer init.gpa.destroy(set);
    set.* = .{};
    defer set.deinit();
    try set.addImages(gpu, stream, &list, ergo, tfq);
    var tally: g.Tally = .{};
    try g.runAll(init.gpa, list.items, 0x4552474f, &tally);
    var errors = tally.problems();
    const sm: u32 = @intCast(try ctx.capability());
    const target = limits.target(sm) orelse return error.UnregisteredSm;
    const at = for (limits.sms, 0..) |s, i| {
        if (s.sm == sm) break i;
    } else return error.UnregisteredSm;
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(init.gpa);
    for (registry.all_cuda) |record| {
        if (!std.mem.startsWith(u8, record.launch.name, "ergo ")) continue;
        const mod = if (std.mem.eql(u8, record.launch.image, "ergo")) set.module.?.mod else set.tfq_module.?.mod;
        const sym = try init.gpa.dupeSentinel(u8, record.launch.symbol, 0);
        defer init.gpa.free(sym);
        const f = try mod.function(sym);
        const actual: limits.Usage = .{ .regs = @intCast(try f.attribute(.num_regs)), .static = @intCast(try f.attribute(.shared_size_bytes)), .bound = @intCast(try f.attribute(.max_threads_per_block)) };
        const expected = record.usage[at];
        const same = actual.regs == expected.regs and actual.static == expected.static and actual.bound == expected.bound;
        if (!same) errors += 1;
        errors += try limits.cuda(record.launch, actual, target, &text, init.gpa);
        std.debug.print("{s} limits {s} sm_{d}: regs {d}, shared {d}, bound {d}\n", .{ if (same) "PASS" else "FAIL", record.launch.name, sm, actual.regs, actual.static, actual.bound });
    }
    std.debug.print("{s}SUMMARY ergo passed={d} kernels={d} controls_caught={d} controls={d} problems={d}\n", .{ text.items, tally.passed, tally.kernels, tally.caught, tally.controls, errors });
    return if (errors == 0) 0 else 1;
}
