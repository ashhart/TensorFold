//! CDNA3 live and object audits use their own compiler measurements and resource model.
const std = @import("std");
const hip = @import("hip");
const records = @import("core").contract.hip_records;
const hsaco = @import("core").contract.hsaco;
const cdna = records.gfx942;

pub fn accepts(arch: []const u8) bool {
    return std.mem.eql(u8, arch, "gfx942") or std.mem.startsWith(u8, arch, "gfx942:");
}

pub fn table(a: std.mem.Allocator, list: []const records.Record) !usize {
    const n = try cdna.check(a, list, false);
    std.debug.print("{s} limits gfx942: {d} launches joined to compiler-bound wave64 measurements, {d} problems\n", .{ if (n == 0) "PASS" else "FAIL", list.len, n });
    return n;
}

fn control(record: records.Record) bool {
    return std.mem.startsWith(u8, record.launch.name, "control");
}

fn compare(a: std.mem.Allocator, record: records.Record, actual: hsaco.Kernel) !bool {
    const expected = cdna.find(cdna.launchSymbol(record.launch)) orelse return error.MissingGfx942Measurement;
    if (!std.meta.eql(actual.usage, expected.usage) or actual.agprs != expected.agprs)
        return error.Gfx942CompilerResourcesChanged;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    const problems = try cdna.problems(a, record.launch, expected.*, &out);
    if (out.items.len > 0) std.debug.print("{s}", .{out.items});
    return if (control(record)) problems > 0 else problems == 0;
}

pub fn live(a: std.mem.Allocator, r: *const hip.Runtime, ctx: hip.Context, arch: []const u8, list: []const records.Record, comptime image: anytype) !usize {
    _ = try hip.caps.resourceIndex(arch, [_]cdna.Architecture{cdna.architecture});
    var n: usize = 0;
    const attributes = [_]struct { hip.abi.DeviceAttribute, u32 }{
        .{ .max_threads_per_block, cdna.architecture.threads },
        .{ .max_shared_memory_per_block, cdna.architecture.lds },
        .{ .warp_size, cdna.architecture.wave },
    };
    for (attributes) |attribute| {
        const actual = try ctx.attribute(attribute[0]);
        if (actual != attribute[1]) n += 1;
        std.debug.print("{s} limits gfx942 device {t}: {d}, expected {d}\n", .{ if (actual == attribute[1]) "PASS" else "FAIL", attribute[0], actual, attribute[1] });
    }
    for (list) |record| {
        const symbol = cdna.launchSymbol(record.launch);
        if (cdna.isUnserved(symbol)) {
            std.debug.print("N/A limits gfx942 {s}: WMMA unavailable in the native capability row\n", .{record.launch.name});
            continue;
        }
        const bytes = try image(record.launch.image);
        const kernels = try hsaco.kernels(a, bytes);
        defer a.free(kernels);
        const metadata = hsaco.find(kernels, symbol) orelse return error.SymbolNotInImage;
        const current = try compare(a, record, metadata);
        var module = try hip.Module.load(r, bytes);
        defer module.unload();
        const name = try a.dupeSentinel(u8, symbol, 0);
        defer a.free(name);
        const function = try module.function(name);
        const regs = try function.attribute(.num_regs);
        const lds = try function.attribute(.shared_size_bytes);
        const threads = try function.attribute(.max_threads_per_block);
        const same = regs == metadata.usage.vgprs and lds == metadata.usage.lds;
        const fits = record.launch.threads <= threads and @as(u64, metadata.usage.lds) + record.launch.dynamic <= cdna.architecture.lds;
        const good = current and same and (if (control(record)) !fits else fits);
        if (!good) n += 1;
        std.debug.print("{s} limits gfx942 {s}: {d} VGPR high-water, {d} AGPRs, {d} LDS, {d} threads\n", .{ if (!good) "FAIL" else if (control(record)) "RED" else "PASS", record.launch.name, metadata.usage.vgprs, metadata.agprs, metadata.usage.lds, record.launch.threads });
    }
    return n;
}

pub fn objects(a: std.mem.Allocator, io: std.Io, dir: []const u8, list: []const records.Record, comptime file: anytype) !usize {
    const stamp_path = try std.fmt.allocPrint(a, "{s}/gfx942/compiler-version.txt", .{dir});
    defer a.free(stamp_path);
    const stamp = try std.Io.Dir.cwd().readFileAlloc(io, stamp_path, a, .limited(16 * 1024));
    defer a.free(stamp);
    var lines = std.mem.splitScalar(u8, cdna.compiler, '\n');
    while (lines.next()) |line| {
        if ((std.mem.startsWith(u8, line, "HIP version:") or std.mem.startsWith(u8, line, "AMD clang version")) and
            std.mem.indexOf(u8, stamp, line) == null) return error.Gfx942CompilerIdentityChanged;
    }
    var n: usize = 0;
    for (list) |record| {
        const symbol = cdna.launchSymbol(record.launch);
        if (cdna.isUnserved(symbol)) continue;
        const path = try file(a, dir, "gfx942", record.launch.image);
        defer a.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 28));
        defer a.free(bytes);
        const kernels = try hsaco.kernels(a, bytes);
        defer a.free(kernels);
        const metadata = hsaco.find(kernels, symbol) orelse return error.SymbolNotInImage;
        const good = try compare(a, record, metadata);
        if (!good) n += 1;
        std.debug.print("{s} limits gfx942 object {s}\n", .{ if (!good) "FAIL" else if (control(record)) "RED" else "PASS", record.launch.name });
    }
    return n;
}
