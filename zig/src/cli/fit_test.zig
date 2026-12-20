const std = @import("std");
const core = @import("core");
const fit = @import("fit.zig");
const fit_domains = core.fit_domains;
const fit_contract = core.fit_contract;
const fit_receipt = core.fit_receipt;
const plan = core.low_memory_plan;

const GiB = fit_domains.GiB;
const MiB: u64 = 1 << 20;

/// A mock family priced from checkpoint headers against a declared 16 GiB card; no device is opened.
pub const Recorder = struct {
    measures: u32 = 0,
    families: u32 = 0,
    device_allocations: u32 = 0,
    architecture: []const u8 = "mock",
    blocked: ?fit_contract.Blocked = null,
    priced: bool = true,
    placements: [1]plan.Placement = undefined,
    domains: [1]fit_domains.Domain = .{fit_domains.declared(.discrete, .card, 16 * GiB)},

    fn family(ctx: *const anyopaque, _: std.mem.Allocator, meta: core.fit_checkpoint.Metadata) anyerror!?fit_contract.Family {
        const r: *Recorder = @ptrCast(@alignCast(@constCast(ctx)));
        r.families += 1;
        if (!std.mem.eql(u8, meta.model_type, "mock")) return null;
        r.placements = .{.{ .name = "resident", .checkpoint = meta.identity, .target = .{ .device = meta.weight_bytes } }};
        const model: plan.Model = .{ .checkpoint = meta.identity, .weight_bytes = meta.weight_bytes, .max_context = meta.trained_context.?, .max_streams = 64, .kv = .{ .stream_bytes = 256 * MiB, .stream_token_bytes = 65536 }, .scratch = .{ .fixed_bytes = GiB } };
        const limits: core.fit_request.Limits = .{ .trained_context = meta.trained_context.?, .default_context = 65536, .max_streams = 64, .cache_target = GiB, .cache_floor = GiB };
        return .{ .name = "Mock", .limits = limits, .costs = if (r.priced) .{ .model = model, .placements = &r.placements } else null, .missing = "kv_cache" };
    }

    fn measure(ctx: *const anyopaque, _: std.mem.Allocator, _: std.Io) anyerror!fit_contract.Measured {
        const r: *Recorder = @ptrCast(@alignCast(@constCast(ctx)));
        r.measures += 1;
        return .{ .backend = "mock", .architecture = r.architecture, .domains = &r.domains, .blocked = r.blocked, .measured_at_ns = 42 };
    }

    pub fn source(r: *Recorder) fit.Source {
        return .{ .ctx = r, .family = family, .measure = measure };
    }
};

const header = "{\"w\":{\"dtype\":\"U8\",\"shape\":[12884901888],\"data_offsets\":[0,12884901888]}}";
const config = "{\"model_type\":\"mock\",\"max_position_embeddings\":65536}";

/// A cached checkpoint: config.json and one sparse 12 GiB shard whose payload is never written; reading it would stall.
pub fn checkpoint(a: std.mem.Allocator, tmp: *std.testing.TmpDir, model_type: []const u8) ![]const u8 {
    const io = std.testing.io;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = try std.fmt.allocPrint(a, "{{\"model_type\":\"{s}\",\"max_position_embeddings\":65536}}", .{model_type}) });
    var file = try tmp.dir.createFile(io, "model.safetensors", .{});
    defer file.close(io);
    markSparse(file);
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, header.len, .little);
    try file.writePositionalAll(io, &len, 0);
    try file.writePositionalAll(io, header, 8);
    try file.setLength(io, 8 + header.len + 12 * GiB);
    return tmp.dir.realPathFileAlloc(io, ".", a);
}

test "auto fit: A01 fit --json dispatches on a cached checkpoint, reads only metadata and opens no device" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try checkpoint(a, &tmp, "mock");
    var problem: core.fit_checkpoint.Problem = undefined;
    const meta = (try core.fit_checkpoint.read(a, std.testing.io, dir, &problem)).?;
    try std.testing.expectEqual(12 * GiB, meta.weight_bytes);
    try std.testing.expectEqual(@as(u64, config.len + 8 + header.len), meta.read_bytes);
    try std.testing.expectEqual(@as(?u32, 65536), meta.trained_context);
    var rec: Recorder = .{};
    var out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try fit.run(a, std.testing.io, &out.writer, dir, fit.parse(&.{ dir, "--json" }).?, rec.source()));
    try std.testing.expectEqual(@as(u32, 1), rec.measures);
    try std.testing.expectEqual(@as(u32, 1), rec.families);
    try std.testing.expectEqual(@as(u32, 0), rec.device_allocations);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    const policy = parsed.value.object.get("policy").?.object;
    try std.testing.expectEqualStrings("fits", policy.get("reason").?.string);
    try std.testing.expectEqual(@as(i64, 12288), policy.get("context").?.integer);
    try std.testing.expectEqual(@as(i64, 1), policy.get("streams").?.integer);
    try std.testing.expectEqual(@as(i64, 12 * GiB), policy.get("peaks").?.object.get("weights").?.integer);
    try std.testing.expectEqualStrings(&std.fmt.bytesToHex(meta.identity, .lower), policy.get("checkpoint").?.string);
    try std.testing.expectEqual(@as(i64, 42), parsed.value.object.get("snapshot").?.object.get("measured_at_ns").?.integer);
    var again: std.Io.Writer.Allocating = .init(a);
    _ = try fit.run(a, std.testing.io, &again.writer, dir, fit.parse(&.{ dir, "--json" }).?, rec.source());
    try std.testing.expectEqualStrings(out.written(), again.written());
    var prose: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 1), try fit.run(a, std.testing.io, &prose.writer, dir, fit.parse(&.{ dir, "--context", "65536" }).?, rec.source()));
    try std.testing.expectEqualStrings("No load attempted: fixed context 65536 needs 3.25 GiB more; retry with --context 12288.\n", prose.written());
}

/// The serve arguments `serve --auto-fit` reads, as the serve parser stores them.
const ServeArgs = struct {
    context: ?i64 = null,
    parallel: []const u8 = "auto",
    parallel_named: bool = false,
    prompt_cache_gib: ?f64 = null,
    kv_cache: []const u8 = "bf16",
    ssd_experts_gib: ?f64 = null,
    embedding_residency: ?u8 = null,
};

test "auto fit: A01 serve --auto-fit reaches the same request and receipt as fit, and fills only an omitted context" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try checkpoint(a, &tmp, "mock");
    var rec: Recorder = .{};
    const cases = [_]struct { argv: []const []const u8, serve: ServeArgs, context: ?i64 }{
        .{ .argv = &.{}, .serve = .{}, .context = 12288 },
        .{ .argv = &.{ "--context", "65536" }, .serve = .{ .context = 65536 }, .context = null },
        .{ .argv = &.{ "--parallel", "1", "--kv-cache", "bf16" }, .serve = .{ .parallel = "1", .parallel_named = true }, .context = 12288 },
        .{ .argv = &.{ "--prompt-cache-gib", "0.5" }, .serve = .{ .prompt_cache_gib = 0.5 }, .context = 20480 },
    };
    for (cases) |case| {
        const argv = try std.mem.concat(a, []const u8, &.{ &.{dir}, case.argv });
        const from_cli = try fit.receipt(a, std.testing.io, dir, fit.parse(argv).?.flags, rec.source());
        const from_serve = try fit.receipt(a, std.testing.io, dir, fit.serveFlags(case.serve), rec.source());
        try std.testing.expectEqual(try from_cli.policyIdentity(a), try from_serve.policyIdentity(a));
        try std.testing.expectEqual(case.context, fit.serveContext(from_serve));
    }
}

test "auto fit: A01 typed reasons exit 2 before any capacity: bad flags, checkpoints, formats, families and devices" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try checkpoint(a, &tmp, "mock");
    var rec: Recorder = .{};
    const Case = struct { flags: core.fit_request.Flags = .{}, reason: fit_receipt.Reason };
    try std.testing.expect(fit.parse(&.{ dir, "--wat", "1" }) == null and fit.parse(&.{ dir, "--context" }) == null and fit.parse(&.{}) == null);
    for ([_][]const u8{ "abc", "-1" }) |text| {
        const r = try fit.receipt(a, io, dir, .{ .parallel = text, .parallel_named = true }, rec.source());
        try std.testing.expectEqual(fit_receipt.Reason.usage, r.reason);
        try std.testing.expectEqual(@as(u8, 2), r.exit());
    }
    try std.testing.expectEqual(@as(u32, 0), rec.measures);
    for ([_][]const u8{ "0", "auto", "unlimited" }) |text| {
        const flags = fit.parse(&.{ dir, "--parallel", text }).?.flags;
        const r = try fit.receipt(a, io, dir, flags, rec.source());
        try std.testing.expectEqual(fit_receipt.Reason.fits, r.reason);
        try std.testing.expectEqual(@as(u8, 0), r.exit());
        try std.testing.expectEqual(core.fit_request.Provenance.auto, r.request.lanes.provenance);
    }
    for ([_]Case{ .{ .flags = .{ .kv_cache = "fp8" }, .reason = .usage }, .{ .reason = .fits } }) |case|
        try std.testing.expectEqual(case.reason, (try fit.receipt(a, io, dir, case.flags, rec.source())).reason);
    rec.priced = false;
    try std.testing.expectEqual(fit_receipt.Reason.unpriced_component, (try fit.receipt(a, io, dir, .{}, rec.source())).reason);
    rec.blocked = .{ .reason = .unsupported_architecture, .detail = "gfx942" };
    rec.domains = .{fit_domains.declared(.discrete, .card, 192 * GiB)};
    const cdna3 = try fit.receipt(a, io, dir, .{}, rec.source());
    try std.testing.expectEqual(fit_receipt.Reason.unsupported_architecture, cdna3.reason);
    try std.testing.expectEqual(@as(u8, 2), cdna3.exit());
    rec = .{};
    var other = std.testing.tmpDir(.{});
    defer other.cleanup();
    const unknown = try checkpoint(a, &other, "not_a_family");
    try std.testing.expectEqual(fit_receipt.Reason.unsupported_architecture, (try fit.receipt(a, io, unknown, .{}, rec.source())).reason);
    var gguf = std.testing.tmpDir(.{});
    defer gguf.cleanup();
    try gguf.dir.writeFile(io, .{ .sub_path = "config.json", .data = config });
    try gguf.dir.writeFile(io, .{ .sub_path = "model.gguf", .data = "GGUF" });
    const gguf_dir = try gguf.dir.realPathFileAlloc(io, ".", a);
    try std.testing.expectEqual(fit_receipt.Reason.unsupported_format, (try fit.receipt(a, io, gguf_dir, .{}, rec.source())).reason);
    try gguf.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{" });
    try std.testing.expectEqual(fit_receipt.Reason.invalid_checkpoint, (try fit.receipt(a, io, gguf_dir, .{}, rec.source())).reason);
    try std.testing.expectEqual(@as(u32, 0), rec.device_allocations);
}

// Windows requires FSCTL_SET_SPARSE before extending a file across unwritten GiB ranges on NTFS.
fn markSparse(file: std.Io.File) void {
    if (@import("builtin").os.tag == .windows) {
        const w = std.os.windows;
        const api = struct {
            extern "kernel32" fn DeviceIoControl(
                handle: w.HANDLE,
                control: w.DWORD,
                input: ?*const anyopaque,
                input_bytes: w.DWORD,
                output: ?*anyopaque,
                output_bytes: w.DWORD,
                returned_bytes: *w.DWORD,
                overlapped: ?*anyopaque,
            ) callconv(.winapi) w.BOOL;
        };
        const FSCTL_SET_SPARSE: w.DWORD = 0x000900c4;
        var returned: w.DWORD = 0;
        _ = api.DeviceIoControl(file.handle, FSCTL_SET_SPARSE, null, 0, null, 0, &returned, null);
    }
}
