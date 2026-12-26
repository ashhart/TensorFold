//! `doctor --golden10`: the table against the audited engine, the receipt hash, the snapshot proof, dispatch.
const std = @import("std");
const T = std.testing;
const cli = @import("cli.zig");
const doctor = @import("doctor.zig");
const fit = @import("fit_recommend.zig");
const g10 = @import("doctor_golden10.zig");
const receipt = @import("doctor_receipt.zig");
const snapshot = @import("doctor_snapshot.zig");
const hib = @import("core").agent_hibernate;
const GiB = fit.GiB;

fn mac(total: u64) g10.Host {
    const hw: fit.HardwareProfile = .{ .name = "test Mac", .backend = .metal, .total_mem_bytes = total, .avail_mem_bytes = total, .is_unified_memory = true, .supports_metal4 = true };
    return .{ .hw = hw, .class = g10.classOf(hw), .memory_known = true };
}

fn rowById(rows: []const g10.Row, id: []const u8) g10.Row {
    for (rows) |r| if (std.mem.eql(u8, r.id, id)) return r;
    @panic("no such row");
}

test "golden10: ten distinct pairs, each audited one priced by a catalog entry that admits its backend" {
    try T.expectEqual(@as(usize, 10), g10.table.len);
    var audited: usize = 0;
    for (g10.table, 0..) |p, i| {
        for (g10.table[0..i]) |q| try T.expect(!std.mem.eql(u8, p.id, q.id));
        const id = p.catalog_id orelse continue;
        const c = g10.findCandidate(id) orelse return error.TestUnexpectedResult;
        try T.expect(c.backends.supports(p.backend));
        try T.expectEqualStrings(c.format, p.format.?);
        audited += 1;
    }
    try T.expectEqual(@as(usize, 4), audited);
}

test "golden10: an audited pair carries the engine's own verdict and sizes, unchanged" {
    for ([_]u64{ 16 * GiB, 96 * GiB, 192 * GiB, 512 * GiB }) |total| {
        const host = mac(total);
        for (g10.table) |p| {
            const row = g10.judge(host, p, g10.golden_tier);
            const id = p.catalog_id orelse continue;
            if (p.backend != .metal) continue;
            const rec = fit.evaluate(host.hw, .coding, g10.findCandidate(id).?);
            try T.expectEqual(rec.fit, row.fit_tier.?);
            try T.expectEqual(rec.usable_mem_bytes, row.usable_mem_bytes.?);
            try T.expectEqualStrings(rec.reason, row.reason);
            if (rec.fits) {
                try T.expectEqual(rec.estimated_footprint_bytes, row.footprint_bytes.?);
                try T.expectEqual(rec.headroom_bytes, row.headroom_bytes.?);
                try T.expectEqual(rec.usable_mem_bytes, row.footprint_bytes.? + row.headroom_bytes.?);
            } else try T.expectEqual(@as(?u64, null), row.headroom_bytes);
        }
    }
}

test "golden10: a big Mac fits Flash Next, a small one is an OOM risk, other backends and unaudited pairs are not judged" {
    const big = g10.judgeTable(mac(512 * GiB));
    try T.expectEqual(g10.Status.fits, rowById(&big, "flash-next-4bit/metal").status);
    try T.expect(rowById(&big, "flash-next-4bit/metal").headroom_bytes.? > 0);
    try T.expectEqual(g10.Status.other_backend, rowById(&big, "flash-next-4bit/cuda").status);
    const small = g10.judgeTable(mac(16 * GiB));
    const oom = rowById(&small, "flash-next-4bit/metal");
    try T.expectEqual(g10.Status.oom_risk, oom.status);
    try T.expectEqual(fit.FitTier.too_large, oom.fit_tier.?);
    try T.expectEqual(g10.findCandidate("qwen3.8-flash-next-4bit").?.weights_bytes, oom.weights_bytes.?);
    for ([_][]const u8{ "qwen4/metal", "deepseek-v4.1/cuda", "muse-glimmer/metal" }) |id| {
        const r = rowById(&big, id);
        try T.expectEqual(g10.Status.not_audited, r.status);
        try T.expectEqual(@as(?u64, null), r.weights_bytes);
        try T.expectEqual(@as(?fit.FitTier, null), r.fit_tier);
    }
    const s = g10.summarize(&big);
    try T.expectEqual(@as(u32, 6), s.not_audited);
    try T.expectEqual(@as(u32, 10), s.fits + s.tight + s.oom_risk + s.needs_cluster + s.unsupported_hardware + s.other_backend + s.not_audited + s.not_measured);
}

test "golden10: memory that was not read judges nothing; a CPU machine's fits are experimental only" {
    var host = mac(512 * GiB);
    host.memory_known = false;
    const rows = g10.judgeTable(host);
    try T.expectEqual(g10.Status.not_measured, rowById(&rows, "flash-next-4bit/metal").status);
    try T.expectEqual(@as(?u64, null), rowById(&rows, "flash-next-4bit/metal").usable_mem_bytes);
    try T.expect(g10.memoryKnown(true, 64 * GiB, 32 * GiB) and !g10.memoryKnown(true, 64 * GiB, 0) and !g10.memoryKnown(false, 0, 8 * GiB));
    const cpu_hw: fit.HardwareProfile = .{ .backend = .cpu, .total_mem_bytes = 64 * GiB, .avail_mem_bytes = 64 * GiB };
    const cpu: g10.Host = .{ .hw = cpu_hw, .class = g10.classOf(cpu_hw), .memory_known = true };
    try T.expectEqual(g10.DeviceClass.cpu, cpu.class);
    for (g10.judgeTable(cpu)) |r| try T.expect(r.status == .other_backend or r.status == .not_audited);
    const others = try g10.judgeExperimental(T.allocator, cpu);
    defer T.allocator.free(others);
    try T.expect(others.len > 0);
    for (others) |r| {
        try T.expectEqualStrings(g10.experimental_tier, r.tier);
        try T.expect(g10.findCandidate(r.id).?.backends.supports(.cpu));
    }
    const gb10_hw: fit.HardwareProfile = .{ .backend = .cuda, .total_mem_bytes = 128 * GiB, .is_unified_memory = true };
    try T.expectEqual(g10.DeviceClass.cuda_unified, g10.classOf(gb10_hw));
}

fn body(a: std.mem.Allocator) !receipt.Body {
    const host = mac(96 * GiB);
    const rows = try a.dupe(g10.Row, &g10.judgeTable(host));
    return .{
        .hardware = .{ .device_class = host.class, .backend = "metal", .chip = "test", .memory_bytes = 96 * GiB, .gpu_limit_bytes = null, .devices = 1, .unified_memory = true, .model_cache_free_bytes = null },
        .golden10 = rows,
        .summary = g10.summarize(rows),
        .experimental = try g10.judgeExperimental(a, host),
        .snapshot = null,
        .measures = .{ .probe_to_report = receipt.elapsed(5, 12), .peak_rss = receipt.peakRss() },
    };
}

test "golden10 receipt: the body hashes to its digest; a changed byte, digest or frame is refused" {
    var arena: std.heap.ArenaAllocator = .init(T.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const doc = try receipt.encodeAlloc(a, try body(a));
    const digest = try receipt.check(a, doc);
    var direct: [32]u8 = undefined;
    const start = std.mem.indexOf(u8, doc, "\"body\":").? + "\"body\":".len;
    std.crypto.hash.sha2.Sha256.hash(doc[start .. doc.len - 2], &direct, .{});
    try T.expectEqualSlices(u8, &direct, &digest);
    const flipped = try a.dupe(u8, doc);
    flipped[std.mem.indexOf(u8, flipped, "\"oom_risk\":").? + 11] ^= 1;
    try T.expectError(error.BodyHashMismatch, receipt.check(a, flipped));
    const bad_digest = try a.dupe(u8, doc);
    bad_digest[std.mem.indexOf(u8, bad_digest, "body_sha256\":\"").? + 14] ^= 1;
    if (receipt.check(a, bad_digest)) |_| return error.TestUnexpectedResult else |e| try T.expect(e == error.BodyHashMismatch or e == error.NotAReceipt);
    try T.expectError(error.NotAReceipt, receipt.check(a, "{}"));
    try T.expectError(error.BodyHashMismatch, receipt.check(a, doc[0 .. doc.len - 3]));
    const reframed = try a.dupe(u8, doc);
    reframed[std.mem.indexOf(u8, reframed, "\"body\":").? + 4] = 'x';
    try T.expectError(error.NotAReceipt, receipt.check(a, reframed));
    const parsed = try std.json.parseFromSlice(std.json.Value, a, doc[start .. doc.len - 2], .{});
    const m = parsed.value.object.get("measures").?.object;
    try T.expectEqualStrings("measured", m.get("probe_to_report").?.object.get("status").?.string);
    try T.expectEqual(@as(i64, 7), m.get("probe_to_report").?.object.get("value").?.integer);
    try T.expectEqualStrings("not_measured", m.get("energy").?.object.get("status").?.string);
    try T.expect(m.get("energy").?.object.get("value").? == .null);
    try T.expectEqualStrings("not_measured", parsed.value.object.get("readiness").?.object.get("status").?.string);
    try T.expectEqual(@as(usize, 10), parsed.value.object.get("golden10").?.array.items.len);
    try T.expectEqual(@as(?u64, null), receipt.elapsed(9, 3).value);
}

fn frozen(a: std.mem.Allocator) ![]u8 {
    var kv: [64]u8 = undefined;
    for (&kv, 0..) |*b, i| b.* = @truncate(i * 7 + 3);
    var r = try hib.freeze(a, .{ .model_digest = @splat(1), .contract_digest = @splat(2), .layers = 1, .kv_heads = 1, .head_dim = 4, .seq_len = 2, .prompt_len = 2, .vocab_size = 4, .tokens = &.{ 11, 12 }, .kv_bytes = &kv, .tool_state_json = "{\"t\":1}" });
    defer r.deinit();
    return a.dupe(u8, r.bytes);
}

test "golden10 snapshot: thaw, refreeze and fork keep the state hash; one changed byte fails closed" {
    var arena: std.heap.ArenaAllocator = .init(T.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const bytes = try frozen(a);
    const p = try snapshot.prove(a, T.allocator, bytes);
    try T.expect(p.exact());
    try T.expectEqualStrings(p.state_sha256.?, p.refreeze_state_sha256.?);
    try T.expectEqualStrings(p.state_sha256.?, p.fork_parent_sha256.?);
    try T.expect(p.refreeze_file_identical.?);
    try T.expect(p.fork_pages_shared.? >= 1);
    for ([_]usize{ 0, 40, bytes.len - 1 }) |at| {
        const bad = try a.dupe(u8, bytes);
        bad[at] ^= 0x20;
        const f = try snapshot.prove(a, T.allocator, bad);
        try T.expect(!f.exact());
        try T.expectEqualStrings("inspect", f.failed_step.?);
        try T.expectEqual(@as(?[]const u8, null), f.state_sha256);
    }
}

test "golden10 flags: a receipt or snapshot implies the report; a URL or a check alongside is a usage error" {
    try T.expect(doctor.parseArgs(&.{"--golden10"}).?.golden10);
    try T.expect(doctor.parseArgs(&.{ "--receipt", "r.json" }).?.golden10);
    try T.expect(doctor.parseArgs(&.{ "--snapshot", "s.tfsnap", "--json" }).?.golden10);
    try T.expect(!doctor.parseArgs(&.{"--json"}).?.golden10);
    try T.expectEqual(@as(?doctor.Options, null), doctor.parseArgs(&.{ "--golden10", "--url", "http://127.0.0.1:8080" }));
    try T.expectEqual(@as(?doctor.Options, null), doctor.parseArgs(&.{"--receipt"}));
    try T.expectEqual(@as(?doctor.Options, null), doctor.parseArgs(&.{ "--snapshot", "" }));
    try T.expectEqual(@as(?doctor.Options, null), doctor.parseArgs(&.{ "--check-receipt", "r.json", "--golden10" }));
    try T.expectEqual(@as(?doctor.Options, null), doctor.parseArgs(&.{ "--check-receipt", "r.json", "--json" }));
}

test "cli.dispatch: doctor --golden10 writes a receipt that --check-receipt accepts and never overwrites" {
    var arena: std.heap.ArenaAllocator = .init(T.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = T.io;
    var env: std.process.Environ.Map = .init(a);
    var tmp = T.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    const snap_path = try std.fmt.allocPrint(a, "{s}/s.tfsnap", .{dir});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = snap_path, .data = try frozen(a) });
    const path = try std.fmt.allocPrint(a, "{s}/receipt.json", .{dir});
    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    const rc = try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "doctor", "--golden10", "--json", "--receipt", path, "--snapshot", snap_path });
    try T.expectEqual(@as(u8, 0), rc);
    const written = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20));
    try T.expectEqualStrings(written, out.written());
    _ = try receipt.check(a, written);
    try T.expect(std.mem.indexOf(u8, written, dir) == null);
    try T.expect(std.mem.indexOf(u8, written, "\"status\":\"exact\"") != null);
    out.clearRetainingCapacity();
    try T.expectEqual(@as(u8, 0), try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "doctor", "--check-receipt", path }));
    try T.expect(std.mem.startsWith(u8, out.written(), "receipt ok: body sha256 "));
    err_w.clearRetainingCapacity();
    try T.expectEqual(@as(u8, 1), try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "doctor", "--golden10", "--receipt", path }));
    try T.expect(std.mem.indexOf(u8, err_w.written(), "never overwritten") != null);
    try T.expectEqualStrings(written, try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20)));
    out.clearRetainingCapacity();
    try T.expectEqual(@as(u8, 0), try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "doctor", "--golden10" }));
    try T.expect(std.mem.indexOf(u8, out.written(), "TensorFold Golden-10 fit") != null);
}
