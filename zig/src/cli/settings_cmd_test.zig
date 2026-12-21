//! Host unit tests for `tensorfold settings hive ...` CLI parsing, persistence, and zero-logs guards.
const std = @import("std");
const cli = @import("cli.zig");
const settings_cmd = @import("settings_cmd.zig");
const core = @import("core");
const hive_sync = core.myelin_hive_sync;
const t = std.testing;

const js_pub_hex = "23ac0770a1060241604a8e60a47166e3e5b4034d4ee321dbe19b342e85b21544";
const js_manifest =
    "{\"payload\":{\"schema\":\"tensorfold.myelin.hive.v1\",\"privacy\":\"Off by default (both fetch and push). " ++
    "Strict zero-logs: no IP addresses, no request logs, no prompts, no model names, no weights, no user IDs " ++
    "\xe2\x80\x94 only chip type, quantization, and anonymous 0-ULP kernel schedules.\",\"chip_sku\":\"apple-m5-ultra-g17\"," ++
    "\"revision\":1,\"winners\":[{\"id\":\"a2adfa3ac058ddd72cb05c42f532d8ab2e6d4558c18af6288d8dad07ec066ff3\"," ++
    "\"quantization\":\"mlx_q4_g64\",\"codegen_rev\":\"myelin-v1\",\"op_kind\":\"day0_qmm\"," ++
    "\"shape_key\":\"m=1,n=4096,k=14336,g=64\",\"schedule_dna\":{\"epilogue\":\"none\",\"simdgroups\":4," ++
    "\"template_id\":7,\"tile_k\":64,\"tile_m\":16,\"tile_n\":64,\"unroll\":2,\"use_nax\":true}," ++
    "\"witness_digest\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"," ++
    "\"baseline_us\":100,\"candidate_us\":74.5,\"gain_pct\":25.5,\"confirmations\":1,\"revision\":1}]," ++
    "\"candidates\":[]},\"signed\":true,\"signature_ed25519\":" ++
    "\"798920f97f817098d04c9897998f0aaebff7ce5be2e87f41d21d481f97b0defca4f2e5c12f86533004c5c2fec75dcc81e898fc81220445a1dc98a3483083e60f\"," ++
    "\"public_key_ed25519\":\"23ac0770a1060241604a8e60a47166e3e5b4034d4ee321dbe19b342e85b21544\"}";

const CountingMock = struct {
    calls: u32 = 0,
    fn transport(self: *CountingMock) hive_sync.Transport {
        return .{ .ctx = self, .send_fn = sendFn };
    }
    fn sendFn(ctx: *anyopaque, a: std.mem.Allocator, _: hive_sync.TransportRequest) anyerror!hive_sync.TransportResponse {
        const self: *CountingMock = @ptrCast(@alignCast(ctx));
        self.calls += 1;
        return .{ .status = 200, .body = try a.dupe(u8, js_manifest) };
    }
};

test "settings CLI: wants, parseArgs bounds, and help text" {
    try t.expect(cli.wants(&.{"settings"}));
    try t.expect(cli.wants(&.{ "settings", "hive", "status" }));
    try t.expect(cli.wants(&.{ "settings", "hive", "off" }));
    try t.expect(cli.wants(&.{ "settings", "hive", "fetch" }));
    try t.expect(cli.wants(&.{ "settings", "hive", "contribute" }));
    try t.expect(cli.wants(&.{ "settings", "hive", "sync" }));
    try t.expect(cli.wants(&.{ "settings", "hive", "interval", "30" }));

    try t.expectEqual(settings_cmd.Action.set_off, settings_cmd.parseArgs(&.{ "hive", "off" }).?.action);
    try t.expectEqual(settings_cmd.Action.set_fetch, settings_cmd.parseArgs(&.{ "hive", "fetch" }).?.action);
    try t.expectEqual(settings_cmd.Action.set_contribute, settings_cmd.parseArgs(&.{ "hive", "contribute" }).?.action);
    try t.expectEqual(settings_cmd.Action.sync_now, settings_cmd.parseArgs(&.{ "hive", "sync" }).?.action);
    const iv = settings_cmd.parseArgs(&.{ "hive", "interval", "60", "--json" }).?;
    try t.expectEqual(settings_cmd.Action.set_interval, iv.action);
    try t.expectEqual(@as(?u32, 60), iv.interval_minutes);
    try t.expect(iv.json);

    // Out-of-range or non-numeric intervals and unknown subcommands rejected.
    try t.expectEqual(@as(?settings_cmd.ParsedArgs, null), settings_cmd.parseArgs(&.{ "hive", "interval", "4" }));
    try t.expectEqual(@as(?settings_cmd.ParsedArgs, null), settings_cmd.parseArgs(&.{ "hive", "interval", "1441" }));
    try t.expectEqual(@as(?settings_cmd.ParsedArgs, null), settings_cmd.parseArgs(&.{ "hive", "interval", "abc" }));
    try t.expectEqual(@as(?settings_cmd.ParsedArgs, null), settings_cmd.parseArgs(&.{ "hive", "bogus" }));
    try t.expectEqual(@as(?settings_cmd.ParsedArgs, null), settings_cmd.parseArgs(&.{"unknown"}));
}

test "settings CLI: off by default, persistence round-trip, HF_HUB_OFFLINE block, and verified sync" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    var env: std.process.Environ.Map = .init(a);
    try env.put("XDG_CONFIG_HOME", root);

    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);

    // 1. Default status is OFF with explicit zero-logs statement.
    const st_rc = try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "settings", "hive", "status" });
    try t.expectEqual(@as(u8, 0), st_rc);
    try t.expect(std.mem.indexOf(u8, out.written(), "Mode:            off") != null);
    try t.expect(std.mem.indexOf(u8, out.written(), "Off by default") != null);
    try t.expect(std.mem.indexOf(u8, out.written(), "Strict zero-logs") != null);

    // 2. Sync while off refuses cleanly with clear opt-in instructions and ZERO network calls.
    var mock: CountingMock = .{};
    var pub_key: [32]u8 = undefined;
    _ = try std.fmt.hexToBytes(&pub_key, js_pub_hex);
    const hooks: settings_cmd.RuntimeHooks = .{ .transport = mock.transport(), .pinned_pub_key = pub_key, .now_ms = 50_000 };

    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    const off_sync_rc = try settings_cmd.runWithHooks(a, io, &out.writer, &err_w.writer, &env, &.{ "hive", "sync" }, hooks);
    try t.expectEqual(@as(u8, 1), off_sync_rc);
    try t.expectEqual(@as(u32, 0), mock.calls);
    try t.expect(std.mem.indexOf(u8, err_w.written(), "tensorfold settings hive fetch") != null);

    // 3. Opt in to fetch + set interval 60 + verify persisted across fresh invocation.
    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    try t.expectEqual(@as(u8, 0), try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "settings", "hive", "fetch", "--json" }));
    out.clearRetainingCapacity();
    try t.expectEqual(@as(u8, 0), try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "settings", "hive", "interval", "60", "--json" }));
    out.clearRetainingCapacity();
    try t.expectEqual(@as(u8, 0), try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "settings", "hive", "status", "--json" }));
    const parsed_st = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    try t.expectEqualStrings("fetch", parsed_st.value.object.get("mode").?.string);
    try t.expectEqualStrings("fetch", parsed_st.value.object.get("effective_mode").?.string);
    try t.expectEqual(@as(i64, 60), parsed_st.value.object.get("interval_minutes").?.integer);
    try t.expect(parsed_st.value.object.get("zero_logs").?.bool);

    // 4. Verified sync succeeds when opted in.
    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    const sync_rc = try settings_cmd.runWithHooks(
        a,
        io,
        &out.writer,
        &err_w.writer,
        &env,
        &.{ "hive", "sync", "--chip", "apple-m5-ultra-g17", "--json" },
        hooks,
    );
    try t.expectEqual(@as(u8, 0), sync_rc);
    try t.expectEqual(@as(u32, 1), mock.calls);
    const parsed_sync = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    try t.expect(parsed_sync.value.object.get("ok").?.bool);
    try t.expectEqual(@as(i64, 1), parsed_sync.value.object.get("manifest_revision").?.integer);

    // 5. HF_HUB_OFFLINE=1 overrides even saved contribute mode with ZERO network calls.
    out.clearRetainingCapacity();
    try t.expectEqual(@as(u8, 0), try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "settings", "hive", "contribute", "--json" }));
    try env.put("HF_HUB_OFFLINE", "1");
    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    const offline_rc = try settings_cmd.runWithHooks(
        a,
        io,
        &out.writer,
        &err_w.writer,
        &env,
        &.{ "hive", "sync", "--chip", "apple-m5-ultra-g17" },
        hooks,
    );
    try t.expectEqual(@as(u8, 1), offline_rc);
    try t.expectEqual(@as(u32, 1), mock.calls); // unchanged!

    // 6. Turning back off persists cleanly.
    out.clearRetainingCapacity();
    try t.expectEqual(@as(u8, 0), try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "settings", "hive", "off", "--json" }));
    const off_doc = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    try t.expectEqualStrings("off", off_doc.value.object.get("mode").?.string);
}
