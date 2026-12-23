//! Host tests for OECP-1 L0/L2 HTTP routes, vocab_fingerprint, state_topology, and 32B OecpStepMetrics.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const oecp = @import("oecp.zig");
const routes = @import("routes.zig");
const auth = @import("auth.zig");
const scope = @import("auth_scope.zig");
const http = @import("http_conn.zig");
const model_text = @import("model_text.zig");
const Server = @import("server.zig").Server;
const ByteText = @import("embedding_protocol_test.zig").ByteText;
const Allocator = std.mem.Allocator;
const t = std.testing;

const FakeEngine = struct {
    tp_ranks: u32 = 2,
    lanes: u32 = 8,
    prompt_cache: bool = true,
    decode_tps: f64 = 125.0,
    kv_bytes: u64 = 4_194_304,

    fn engine(self: *FakeEngine) api.Engine {
        return .{
            .ctx = self,
            .vtable = &.{
                .info = infoFn,
                .submit = submitFn,
                .cancel = cancelFn,
                .status = statusFn,
                .memory = memoryFn,
            },
        };
    }

    fn of(ctx: *anyopaque) *FakeEngine {
        return @ptrCast(@alignCast(ctx));
    }

    fn infoFn(ctx: *anyopaque) api.Info {
        const self = of(ctx);
        return .{
            .name = "cuda",
            .lanes = self.lanes,
            .context_window = 65536,
            .prompt_cache = self.prompt_cache,
            .benchmark_ranks = self.tp_ranks,
        };
    }

    fn submitFn(_: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
        return error.Busy;
    }

    fn cancelFn(_: *anyopaque, _: api.Id) void {}

    fn statusFn(ctx: *anyopaque, out: *api.Status, _: []u32) void {
        const self = of(ctx);
        out.* = .{
            .healthy = true,
            .running = 2,
            .waiting = 1,
            .decode_tokens_per_second = self.decode_tps,
            .prefill_tokens_per_second = 3200.0,
            .prompt_cache = .{ .bytes = self.kv_bytes, .states = 3 },
        };
    }

    fn memoryFn(ctx: *anyopaque, _: bool) ?api.Memory {
        const self = of(ctx);
        return .{ .active = self.kv_bytes * 2, .cache = self.kv_bytes, .peak = self.kv_bytes * 3 };
    }
};

const Wire = struct {
    a: Allocator,
    bytes: std.ArrayList(u8) = .empty,

    fn write(p: *anyopaque, bytes: []const u8) error{Closed}!void {
        const w: *Wire = @ptrCast(@alignCast(p));
        w.bytes.appendSlice(w.a, bytes) catch return error.Closed;
    }
};

fn dispatchGet(srv: *Server, a: Allocator, path: []const u8) !struct { status: u16, body: []const u8 } {
    var wire: Wire = .{ .a = a };
    var conn: http.Conn = .{
        .fd = -1,
        .peer = "127.0.0.1",
        .buf = &.{},
        .gpa = a,
        .version = "HTTP/1.1",
        .method = "GET",
        .path = path,
        .write_hooks = .{ .ctx = &wire, .write = Wire.write },
    };
    routes.dispatch(srv, &conn, a);
    const out = wire.bytes.items;
    const at = std.mem.indexOf(u8, out, "\r\n\r\n") orelse return error.MissingHttpHead;
    return .{
        .status = try std.fmt.parseInt(u16, out["HTTP/1.1 ".len..][0..3], 10),
        .body = out[at + 4 ..],
    };
}

test "oecp: OecpStepMetrics is exactly 32 bytes and computes exact margin, top1_prob, and entropy" {
    try t.expectEqual(@as(usize, 32), @sizeOf(oecp.OecpStepMetrics));
    const logits = [_]f32{ 3.0, 1.0, 1.0 };
    const m = oecp.OecpStepMetrics.fromLogits(&logits, 8192, 420);
    try t.expectEqual(
        oecp.flag_logit_margin | oecp.flag_top1_prob | oecp.flag_entropy_nats |
            oecp.flag_kv_bytes_used | oecp.flag_decode_us,
        m.valid_flags,
    );
    try t.expectApproxEqAbs(@as(f32, 2.0), m.logit_margin, 1e-6);
    const e0: f64 = 1.0;
    const e1: f64 = @exp(@as(f64, -2.0));
    const z = e0 + 2.0 * e1;
    const p0 = e0 / z;
    const p1 = e1 / z;
    const want_ent = -(p0 * @log(p0) + 2.0 * p1 * @log(p1));
    try t.expectApproxEqAbs(@as(f32, @floatCast(p0)), m.top1_prob, 1e-6);
    try t.expectApproxEqAbs(@as(f32, @floatCast(want_ent)), m.entropy_nats, 1e-6);
    try t.expectEqual(@as(u64, 8192), m.kv_bytes_used);
    try t.expectEqual(@as(u64, 420), m.decode_us);

    // Non-finite logits fail closed by leaving logit metric validity flags unset.
    const nan_logits = [_]f32{ 1.0, std.math.nan(f32) };
    const bad = oecp.OecpStepMetrics.fromLogits(&nan_logits, 1024, 0);
    try t.expectEqual(oecp.flag_kv_bytes_used, bad.valid_flags);

    var tap: oecp.StepMetricsTap = .{};
    tap.publish(m);
    const snap = tap.read().?;
    try t.expectEqual(m.valid_flags, snap.valid_flags);
    try t.expectEqual(m.kv_bytes_used, snap.kv_bytes_used);
    try t.expectEqual(m.decode_us, snap.decode_us);
}

test "oecp: vocabFingerprint is deterministic and changes when tokenizer mapping or vocab_size changes" {
    const a = t.allocator;
    const base_text = ByteText.model();
    const fp1 = try oecp.vocabFingerprint(a, base_text);
    const fp2 = try oecp.vocabFingerprint(a, base_text);
    try t.expectEqualSlices(u8, &fp1, &fp2);

    const AltText = struct {
        const table = blk: {
            var v = ByteText.model().vtable.*;
            v.vocab_size = altVocab;
            break :blk v;
        };
        fn altVocab(_: *anyopaque) u32 {
            return 512;
        }
        fn model() model_text.Text {
            return .{ .ctx = undefined, .vtable = &table };
        }
    };
    const fp_alt = try oecp.vocabFingerprint(a, AltText.model());
    try t.expect(!std.mem.eql(u8, &fp1, &fp_alt));
}

test "oecp: parseGeometry classifies full_attn, sliding_attn, mla_latent, and gdn_recurrent topologies" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const full_json =
        "{\"model_type\":\"llama\",\"num_hidden_layers\":32," ++
        "\"num_attention_heads\":32,\"num_key_value_heads\":8,\"hidden_size\":4096}";
    const g_full = oecp.parseGeometry((try json.parse(a, full_json)).ok);
    try t.expectEqual(oecp.TopologyKind.full_attn, g_full.topology.primary);
    try t.expectEqual(@as(u32, 32), g_full.topology.full_attn_layers);
    try t.expectEqual(@as(?u32, 128), g_full.head_dim);

    const swa_json = "{\"model_type\":\"mistral\",\"num_hidden_layers\":24,\"sliding_window\":4096}";
    const g_swa = oecp.parseGeometry((try json.parse(a, swa_json)).ok);
    try t.expectEqual(oecp.TopologyKind.sliding_attn, g_swa.topology.primary);
    try t.expectEqual(@as(u32, 24), g_swa.topology.sliding_attn_layers);

    const mla_json =
        "{\"model_type\":\"deepseek_v3\",\"num_hidden_layers\":61," ++
        "\"kv_lora_rank\":512,\"qk_rope_head_dim\":64}";
    const g_mla = oecp.parseGeometry((try json.parse(a, mla_json)).ok);
    try t.expectEqual(oecp.TopologyKind.mla_latent, g_mla.topology.primary);
    try t.expectEqual(@as(u32, 61), g_mla.topology.mla_latent_layers);
    try t.expectEqualStrings("mla_decoupled", g_mla.rope_style);

    const gdn_json =
        "{\"model_type\":\"qwen3_5\",\"num_hidden_layers\":64," ++
        "\"full_attention_interval\":4,\"linear_num_key_heads\":16}";
    const g_gdn = oecp.parseGeometry((try json.parse(a, gdn_json)).ok);
    try t.expectEqual(oecp.TopologyKind.gdn_recurrent, g_gdn.topology.primary);
    try t.expectEqual(@as(u32, 48), g_gdn.topology.gdn_recurrent_layers);
    try t.expectEqual(@as(u32, 16), g_gdn.topology.full_attn_layers);
}

test "oecp: HTTP routes serve /.well-known/oecp, /v1/oecp/capabilities, and /v1/oecp/stats with auth scopes" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json =
        "{\"model_type\":\"qwen3_5\",\"num_hidden_layers\":16," ++
        "\"num_attention_heads\":16,\"num_key_value_heads\":4," ++
        "\"head_dim\":128,\"full_attention_interval\":4,\"linear_num_key_heads\":16}";
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = cfg_json });
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);

    var eng: FakeEngine = .{};
    const srv = try Server.init(t.allocator, t.io, eng.engine(), ByteText.model(), .{
        .served_name = "test-oecp-model",
        .model_ids = &.{"test-oecp-model"},
        .model_dir = dir,
        .enable_thinking = false,
        .use_drafts = false,
        .keep_warm_s = 0,
        .identity = .{ .version = "1.5.0", .backend = "cuda", .device = "NVIDIA GPU" },
    }, null);
    defer srv.deinit();

    const wk = try dispatchGet(srv, a, oecp.well_known_path);
    try t.expectEqual(@as(u16, 200), wk.status);
    const cap = try dispatchGet(srv, a, oecp.capabilities_path);
    try t.expectEqual(@as(u16, 200), cap.status);
    try t.expectEqualStrings(wk.body, cap.body);

    const doc = (try json.parse(a, wk.body)).ok;
    try t.expectEqualStrings("oecp-1", doc.strField("protocol").?);
    try t.expectEqualStrings("tensorfold", doc.strField("engine").?);
    const model = doc.get("model").?;
    try t.expectEqualStrings("test-oecp-model", model.strField("id").?);
    try t.expectEqualStrings(oecp.vocab_probe_version, model.strField("vocab_probe").?);
    try t.expectEqual(@as(usize, 64), model.strField("vocab_fingerprint").?.len);
    try t.expectEqual(@as(i64, 16), model.get("num_hidden_layers").?.int64().?);

    const par = doc.get("parallelism").?;
    try t.expectEqual(@as(i64, 2), par.get("tp_size").?.int64().?);
    try t.expectEqualStrings("nvidia", par.get("vendors").?.array[0].string);
    try t.expectEqualStrings("canonical_tp_bit_exact", par.strField("exactness_scope").?);

    const topo = doc.get("state_topology").?;
    try t.expectEqualStrings("gdn_recurrent", topo.strField("primary").?);
    try t.expectEqual(@as(i64, 12), topo.get("gdn_recurrent_layers").?.int64().?);
    try t.expectEqual(@as(i64, 4), topo.get("full_attn_layers").?.int64().?);

    const exact = doc.get("exactness").?;
    try t.expect(exact.get("bit_exact").?.bool);
    try t.expect(exact.get("lossless_kv_only").?.bool);
    try t.expectEqual(@as(i64, 8), exact.get("greedy_batched_exact_max_width").?.int64().?);

    const st = try dispatchGet(srv, a, oecp.stats_path);
    try t.expectEqual(@as(u16, 200), st.status);
    const st_doc = (try json.parse(a, st.body)).ok;
    try t.expect(st_doc.get("healthy").?.bool);
    try t.expectEqual(@as(i64, 32), st_doc.get("step_metrics_bytes").?.int64().?);
    const sm = st_doc.get("step_metrics").?;
    try t.expectEqual(@as(i64, 4_194_304), sm.get("kv_bytes_used").?.int64().?);
    try t.expectEqual(@as(i64, 8000), sm.get("decode_us").?.int64().?);

    // Auth scopes: read and admin allow all 3 OECP routes; inference-only is refused; keyed server gates them.
    for ([_][]const u8{ oecp.well_known_path, oecp.capabilities_path, oecp.stats_path }) |p| {
        try t.expect(auth.gated(p, false));
        try t.expect(scope.allows(.{ .read = true }, "GET", p));
        try t.expect(scope.allows(scope.full, "GET", p));
        try t.expect(!scope.allows(.{ .inference = true }, "GET", p));
        try t.expect(!scope.allows(.{ .read = true }, "POST", p));
    }

    // Draining server returns 503 with Retry-After.
    srv.draining.store(true, .seq_cst);
    try t.expectEqual(@as(u16, 503), (try dispatchGet(srv, a, oecp.well_known_path)).status);
    try t.expectEqual(@as(u16, 503), (try dispatchGet(srv, a, oecp.stats_path)).status);
}

test "oecp: StepMetricsTap concurrent writers and readers are race-free with zero torn snapshots" {
    var tap: oecp.StepMetricsTap = .{};
    var done: std.atomic.Value(bool) = .init(false);
    var reads_ok: std.atomic.Value(u64) = .init(0);
    var torn: std.atomic.Value(u64) = .init(0);
    var ready: std.atomic.Value(u32) = .init(0);

    const Writer = struct {
        tap: *oecp.StepMetricsTap,
        base: u32,
        fn run(self: @This()) void {
            var i: u32 = 1;
            while (i <= 20_000) : (i += 1) {
                const tag = self.base + i;
                self.tap.publish(.{
                    .logit_margin = @floatFromInt(tag),
                    .top1_prob = @floatFromInt(tag + 1),
                    .entropy_nats = @floatFromInt(tag + 2),
                    .valid_flags = tag,
                    .kv_bytes_used = @as(u64, tag) * 4096,
                    .decode_us = @as(u64, tag) * 17,
                });
            }
        }
    };
    const Reader = struct {
        tap: *const oecp.StepMetricsTap,
        done: *std.atomic.Value(bool),
        reads_ok: *std.atomic.Value(u64),
        torn: *std.atomic.Value(u64),
        ready: *std.atomic.Value(u32),
        fn run(self: @This()) void {
            _ = self.ready.fetchAdd(1, .release);
            while (true) {
                const stopping = self.done.load(.acquire);
                if (self.tap.read()) |snap| {
                    if (snap.valid_flags != 0) {
                        const tag = snap.valid_flags;
                        const ok = snap.logit_margin == @as(f32, @floatFromInt(tag)) and
                            snap.top1_prob == @as(f32, @floatFromInt(tag + 1)) and
                            snap.entropy_nats == @as(f32, @floatFromInt(tag + 2)) and
                            snap.kv_bytes_used == @as(u64, tag) * 4096 and
                            snap.decode_us == @as(u64, tag) * 17;
                        if (ok) {
                            _ = self.reads_ok.fetchAdd(1, .monotonic);
                        } else {
                            _ = self.torn.fetchAdd(1, .monotonic);
                        }
                    }
                }
                if (stopping) break;
            }
        }
    };

    const r1 = try std.Thread.spawn(.{}, Reader.run, .{Reader{
        .tap = &tap,
        .done = &done,
        .reads_ok = &reads_ok,
        .torn = &torn,
        .ready = &ready,
    }});
    const r2 = try std.Thread.spawn(.{}, Reader.run, .{Reader{
        .tap = &tap,
        .done = &done,
        .reads_ok = &reads_ok,
        .torn = &torn,
        .ready = &ready,
    }});
    while (ready.load(.acquire) < 2) {
        std.Thread.yield() catch std.atomic.spinLoopHint();
    }
    const w1 = try std.Thread.spawn(.{}, Writer.run, .{Writer{ .tap = &tap, .base = 100_000 }});
    const w2 = try std.Thread.spawn(.{}, Writer.run, .{Writer{ .tap = &tap, .base = 200_000 }});
    w1.join();
    w2.join();
    done.store(true, .release);
    r1.join();
    r2.join();

    try t.expectEqual(@as(u64, 0), torn.load(.acquire));
    try t.expect(reads_ok.load(.acquire) > 0);
    const final_snap = tap.read().?;
    try t.expectEqual(@as(u64, final_snap.valid_flags) * 4096, final_snap.kv_bytes_used);
}
