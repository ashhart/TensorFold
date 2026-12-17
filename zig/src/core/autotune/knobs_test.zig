const std = @import("std");
const t = std.testing;
const knobs = @import("knobs.zig");
const d = @import("dispatch.zig");
const gate = @import("verify_gate.zig");
const store = @import("profile.zig");
const gov = @import("governor.zig");
const fx = @import("autotune_test.zig");
const Config = knobs.CandidateConfig;

fn options() !d.Options {
    return .{ .enabled = true, .key = try fx.storeKey(), .hardware = fx.ada, .budget = .{
        .context_tokens = 8192,
        .resident_bytes = 1024 * 1024 * 1024,
        .kv_bytes_per_token = 1024,
        .scratch_bytes_per_token = 4096,
    } };
}

fn candidate() Config {
    var cfg = Config.canonical;
    cfg.backend_knobs = .{ .horizon = .{ .value = 0 }, .kernel = .{ .cuda_graph_depth = 8 } };
    return cfg;
}

fn evidence(ns: u64) !d.Evidence {
    const ref = try gate.seal(&fx.ref_tokens, .fromFloats(&fx.ref_logits));
    return .{ .reference = ref, .candidate = ref, .reference_latency_ns = 10_000, .candidate_latency_ns = ns };
}

fn fallback(o: d.Options, p: ?*const store.Profile) !void {
    const got = d.resolveKnobs(o, p);
    try t.expect(!got.verified and got.gain_bps == 0);
    try t.expect(got.config.eql(.canonical));
}

test "backend assignments round trip every chunk domain horizon and concurrency bucket" {
    for (std.enums.values(knobs.PrefillChunk)) |chunk| {
        for (std.enums.values(knobs.PromptDomain)) |domain| {
            for (0..17) |k| {
                for (1..65) |bucket| {
                    var cfg = candidate();
                    cfg.prefill_chunk = chunk;
                    cfg.domain = domain;
                    cfg.concurrency = @intCast(bucket);
                    cfg.backend_knobs.?.horizon = try .init(@intCast(k));
                    const id = try cfg.id();
                    try t.expectEqual(knobs.CandidateId.backend_tag, id.raw >> 24);
                    try t.expect(cfg.eql(try id.decode()));
                    try t.expect(id.eql(try knobs.CandidateId.parse(&id.text())));
                }
            }
        }
    }
    try t.expectEqual(@as(u32, 0xa100003e), (try Config.canonical.id()).raw);
    try t.expectError(error.HorizonRange, knobs.SpecHorizonKnob.init(17));
    try t.expectError(error.HorizonRange, knobs.SpecHorizonKnob.init(std.math.maxInt(u32)));
}

test "backend values validate and round trip independently of the legacy dispatch catalogue" {
    const variants = [_]knobs.KernelVariantKnob{
        .default,                    .{ .cuda_moe_cta_tile = 16 },  .{ .metal_nax_threshold = 31 },
        .{ .cuda_graph_depth = 16 }, .{ .metal_cmdbuf_batch = 16 },
    };
    for (variants) |v| {
        var cfg = candidate();
        cfg.backend_knobs.?.kernel = v;
        try t.expect(cfg.eql(try (try cfg.id()).decode()));
        if (v != .default) try t.expect(!v.runsOn(.cpu));
    }
    const invalid = [_]knobs.KernelVariantKnob{
        .{ .cuda_moe_cta_tile = 0 }, .{ .cuda_moe_cta_tile = 3 },  .{ .metal_nax_threshold = 32 },
        .{ .cuda_graph_depth = 17 }, .{ .metal_cmdbuf_batch = 0 },
    };
    for (invalid) |v| {
        var cfg = candidate();
        cfg.backend_knobs.?.kernel = v;
        try t.expectError(error.BadCandidateId, cfg.id());
    }
    for ([_]u32{ 0xa2800000, 0xa2000010 | (31 << 4), 0xa2001000, 0xa2000a00, 0xa2000200 }) |raw|
        try t.expectError(error.BadCandidateId, (knobs.CandidateId{ .raw = raw }).decode());
    var cfg = candidate();
    cfg.dispatch = .cuda_graph;
    try t.expectError(error.BadCandidateId, cfg.id());
    cfg = candidate();
    cfg.draft_depth.value = 8;
    try t.expectError(error.BadCandidateId, cfg.id());
}

test "prefill chunks respect full context KV scratch concurrency and VRAM with wide arithmetic" {
    var o = try options();
    var cfg = candidate();
    for (std.enums.values(knobs.PrefillChunkKnob), [_]u32{ 512, 1024, 2048, 4096 }) |chunk, tokens| {
        cfg.prefill_chunk = chunk;
        try t.expectEqual(tokens, chunk.tokens());
        try t.expect(o.budget.fits(o.hardware, cfg));
        o.budget.context_tokens = tokens - 1;
        try t.expect(!o.budget.fits(o.hardware, cfg));
        o.budget.context_tokens = 8192;
    }
    o.hardware.memory_gib = 1;
    o.budget.resident_bytes = 0;
    o.budget.context_tokens = 4096;
    o.budget.kv_bytes_per_token = 1;
    o.budget.scratch_bytes_per_token = 1;
    o.budget.resident_bytes = 1024 * 1024 * 1024 - 8192;
    try t.expect(o.budget.fits(o.hardware, cfg));
    o.budget.resident_bytes += 1;
    try t.expect(!o.budget.fits(o.hardware, cfg));
    o.budget.resident_bytes -= 1;
    cfg.concurrency = 2;
    try t.expect(!o.budget.fits(o.hardware, cfg));
    o.budget.kv_bytes_per_token = std.math.maxInt(u64);
    o.budget.scratch_bytes_per_token = std.math.maxInt(u64);
    o.budget.context_tokens = std.math.maxInt(u32);
    cfg.concurrency = 64;
    try t.expect(!o.budget.fits(o.hardware, cfg));
    o.budget.kv_bytes_per_token = 0;
    try t.expect(!o.budget.fits(o.hardware, cfg));
}

test "promotion accepts exactly the improvement boundary and rejects smaller equal or slower times" {
    const o = try options();
    for ([_]u64{ 9801, 9800, 9799, 10_000, 20_000 }) |ns| {
        var p = store.Profile.init(o.key);
        defer p.deinit(t.allocator);
        const got = try d.promote(t.allocator, o, &p, candidate(), try evidence(ns));
        try t.expectEqual(if (ns <= 9800) d.Promotion.promoted else .below_threshold, got);
        try t.expectEqual(ns <= 9800, d.resolveKnobs(o, &p).verified);
    }
    var p = store.Profile.init(o.key);
    defer p.deinit(t.allocator);
    _ = try d.promote(t.allocator, o, &p, candidate(), try evidence(9700));
    var slower = candidate();
    slower.prefill_chunk = .c512;
    try t.expectEqual(d.Promotion.below_threshold, try d.promote(t.allocator, o, &p, slower, try evidence(9800)));
    try t.expect(d.resolveKnobs(o, &p).config.eql(candidate()));
}

test "resolver returns the exact canonical baseline on every untrusted or absent profile" {
    const o = try options();
    var p = store.Profile.init(o.key);
    defer p.deinit(t.allocator);
    try fallback(o, null);
    try fallback(o, &p);
    _ = try d.promote(t.allocator, o, &p, candidate(), try evidence(9800));
    try t.expect(d.resolveKnobs(o, &p).verified);
    var disabled = o;
    disabled.enabled = false;
    try fallback(disabled, &p);
    for (0..3) |i| {
        var mismatch = o;
        switch (i) {
            0 => mismatch.key.hw[0] = if (o.key.hw[0] == '0') '1' else '0',
            1 => mismatch.key.model[0] = if (o.key.model[0] == '0') '1' else '0',
            else => mismatch.key.binary[0] = if (o.key.binary[0] == '0') '1' else '0',
        }
        try fallback(mismatch, &p);
    }
    var mismatch = o;
    mismatch.hardware.driver_tag = "different driver";
    try fallback(mismatch, &p);
    mismatch = o;
    mismatch.budget.context_tokens = 511;
    try fallback(mismatch, &p);
    p.winners.items[0].verified = false;
    try fallback(o, &p);
    p.winners.items[0].verified = true;
    p.winners.items[0].candidate[0] ^= 1;
    try fallback(o, &p);
    p.winners.items[0].candidate[0] ^= 1;
    p.poisoned = true;
    try fallback(o, &p);
}

test "every one bit token or logit digest drift blacklists before latency checks and survives reload" {
    const o = try options();
    const cfg = candidate();
    for (0..512) |bit| {
        var p = store.Profile.init(o.key);
        defer p.deinit(t.allocator);
        _ = try d.promote(t.allocator, o, &p, cfg, try evidence(9800));
        var e = try evidence(0);
        const bytes = if (bit < 256) &e.candidate.token_digest else &e.candidate.logit_digest;
        bytes[(bit % 256) / 8] ^= @as(u8, 1) << @intCast(bit % 8);
        try t.expectEqual(d.Promotion.blacklisted, try d.promote(t.allocator, o, &p, cfg, e));
        try t.expectEqual(@as(usize, 1), p.blacklisted.items.len);
        try t.expectEqual(@as(usize, 0), p.winners.items.len);
        try t.expect(!d.canTrial(o, &p, cfg));
        try t.expectEqual(.blacklisted, gov.skipReason(&p, .cuda, .canonical, cfg).?);
        try t.expectError(error.Blacklisted, d.promote(t.allocator, o, &p, cfg, try evidence(9000)));
        const encoded = try p.encode(t.allocator);
        defer t.allocator.free(encoded);
        var loaded = (try store.decode(t.allocator, encoded, o.key)).hit;
        defer loaded.deinit(t.allocator);
        try t.expect(!d.canTrial(o, &loaded, cfg));
        try fallback(o, &loaded);
    }
}

test "blacklist identity covers every profile digest and complete knob assignment deterministically" {
    const o = try options();
    const entry = d.BlacklistEntry.of(o.key, try candidate().id());
    const digest = entry.digest();
    try t.expectEqual(digest, entry.digest());
    for (0..4) |i| {
        var changed = entry;
        switch (i) {
            0 => changed.hw_fingerprint[0] ^= 1,
            1 => changed.model_sha[0] ^= 1,
            2 => changed.binary_sha[0] ^= 1,
            else => changed.candidate_value.raw ^= 1,
        }
        try t.expect(!std.mem.eql(u8, &digest, &changed.digest()));
    }
}

test "domain and concurrency winners coexist and persist in the existing atomic profile store" {
    var o = try options();
    var p = store.Profile.init(o.key);
    defer p.deinit(t.allocator);
    for (std.enums.values(knobs.PromptDomain)) |domain| {
        for ([_]u16{ 1, 4, 64 }) |bucket| {
            o.prompt_domain = domain;
            o.concurrency_bucket = bucket;
            var cfg = candidate();
            cfg.domain = domain;
            cfg.concurrency = bucket;
            cfg.backend_knobs.?.horizon = .{ .value = @intCast(bucket % 17) };
            try t.expectEqual(d.Promotion.promoted, try d.promote(t.allocator, o, &p, cfg, try evidence(9800)));
            try t.expect(d.resolveKnobs(o, &p).config.eql(cfg));
        }
    }
    try t.expectEqual(@as(usize, 12), p.winners.items.len);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const disk: store.ProfileStore = .{ .dir = tmp.dir, .io = t.io };
    try disk.save(t.allocator, &p);
    var loaded = (try disk.load(t.allocator, o.key)).hit;
    defer loaded.deinit(t.allocator);
    for (p.winners.items) |w| {
        const cfg = try w.id.decode();
        o.prompt_domain = cfg.domain;
        o.concurrency_bucket = cfg.concurrency;
        try t.expect(d.resolveKnobs(o, &loaded).config.eql(cfg));
    }
    o.concurrency_bucket = 2;
    try fallback(o, &loaded);
}

test "wrong backend invalid policies and zero or nonfinite latencies fail closed" {
    var o = try options();
    var p = store.Profile.init(o.key);
    defer p.deinit(t.allocator);
    var cfg = candidate();
    cfg.backend_knobs.?.kernel = .{ .metal_cmdbuf_batch = 1 };
    try t.expect(!d.canTrial(o, &p, cfg));
    try t.expectEqual(.wrong_backend, gov.skipReason(&p, .cuda, .canonical, cfg).?);
    try t.expectError(error.Ineligible, d.promote(t.allocator, o, &p, cfg, try evidence(9800)));
    for ([_]u32{ 0, 10_001, std.math.maxInt(u32) }) |bps| {
        o.min_improvement_bps = bps;
        try t.expect(!d.canTrial(o, &p, candidate()));
        try fallback(o, &p);
    }
    o = try options();
    for (0..2) |i| {
        var e = try evidence(0);
        if (i == 1) {
            e.candidate_latency_ns = 1;
            e.reference_latency_ns = 0;
        }
        try t.expectError(error.BadLatency, d.promote(t.allocator, o, &p, candidate(), e));
    }
    for ([_]f64{ 0, -1, 0.5, std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64), 1.8446744073709552e19 }) |v|
        try t.expectError(error.BadLatency, d.latencyNanoseconds(v));
    try t.expectEqual(@as(u64, 1), try d.latencyNanoseconds(1));
    var e = try evidence(1);
    e.reference_latency_ns = std.math.maxInt(u64);
    try t.expectEqual(d.Promotion.promoted, try d.promote(t.allocator, o, &p, candidate(), e));
    try t.expectEqual(@as(u32, 9999), d.resolveKnobs(o, &p).gain_bps);
    try t.expectError(error.NonFinite, gate.seal(&.{1}, .fromFloats(&.{std.math.nan(f32)})));
}

fn allocationLifecycle(a: std.mem.Allocator) !void {
    const o = try options();
    var p = store.Profile.init(o.key);
    defer p.deinit(a);
    _ = try d.promote(a, o, &p, candidate(), try evidence(9800));
    var e = try evidence(9700);
    e.candidate.logit_digest[0] ^= 1;
    _ = try d.promote(a, o, &p, candidate(), e);
    const encoded = try p.encode(a);
    defer a.free(encoded);
    var loaded = (try store.decode(a, encoded, o.key)).hit;
    defer loaded.deinit(a);
}

test "promotion blacklist serialization and reload release all memory at every allocation failure" {
    try t.checkAllAllocationFailures(t.allocator, allocationLifecycle, .{});
}

test "all backend controls require their own backend and a fresh matching hardware identity" {
    const variants = [_]knobs.KernelVariantKnob{
        .default,                   .{ .cuda_moe_cta_tile = 4 },  .{ .metal_nax_threshold = 8 },
        .{ .cuda_graph_depth = 4 }, .{ .metal_cmdbuf_batch = 4 },
    };
    for (std.enums.values(@import("fingerprint.zig").Backend)) |backend| {
        for (variants) |v| {
            var o = try options();
            o.hardware.backend = backend;
            o.key.hw = try o.hardware.hwHash();
            var p = store.Profile.init(o.key);
            defer p.deinit(t.allocator);
            var cfg = candidate();
            cfg.backend_knobs.?.kernel = v;
            if (v.runsOn(backend)) {
                try t.expectEqual(d.Promotion.promoted, try d.promote(t.allocator, o, &p, cfg, try evidence(9800)));
                try t.expect(d.resolveKnobs(o, &p).config.eql(cfg));
            } else {
                try t.expect(!d.canTrial(o, &p, cfg));
                try t.expectError(error.Ineligible, d.promote(t.allocator, o, &p, cfg, try evidence(9800)));
                try fallback(o, &p);
            }
        }
    }
}

test "blacklist allocation failure poisons and persists a permanent refusal instead of losing drift" {
    const o = try options();
    var p = store.Profile.init(o.key);
    defer p.deinit(t.allocator);
    _ = try d.promote(t.allocator, o, &p, candidate(), try evidence(9800));
    var e = try evidence(9000);
    e.candidate.token_digest[0] ^= 1;
    var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    try t.expectError(error.OutOfMemory, d.promote(failing.allocator(), o, &p, candidate(), e));
    try t.expect(p.poisoned and p.winners.items.len == 0);
    try t.expect(!d.canTrial(o, &p, candidate()));
    const encoded = try p.encode(t.allocator);
    defer t.allocator.free(encoded);
    var loaded = (try store.decode(t.allocator, encoded, o.key)).hit;
    defer loaded.deinit(t.allocator);
    try t.expect(loaded.poisoned and !d.canTrial(o, &loaded, candidate()));
    try fallback(o, &loaded);
}

test "canonical reference assignments are never trial candidates even under the extended encoding" {
    const o = try options();
    var p = store.Profile.init(o.key);
    defer p.deinit(t.allocator);
    try t.expect(!d.canTrial(o, &p, .canonical));
    var cfg = candidate();
    cfg.backend_knobs = .{ .horizon = .{ .value = 4 }, .kernel = .default };
    try t.expect(!d.canTrial(o, &p, cfg));
    try t.expectError(error.Ineligible, d.promote(t.allocator, o, &p, cfg, try evidence(9800)));
}
