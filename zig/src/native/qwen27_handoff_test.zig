//! Slot 0 after a hand-off turn (#1594 step 2b): the real lane host and qwen27_slots on a fake backend, no device.
const std = @import("std");
const api = @import("engine_api");
const tf = @import("tensorfold");
const lanes = tf.lanes;
const slots = @import("qwen27_slots.zig");
const standing = @import("qwen27_standing.zig");
const remote = @import("qwen27_remote.zig");
const Metal = @import("qwen27_lanes.zig").Metal;
const Remote = api.LaneHost.Remote;
const Buffer = @import("metal").Buffer;
const t = std.testing;
const gpa = t.allocator;

/// A GB10 that fills a prompt's first `at` tokens: its copy is the fake backend's kept form, the prefix's tokens.
const Peer = struct {
    at: u32,
    fills: u32 = 0,
    running: std.atomic.Value(u32) = .init(0),
    kept: std.ArrayList(u32) = .empty,

    fn wants(ptr: *anyopaque, _: u64, cached: u64) bool {
        const p: *Peer = @ptrCast(@alignCast(ptr));
        return p.at > cached;
    }
    fn fill(ptr: *anyopaque, prompt: []const u32, _: u64) anyerror!?Remote.Filled {
        const p: *Peer = @ptrCast(@alignCast(ptr));
        p.fills += 1;
        p.kept.clearRetainingCapacity();
        try p.kept.appendSlice(gpa, prompt[0..p.at]);
        return .{ .saved = &p.kept, .at = p.at };
    }
    fn drop(_: *anyopaque, _: api.prompt_cache.Saved) void {}
};

/// What a reply heard: its finished stats, the server's prefilled and remote counts.
const Heard = struct {
    reason: ?api.Reason = null,
    remote_prefix: u32 = 0,
    pulled_prefix: u32 = 0,
    done: std.atomic.Value(bool) = .init(false),
    fn event(ctx: *anyopaque, _: api.Id, ev: *const api.Event) void {
        const x: *Heard = @ptrCast(@alignCast(ctx));
        switch (ev.*) {
            .finished => |f| {
                x.* = .{ .reason = f.reason, .remote_prefix = f.stats.remote_prefix, .pulled_prefix = f.stats.pulled_prefix };
                x.done.store(true, .release);
            },
            else => {},
        }
    }
    /// The same, without the atomic, for comparing.
    fn plain(x: Heard) Heard {
        return .{ .reason = x.reason, .remote_prefix = x.remote_prefix, .pulled_prefix = x.pulled_prefix };
    }
};

/// A Metal with no device: slot 0's record, rewind buffer flag and offsets, and nothing a GPU pass would touch.
const Mac = struct {
    runner: tf.qwen27.decode_round.Runner = undefined,
    offsets: [1]u32 = .{0},
    back: Metal = undefined,
    fake_prefill: ?*const fn (ptr: *anyopaque, s: *lanes.Stream) anyerror!void = null,
    resumed: u32 = 0, // where the last pass's opening resumed slot 0 (0: it ran as a GPU pass would, not here)
    released: std.atomic.Value(u32) = .init(0),
    context: std.ArrayList(u32) = .empty, // the last stream's prompt and reply

    fn deinit(m: *Mac) void {
        m.back.standing.deinit(gpa);
        m.context.deinit(gpa);
    }

    fn init(m: *Mac) void {
        m.runner.offsets = &m.offsets;
        m.runner.slots = 1;
        m.runner.ready = 0; // a pass that does not resume in slot 0 would reset it: RoundNotReady, never the GPU
        m.runner.capacity = 4096;
        m.runner.active = null;
        m.runner.failed = false;
        m.runner.rope = @splat(.{});
        m.runner.reading = @splat(null);
        const b = &m.back;
        b.gpa = gpa;
        b.runner = &m.runner;
        b.draft = null;
        b.chunk = 16;
        b.window = 16;
        b.owners = @splat(null);
        b.checkpoint_hook = null;
        b.vision = null;
        b.image_fill = null;
        b.standing = .{};
        b.rewind = null;
        b.slot_resume = true;
    }

    /// The pass: slot 0's own opening where it resumes there (no copy, no GPU), else as a pass from its restore.
    fn prefill(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
        const m = current.?;
        m.resumed = 0;
        var cached: ?u32 = null; // what opening left in s.cached, which the fake's own fill overwrites
        if (standing.resumeAt(&m.back, s.prompt(), s.decode_spans) > 0) {
            const f = try slots.opening(&m.back, s, 0);
            m.resumed = @intCast(f.from);
            cached = s.cached;
            if (f.rewind > 0) m.back.standing.rewind_at = f.rewind; // chunk's saveRewind there, which needs a GPU
        } else {
            const at: usize = if (s.reuse.saved != null) s.reuse.at else 0;
            const point = standing.rewindPoint(&m.back, s, 0, at, .{});
            m.back.standing.deinit(gpa); // the pass takes slot 0 from 0 or the restore (takeStanding's .none)
            m.back.standing.rewind_at = point; // saveRewind's blit at the point, which needs a GPU, landed
        }
        try m.fake_prefill.?(ptr, s);
        if (cached) |n| s.cached = n; // opening's own value: the fake fills from 0, the Metal stood there already
    }

    /// The stream leaves slot 0 one short of its reply's end, as unbind does.
    fn release(ctx: *anyopaque, s: *lanes.Stream) void {
        const m: *Mac = @ptrCast(@alignCast(ctx));
        m.offsets[0] = @intCast(s.context.items.len - 1);
        standing.leave(&m.back, s);
        m.context.clearRetainingCapacity();
        m.context.appendSlice(gpa, s.context.items) catch unreachable;
        _ = m.released.fetchAdd(1, .acq_rel);
    }
};

var current: ?*Mac = null;

/// One request on a fresh lane host over `m` (the same Mac across turns), TF_PREFILL_KEEP `keep`, the GB10 `peer`.
fn turn(m: *Mac, peer: *Peer, request: *const api.Request, keep: bool) !Heard {
    var cfg = try lanes.Config.init(gpa, .{}, 1, 0);
    defer cfg.deinit(gpa);
    var fake: lanes.fake.Fake = .{ .gpa = gpa, .release_hook = Mac.release, .release_hook_ctx = m };
    defer fake.deinit();
    var backend = fake.backend();
    var vtable = backend.vtable.*;
    m.fake_prefill = vtable.prefill;
    vtable.prefill = Mac.prefill;
    backend.vtable = &vtable;
    current = m;
    defer current = null;
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, backend, clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(gpa, t.io, &core, .{ .lanes = 1 });
    host.decoded_rows = true; // as the 27B's served host
    host.handoff.remote = .{ .ptr = peer, .wants = Peer.wants, .fill = Peer.fill, .drop = Peer.drop, .running = &peer.running };
    remote.keepRule(.{ .host = &host, .back = &m.back }, keep); // as attach, on --prefill-from
    host.handoff.resume_peek = .{ .ctx = &m.back, .at = standing.resumeAt };
    const left = m.released.load(.acquire);
    try host.start();
    defer host.stop();
    var heard: Heard = .{};
    try host.engine().submit(1, request, .{ .ctx = &heard, .event = Heard.event });
    const until = std.Io.Clock.awake.now(t.io).toNanoseconds() + 5 * std.time.ns_per_s;
    while (!heard.done.load(.acquire) or m.released.load(.acquire) == left or peer.running.load(.acquire) > 0) {
        if (std.Io.Clock.awake.now(t.io).toNanoseconds() > until) return error.HandoffFixtureTimeout;
        try std.Io.sleep(t.io, .fromMilliseconds(1), .awake);
    }
    return heard;
}

const p1 = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 20 }; // a history of 8 tokens, then 20 opens the reply

test "qwen27 hand-off: the follow-up resumes slot 0 where the pulled turn left it, pulls nothing and reports it remote" {
    var m: Mac = .{};
    m.init();
    defer m.deinit();
    m.back.rewind = @as(Buffer, undefined); // a rewind buffer: only its presence is read here
    var peer: Peer = .{ .at = 4 };
    defer peer.kept.deinit(gpa);
    const first = try turn(&m, &peer, &.{ .prompt = &p1, .max_tokens = 3, .history_len = 8 }, true);
    try t.expectEqual(@as(u32, 1), peer.fills);
    try t.expect(first.remote_prefix == 4 and first.pulled_prefix == 4); // the GB10 filled 4 tokens just now
    const st = &m.back.standing;
    const stood = .{ st.keep_remote, st.remote, st.rewind_at, st.tokens.len }; // what turn 1 left in slot 0
    const back = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 20, 30, 31 }; // the reply rendered without its reasoning
    const back_at = standing.resumeAt(&m.back, &back, &.{.{ 9, 10 }});
    var follow: [p1.len + 5]u32 = undefined; // the reply sent back as generated (decoded rows 9-11), then a new turn
    @memcpy(follow[0 .. p1.len + 3], m.context.items);
    follow[p1.len + 3] = 40;
    follow[p1.len + 4] = 20;
    const next = try turn(&m, &peer, &.{ .prompt = &follow, .max_tokens = 3, .history_len = p1.len + 4, .decode_spans = &.{.{ p1.len, p1.len + 3 }} }, true);
    try t.expectEqual(@as(u32, 1), peer.fills); // nothing pulled again
    try t.expectEqual(@as(u32, p1.len + 2), m.resumed); // in place where turn 1 left slot 0, not at 0
    try t.expectEqual(Heard{ .reason = .length, .remote_prefix = p1.len + 2, .pulled_prefix = 0 }, next.plain()); // kept remote
    // and it stands remote again, its point still turn 1's: a pass resumed in a reply sent back as generated makes none
    try t.expect(st.remote and st.rewind_at == 8 and st.tokens.len == follow.len + 2);
    try t.expectEqual(.{ true, true, @as(u32, 8), @as(usize, p1.len + 2) }, stood); // a remote record one short of the end
    try t.expectEqual(@as(u32, 8), back_at); // a turn without the reply's reasoning goes back to the history end
}

test "qwen27 hand-off: with TF_PREFILL_KEEP=0 the pulled turn leaves nothing in slot 0, so the follow-up pulls again" {
    var m: Mac = .{};
    m.init();
    defer m.deinit();
    m.back.rewind = @as(Buffer, undefined); // a rewind buffer: only its presence is read here
    var peer: Peer = .{ .at = 4 };
    defer peer.kept.deinit(gpa);
    _ = try turn(&m, &peer, &.{ .prompt = &p1, .max_tokens = 3, .history_len = 8 }, false);
    const st = &m.back.standing;
    try t.expect(!st.keep_remote and st.tokens.len == 0 and st.rewind_at == 0);
    var follow: [p1.len + 5]u32 = undefined;
    @memcpy(follow[0 .. p1.len + 3], m.context.items);
    follow[p1.len + 3] = 40;
    follow[p1.len + 4] = 20;
    const next = try turn(&m, &peer, &.{ .prompt = &follow, .max_tokens = 3, .history_len = p1.len + 4, .decode_spans = &.{.{ p1.len, p1.len + 3 }} }, false);
    try t.expectEqual(@as(u32, 2), peer.fills);
    try t.expectEqual(@as(u32, 0), m.resumed);
    try t.expect(next.pulled_prefix == 4 and st.tokens.len == 0);
}

/// Mark hooks that must never run: opening only plans where its pass stops.
fn noMark(_: *anyopaque, _: *lanes.Stream, _: u32) void {
    unreachable;
}

test "qwen27 hand-off: a pass resuming slot 0's remote rows makes no unplanned checkpoint, and on its own rows it does" {
    var hook_ctx: u8 = 0;
    const hook: lanes.stream.MarkHook = .{ .ptr = &hook_ctx, .at = noMark };
    var ids: [232]u32 = undefined;
    for (&ids, 0..) |*x, i| x.* = @intCast(i + 1);
    for ([_]bool{ true, false }) |on_remote| {
        var m: Mac = .{};
        m.init();
        defer m.deinit();
        m.back.standing.keep_remote = true;
        m.back.checkpoint_hook = hook;
        var s0 = try lanes.Stream.init(gpa, .{ .id = "turn", .prompt = ids[0..32], .max_new = 1, .reuse = .{ .remote = on_remote } });
        defer s0.deinit(gpa);
        s0.fill_at.store(32, .monotonic); // a pass that yielded at a landed chunk's end
        m.offsets[0] = 32;
        standing.leave(&m.back, &s0);
        try t.expect(m.back.standing.tokens.len == 32 and m.back.standing.remote == on_remote);
        // its follow-up: a pull slot 0 overtook (lane_remote.ownFirst), a mark hook, a history end the cache keeps not
        var s = try lanes.Stream.init(gpa, .{ .id = "next", .prompt = &ids, .max_new = 2, .history_len = 200, .reuse = .{ .hook = hook, .pulled = true } });
        defer s.deinit(gpa);
        const f = try slots.opening(&m.back, &s, 0);
        try t.expect(f.from == 32 and s.cached == 32);
        try t.expect(s.reuse.remote == on_remote and !s.reuse.pulled); // its rows' origin, and no pull just now
        try t.expectEqual(@as(u32, if (on_remote) 0 else 48), f.checkpoint); // 48: the first chunk's end, on own rows
    }
}

test "qwen27 hand-off: a salted request makes no rewind point in slot 0" {
    var m: Mac = .{};
    m.init();
    defer m.deinit();
    m.back.rewind = @as(Buffer, undefined); // a rewind buffer: only its presence is read here
    var own = try lanes.Stream.init(gpa, .{ .id = "own", .prompt = &p1, .max_new = 1, .history_len = 8 });
    defer own.deinit(gpa);
    try t.expectEqual(@as(u32, 8), standing.rewindPoint(&m.back, &own, 0, 7, .{})); // an unsalted one does go back
    var s = try lanes.Stream.init(gpa, .{ .id = "salted", .prompt = &p1, .max_new = 1, .history_len = 8, .cache_salt = 1 });
    defer s.deinit(gpa);
    try t.expectEqual(@as(u32, 0), standing.rewindPoint(&m.back, &s, 0, 7, .{}));
}

test "qwen27 hand-off: attach's TF_PREFILL_KEEP reaches slot 0 as it reaches the lane host" {
    var m: Mac = .{};
    m.init();
    var host: struct { handoff: api.LaneHost.Remote.Bind = .{} } = .{};
    remote.keepRule(.{ .host = &host, .back = &m.back }, true);
    try t.expect(host.handoff.keep_remote and m.back.standing.keep_remote);
    remote.keepRule(.{ .host = &host, .back = &m.back }, false);
    try t.expect(!host.handoff.keep_remote and !m.back.standing.keep_remote);
}

/// remote.attach's view of a served host: its link, the lane host's remote fields and slot 0's keep rule.
const Attached = struct {
    gpa: std.mem.Allocator = gpa,
    runner: tf.qwen27.decode_round.Runner = undefined,
    link: ?*remote.Link = null,
    host: struct { handoff: Remote.Bind = .{} } = .{},
    back: struct { standing: struct { keep_remote: bool = false } = .{} } = .{},
};

/// A one-shard checkpoint's shard, every payload byte `byte`, renamed whole over `dir`'s model.safetensors.
fn landShard(io: std.Io, dir: std.Io.Dir, byte: u8) !void {
    const head = "{\"m.w.weight\":{\"dtype\":\"U8\",\"shape\":[64],\"data_offsets\":[0,64]}}";
    var buf: [8 + head.len + 64]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], head.len, .little);
    @memcpy(buf[8..][0..head.len], head);
    @memset(buf[8 + head.len ..], byte);
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.new", .data = &buf });
    try std.Io.Dir.rename(dir, "model.safetensors.new", dir, "model.safetensors", io);
}

test "qwen27 hand-off: a checkpoint replaced after its stamps, before the load, names nothing and starts no link" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"hidden_size\": 8}" });
    try landShard(io, tmp.dir, 1);
    var bound = try tf.checkpoint_identity.Bound.stamp(gpa, io, try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path}));
    defer bound.deinit();
    try landShard(io, tmp.dir, 2); // checkpoint B where A was stamped: open's load would read B
    const flags: Remote.Flags = .{ .url = "http://localhost", .link = "test" };
    var h: Attached = .{};
    var why: []const u8 = "";
    try t.expectError(error.CheckpointChanged, remote.attach(&h, io, a, flags, &bound, undefined, &why));
    try t.expect(h.link == null and h.host.handoff.remote == null and h.host.handoff.resume_peek == null);
    try t.expect(std.mem.indexOf(u8, why, "CheckpointChanged") != null);
    try t.expectError(error.CheckpointUnbound, remote.attach(&h, io, a, flags, null, undefined, &why));
    try t.expect(h.link == null and h.host.handoff.remote == null);
}

test "qwen27 hand-off: consumer A->B->A openModelBound refusal and in-place rewrites never attach wrong identity" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var d_a = try tmp.dir.createDirPathOpen(io, "a", .{});
    try d_a.writeFile(io, .{ .sub_path = "config.json", .data = "{\"hidden_size\": 8}" });
    try landShard(io, d_a, 1);
    d_a.close(io);
    var d_b = try tmp.dir.createDirPathOpen(io, "b", .{});
    try d_b.writeFile(io, .{ .sub_path = "config.json", .data = "{\"hidden_size\": 8}" });
    try landShard(io, d_b, 2);
    d_b.close(io);
    const dir_a = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/a", .{tmp.sub_path});
    const flags: Remote.Flags = .{ .url = "http://localhost", .link = "test" };

    // Swap A->B before load: bound loader refuses, and attach with real &bound refuses without attaching.
    var bound = try tf.checkpoint_identity.Bound.stamp(gpa, io, dir_a);
    defer bound.deinit();
    try std.Io.Dir.rename(tmp.dir, "a", tmp.dir, "a_aside", io);
    try std.Io.Dir.rename(tmp.dir, "b", tmp.dir, "a", io);
    try t.expectError(error.CheckpointChanged, tf.Checkpoint.openModelBound(gpa, io, &bound));
    var h: Attached = .{};
    var why: []const u8 = "";
    try t.expectError(error.CheckpointChanged, remote.attach(&h, io, a, flags, &bound, undefined, &why));
    try t.expect(h.link == null and h.host.handoff.remote == null and h.host.handoff.resume_peek == null);
    try std.Io.Dir.rename(tmp.dir, "a", tmp.dir, "b", io);
    try std.Io.Dir.rename(tmp.dir, "a_aside", tmp.dir, "a", io);

    // Pre-load in-place rewrite A->B->A: loader refuses and poisons Bound so attach still refuses after restore.
    {
        var p_bound = try tf.checkpoint_identity.Bound.stamp(gpa, io, dir_a);
        defer p_bound.deinit();
        var da = try tmp.dir.openDir(io, "a", .{});
        defer da.close(io);
        try landShard(io, da, 2);
        try t.expectError(error.CheckpointChanged, tf.Checkpoint.openModelBound(gpa, io, &p_bound));
        try landShard(io, da, 1);
        var h2: Attached = .{};
        try t.expectError(error.CheckpointChanged, remote.attach(&h2, io, a, flags, &p_bound, undefined, &why));
        try t.expect(h2.link == null and h2.host.handoff.remote == null and h2.host.handoff.resume_peek == null);
    }

    // Post-open in-place A->B->A: snapshot keeps consumed A even if disk temporarily holds B.
    var bound2 = try tf.checkpoint_identity.Bound.stamp(gpa, io, dir_a);
    defer bound2.deinit();
    var ck = try tf.Checkpoint.openModelBound(gpa, io, &bound2);
    defer ck.close();
    var da2 = try tmp.dir.openDir(io, "a", .{});
    defer da2.close(io);
    const sf = try da2.openFile(io, "model.safetensors", .{ .mode = .read_write });
    defer sf.close(io);
    var orig: [512]u8 = undefined;
    const n = try sf.readPositionalAll(io, &orig, 0);
    var mod: [512]u8 = undefined;
    @memcpy(mod[0..n], orig[0..n]);
    mod[n - 1] ^= 0xff;
    try sf.writePositionalAll(io, mod[0..n], 0);
    try t.expectEqualSlices(u8, &@as([64]u8, @splat(1)), (try ck.get("m.w.weight")).bytes);
    try sf.writePositionalAll(io, orig[0..n], 0);
    if (bound2.name(a)) |got| {
        try t.expect(std.mem.startsWith(u8, got, "checkpoint-"));
    } else |err| {
        try t.expectEqual(error.CheckpointChanged, err);
    }
}

fn initGeometryRunner(model: *tf.qwen27.model.Model, runner: *tf.qwen27.decode_round.Runner, caches: []tf.qwen27.attention.Cache, c: tf.qwen27.config.Config) !void {
    model.config = c;
    var gdn_layers: usize = 0;
    var attn_layers: usize = 0;
    for (0..c.layers) |i| {
        if (c.kind(i) == .linear) gdn_layers += 1 else attn_layers += 1;
    }
    const shape = try tf.qwen27.gdn_contract.Shape.init(c);
    runner.model = model;
    runner.slots = 1;
    runner.caches = caches[0..attn_layers];
    runner.gdn.budget = try tf.qwen27.gdn_pool.Budget.init(shape, gdn_layers, 1, 16);
}

test "qwen27 hand-off: startup geometry accepts Qwen3.8-27B and refuses Qwen3.5-9B and wrong schedule before attach" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"hidden_size\": 8}" });
    try landShard(io, tmp.dir, 1);
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var bound = try tf.checkpoint_identity.Bound.stamp(gpa, io, dir);
    defer bound.deinit();
    // TensorFold/Qwen3.8-27B-MLX-4bit (rev 70ae7fac / 22d8d538) and mlx-community/Qwen3.5-9B-MLX-4bit (rev 938d8919).
    const q27_json =
        \\{"model_type":"qwen3_5","eos_token_id":[248046,248044],
        \\ "quantization":{"group_size":64,"bits":4,"mode":"affine"},"tie_word_embeddings":false,
        \\ "text_config":{"model_type":"qwen3_5_text","attention_bias":false,"attn_output_gate":true,"hidden_act":"silu",
        \\ "output_gate_type":"swish","eos_token_id":248044,"head_dim":256,"linear_key_head_dim":128,
        \\ "linear_value_head_dim":128,"linear_conv_kernel_dim":4,"hidden_size":5120,"intermediate_size":17408,
        \\ "num_hidden_layers":64,"vocab_size":248320,"linear_num_key_heads":16,"linear_num_value_heads":48,
        \\ "num_attention_heads":24,"num_key_value_heads":4,"rms_norm_eps":1e-06,"full_attention_interval":4,
        \\ "max_position_embeddings":262144,"tie_word_embeddings":false,
        \\ "rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"partial_rotary_factor":0.25,
        \\ "rope_theta":10000000,"rope_type":"default"}}}
    ;
    const q9_json =
        \\{"model_type":"qwen3_5","quantization":{"group_size":64,"bits":4,"mode":"affine"},
        \\ "text_config":{"model_type":"qwen3_5_text","attention_bias":false,"attn_output_gate":true,"hidden_act":"silu",
        \\ "eos_token_id":248044,"head_dim":256,"linear_key_head_dim":128,"linear_value_head_dim":128,
        \\ "linear_conv_kernel_dim":4,"hidden_size":4096,"intermediate_size":12288,"num_hidden_layers":32,
        \\ "vocab_size":248320,"linear_num_key_heads":16,"linear_num_value_heads":32,"num_attention_heads":16,
        \\ "num_key_value_heads":4,"rms_norm_eps":1e-06,"full_attention_interval":4,"max_position_embeddings":262144,
        \\ "rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"partial_rotary_factor":0.25,
        \\ "rope_theta":10000000,"rope_type":"default"}}}
    ;
    const c27 = try tf.qwen27.config.parse(gpa, q27_json, null);
    var caches: [16]tf.qwen27.attention.Cache = undefined;
    var model27: tf.qwen27.model.Model = undefined;
    var h27: Attached = .{};
    try initGeometryRunner(&model27, &h27.runner, &caches, c27);
    try t.expect(remote.fitsConfig(c27));
    try t.expect(remote.fits(&h27.runner));

    const flags: Remote.Flags = .{ .url = "http://localhost", .link = "test" };
    const c9 = try tf.qwen27.config.parse(gpa, q9_json, null);
    var model9: tf.qwen27.model.Model = undefined;
    var h9: Attached = .{};
    try initGeometryRunner(&model9, &h9.runner, &caches, c9);
    var why: []const u8 = "";
    try t.expectError(error.HybridGeometryDiffers, remote.attach(&h9, io, a, flags, &bound, undefined, &why));
    try t.expect(h9.link == null and h9.host.handoff.remote == null and h9.host.handoff.resume_peek == null);
    try t.expect(std.mem.indexOf(u8, why, "Qwen3.8-27B states only") != null);

    // Same-total-bytes control: 48 linear + 16 attention with wrong schedule must be refused before attach.
    var c_sched = c27;
    for (0..c_sched.layers) |i| c_sched.kinds[i] = if (i % 4 == 0) .attention else .linear;
    var model_sched: tf.qwen27.model.Model = undefined;
    var h_sched: Attached = .{};
    try initGeometryRunner(&model_sched, &h_sched.runner, &caches, c_sched);
    try t.expectEqual(tf.fabric.hybrid_state.qwen27.bytes(remote.block), tf.qwen27.snapshot.slotBytes(&h_sched.runner, null, remote.block));
    why = "";
    try t.expectError(error.HybridGeometryDiffers, remote.attach(&h_sched, io, a, flags, &bound, undefined, &why));
    try t.expect(h_sched.link == null and h_sched.host.handoff.remote == null and h_sched.host.handoff.resume_peek == null);
    try t.expect(std.mem.indexOf(u8, why, "Qwen3.8-27B states only") != null);

    var c_loop = c27;
    c_loop.looped = true;
    try t.expect(!remote.fitsConfig(c_loop));
    var c_ranks = c27;
    c_ranks.ranks = 2;
    try t.expect(!remote.fitsConfig(c_ranks));
}
