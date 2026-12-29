//! --vision on a small checkpoint booted as the server boots one: the tower, the image biases, an image prompt.
const std = @import("std");
const pkg = @import("dsv41_metal");
const fv = @import("fixture_vis.zig");
const boot_test = @import("boot_test.zig");
const vt = @import("vision_test.zig");

const testing = std.testing;
const host = @import("dsv41");
const api = host.api;
const vis = pkg.vision;
const prep = pkg.vision_prep;
const vrows = pkg.vision_rows;
const say = vt.say;

/// A booted small checkpoint's folder with the tiny tower's tensors as a fourth shard named in the index.
fn writeWithVision(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, cfg: vis.Config, seed: u64) !void {
    try boot_test.write(a, io, dir, seed);
    const c = boot_test.config();
    const img = try fv.image(a, cfg, c.layers, c.experts, seed + 1);
    defer a.free(img);
    try dir.writeFile(io, .{ .sub_path = "model-vision.safetensors", .data = img });
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const al = arena.allocator();
    const hlen: usize = @intCast(std.mem.readInt(u64, img[0..8], .little));
    const head = try std.json.parseFromSliceLeaky(std.json.Value, al, img[8..][0..hlen], .{});
    var index: []const u8 = try dir.readFileAlloc(io, "model.safetensors.index.json", al, .limited(1 << 24));
    index = std.mem.trimEnd(u8, index, "}");
    var out: std.Io.Writer.Allocating = .init(al);
    try out.writer.writeAll(index);
    var it = head.object.iterator();
    while (it.next()) |e| if (!std.mem.eql(u8, e.key_ptr.*, "__metadata__")) try out.writer.print(",\"{s}\":\"model-vision.safetensors\"", .{e.key_ptr.*});
    try out.writer.writeAll("}}");
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = out.written() });
    // the config names the tower and the image token
    var json: []const u8 = try dir.readFileAlloc(io, "config.json", al, .limited(1 << 24));
    json = std.mem.trimEnd(u8, json, " \n");
    json = json[0 .. json.len - 1];
    const extra = try std.fmt.allocPrint(al, ",\"image_token_id\":{d},\"vision_config\":{{\"num_hidden_layers\":{d},\"hidden_size\":{d},\"num_attention_heads\":{d},\"intermediate_size\":{d},\"patch_size\":{d},\"rope_theta\":10000,\"downsample_ratio\":{d},\"max_image_tokens\":{d},\"min_pixels\":{d}}}}}", .{ cfg.image_token_id, cfg.layers, cfg.dim, cfg.heads, cfg.inter, cfg.patch, cfg.ratio, cfg.max_tokens, cfg.min_pixels });
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = try std.mem.concat(al, u8, &.{ json, extra }) });
}

test "dsv41 metal vision: --vision at boot loads the tower and the image biases; an image prompt replies, then resumes from the cache" {
    const a = testing.allocator;
    const io = testing.io;
    var cfg = fv.config();
    cfg.image_token_id = 300;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeWithVision(a, io, tmp.dir, cfg, 85);
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const m = try pkg.boot.Boot.open(a, io, dir, .{ .slots = 2, .context = 1024, .small = true, .cache_bytes = 1 << 26, .vision = true });
    defer {
        const md = m.model();
        md.close(md.ptr);
    }
    const layers = m.parts.env.model.layers;
    var biased: usize = 0;
    for (layers) |l| biased += @intFromBool(l.gate_bvl != null);
    try testing.expect(m.t.tower != null);
    try testing.expectEqual(layers.len, biased);
    // 40 text tokens, an image of 10 span tokens, 30 more
    const px = try fv.patches(a, cfg, 5, 7, 86);
    defer a.free(px);
    const lg = prep.llmGrid(5, 7, cfg.ratio);
    const image: vrows.Image = .{ .pixels = px, .gh = 5, .gw = 7, .at = 40, .tokens = prep.spanTokens(lg[0], lg[1]), .hash = 0x1234567 };
    var ids: [80]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = if (i >= 40 and i < 50) cfg.image_token_id else @intCast(70 + i % 50);
    try m.t.setImages(0, &.{image});
    const first = try m.t.serial(0, &ids, 6, null);
    defer a.free(first);
    const hits = m.t.stats.hits;
    try m.t.setImages(1, &.{image});
    const again = try m.t.serial(1, &ids, 6, null);
    defer a.free(again);
    say(m.t.stats.hits == hits + 1 and std.mem.eql(u32, first, again), "(boot) {d} layers with image biases, a 10-token image prompt replied {any}, again from the cache: {any}", .{ biased, first, again });
    try testing.expectEqual(hits + 1, m.t.stats.hits);
    try testing.expectEqualSlices(u32, first, again);
}

/// One reply of the served engine: its tokens and the prompt rows it took from kept state.
const Got = struct {
    mutex: std.Io.Mutex = .init,
    out: std.ArrayList(u32) = .empty,
    done: bool = false,
    cached: u32 = 0,

    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const g: *Got = @ptrCast(@alignCast(ctx));
        g.mutex.lockUncancelable(testing.io);
        defer g.mutex.unlock(testing.io);
        switch (e.*) {
            .tokens => |ts| g.out.appendSlice(testing.allocator, ts) catch {},
            .prefilled => |n| g.cached = n,
            .finished => g.done = true,
            else => {},
        }
    }

    fn wait(g: *Got) !void {
        for (0..600_000) |_| {
            g.mutex.lockUncancelable(testing.io);
            const done = g.done;
            g.mutex.unlock(testing.io);
            if (done) return;
            std.Io.sleep(testing.io, .fromMilliseconds(1), .awake) catch {};
        }
        return error.Timeout;
    }
};

var request_id: api.Id = 500;

/// One request to the engine, waited for: its reply (testing.allocator's) and the rows it resumed.
fn ask(e: api.Engine, ids: []const u32, images: []const api.Image, n: u32) !struct { []u32, u32 } {
    var g: Got = .{};
    defer g.out.deinit(testing.allocator);
    const r: api.Request = .{ .prompt = ids, .max_tokens = n, .drafts = false, .images = images };
    request_id += 1;
    try e.submit(request_id, &r, .{ .ctx = &g, .event = Got.event });
    try g.wait();
    return .{ try g.out.toOwnedSlice(testing.allocator), g.cached };
}

test "dsv41 metal vision: a PNG through the engine's image input and an image request == the target's reply, again from the cache" {
    const a = testing.allocator;
    const io = testing.io;
    var cfg = fv.config();
    cfg.image_token_id = 300;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeWithVision(a, io, tmp.dir, cfg, 87);
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const o: pkg.boot.Options = .{ .slots = 2, .context = 1024, .small = true, .vision = true };
    var served = o;
    served.cache_bytes = 1 << 26;
    const m = try pkg.boot.Boot.open(a, io, dir, served);
    const s = try host.serve_lanes.Served.open(a, io, m.model(), dir, null);
    defer host.serve_lanes.Served.close(s);
    var plain = o;
    plain.cache_bytes = 0;
    const ref = try pkg.boot.Boot.open(a, io, dir, plain);
    defer ref.model().close(ref.model().ptr);
    const e = s.engine();
    const v = e.info().vision orelse return error.TestNoVision;
    try testing.expectEqual(cfg.image_token_id, v.image_token);
    // the engine's prepare is the package's: the bytes to patches, a grid, span tokens and an identity
    const png = try pkg.vision_prepare.solidPng(a, 60, 50, .{ 200, 100, 50 });
    defer a.free(png);
    const p = try v.prepare(v.ctx, a, png, 64);
    defer a.free(p.pixels);
    const direct = try pkg.vision_prepare.prepare(io, a, png, 64, cfg);
    defer a.free(direct.pixels);
    try testing.expect(p.tokens <= 64 and p.tokens == direct.tokens and p.hash == direct.hash);
    try testing.expectEqualSlices(f32, direct.pixels, p.pixels);
    // 20 text tokens, the image token once a span token, 25 more: the prompt as the server expands it
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(a);
    for (0..20) |i| try ids.append(a, @intCast(70 + i % 50));
    for (0..p.tokens) |_| try ids.append(a, cfg.image_token_id);
    for (0..25) |i| try ids.append(a, @intCast(90 + i % 50));
    const image: api.Image = .{ .pixels = p.pixels, .gh = p.gh, .gw = p.gw, .at = 20, .tokens = p.tokens, .hash = p.hash };
    const first = try ask(e, ids.items, &.{image}, 6);
    defer a.free(first[0]);
    const again = try ask(e, ids.items, &.{image}, 6);
    defer a.free(again[0]);
    try ref.t.setImages(0, &.{image});
    const want = try ref.t.serial(0, ids.items, 6, null);
    defer a.free(want);
    const ok = std.mem.eql(u32, want, first[0]) and std.mem.eql(u32, want, again[0]) and first[1] == 0 and again[1] > 0;
    say(ok, "(serve) a {d}-token PNG image request replied {any} == the target's; resumed rows {d} then {d}", .{ p.tokens, first[0], first[1], again[1] });
    try testing.expectEqualSlices(u32, want, first[0]);
    try testing.expectEqualSlices(u32, want, again[0]);
    try testing.expectEqual(@as(u32, 0), first[1]);
    try testing.expect(again[1] > 0 and again[1] <= ids.items.len);
}

/// Two requests submitted together, so their prompts fill in the same host visits; each waited for.
fn askBoth(e: api.Engine, ids0: []const u32, images0: []const api.Image, ids1: []const u32, n: u32) !struct { []u32, []u32 } {
    var g0: Got = .{};
    defer g0.out.deinit(testing.allocator);
    var g1: Got = .{};
    defer g1.out.deinit(testing.allocator);
    const r0: api.Request = .{ .prompt = ids0, .max_tokens = n, .drafts = false, .images = images0 };
    const r1: api.Request = .{ .prompt = ids1, .max_tokens = n, .drafts = false };
    request_id += 1;
    try e.submit(request_id, &r0, .{ .ctx = &g0, .event = Got.event });
    request_id += 1;
    try e.submit(request_id, &r1, .{ .ctx = &g1, .event = Got.event });
    try g0.wait();
    try g1.wait();
    const o0 = try g0.out.toOwnedSlice(testing.allocator);
    errdefer testing.allocator.free(o0);
    return .{ o0, try g1.out.toOwnedSlice(testing.allocator) };
}

/// `pre` text tokens, the image's span, then `post` more.
fn imagePrompt(a: std.mem.Allocator, image_token: u32, pre: usize, span: u32, post: usize) !std.ArrayList(u32) {
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(a);
    for (0..pre) |i| try ids.append(a, @intCast(70 + i % 50));
    for (0..span) |_| try ids.append(a, image_token);
    for (0..post) |i| try ids.append(a, @intCast(90 + i % 50));
    return ids;
}

test "dsv41 metal vision: a failed first grammar mask leaves no pending image on the reused slot" {
    const Grammar = host.lanes.grammar;
    const Rejected = struct {
        got: Got = .{},
        dead_end: bool = false,

        fn fill(_: *anyopaque, words: [*]i32, n: c_int) callconv(.c) c_int {
            @memset(words[0..@intCast(n)], 0);
            return 0;
        }

        fn event(ctx: *anyopaque, id: api.Id, e: *const api.Event) void {
            const r: *@This() = @ptrCast(@alignCast(ctx));
            if (e.* == .finished) r.dead_end = e.finished.reason == .failed and std.mem.eql(u8, e.finished.message, "GrammarDeadEnd");
            Got.event(&r.got, id, e);
        }
    };
    const a = testing.allocator;
    const io = testing.io;
    var cfg = fv.config();
    cfg.image_token_id = 300;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeWithVision(a, io, tmp.dir, cfg, 85);
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const pixels = try fv.patches(a, cfg, 5, 7, 86);
    defer a.free(pixels);
    const lg = prep.llmGrid(5, 7, cfg.ratio);
    const image: api.Image = .{ .pixels = pixels, .gh = 5, .gw = 7, .at = 6, .tokens = prep.spanTokens(lg[0], lg[1]), .hash = 0x1234567 };
    var image_ids = try imagePrompt(a, cfg.image_token_id, image.at, image.tokens, 4);
    defer image_ids.deinit(a);
    var compiler = host.lanes.grammar_fake.compiler();
    compiler.f.fill = Rejected.fill;
    const old = Grammar.swapLibrary(compiler.f);
    defer _ = Grammar.swapLibrary(old);
    var rejected: Rejected = .{};
    defer rejected.got.out.deinit(a);
    const m = try pkg.boot.Boot.open(a, io, dir, .{ .slots = 1, .context = 1024, .small = true, .vision = true, .drafts = false, .cache_bytes = 0 });
    const s = try host.serve_lanes.Served.open(a, io, m.model(), dir, null);
    defer host.serve_lanes.Served.close(s);
    const e = s.engine();
    const text = [_]u32{ 70, 71 };
    const want = try ask(e, &text, &.{}, 3);
    defer a.free(want[0]);
    try testing.expectEqual(@as(usize, 3), want[0].len);
    const bad: api.Request = .{ .prompt = image_ids.items, .max_tokens = 3, .drafts = false, .images = &.{image}, .structure = .{ .kind = .json, .compiler = &compiler } };
    request_id += 1;
    try e.submit(request_id, &bad, .{ .ctx = &rejected, .event = Rejected.event });
    try rejected.got.wait();
    try testing.expect(rejected.dead_end);
    try testing.expectEqual(@as(usize, 0), rejected.got.out.items.len);
    const recovered = try ask(e, &text, &.{}, 3);
    defer a.free(recovered[0]);
    try testing.expectEqualSlices(u32, want[0], recovered[0]);
}

test "dsv41 metal vision steps: a prompt filled in steps sees its image, a step that would cut its span, beside a text prompt" {
    const a = testing.allocator;
    const io = testing.io;
    var cfg = fv.config();
    cfg.image_token_id = 300;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeWithVision(a, io, tmp.dir, cfg, 87);
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const o: pkg.boot.Options = .{ .slots = 2, .context = 8192, .small = true, .vision = true, .cache_bytes = 0 };
    var stepped = o;
    stepped.steps = true;
    const m = try pkg.boot.Boot.open(a, io, dir, stepped);
    const s = try host.serve_lanes.Served.open(a, io, m.model(), dir, null);
    defer host.serve_lanes.Served.close(s);
    const ref = try pkg.boot.Boot.open(a, io, dir, o);
    defer ref.model().close(ref.model().ptr);
    const e = s.engine();
    const v = e.info().vision orelse return error.TestNoVision;
    const png = try pkg.vision_prepare.solidPng(a, 60, 50, .{ 200, 100, 50 });
    defer a.free(png);
    const p = try v.prepare(v.ctx, a, png, 64);
    defer a.free(p.pixels);
    // a step is the prompt chunk's rows: the long prompts below run in two steps or more
    const step: u32 = m.t.opt.prompt.chunk;
    try testing.expect(step + 400 < 8192);
    var bad: usize = 0;
    // (0) a short prompt: one step; (1) the image's span across the first step's end
    for ([_][2]u32{ .{ 20, 25 }, .{ step - 7, 25 } }, 0..) |shape, ci| {
        var ids = try imagePrompt(a, cfg.image_token_id, shape[0], p.tokens, shape[1]);
        defer ids.deinit(a);
        const image: api.Image = .{ .pixels = p.pixels, .gh = p.gh, .gw = p.gw, .at = shape[0], .tokens = p.tokens, .hash = p.hash };
        try ref.t.setImages(0, &.{image});
        const want = try ref.t.serial(0, ids.items, 6, null);
        defer a.free(want);
        const blind = try ref.t.serial(0, ids.items, 6, null);
        defer a.free(blind);
        const pieces0 = m.t.stats.pieces;
        const got = ask(e, ids.items, &.{image}, 6) catch |err| {
            say(false, "(steps {d}) a {d}-token image at {d} of {d} rows: the request failed: {s}", .{ ci, p.tokens, shape[0], ids.items.len, @errorName(err) });
            bad += 1;
            continue;
        };
        defer a.free(got[0]);
        const pieces = m.t.stats.pieces - pieces0;
        const ok = std.mem.eql(u32, want, got[0]) and !std.mem.eql(u32, want, blind) and (ci == 0 or pieces > 0);
        bad += @intFromBool(!ok);
        say(ok, "(steps {d}) a {d}-token image at {d} of {d} rows, {d} pieces: {any}; with the image {any}, without {any}", .{ ci, p.tokens, shape[0], ids.items.len, pieces, got[0], want, blind });
    }
    // (2) an image prompt (the image in its first step) and a text prompt side by side: each equals its solo reply
    var ids0 = try imagePrompt(a, cfg.image_token_id, step - 40, p.tokens, 25);
    defer ids0.deinit(a);
    var ids1: std.ArrayList(u32) = .empty;
    defer ids1.deinit(a);
    for (0..ids0.items.len) |i| try ids1.append(a, @intCast(75 + (i * 7) % 50));
    const image0: api.Image = .{ .pixels = p.pixels, .gh = p.gh, .gw = p.gw, .at = step - 40, .tokens = p.tokens, .hash = p.hash };
    try ref.t.setImages(0, &.{image0});
    const want0 = try ref.t.serial(0, ids0.items, 6, null);
    defer a.free(want0);
    const want1 = try ref.t.serial(1, ids1.items, 6, null);
    defer a.free(want1);
    const blind0 = try ref.t.serial(0, ids0.items, 6, null);
    defer a.free(blind0);
    const pieces0 = m.t.stats.pieces;
    if (askBoth(e, ids0.items, &.{image0}, ids1.items, 6)) |both| {
        defer a.free(both[0]);
        defer a.free(both[1]);
        const pieces = m.t.stats.pieces - pieces0;
        const ok = std.mem.eql(u32, want0, both[0]) and std.mem.eql(u32, want1, both[1]) and !std.mem.eql(u32, want0, blind0) and pieces > 0;
        bad += @intFromBool(!ok);
        say(ok, "(steps 2) image and text prompts side by side, {d} pieces: {any} vs solo {any} (without the image {any}); {any} vs solo {any}", .{ pieces, both[0], want0, blind0, both[1], want1 });
    } else |err| {
        say(false, "(steps 2) image and text prompts side by side: failed: {s}", .{@errorName(err)});
        bad += 1;
    }
    try testing.expectEqual(@as(usize, 0), bad);
}

/// `n` greedy tokens of a slot whose prompt is in (`first` its first choice), then the slot released, as Target.serial.
fn replyAfter(tg: anytype, slot: u32, ids: []const u32, first: u32, n: usize) ![]u32 {
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(testing.allocator);
    var tok = first;
    while (out.items.len < n) {
        try out.append(testing.allocator, tok);
        const at: u64 = ids.len + out.items.len - 1;
        var ch: [1]u32 = undefined;
        var cs = [_][]u32{&ch};
        try tg.window(&.{.{ .slot = slot, .start = at, .tokens = &.{tok}, .parents = null, .draws = &.{at + 1}, .sampling = null }}, &cs);
        tok = ch[0];
    }
    tg.release(slot);
    return out.toOwnedSlice(testing.allocator);
}

test "dsv41 metal vision steps: a whole text prompt between an image prompt's begin and its pieces" {
    const a = testing.allocator;
    const io = testing.io;
    var cfg = fv.config();
    cfg.image_token_id = 300;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeWithVision(a, io, tmp.dir, cfg, 87);
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const m = try pkg.boot.Boot.open(a, io, dir, .{ .slots = 2, .context = 2048, .small = true, .vision = true, .cache_bytes = 0 });
    defer m.model().close(m.model().ptr);
    const png = try pkg.vision_prepare.solidPng(a, 60, 50, .{ 200, 100, 50 });
    defer a.free(png);
    const p = try pkg.vision_prepare.prepare(io, a, png, 64, cfg);
    defer a.free(p.pixels);
    // A: 100 text tokens, the image, 800 more; B: 300 text tokens, its rows 100.. where A's span is
    var ida = try imagePrompt(a, cfg.image_token_id, 100, p.tokens, 800);
    defer ida.deinit(a);
    var idb: [300]u32 = undefined;
    for (&idb, 0..) |*id, i| id.* = @intCast(75 + (i * 7) % 50);
    const image: vrows.Image = .{ .pixels = p.pixels, .gh = p.gh, .gw = p.gw, .at = 100, .tokens = p.tokens, .hash = p.hash };
    try m.t.setImages(0, &.{image});
    const want_a = try m.t.serial(0, ida.items, 6, null);
    defer a.free(want_a);
    const want_b = try m.t.serial(1, &idb, 6, null);
    defer a.free(want_b);
    const tg = m.t.target();
    try m.t.setImages(0, &.{image});
    _ = try tg.begin(0, ida.items);
    // B whole and decoded while A is begun, as a short prompt runs while a long one waits for its first step
    const got_b = try m.t.serial(1, &idb, 6, null);
    defer a.free(got_b);
    const got_a: ?[]u32 = blk: {
        tg.piece(0, ida.items, 0, 512, false) catch |err| {
            say(false, "(steps 3) the image prompt's first piece after a text prompt: {s}", .{@errorName(err)});
            break :blk null;
        };
        const fa = try tg.finish(0, ida.items, null, ida.items.len);
        break :blk try replyAfter(tg, 0, ida.items, fa, 6);
    };
    defer if (got_a) |g| a.free(g);
    const ok_a = if (got_a) |g| std.mem.eql(u32, want_a, g) else false;
    const ok_b = std.mem.eql(u32, want_b, got_b);
    say(ok_a and ok_b, "(steps 3) a text prompt between an image prompt's begin and pieces: text {any} vs solo {any}; image {any} vs solo {any}", .{ got_b, want_b, got_a, want_a });
    try testing.expect(ok_a and ok_b);
}
