//! `ling-tp DIR OUT [--layers a,b] [--steps N] [--seed S] [--ids FILE]`: prompt + N greedy rows (TP=1/2).

// --ids FILE: int32 ids (oracle/ling_ref_stream.py <text>.ids); first half prompt, rest forced rows.

// TP=2 via TF_LING_RANK, TF_LING_WORLD, NCCL_COMM_ID; rank 1 runs tp.follow on rank 0 steps.

// OUT (rank 0): "TFLTP001", u32 world, vocab, rows (the prompt's last row, then N), u32 tokens[rows], bf16 logits.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const check = @import("check.zig");
const ling = @import("ling_cuda");

const engine = ling.engine;
const dc = ling.dspark_config;

/// The clock step() times drafts by (run sets it).
var clock: std.Io = undefined;

const DsDump = struct {
    depth: usize = 0,
    block: usize = 0,
    drafts: [dc.max_block]u32 = @splat(0),
    confs: [dc.max_block]f32 = @splat(0),
    logits: []u16 = &.{},
    dec_drafts: [dc.max_block]u32 = @splat(0),
    dec_confs: [dc.max_block]f32 = @splat(0),
    dec_logits: []u16 = &.{},
    has_dec: bool = false,
};

pub fn run(gpu: check.Gpu, rest: []const [:0]const u8) !void {
    clock = gpu.io;
    if (rest.len < 2) return error.MissingArgument;
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var layers: ?[]u32 = null;
    var steps: usize = 64;
    var seed: u64 = 0;
    var cap: usize = 512;
    var P: usize = 40;
    var prompt_set = false;
    var resume_at: ?u32 = null;
    var ids_file: ?[]const u8 = null; // --ids FILE: int32 ids, half prompt, rest forced rows
    var dspark_dir: ?[]const u8 = null;
    var dump_dspark: ?[]const u8 = null;
    var vision_raw: ?[]const u8 = null;
    var win: usize = 1; // --window W: each greedy step verifies W rows (the token, then W - 1 made-up drafts), keeps 1
    var k: usize = 2;
    while (k < rest.len) : (k += 1) {
        if (std.mem.eql(u8, rest[k], "--layers") and k + 1 < rest.len) {
            k += 1;
            var list: std.ArrayList(u32) = .empty;
            var it = std.mem.splitScalar(u8, rest[k], ',');
            while (it.next()) |x| try list.append(a, try std.fmt.parseInt(u32, x, 10));
            layers = list.items;
        } else if (std.mem.eql(u8, rest[k], "--seed") and k + 1 < rest.len) {
            k += 1;
            seed = try std.fmt.parseInt(u64, rest[k], 10);
        } else if (std.mem.eql(u8, rest[k], "--steps") and k + 1 < rest.len) {
            k += 1;
            steps = try std.fmt.parseInt(usize, rest[k], 10);
        } else if (std.mem.eql(u8, rest[k], "--prompt") and k + 1 < rest.len) {
            k += 1;
            P = try std.fmt.parseInt(usize, rest[k], 10);
            prompt_set = true;
        } else if (std.mem.eql(u8, rest[k], "--capacity") and k + 1 < rest.len) {
            k += 1;
            cap = try std.fmt.parseInt(usize, rest[k], 10);
        } else if (std.mem.eql(u8, rest[k], "--resume") and k + 1 < rest.len) {
            k += 1;
            resume_at = try std.fmt.parseInt(u32, rest[k], 10);
        } else if (std.mem.eql(u8, rest[k], "--ids") and k + 1 < rest.len) {
            k += 1;
            ids_file = rest[k];
        } else if (std.mem.eql(u8, rest[k], "--dspark") and k + 1 < rest.len) {
            k += 1;
            dspark_dir = rest[k];
        } else if (std.mem.eql(u8, rest[k], "--dump-dspark") and k + 1 < rest.len) {
            k += 1;
            dump_dspark = rest[k];
        } else if (std.mem.eql(u8, rest[k], "--vision-raw") and k + 1 < rest.len) {
            k += 1;
            vision_raw = rest[k];
        } else if (std.mem.eql(u8, rest[k], "--window") and k + 1 < rest.len) {
            k += 1;
            win = try std.fmt.parseInt(usize, rest[k], 10);
        } else return error.BadArgument;
    }
    var vis_img: ?lanes.stream.Image = null;
    if (vision_raw) |vf| {
        const raw = try std.Io.Dir.cwd().readFileAlloc(gpu.io, vf, a, .limited(64 << 20));
        if (raw.len < 16) return error.BadArgument;
        const hdr = std.mem.bytesAsSlice(u32, raw[0..16]);
        const gh = hdr[0];
        const gw = hdr[1];
        const tokens = hdr[2];
        const at_pos = hdr[3];
        const px_bytes = raw[16..];
        const px = try a.alloc(f32, px_bytes.len / 4);
        @memcpy(std.mem.sliceAsBytes(px), px_bytes[0 .. px.len * 4]);
        vis_img = .{ .pixels = px, .gh = gh, .gw = gw, .tokens = tokens, .at = at_pos };
    }
    const p = try ling.tp.place(ling.tp.env);
    var group: ?cuda.tp_group.Group = null;
    if (p.world > 1) {
        try cuda.tp_watch.start(gpu.io, p.rank, p.world);
        group = try ling.tp.group(gpu.io, p);
    }
    defer if (group) |*g| g.close();
    const vis_lim: ?ling.vision.Limits = if (vis_img) |vi| .{ .image_tokens = @max(vi.tokens, 64), .max_images = 4 } else null;
    const e = try engine.Engine.init(gpu.gpa, gpu.io, gpu.d, gpu.ctx, rest[0], .{ .capacity = cap, .layers = layers, .group = if (group) |*g| g else null, .drafter = dspark_dir, .vision = vis_lim });
    defer e.deinit();
    var link: ?ling.tp.Link = null;
    defer if (link) |*l| l.deinit();
    if (group) |*g| {
        try ling.tp.roce(g, gpu.gpa, gpu.io, gpu.d, e.stream);
        link = try ling.tp.Link.init(gpu.gpa, gpu.d, &g.lib, g.comm, e.stream, cap);
        e.link = &link.?;
        e.lead = p.rank == 0;
        var dg: [32]u8 = @splat(0);
        std.crypto.hash.sha2.Sha256.hash(rest[0], &dg, .{});
        try cuda.tp_watch.ready(gpu.io, dg);
        if (p.rank != 0) {
            try ling.tp.follow(e, gpu.io);
            check.pass("ling-tp rank {d}: followed rank 0's steps to its end", .{p.rank});
            return;
        }
        e.asleep = cuda.tp_watch.open();
    }
    const V: usize = e.c.vocab;
    var forced: ?[]const u32 = null;
    var all_ids: []u32 = &.{};
    if (ids_file) |f| {
        const raw = try std.Io.Dir.cwd().readFileAlloc(gpu.io, f, a, .limited(1 << 24));
        all_ids = try a.alloc(u32, raw.len / 4);
        @memcpy(std.mem.sliceAsBytes(all_ids), raw[0 .. all_ids.len * 4]);
        if (prompt_set) {
            if (P == 0 or P > all_ids.len) return error.BadArgument;
            steps = all_ids.len - P;
        } else {
            P = all_ids.len / 2;
            steps = all_ids.len - P - 1;
        }
        forced = all_ids[P..];
    }
    const ids = try a.alloc(u32, P);
    var rng = std.Random.DefaultPrng.init(0x6c696e67 +% seed);
    for (ids) |*t| t.* = rng.random().uintLessThan(u32, @intCast(@min(V, 30000)));
    if (forced != null) @memcpy(ids, all_ids[0..P]);
    const rows = steps + 1;
    const logits = try a.alloc(u16, rows * V);
    const toks = try a.alloc(u32, rows);
    var keep: Keep = .{ .e = e };
    const at = [_]u32{resume_at orelse 0};
    const marks: ?engine.Marks = if (resume_at != null) .{ .at = &at, .ctx = &keep, .call = Keep.call } else null;
    var all = std.crypto.hash.sha2.Sha256.init(.{});
    var ds_dump: DsDump = .{};
    if (e.dspark) |ds| {
        ds_dump.block = ds.c.block;
        ds_dump.depth = ds.c.depth();
        ds_dump.logits = try a.alloc(u16, ds_dump.block * V);
        ds_dump.dec_logits = try a.alloc(u16, ds_dump.block * V);
    }
    try greedy(e, ids, null, marks, toks, logits, win, &all, forced, vis_img, if (e.dspark != null) &ds_dump else null);
    if (keep.err) |err| return err;
    var same: usize = rows;
    var ds_same = true;
    if (resume_at) |m| { // resumed == fresh: the same prompt again from the state kept at m, every row's bytes compared
        const toks2 = try a.alloc(u32, rows);
        const logits2 = try a.alloc(u16, rows * V);
        var all2 = std.crypto.hash.sha2.Sha256.init(.{});
        var ds2: DsDump = .{};
        if (e.dspark) |ds| {
            ds2.block = ds.c.block;
            ds2.depth = ds.c.depth();
            ds2.logits = try a.alloc(u16, ds2.block * V);
            ds2.dec_logits = try a.alloc(u16, ds2.block * V);
        }
        try greedy(e, ids, .{ .id = keep.id orelse return error.NoKeptState, .at = m }, null, toks2, logits2, win, &all2, forced, vis_img, if (e.dspark != null) &ds2 else null);
        same = 0;
        for (0..rows) |r| same += @intFromBool(toks[r] == toks2[r] and std.mem.eql(u16, logits[r * V ..][0..V], logits2[r * V ..][0..V]));
        if (e.dspark != null) {
            const d = ds_dump.depth;
            ds_same = std.mem.eql(u32, ds_dump.drafts[0..d], ds2.drafts[0..d]) and
                std.mem.eql(u16, ds_dump.logits, ds2.logits) and
                (!ds_dump.has_dec or std.mem.eql(u32, ds_dump.dec_drafts[0..d], ds2.dec_drafts[0..d]));
            std.debug.print("RESULT ling-tp dspark resumed at {d} == fresh: {}\n", .{ m, ds_same });
        }
        std.debug.print("RESULT ling-tp resumed at {d} == fresh: {d}/{d} rows byte-equal\n", .{ m, same, rows });
    }
    var dg: [32]u8 = undefined;
    all.final(&dg);
    std.debug.print("RESULT ling-tp windows of {d}: every row's logits and draws sha256 {x}\n", .{ win, dg[0..8] });
    cuda.tp_watch.ended(); // rank 1 leaves on the end step: its line closing from here is expected
    try e.end();
    if (dump_dspark) |df| if (e.dspark != null) {
        var db: std.ArrayList(u8) = .empty;
        try db.appendSlice(a, "TFDS0001");
        const hdr = [_]u32{ @intCast(ds_dump.block), @intCast(V), @intCast(ds_dump.depth), @intFromBool(ds_dump.has_dec) };
        try db.appendSlice(a, std.mem.sliceAsBytes(&hdr));
        try db.appendSlice(a, std.mem.sliceAsBytes(ds_dump.drafts[0..ds_dump.depth]));
        try db.appendSlice(a, std.mem.sliceAsBytes(ds_dump.confs[0..ds_dump.depth]));
        try db.appendSlice(a, std.mem.sliceAsBytes(ds_dump.logits));
        if (ds_dump.has_dec) {
            try db.appendSlice(a, std.mem.sliceAsBytes(ds_dump.dec_drafts[0..ds_dump.depth]));
            try db.appendSlice(a, std.mem.sliceAsBytes(ds_dump.dec_confs[0..ds_dump.depth]));
            try db.appendSlice(a, std.mem.sliceAsBytes(ds_dump.dec_logits));
        }
        try std.Io.Dir.cwd().writeFile(gpu.io, .{ .sub_path = df, .data = db.items });
    };
    var buf: std.ArrayList(u8) = .empty;
    try buf.appendSlice(a, "TFLTP001");
    for ([_]u32{ p.world, @intCast(V), @intCast(rows) }) |v| try buf.appendSlice(a, std.mem.asBytes(&v));
    try buf.appendSlice(a, std.mem.sliceAsBytes(toks));
    try buf.appendSlice(a, std.mem.sliceAsBytes(logits));
    try std.Io.Dir.cwd().writeFile(gpu.io, .{ .sub_path = rest[1], .data = buf.items });
    std.debug.print("RESULT ling-tp world {d}: {d} prompt ids, {d} greedy rows; tokens {any}\n", .{ p.world, P, steps, toks[0..@min(rows, 16)] });
    if (same != rows or !ds_same) return error.ResumedDiffers;
    check.pass("ling-tp world {d}: rows saved in {s}", .{ p.world, rest[1] });
}

/// The pass's mark: the state kept there (an error kept for after the pass).
const Keep = struct {
    e: *engine.Engine,
    id: ?u64 = null,
    err: ?anyerror = null,

    fn call(ctx: *anyopaque, at: u32) void {
        const kp: *Keep = @ptrCast(@alignCast(ctx));
        _ = at;
        kp.id = kp.e.keepState() catch |err| {
            kp.err = err;
            return;
        };
    }
};

/// Fresh or resumed sequence: prompt, then greedy `win`-row windows; store all logits, keep 1.
fn greedy(e: *engine.Engine, ids: []const u32, from: ?engine.Resume, marks: ?engine.Marks, toks: []u32, logits: []u16, win: usize, all: *std.crypto.hash.sha2.Sha256, forced: ?[]const u32, vis: ?lanes.stream.Image, ds_out: ?*DsDump) !void {
    const V: usize = e.c.vocab;
    try e.bind(0);
    try e.begin(null);
    if (vis) |vi| try e.encodeImages(&.{vi}, ids.len, if (from) |f| f.at else 0);
    const t0 = check.now(clock);
    toks[0] = try e.prefill(ids, from, null, marks);
    try e.stream.synchronize();
    std.debug.print("RESULT ling-tp prompt: {d} ids from {d} in {d:.1} ms\n", .{ ids.len, if (from) |f| f.at else 0, @as(f64, @floatFromInt(check.now(clock) - t0)) / 1e6 });
    try e.bp.arena.buf.download(e.bp.logits - e.bp.arena.buf.ptr, std.mem.sliceAsBytes(logits[0..V]));
    if (ds_out) |ds| {
        try e.draft(toks[0], e.pos(), ds.depth, ds.drafts[0..ds.depth], ds.confs[0..ds.depth], ds.logits);
        std.debug.print("RESULT ling-tp dspark prefill drafts={any} confs={any}\n", .{ ds.drafts[0..ds.depth], ds.confs[0..ds.depth] });
    }
    const row = try std.heap.page_allocator.alloc(u16, 16 * V);
    defer std.heap.page_allocator.free(row);
    for (1..toks.len) |s| {
        var out: [16]u32 = undefined;
        const w = try step(e, if (forced) |f| f[s - 1] else toks[s - 1], win, &out);
        const n = @min(w * V, row.len);
        try e.bd.arena.buf.download(e.bd.logits - e.bd.arena.buf.ptr, std.mem.sliceAsBytes(row[0..n]));
        @memcpy(logits[s * V ..][0..V], row[0..V]);
        all.update(std.mem.sliceAsBytes(row[0..n]));
        all.update(std.mem.sliceAsBytes(out[0..w]));
        toks[s] = out[0];
        if (s == 1) if (ds_out) |ds| {
            try e.draft(toks[1], e.pos(), ds.depth, ds.dec_drafts[0..ds.depth], ds.dec_confs[0..ds.depth], ds.dec_logits);
            ds.has_dec = true;
            std.debug.print("RESULT ling-tp dspark decode1 drafts={any} confs={any}\n", .{ ds.dec_drafts[0..ds.depth], ds.dec_confs[0..ds.depth] });
        };
    }
}

/// One verify of `win` rows from `tok` (made-up drafts after it), the first kept; rows verified.
fn step(e: *engine.Engine, tok: u32, win: usize, out: *[16]u32) !usize {
    const w = @min(@max(win, 1), 16);
    var ids: [16]u32 = undefined;
    ids[0] = tok;
    for (1..w) |j| ids[j] = @intCast((@as(u64, tok) * 31 + j * 7919) % @min(e.c.vocab, 30000));
    try e.verify(ids[0..w], out[0..w]);
    try e.keep(1);
    return w;
}
