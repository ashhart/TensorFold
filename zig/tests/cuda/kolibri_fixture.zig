//! Kolibri-1 on CUDA over the seeded checkpoints or a repacked real layer: logits and routes for Metal, f64's gate.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const kolibri1 = @import("kolibri1");
const check = @import("check.zig");
const Rig = @import("kolibri_layer_tests.zig").Rig;
const Gpu = check.Gpu;

const fwd = kolibri1.forward;
const fixture = kolibri1.fixture;
const Sha256 = std.crypto.hash.sha2.Sha256;

const ids_n = fixture.dump.ids_n;
const chunk = fixture.dump.chunk;

/// `kolibri-fixture OUT REV [skip|faults]`: the seeded dump; skip: a missed copy; faults: f64 faults, exact cases.
pub fn run(gpu: Gpu, out_path: []const u8, rev: []const u8, mode: []const u8) !void {
    var arena: std.heap.ArenaAllocator = .init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const skip = std.mem.eql(u8, mode, "skip");
    const faulted = std.mem.eql(u8, mode, "faults");
    if (!skip and !faulted and mode.len != 0) return error.BadMode;
    var d = try Dump.open(gpu, a, out_path, rev, "kolibri1-fixture 1", ids_n);
    defer d.out.close(gpu.io);
    kolibri1.indexed.keep_picks = true; // every row's picks stay, for the dump
    defer kolibri1.indexed.keep_picks = false;
    for (fixture.dump.cases) |cs| {
        if (cs.shape.vocab != 1024) return error.VocabChanged;
        try d.out.createDirPath(gpu.io, cs.name);
        var dir = try d.out.openDir(gpu.io, cs.name, .{});
        defer dir.close(gpu.io);
        try fixture.write(gpu.gpa, gpu.io, dir, cs.shape);
        try d.case(cs.name, dir, skip, cs.tokens, cs.singles);
        if (faulted and cs.exact) try d.exactFaults(cs.name, cs.tokens);
    }
    d.bad += try fp4Rows(gpu, a, d.out, &d.man.writer);
    d.bad += try @import("kolibri_fixture_sel.zig").run(gpu, a, d.out, &d.man.writer);
    try d.finish();
    check.pass("kolibri1 fixture: {d} checkpoints, A and B, every row's logits finite and every route written and valid, in {s}", .{ fixture.dump.cases.len, out_path });
}

/// `kolibri-layer SRC LAYER OUT REV [skip|plant:logit|plant:route|faults]`: a released layer repacked, run and gated.
pub fn layer(gpu: Gpu, src: []const u8, layer_text: []const u8, out_path: []const u8, rev: []const u8, mode: []const u8) !void {
    var arena: std.heap.ArenaAllocator = .init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const at = try std.fmt.parseInt(usize, layer_text, 10);
    const skip = std.mem.eql(u8, mode, "skip");
    const plant: kolibri1.bound.Plant = if (std.mem.startsWith(u8, mode, "plant:")) std.meta.stringToEnum(kolibri1.bound.Plant, mode[6..]) orelse return error.BadMode else if (skip or mode.len == 0) .none else if (std.mem.eql(u8, mode, "faults")) return faults(gpu, a, src, at, out_path) else return error.BadMode;
    var d = try Dump.open(gpu, a, out_path, rev, "kolibri1-layer 1", fixture.dump.tokens_n);
    defer d.out.close(gpu.io);
    // the release's provenance is required: the manifest names the model revision the layer came from
    const Source = struct { repository: []const u8, revision: []const u8 };
    const text = try std.Io.Dir.cwd().readFileAlloc(gpu.io, try std.fmt.allocPrint(a, "{s}/SOURCE.json", .{src}), a, .limited(1 << 20));
    const source = try std.json.parseFromSliceLeaky(Source, a, text, .{ .ignore_unknown_fields = true });
    const label = try std.fmt.allocPrint(a, "{s}@{s} layer {d}, embedding and head rows 0-1023", .{ source.repository, source.revision, at });
    try d.man.writer.print("model {s}\nlayer {d}\n", .{ source.revision, at });
    try d.out.createDirPath(gpu.io, "real");
    var dir = try d.out.openDir(gpu.io, "real", .{});
    defer dir.close(gpu.io);
    const copied = try fixture.repack(a, gpu.io, src, label, at, 1024, dir);
    try d.man.writer.print("repacked {s}\n", .{label});
    for (copied) |c| try d.man.writer.print("tensor {s} {s} {d} {s}\n", .{ c.from, c.to, c.len, &std.fmt.bytesToHex(c.sha, .lower) });
    // the gate: A and B against the float64 reference on the same bytes, within bound.zig's bound
    const path = try std.fmt.allocPrint(a, "{s}/real", .{out_path});
    const c = try kolibri1.config.Config.read(a, gpu.io, path);
    var ck = try core.checkpoint.Checkpoint.openModel(gpu.gpa, gpu.io, path);
    defer ck.close();
    var map = try kolibri1.names.map(gpu.gpa, &ck, c);
    defer map.deinit();
    const r = try kolibri1.bound.reference(a, &map, c, d.ids);
    d.ref = &r;
    d.plant = plant;
    try d.case("real", dir, skip, fixture.dump.tokens_n, fixture.dump.singles);
    try d.finish();
    check.pass("kolibri1 layer: {s} repacked ({d} tensors), A and B finite, routed and within the f64 bound, in {s}", .{ label, copied.len, out_path });
}

/// `faults`: bug classes in float64 on the repacked layer (OUT must not hold a dump); the structural ones must go red.
fn faults(gpu: Gpu, a: std.mem.Allocator, src: []const u8, at: usize, out_path: []const u8) !void {
    const man = try std.fmt.allocPrint(a, "{s}/manifest", .{out_path});
    if (std.Io.Dir.cwd().access(gpu.io, man, .{})) |_| return error.OutHoldsADump else |e| if (e != error.FileNotFound) return e;
    const path = try std.fmt.allocPrint(a, "{s}/real", .{out_path});
    try std.Io.Dir.cwd().createDirPath(gpu.io, path);
    var dir = try std.Io.Dir.cwd().openDir(gpu.io, path, .{});
    defer dir.close(gpu.io);
    _ = try fixture.repack(a, gpu.io, src, "fault check", at, 1024, dir);
    const c = try kolibri1.config.Config.read(a, gpu.io, path);
    var ck = try core.checkpoint.Checkpoint.openModel(gpu.gpa, gpu.io, path);
    defer ck.close();
    var map = try kolibri1.names.map(gpu.gpa, &ck, c);
    defer map.deinit();
    const ids = try a.alloc(u32, fixture.dump.tokens_n);
    var prng = std.Random.DefaultPrng.init(fixture.prompt_seed);
    fixture.prompt(prng.random(), ids, 1024);
    const r = try kolibri1.bound.reference(a, &map, c, ids);
    var missed: usize = 0;
    for (std.enums.values(kolibri1.ref.Fault)[1..]) |f| {
        var fa: std.heap.ArenaAllocator = .init(gpu.gpa); // per fault: its runs are freed once judged
        defer fa.deinit();
        const passed = try kolibri1.bound.simulate(fa.allocator(), &r, f);
        const rounding = f == .raw_qkv or f == .scale_bf16; // as large as a correct backend's own error: information
        std.debug.print("FAULT {t}: {s}\n", .{ f, if (!passed) "red" else if (rounding) "passes, rounding-level (information)" else "PASSES the bound" });
        missed += @intFromBool(passed and !rounding);
    }
    try check.expect(missed == 0, "kolibri1 layer: {d} structural bug classes pass the f64 bound", .{missed});
    check.pass("kolibri1 layer: both structural bug classes (kv_shift, wrong_expert) go red under the f64 bound", .{});
}

const Dump = struct {
    gpu: Gpu,
    a: std.mem.Allocator,
    path: []const u8,
    out: std.Io.Dir,
    man: std.Io.Writer.Allocating,
    ids: []u32,
    bad: usize = 0,
    ref: ?*const kolibri1.bound.Reference = null, // a real layer: each arm gated against float64
    plant: kolibri1.bound.Plant = .none,
    over: usize = 0,

    fn open(gpu: Gpu, a: std.mem.Allocator, path: []const u8, rev: []const u8, kind: []const u8, ids_len: usize) !Dump {
        if (rev.len != 40 or std.mem.indexOfNone(u8, rev, "0123456789abcdef") != null) return error.BadRev; // full head
        // every fallible allocation first: the directory handle is taken last, so no failure leaks it
        var d: Dump = .{ .gpu = gpu, .a = a, .path = path, .out = undefined, .man = .init(a), .ids = try a.alloc(u32, ids_len) };
        var prng = std.Random.DefaultPrng.init(fixture.prompt_seed);
        fixture.prompt(prng.random(), d.ids, 1024); // every case's vocab
        try d.man.writer.print("{s}\nrev {s}\nids {d} {x:0>16}\n", .{ kind, rev, ids_len, std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(d.ids)) });
        try std.Io.Dir.cwd().createDirPath(gpu.io, path);
        // a reused OUT loses its old manifest before any payload is rewritten: a failed rerun leaves no qualifying dump
        const old = try std.fmt.allocPrint(a, "{s}/manifest", .{path});
        std.Io.Dir.cwd().deleteFile(gpu.io, old) catch |e| if (e != error.FileNotFound) return e;
        d.out = try std.Io.Dir.cwd().openDir(gpu.io, path, .{});
        return d;
    }

    /// OUT/<name>'s checkpoint (in `dir`) run as A and B: its digest, logits and routes into the dump.
    fn case(d: *Dump, name: []const u8, dir: std.Io.Dir, skip: bool, tokens_n: usize, singles: usize) !void {
        const gpu = d.gpu;
        const a = d.a;
        const ids = d.ids;
        const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ d.path, name });
        const digest = try fixture.digest(gpu.gpa, gpu.io, path, dir);
        try d.man.writer.print("case {s} {s}\n", .{ name, &std.fmt.bytesToHex(digest, .lower) });
        var rig: Rig = undefined;
        try rig.init(gpu, path, null, @max(1024, tokens_n), 2, tokens_n);
        defer rig.deinit();
        const c = rig.m.c;
        if (c.vocab != 1024) return error.VocabChanged;
        const slots = c.top_k + 1;
        const routes_len = c.layers * tokens_n * slots;
        var routes = try cuda.DeviceBuffer.alloc(gpu.d, routes_len * 4);
        defer routes.free();
        const poison = try a.alloc(u32, routes_len);
        @memset(poison, fixture.poison);
        const logits = try a.alloc(f32, tokens_n * c.vocab);
        const picks = try a.alloc(u32, routes_len);
        const cap = if (rig.m.ix) |x| x.cap else tokens_n; // rows from `cap` on: their indexed layers' picks dumped
        const k = if (rig.m.ix) |x| x.p.topk else 0;
        const top = try a.alloc(i32, c.layers * (tokens_n - cap) * k);
        for ([_][]const u8{ "A", "B" }, 0..) |arm, slot| {
            try routes.upload(0, std.mem.sliceAsBytes(poison)); // fresh per arm: a missed copy shows as poison
            @memset(logits, std.math.nan(f32));
            @memset(top, -1);
            var at: usize = 0;
            while (at < tokens_n) {
                const n: usize = if (slot == 0) tokens_n else if (at < singles) chunk else 1;
                // skip, the missing-copy control: B's last row runs without its route copy, so the run must fail
                rig.m.routes = if (skip and slot == 1 and at + n == tokens_n) null else .{ .buf = routes.ptr, .rows = tokens_n, .at = at };
                const rows = try a.alloc(usize, n);
                for (rows, 0..) |*x, i| x.* = i;
                try rig.m.forward(rig.ops(), &.{.{ .slot = slot, .p0 = at, .tokens = ids[at..][0..n] }}, at < singles or slot == 0, rows, rig.logits.ptr);
                try rig.s.synchronize();
                try rig.logits.download(0, std.mem.sliceAsBytes(logits[at * c.vocab ..][0 .. n * c.vocab]));
                if (rig.m.ix) |x| if (at + n > cap) for (0..c.layers) |i| if (x.top[i] != 0) {
                    const from = cap -| at; // this call's first row past the capacity
                    const dst = top[(i * (tokens_n - cap) + at + from - cap) * k ..][0 .. (n - from) * k];
                    try cuda.memory.download(gpu.d, x.top[i] + from * k * 4, std.mem.sliceAsBytes(dst));
                };
                at += n;
            }
            rig.m.routes = null;
            try routes.download(0, std.mem.sliceAsBytes(picks));
            const tokens = try a.alloc(u32, tokens_n);
            const nonfinite = fixture.argmaxRows(logits, c.vocab, tokens);
            const wrong = fixture.badRoute(picks, tokens_n, c.top_k, c.experts, c.dense[0..c.layers]);
            if (nonfinite) |r| std.debug.print("FAIL kolibri1 fixture {s} {s}: row {d}'s logits are not all finite\n", .{ name, arm, r });
            if (wrong) |w| std.debug.print("FAIL kolibri1 fixture {s} {s}: layer {d} row {d} is not a route: {any}\n", .{ name, arm, w.layer, w.row, picks[(w.layer * tokens_n + w.row) * slots ..][0..slots] });
            if (nonfinite != null or wrong != null) d.bad += 1;
            const arm_name = try std.fmt.allocPrint(a, "CUDA {s} {s}", .{ name, arm });
            if (d.ref) |r| if (nonfinite == null and wrong == null and !try kolibri1.bound.judge(a, r, arm_name, logits, picks, d.plant)) {
                d.over += 1;
            };
            // .logits fp32 [row][vocab], .routes u32 [layer][row][slot], .top i32 [layer][row - cap][topk]
            const kinds = [_][]const u8{ "logits", "routes", "top" };
            const data = [_][]const u8{ std.mem.sliceAsBytes(logits), std.mem.sliceAsBytes(picks), std.mem.sliceAsBytes(top) };
            for (kinds[0..if (top.len > 0) 3 else 2], data[0..if (top.len > 0) 3 else 2]) |kind, bytes| {
                const file = try std.fmt.allocPrint(a, "{s}-{s}.{s}", .{ name, arm, kind });
                try d.out.writeFile(gpu.io, .{ .sub_path = file, .data = bytes });
                var h: [32]u8 = undefined;
                Sha256.hash(bytes, &h, .{});
                try d.man.writer.print("file {s} {d} {s}\n", .{ file, bytes.len, &std.fmt.bytesToHex(h, .lower) });
            }
            std.debug.print("RESULT kolibri1 fixture {s} {s}: {d} rows, {d} layers of routes, tokens hash {x:0>16}\n", .{ name, arm, tokens_n, c.layers, std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(tokens)) });
        }
    }

    /// f64 on `name`, clean (must pass) and per rounding-size fault (printed, not failed): tokens and routes == CUDA A.
    fn exactFaults(d: *Dump, name: []const u8, tokens_n: usize) !void {
        const gpu = d.gpu;
        const a = d.a;
        const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ d.path, name });
        const c = try kolibri1.config.Config.read(a, gpu.io, path);
        var ck = try core.checkpoint.Checkpoint.openModel(gpu.gpa, gpu.io, path);
        defer ck.close();
        var map = try kolibri1.names.map(gpu.gpa, &ck, c);
        defer map.deinit();
        const n = tokens_n;
        const slots = c.top_k + 1;
        const lg = try d.out.readFileAllocOptions(gpu.io, try std.fmt.allocPrint(a, "{s}-A.logits", .{name}), a, .limited(n * c.vocab * 4 + 1), .@"4", null);
        const rt = try d.out.readFileAllocOptions(gpu.io, try std.fmt.allocPrint(a, "{s}-A.routes", .{name}), a, .limited(c.layers * n * slots * 4 + 1), .@"4", null);
        const theirs = std.mem.bytesAsSlice(u32, rt);
        const tokens = try a.alloc(u32, n);
        if (fixture.argmaxRows(std.mem.bytesAsSlice(f32, lg), c.vocab, tokens) != null) return error.NonFinite;
        for ([_]kolibri1.ref.Fault{ .none, .raw_qkv, .scale_bf16 }) |f| {
            var fa: std.heap.ArenaAllocator = .init(gpu.gpa); // per run: freed once judged
            defer fa.deinit();
            const picks = try fa.allocator().alloc([]u32, c.layers);
            for (picks) |*p| p.* = try fa.allocator().alloc(u32, n * slots);
            const out = try kolibri1.ref.runWith(fa.allocator(), &map, c, d.ids[0..n], .{ .picks = picks, .fault = f });
            // the head's output as a backend writes it (f32), judged by the exact gate's own argmax and finite check
            const lf = try fa.allocator().alloc(f32, out.logits.len);
            for (lf, out.logits) |*x, y| x.* = @floatCast(y);
            const mine = try fa.allocator().alloc(u32, n);
            if (fixture.argmaxRows(lf, c.vocab, mine) != null) return error.NonFinite;
            var tok: usize = 0;
            var routes: usize = 0;
            for (mine, tokens) |x, y| tok += @intFromBool(x != y);
            for (picks, 0..) |p, l| for (0..n) |r| {
                routes += @intFromBool(!std.mem.eql(u32, p[r * slots ..][0..slots], theirs[(l * n + r) * slots ..][0..slots]));
            };
            const same = tok == 0 and routes == 0;
            const verdict = if (f == .none) (if (same) "PASS" else "FAIL") else if (same) "passes (not caught)" else "red";
            std.debug.print("{s} {s} exact gate, f64 {t} vs CUDA A: tokens differ on {d} of {d} rows, routes on {d} of {d}\n", .{ verdict, name, f, tok, n, routes, c.layers * n });
            // the control: a clean reference that is not CUDA's judges no fault
            try check.expect(f != .none or same, "kolibri1 fixture {s}: the clean f64 reference differs from CUDA A", .{name});
        }
    }

    /// The manifest only after every check passed: a dump that failed its own gates has none, so Metal refuses it.
    fn finish(d: *Dump) !void {
        try check.expect(d.bad == 0, "kolibri1 fixture: {d} arms with a non-finite row or an unwritten or invalid route", .{d.bad});
        try check.expect(d.over == 0, "kolibri1 layer: {d} arms past the f64 bound", .{d.over});
        try d.out.writeFile(d.gpu.io, .{ .sub_path = "manifest", .data = d.man.written() });
    }
};

/// core nvfp4_round.hazards rows through tf_nvfp4_round_kv into nvfp4.out, the bytes Metal must equal; 1 if off rule.
fn fp4Rows(gpu: Gpu, a: std.mem.Allocator, out: std.Io.Dir, man: *std.Io.Writer) !usize {
    const n = fixture.dump.fp4_rows;
    const w = fixture.dump.fp4_width;
    const rows = try a.alloc(u16, n * w);
    var prng = std.Random.DefaultPrng.init(fixture.dump.fp4_seed);
    core.nvfp4_round.hazards(prng.random(), rows);
    const want = try a.dupe(u16, rows);
    core.nvfp4_round.roundBf16(want);
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var k = try cuda.nvfp4_round.Nvfp4Round.load(gpu.d);
    defer k.unload();
    var kb = try cuda.DeviceBuffer.alloc(gpu.d, rows.len * 2); // the rows as K and again as V
    defer kb.free();
    var vb = try cuda.DeviceBuffer.alloc(gpu.d, rows.len * 2);
    defer vb.free();
    try kb.upload(0, std.mem.sliceAsBytes(rows));
    try vb.upload(0, std.mem.sliceAsBytes(rows));
    try k.kv(s, kb.ptr, vb.ptr, n, w, 0, 0, 0, 0, 0);
    try s.synchronize();
    const v = try a.alloc(u16, rows.len);
    try kb.download(0, std.mem.sliceAsBytes(rows));
    try vb.download(0, std.mem.sliceAsBytes(v));
    var off: usize = 0;
    for (rows, v, want) |x, y, z| off += @intFromBool(!core.nvfp4_round.same(x, z) or x != y);
    const bytes = std.mem.sliceAsBytes(rows);
    try out.writeFile(gpu.io, .{ .sub_path = "nvfp4.out", .data = bytes });
    var h: [32]u8 = undefined;
    Sha256.hash(bytes, &h, .{});
    try man.print("file nvfp4.out {d} {s}\n", .{ bytes.len, &std.fmt.bytesToHex(h, .lower) });
    std.debug.print("RESULT kolibri1 fixture nvfp4: {d} rows of {d}, {d} values off core's rule\n", .{ n, w, off });
    return @intFromBool(off != 0);
}
