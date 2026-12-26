//! Inkling 2 Mini text weights on one Intel GPU: shared loader, single arena, joined projections, tables.
const std = @import("std");
const core = @import("core");
const config = @import("config.zig");
const plan_ = @import("plan.zig");
const names = @import("names.zig");
const weights = @import("weights.zig");
const proj = @import("xpu_proj.zig");
const modelopt = @import("modelopt.zig");
const experts_load = @import("xpu_experts_load.zig");

/// A layer's joined projection weight (rows of xpu_proj.rows, K = hidden) and the tile table of its kind.
pub const Joined = struct { w: u64, tiles: u64, n_tiles: u32 };

/// The roles joined into one weight, in ink2_proj's segment order (the taps only on a global layer).
const roles = [8][]const u8{ "wq_du.weight", "wr_du.weight", "gate_attn.weight", "attn_sink_proj.weight", "wk_dv.weight", "k_sconv.weight_proj", "wv_dv.weight", "v_sconv.weight_proj" };

const Role = struct { layer: u32, role: u3 };

/// Which role of which layer a text tensor name is, or null when the tensor is loaded as it is.
fn roleOf(name: []const u8) ?Role {
    const head = "model.llm.layers.";
    if (!std.mem.startsWith(u8, name, head)) return null;
    const rest = name[head.len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const layer = std.fmt.parseInt(u32, rest[0..dot], 10) catch return null;
    const tail = rest[dot + 1 ..];
    if (!std.mem.startsWith(u8, tail, "attn.")) return null;
    for (roles, 0..) |r, i| if (std.mem.eql(u8, tail["attn.".len..], r)) return .{ .layer = layer, .role = @intCast(i) };
    return null;
}

/// The segments of layer i's joined weight.
fn segsOf(c: *const config.Config, i: u32, buf: *[8]proj.Seg) []const proj.Seg {
    const hd = c.text.heads(i);
    return proj.attention(hd.q, hd.kv, config.isGlobal(i), buf);
}

/// The role (index into `roles`) of each segment `segsOf` returns.
fn roleIndex(global: bool, seg: usize) usize {
    return if (global or seg < 5) seg else 6;
}

fn padded(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

/// The checkpoint's own tower opens or not: `vision` leaves `model.visual.*` for the tower's reader (X7).
pub const Options = struct { vision: bool = false };

/// Dev: Context, Stream, Memory; alloc(ctx, len), addr(m), upload(ctx, stream, m, offset, bytes), free(ctx, *m).
pub fn Xpu(comptime Dev: type) type {
    return struct {
        pub const Place = struct { ctx: *const Dev.Context, stream: Dev.Stream };

        /// One device allocation as the shared loader takes it.
        pub const Buffer = struct {
            place: Place,
            mem: Dev.Memory,
            ptr: u64,
            len: usize,

            pub fn alloc(p: Place, len: usize) !Buffer {
                var m = try Dev.alloc(p.ctx, len);
                errdefer Dev.free(p.ctx, &m);
                return .{ .place = p, .mem = m, .ptr = Dev.addr(m), .len = len };
            }

            pub fn upload(b: Buffer, offset: usize, bytes: []const u8) !void {
                if (offset > b.len or bytes.len > b.len - offset) return error.Inkling2WeightsOverflow;
                try Dev.upload(b.place.ctx, b.place.stream, b.mem, offset, bytes);
            }

            pub fn free(b: *Buffer) void {
                Dev.free(b.place.ctx, &b.mem);
                b.* = undefined;
            }
        };

        pub const Text = weights.Weights(Buffer);
        const Base = weights.Loader(Buffer);

        /// Every text tensor as the shared loader places it, but the joined projections: `attn` replaces them.
        pub const Loaded = struct {
            text: Text,
            attn: []Joined = &.{},
            wo_tiles: u64 = 0, // hidden / 16 tiles of the output projection, K = the query width
            head_tiles: u64 = 0, // vocab / 16 tiles of the unembedding, K = hidden
            arena: usize = 0, // the device bytes allocated
            gpa: std.mem.Allocator,

            pub fn deinit(l: *Loaded) void {
                l.gpa.free(l.attn);
                l.text.deinit();
                l.* = undefined;
            }
        };

        /// The shared loader's traversal, with the joined roles held back as the checkpoint's own bytes.
        const Loader = struct {
            base: Base,
            w: *Text,
            held: []?[]const u8, // [layer * 8 + role]

            pub fn alloc(l: *Loader, len: usize) !u64 {
                return l.base.alloc(len);
            }

            pub fn put(l: *Loader, bytes: []const u8) !u64 {
                return l.base.put(bytes);
            }

            pub fn experts(l: *Loader, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan, i: u32, out: *weights.Layer) !void {
                if (comptime !(@hasDecl(Dev, "pack_experts") and Dev.pack_experts)) return l.base.experts(ck, c, p, i, out);
                const format: modelopt.Format = switch (p.layers[i].precision) {
                    .nvfp4 => .nvfp4,
                    .mxfp8 => .mxfp8,
                    else => return error.UnsupportedExpertFormat,
                };
                var prefix: [96]u8 = undefined;
                const name = try std.fmt.bufPrint(&prefix, "model.llm.layers.{d}.mlp.experts.", .{i});
                out.experts = try experts_load.load(l, l.w.gpa, ck, name, format, c.text.experts, c.text.hidden, c.text.expert_inter);
            }

            pub fn tensor(l: *Loader, ck: *core.Checkpoint, comptime fmt: []const u8, args: anytype, dtype: core.safetensors.DType, dims: []const usize) !u64 {
                var buf: [256]u8 = undefined;
                const name = try std.fmt.bufPrint(&buf, fmt, args);
                const r = roleOf(name) orelse return l.base.tensor(ck, fmt, args, dtype, dims);
                l.held[r.layer * 8 + r.role] = (try ck.expect(name, dtype, dims)).bytes;
                return 0;
            }
        };

        /// True when nothing queued on the stream can still run; a Dev without `sync` queues nothing.
        fn drained(place: Place) bool {
            if (!@hasDecl(Dev, "sync")) return true;
            Dev.sync(place.ctx, place.stream) catch return false;
            return true;
        }

        /// Arena: shared loader total with joined parts replaced by joined weights plus tile tables.
        fn arenaBytes(ck: *const core.Checkpoint, c: *const config.Config) !usize {
            var total = try weights.checkpointBytes(ck);
            for (ck.files.items) |file| for (file.names.keys(), file.names.values()) |name, e| {
                if (roleOf(name) != null) total -= padded(e.end - e.begin);
            };
            const k: usize = c.text.hidden;
            var buf: [8]proj.Seg = undefined;
            for (0..c.text.layers) |i| total += padded(proj.rows(segsOf(c, @intCast(i), &buf)) * k * 2);
            const tiles = [_]usize{ globalTiles(c), slidingTiles(c), c.text.hidden / 16, c.text.vocab / 16 };
            for (tiles) |n| total += padded(n * @sizeOf(proj.Tile));
            return total;
        }

        fn kindTiles(c: *const config.Config, global: bool) usize {
            var buf: [8]proj.Seg = undefined;
            var i: u32 = 0;
            while (i < c.text.layers) : (i += 1) if (config.isGlobal(i) == global) return proj.rows(segsOf(c, i, &buf)) / 16;
            return 0;
        }
        fn globalTiles(c: *const config.Config) usize {
            return kindTiles(c, true);
        }
        fn slidingTiles(c: *const config.Config) usize {
            return kindTiles(c, false);
        }

        /// Upload the text tensors once each into one aligned arena, the joined weights and tile tables with them.
        pub fn load(gpa: std.mem.Allocator, place: Place, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan) !Loaded {
            if (c.text.loop == null) return error.Inkling2LoopRequired;
            if (c.quant != .modelopt_nvfp4) return error.UnsupportedQuant;
            for (p.layers[0..c.text.layers]) |layer| switch (layer.precision) {
                .nvfp4, .mxfp8 => {},
                else => return error.UnsupportedExpertFormat,
            };
            if (c.text.hidden % 256 != 0 or c.text.vocab % 16 != 0) return error.Inkling2Geometry;
            const total = try arenaBytes(ck, c);
            var arena = try Buffer.alloc(place, @max(total, 256));
            var out: Loaded = .{ .text = .{ .gpa = gpa, .c = c.*, .p = p }, .gpa = gpa, .arena = arena.len };
            // an upload whose wait failed may still be running: the arena is freed only once the stream drains
            errdefer if (drained(place)) out.deinit();
            const w = &out.text;
            w.buffers.append(gpa, arena) catch |err| {
                arena.free();
                return err;
            };
            w.layers = try gpa.alloc(weights.Layer, c.text.layers);
            w.attn_queries = try gpa.alloc(u64, c.text.layers);
            w.mlp_queries = try gpa.alloc(u64, c.text.layers);
            const held = try gpa.alloc(?[]const u8, 8 * c.text.layers);
            defer gpa.free(held);
            @memset(held, null);
            var l: Loader = .{ .base = .{ .w = w, .arena = arena }, .w = w, .held = held };
            try weights.fill(&l, ck, c, p);
            try joinAll(&out, gpa, &l, held);
            return out;
        }

        fn joinAll(out: *Loaded, gpa: std.mem.Allocator, l: *Loader, held: []const ?[]const u8) !void {
            const c = &out.text.c;
            const k: usize = c.text.hidden;
            out.attn = try gpa.alloc(Joined, c.text.layers);
            const global_tiles = try gpa.alloc(proj.Tile, globalTiles(c));
            defer gpa.free(global_tiles);
            const sliding_tiles = try gpa.alloc(proj.Tile, slidingTiles(c));
            defer gpa.free(sliding_tiles);
            var buf: [8]proj.Seg = undefined;
            var gt: u64 = 0;
            var st: u64 = 0;
            for (0..c.text.layers) |n| {
                const i: u32 = @intCast(n);
                const global = config.isGlobal(i);
                const segs = segsOf(c, i, &buf);
                if (global and gt == 0) {
                    try proj.tiles(segs, global_tiles);
                    gt = try l.base.put(std.mem.sliceAsBytes(global_tiles));
                } else if (!global and st == 0) {
                    try proj.tiles(segs, sliding_tiles);
                    st = try l.base.put(std.mem.sliceAsBytes(sliding_tiles));
                }
                const rows = proj.rows(segs);
                const stage = try gpa.alloc(u8, rows * k * 2);
                defer gpa.free(stage);
                @memset(stage, 0);
                var off: [8]u32 = undefined;
                proj.offsets(segs, &off);
                for (segs, 0..) |s, si| {
                    const bytes = held[n * 8 + roleIndex(global, si)] orelse return error.Inkling2MissingProjection;
                    if (bytes.len != @as(usize, s.j) * k * 2) return error.Inkling2ProjectionSize;
                    @memcpy(stage[@as(usize, off[si]) * k * 2 ..][0..bytes.len], bytes);
                }
                out.attn[n] = .{ .w = try l.base.put(stage), .tiles = if (global) gt else st, .n_tiles = @intCast(rows / 16) };
            }
            const wo = try gpa.alloc(proj.Tile, c.text.hidden / 16);
            defer gpa.free(wo);
            try proj.uniform(c.text.hidden, wo);
            out.wo_tiles = try l.base.put(std.mem.sliceAsBytes(wo));
            const head = try gpa.alloc(proj.Tile, c.text.vocab / 16);
            defer gpa.free(head);
            try proj.uniform(c.text.vocab, head);
            out.head_tiles = try l.base.put(std.mem.sliceAsBytes(head));
        }
    };
}

/// Marks tower tensors as outside text loader; with `vision`, the tower reader marks them as read.
pub fn skipTower(ck: *core.Checkpoint, o: Options) !void {
    if (!o.vision) try ck.skip("model.visual.");
}

/// The checkpoint of `dir` opened for the text loader.
pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, o: Options) !core.Checkpoint {
    var ck = try core.Checkpoint.openModel(gpa, io, dir);
    errdefer ck.close();
    try skipTower(&ck, o);
    return ck;
}

/// The model's config.json, parsed.
pub fn readConfig(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !config.Config {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
    defer gpa.free(bytes);
    var why: config.Why = .{};
    return config.parse(gpa, bytes, &why) catch |err| {
        std.log.err("Inkling 2 Mini config refused: {s}", .{why.text()});
        return err;
    };
}

/// The plan of the checkpoint's stored expert formats, its shards' headers merged.
pub fn planOf(gpa: std.mem.Allocator, ck: *const core.Checkpoint, c: *const config.Config) !plan_.Plan {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var merged: core.safetensors.Header = .empty;
    for (ck.files.items) |file| try names.merge(arena.allocator(), &merged, file.names);
    var precisions: [config.max_layers]plan_.Precision = undefined;
    try names.precisions(merged, c.text.layers, &precisions);
    return plan_.build(&c.text, precisions[0..c.text.layers]);
}

test {
    _ = @import("xpu_weights_test.zig");
}
