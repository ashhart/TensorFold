// CUDA SM12.1 TP=2 collective helper kernel handles and launch wrappers (loaded from nc_tp.fatbin).
const cuda = @import("cuda");
const kt = @import("kernel_types.zig");

const Module = cuda.Module;
const Function = cuda.Function;
const Stream = cuda.Stream;
const Args = cuda.Args;
const launch = cuda.launch.launch;
const Ref = kt.Ref;

pub fn supportsPdl(sm: u32) bool {
    return sm >= 90;
}

pub fn reduceBf16Grid(n: u32) u32 {
    return ((n + 7) / 8 + 255) / 256;
}

pub fn reduceF32Grid(n: u32) u32 {
    return ((n + 3) / 4 + 255) / 256;
}

pub fn deinterleaveGrid(v_local: u32) u32 {
    return ((v_local + 3) / 4 + 255) / 256;
}

pub const Funcs = struct {
    put_words: Function,
    embed_shard: Function,
    replicate_wide: Function,
    mtp_prep_emb: Function,
    reduce_add_bf16: Function,
    reduce_add_f32: Function,
    pack_bf16_f32: Function,
    unpack_reduce_bf16_f32: Function,
    argmax_parts_to_pairs: Function,
    argmax_pairs_reduce: Function,
    deinterleave_logits: Function,
    pdl: bool = false,

    pub fn load(m: Module) !Funcs {
        return .{
            .put_words = try m.function("nc_put_words"),
            .embed_shard = try m.function("nc_embed_shard"),
            .replicate_wide = try m.function("nc_replicate_wide"),
            .mtp_prep_emb = try m.function("nc_mtp_prep_emb"),
            .reduce_add_bf16 = try m.function("nc_reduce_add_bf16"),
            .reduce_add_f32 = try m.function("nc_reduce_add_f32"),
            .pack_bf16_f32 = try m.function("nc_pack_bf16_f32"),
            .unpack_reduce_bf16_f32 = try m.function("nc_unpack_reduce_bf16_f32"),
            .argmax_parts_to_pairs = try m.function("nc_argmax_parts_to_pairs"),
            .argmax_pairs_reduce = try m.function("nc_argmax_pairs_reduce"),
            .deinterleave_logits = try m.function("nc_deinterleave_logits"),
            .pdl = supportsPdl(m.d.currentCapability() catch 0),
        };
    }
};

pub const Ops = struct {
    pub fn embedShard(f: *const Funcs, s: Stream, ids: Ref, table: Ref, out: Ref, rows: u32, D: u32, v_lo: u32, v_hi: u32) !void {
        var args = Args{};
        args.add(ids.ptr);
        args.add(table.ptr);
        args.add(out.ptr);
        args.add(D);
        args.add(rows);
        args.add(v_lo);
        args.add(v_hi);
        try launch(f.embed_shard, .{ .grid = .{ .x = ((D >> 2) + 255) / 256, .y = rows }, .block = .{ .x = 256 }, .pdl = f.pdl }, s, &args);
    }

    pub fn replicateWide(f: *const Funcs, s: Stream, x_emb: Ref, streams: Ref, rows: u32, D: u32) !void {
        var args = Args{};
        args.add(x_emb.ptr);
        args.add(streams.ptr);
        args.add(D);
        args.add(rows);
        // Post-collective consumer (follows allReduceBf16 / ncclAllReduce): keep PDL off across receive boundary.
        try launch(f.replicate_wide, .{ .grid = .{ .x = ((D >> 2) + 255) / 256, .y = rows }, .block = .{ .x = 256 }, .pdl = false }, s, &args);
    }

    pub fn mtpPrepEmb(f: *const Funcs, s: Stream, x_emb: Ref, h_in: Ref, ne: Ref, nh: Ref, cat: Ref, rows: u32, na: kt.NormArgs) !void {
        var args = Args{};
        args.add(x_emb.ptr);
        args.add(h_in.ptr);
        args.add(ne.ptr);
        args.add(nh.ptr);
        args.add(cat.ptr);
        args.add(na);
        // Post-collective consumer (follows allReduceBf16 / ncclAllReduce): keep PDL off across receive boundary.
        try launch(f.mtp_prep_emb, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 }, .pdl = false }, s, &args);
    }

    pub fn reduceAddBf16(f: *const Funcs, s: Stream, dst: Ref, gathered: Ref, n: u32, world: u32) !void {
        if (n == 0) return;
        var args = Args{};
        args.add(dst.ptr);
        args.add(gathered.ptr);
        args.add(n);
        args.add(world);
        // Post-allGather receive consumer: never emit PDL wait across a cross-rank collective boundary.
        try launch(f.reduce_add_bf16, .{ .grid = .{ .x = reduceBf16Grid(n) }, .block = .{ .x = 256 }, .pdl = false }, s, &args);
    }

    pub fn reduceAddF32(f: *const Funcs, s: Stream, dst: Ref, gathered: Ref, n: u32, world: u32) !void {
        if (n == 0) return;
        var args = Args{};
        args.add(dst.ptr);
        args.add(gathered.ptr);
        args.add(n);
        args.add(world);
        // Post-allGather receive consumer: never emit PDL wait across a cross-rank collective boundary.
        try launch(f.reduce_add_f32, .{ .grid = .{ .x = reduceF32Grid(n) }, .block = .{ .x = 256 }, .pdl = false }, s, &args);
    }

    pub fn packBf16F32(f: *const Funcs, s: Stream, dst: Ref, a: Ref, na: u32, b: Ref, nb: u32) !void {
        const total = (na >> 1) + nb;
        if (total == 0) return;
        var args = Args{};
        args.add(dst.ptr);
        args.add(a.ptr);
        args.add(na);
        args.add(b.ptr);
        args.add(nb);
        try launch(f.pack_bf16_f32, .{ .grid = .{ .x = (total + 255) / 256 }, .block = .{ .x = 256 }, .pdl = f.pdl }, s, &args);
    }

    pub fn unpackReduceBf16F32(f: *const Funcs, s: Stream, gathered: Ref, out_a: Ref, na: u32, out_b: Ref, nb: u32, world: u32) !void {
        const total = (na >> 1) + nb;
        if (total == 0) return;
        var args = Args{};
        args.add(gathered.ptr);
        args.add(out_a.ptr);
        args.add(na);
        args.add(out_b.ptr);
        args.add(nb);
        args.add(world);
        // Post-allGather receive consumer: never emit PDL wait across a cross-rank collective boundary.
        try launch(f.unpack_reduce_bf16_f32, .{ .grid = .{ .x = (total + 255) / 256 }, .block = .{ .x = 256 }, .pdl = false }, s, &args);
    }

    pub fn argmaxPartsToPairs(f: *const Funcs, s: Stream, parts: Ref, best_out: Ref, rows: u32, total_parts: u32) !void {
        var args = Args{};
        args.add(parts.ptr);
        args.add(best_out.ptr);
        args.add(total_parts);
        try launch(f.argmax_parts_to_pairs, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 }, .pdl = f.pdl }, s, &args);
    }

    pub fn argmaxPairsReduce(f: *const Funcs, s: Stream, gathered: Ref, out_tok: Ref, rows: u32, pair_stride: u32, world: u32) !void {
        var args = Args{};
        args.add(gathered.ptr);
        args.add(out_tok.ptr);
        args.add(rows);
        args.add(pair_stride);
        args.add(world);
        // Post-allGather receive consumer: never emit PDL wait across a cross-rank collective boundary.
        try launch(f.argmax_pairs_reduce, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 }, .pdl = false }, s, &args);
    }

    pub fn deinterleaveLogits(f: *const Funcs, s: Stream, gathered: Ref, dst: Ref, rows: u32, v_local: u32, world: u32) !void {
        var args = Args{};
        args.add(gathered.ptr);
        args.add(dst.ptr);
        args.add(rows);
        args.add(v_local);
        args.add(world);
        // Post-allGather receive consumer: never emit PDL wait across a cross-rank collective boundary.
        try launch(f.deinterleave_logits, .{ .grid = .{ .x = deinterleaveGrid(v_local), .y = rows, .z = world }, .block = .{ .x = 256 }, .pdl = false }, s, &args);
    }
};
