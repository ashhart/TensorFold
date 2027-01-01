//! NemoChonk CUDA DSA indexer-cache write: each block reduction keeps its own shared partials.
const std = @import("std");

const kernel_path = "zig/kernels/cuda/nemochonk/nc_dsa.cu";

fn readKernel() ![]const u8 {
    return std.Io.Dir.cwd().readFileAlloc(std.testing.io, kernel_path, std.heap.page_allocator, .limited(1 << 20));
}

/// The kernel's source, from its definition to the next kernel definition.
fn kernelBody(src: []const u8) []const u8 {
    const start = std.mem.indexOf(u8, src, "nc_dsa_kv_ix_write(") orelse return "";
    const rest = src[start..];
    const end = std.mem.indexOfPos(u8, rest, 1, "nc_dsa_ix_scores(") orelse rest.len;
    return rest[0..end];
}

/// True when a per-warp shared partial `<name>[sg] =` is written by fewer than three distinct arrays.
fn hasSharedReductionWarHazard(src: []const u8) bool {
    var written: [8][]const u8 = undefined;
    var n_written: usize = 0;
    var lines = std.mem.splitScalar(u8, src, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (std.mem.startsWith(u8, line, "//")) continue;
        const eq = std.mem.indexOf(u8, line, "[sg] =") orelse continue;
        var start = eq;
        while (start > 0) : (start -= 1) {
            const c = line[start - 1];
            if (!std.ascii.isAlphanumeric(c) and c != '_') break;
        }
        const name = line[start..eq];
        if (name.len == 0) continue;
        var seen = false;
        for (written[0..n_written]) |prev| {
            if (std.mem.eql(u8, prev, name)) seen = true;
        }
        if (!seen and n_written < written.len) {
            written[n_written] = name;
            n_written += 1;
        }
        if (seen) return true;
    }
    return n_written < 3;
}

test "nemochonk cuda: nc_dsa_kv_ix_write uses disjoint shared arrays for sum, variance and amax" {
    const src = try readKernel();
    defer std.heap.page_allocator.free(src);
    const dsa = kernelBody(src);
    try std.testing.expect(dsa.len > 0);
    try std.testing.expect(std.mem.indexOf(u8, dsa, "part_sum[4]") != null);
    try std.testing.expect(std.mem.indexOf(u8, dsa, "part_var[4]") != null);
    try std.testing.expect(std.mem.indexOf(u8, dsa, "part_max[4]") != null);
    try std.testing.expect(std.mem.indexOf(u8, dsa, "part[sg]") == null);
    try std.testing.expect(!hasSharedReductionWarHazard(dsa));

    // Negative control: one shared array reused by the sum, variance and amax reductions is flagged.
    const buggy =
        \\if (lane == 0u) part[sg] = s;
        \\__syncthreads();
        \\if (lane == 0u) part[sg] = v;
        \\__syncthreads();
        \\if (lane == 0u) part[sg] = am;
    ;
    try std.testing.expect(hasSharedReductionWarHazard(buggy));

    // Negative control: splitting only the sum still leaves variance and amax sharing one array.
    const partial =
        \\if (lane == 0u) part_sum[sg] = s;
        \\if (lane == 0u) part[sg] = v;
        \\if (lane == 0u) part[sg] = am;
    ;
    try std.testing.expect(hasSharedReductionWarHazard(partial));
}

test "nemochonk cuda: kernels_seq seqPdl and dsaTopkParGrid propagate sm_90+ PDL" {
    const t = std.testing;
    const seq = @import("kernels_seq.zig");
    const WithPdl = struct { pdl: bool };
    const Plain = struct { dummy: u32 = 0 };
    const on = WithPdl{ .pdl = true };
    const off = WithPdl{ .pdl = false };
    const plain = Plain{};
    try t.expect(seq.seqPdl(&on));
    try t.expect(!seq.seqPdl(&off));
    try t.expect(!seq.seqPdl(&plain));
    try t.expect(seq.seqPdl(on));

    const cfg = seq.dsaTopkParGrid(8, true);
    try t.expectEqual(@as(u32, seq.dsa_topk_par_chunks), cfg.grid.x);
    try t.expectEqual(@as(u32, 8), cfg.grid.y);
    try t.expectEqual(@as(u32, 256), cfg.block.x);
    try t.expect(cfg.pdl);
}

test "nemochonk cuda: kernels_tp vectorized grids and sm_90+ PDL gating" {
    const t = std.testing;
    const tp_k = @import("kernels_tp.zig");
    try t.expect(!tp_k.supportsPdl(80));
    try t.expect(!tp_k.supportsPdl(89));
    try t.expect(tp_k.supportsPdl(90));
    try t.expect(tp_k.supportsPdl(120));
    try t.expect(tp_k.supportsPdl(121));

    try t.expectEqual(@as(u32, 1), tp_k.reduceBf16Grid(1));
    try t.expectEqual(@as(u32, 1), tp_k.reduceBf16Grid(2048));
    try t.expectEqual(@as(u32, 2), tp_k.reduceBf16Grid(3072));
    try t.expectEqual(@as(u32, 1), tp_k.reduceF32Grid(1));
    try t.expectEqual(@as(u32, 1), tp_k.reduceF32Grid(1024));
    try t.expectEqual(@as(u32, 3), tp_k.reduceF32Grid(3072));
    try t.expectEqual(@as(u32, 128), tp_k.deinterleaveGrid(131072));
    try t.expectEqual(@as(u32, 129), tp_k.deinterleaveGrid(131073));
}

test "nemochonk cuda: kernels_tp disables PDL on post-collective consumers and keeps it on local ops" {
    const t = std.testing;
    const cuda = @import("cuda");
    const kt = @import("kernel_types.zig");
    const tp_k = @import("kernels_tp.zig");

    const Fake = struct {
        var plain_calls: usize = 0;
        var ex_calls: usize = 0;
        var pdl_calls: usize = 0;
        fn reset() void {
            plain_calls = 0;
            ex_calls = 0;
            pdl_calls = 0;
        }
        fn launchPlain(_: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
            plain_calls += 1;
            return cuda.abi.success;
        }
        fn launchEx(cfg: *const cuda.abi.LaunchConfig, _: cuda.abi.Function, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
            ex_calls += 1;
            if (cfg.attrs) |attrs| {
                for (attrs[0..cfg.num_attrs]) |a| {
                    if (a.id == .programmatic_stream_serialization and a.value.int == 1) pdl_calls += 1;
                }
            }
            return cuda.abi.success;
        }
    };

    var d: cuda.Driver = undefined;
    d.func_name = null;
    d.api.cuLaunchKernel = Fake.launchPlain;
    d.api.cuLaunchKernelEx = Fake.launchEx;
    const s = cuda.Stream.borrowed(&d, @ptrFromInt(0x10));
    const fn_stub: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(0x100) };
    const r: kt.Ref = .{ .ptr = 0x4000 };
    var funcs: tp_k.Funcs = .{
        .put_words = fn_stub,
        .embed_shard = fn_stub,
        .replicate_wide = fn_stub,
        .mtp_prep_emb = fn_stub,
        .reduce_add_bf16 = fn_stub,
        .reduce_add_f32 = fn_stub,
        .pack_bf16_f32 = fn_stub,
        .unpack_reduce_bf16_f32 = fn_stub,
        .argmax_parts_to_pairs = fn_stub,
        .argmax_pairs_reduce = fn_stub,
        .deinterleave_logits = fn_stub,
        .pdl = true,
    };

    // All 7 post-collective receive consumers must never emit PDL wait even when funcs.pdl == true.
    Fake.reset();
    try tp_k.Ops.reduceAddBf16(&funcs, s, r, r, 3072, 2);
    try tp_k.Ops.reduceAddF32(&funcs, s, r, r, 3072, 2);
    try tp_k.Ops.unpackReduceBf16F32(&funcs, s, r, r, 3072, r, 1024, 2);
    try tp_k.Ops.argmaxPairsReduce(&funcs, s, r, r, 1, 2, 2);
    try tp_k.Ops.deinterleaveLogits(&funcs, s, r, r, 2, 131072, 2);
    try tp_k.Ops.replicateWide(&funcs, s, r, r, 1, 3072);
    try tp_k.Ops.mtpPrepEmb(&funcs, s, r, r, r, r, r, 1, .{ .D = 3072, .x_stride = 3072, .y_stride = 3072, .eps = 1e-5 });
    try t.expectEqual(@as(usize, 7), Fake.plain_calls);
    try t.expectEqual(@as(usize, 0), Fake.ex_calls);
    try t.expectEqual(@as(usize, 0), Fake.pdl_calls);

    // Local intra-GPU producers still emit PDL when funcs.pdl == true and fall back when false.
    Fake.reset();
    try tp_k.Ops.embedShard(&funcs, s, r, r, r, 1, 3072, 0, 131072);
    try tp_k.Ops.packBf16F32(&funcs, s, r, r, 3072, r, 1024);
    try tp_k.Ops.argmaxPartsToPairs(&funcs, s, r, r, 1, 128);
    try t.expectEqual(@as(usize, 0), Fake.plain_calls);
    try t.expectEqual(@as(usize, 3), Fake.ex_calls);
    try t.expectEqual(@as(usize, 3), Fake.pdl_calls);

    funcs.pdl = false;
    Fake.reset();
    try tp_k.Ops.embedShard(&funcs, s, r, r, r, 1, 3072, 0, 131072);
    try tp_k.Ops.packBf16F32(&funcs, s, r, r, 3072, r, 1024);
    try tp_k.Ops.argmaxPartsToPairs(&funcs, s, r, r, 1, 128);
    try t.expectEqual(@as(usize, 3), Fake.plain_calls);
    try t.expectEqual(@as(usize, 0), Fake.ex_calls);
    try t.expectEqual(@as(usize, 0), Fake.pdl_calls);
}
