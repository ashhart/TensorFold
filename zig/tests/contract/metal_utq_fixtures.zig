//! Live Metal fixture parity check across all 15 legal UTQ pairs, MoE experts, aliased signs, and Level 2 vectors.

const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const proj = @import("utq_metal_proj");
const rig_ = @import("rig.zig");

const utq = tf.utq;
const Pipes = proj.PipelinesFor(mtl);
const fixture_dir = "zig/tests/fixtures/utq_v1/positive";

const fixture_ids = [_][]const u8{
    "pair_cb0_r03",           "pair_cb0_r04",          "pair_cb0_r05",
    "pair_cb0_r06",           "pair_cb0_r07",          "pair_cb1_r08",
    "pair_cb1_r09",           "pair_cb1_r10",          "pair_cb1_r11",
    "pair_cb1_r12",           "pair_cb2_r08",          "pair_cb2_r09",
    "pair_cb2_r10",           "pair_cb2_r11",          "pair_cb2_r12",
    "edge_padded_orig_shape", "edge_moe_e4",           "edge_signs_alias_pair",
    "edge_embedding_tied",    "edge_unaligned_reader",
};

fn parseF64(v: std.json.Value) !f64 {
    return switch (v) {
        .float => |x| x,
        .integer => |n| @floatFromInt(n),
        else => error.InvalidFixtureJson,
    };
}

/// Runs `utq_rot_bf16` + `utq_proj_bf16` over all 20 positive UTQ fixtures and Level 2 golden vectors on GPU.
pub fn run(a: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, only: ?[]const u8) !usize {
    if (only) |needle| if (std.mem.indexOf(u8, "core utq fixtures", needle) == null and std.mem.indexOf(u8, "core utq", needle) == null) return 0;

    std.Io.Dir.cwd().access(io, fixture_dir, .{}) catch |err| switch (err) {
        error.FileNotFound => {
            std.debug.print("SKIP core utq fixtures: {s} not found from current working directory\n", .{fixture_dir});
            return 0;
        },
        else => return err,
    };

    const pipes = try Pipes.load(device);
    defer pipes.deinit();
    try pipes.checkCompiledLimits();

    var total_tensors: usize = 0;
    var total_experts: usize = 0;
    var total_l2_outputs: usize = 0;
    var max_l2_err: f64 = 0.0;

    for (fixture_ids) |id| {
        const shard_path = try std.fmt.allocPrint(a, "{s}/{s}.safetensors", .{ fixture_dir, id });
        defer a.free(shard_path);
        const json_path = try std.fmt.allocPrint(a, "{s}/{s}.json", .{ fixture_dir, id });
        defer a.free(json_path);

        var sinfo = try utq.shard.validateFile(a, io, shard_path, .{ .strict_utq = true });
        defer sinfo.deinit();
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, shard_path, a, .limited(16 << 20));
        defer a.free(raw);
        const payload = raw[@intCast(sinfo.data_start)..];

        const jraw = try std.Io.Dir.cwd().readFileAlloc(io, json_path, a, .limited(4 << 20));
        defer a.free(jraw);
        var jparsed = try std.json.parseFromSlice(std.json.Value, a, jraw, .{});
        defer jparsed.deinit();
        const tensors_arr = jparsed.value.object.get("tensors").?.array.items;

        for (tensors_arr) |tval| {
            const tobj = tval.object;
            const prefix = tobj.get("prefix").?.string;
            const tt = sinfo.trellis_tensors.get(prefix) orelse return error.MissingFixtureTensor;
            const cb = tt.codebook orelse sinfo.meta_cb orelse return error.MissingCodebookMetadata;
            const k_pad = tt.n_cb * utq.format.tile_cols;
            const n_pad = tt.n_rt * utq.format.tile_rows;
            const eff_n = if (tt.orig_rank == 3) tt.orig_shape[1] else if (tt.orig_rank == 2) tt.orig_shape[0] else n_pad;
            const eff_k = if (tt.orig_rank == 3) tt.orig_shape[2] else if (tt.orig_rank == 2) tt.orig_shape[1] else k_pad;
            const nw = utq.format.tileWords(tt.bpw_x2);

            const l2_x_arr = tobj.get("l2_x_f32").?.array.items;
            if (l2_x_arr.len != eff_k) return error.InvalidFixtureJson;
            const x_in = try a.alloc(f32, eff_k);
            defer a.free(x_in);
            for (l2_x_arr, x_in) |jv, *dst| dst.* = @floatCast(try parseF64(jv));

            const tw_all = payload[@intCast(tt.trellis.begin)..@intCast(tt.trellis.end)];
            const sc_all = payload[@intCast(tt.scales.begin)..@intCast(tt.scales.end)];
            const sg_all = payload[@intCast(tt.signs.begin)..@intCast(tt.signs.end)];
            const tw_per_exp = tt.n_rt * tt.n_cb * nw * 4;
            const sc_per_exp = n_pad * 4;
            const sg_per_exp = (k_pad >> 5) * 4;

            for (0..tt.experts) |e| {
                const tw = tw_all[e * tw_per_exp ..][0..tw_per_exp];
                const sc = sc_all[e * sc_per_exp ..][0..sc_per_exp];
                const sg = if (tt.signs_per_expert) sg_all[e * sg_per_exp ..][0..sg_per_exp] else sg_all[0..sg_per_exp];

                var r = rig_.Rig{ .a = a, .device = device, .queue = queue };
                defer r.deinit();
                const rx = try r.input(std.mem.sliceAsBytes(x_in));
                const rsg = try r.input(sg);
                const rtw = try r.input(tw);
                const rsc = try r.input(sc);
                const rlut = try r.input(utq.luts.canonical_blob);
                const rxr = try r.scratch(k_pad * 2);
                const ry = try r.output(eff_n * 4);

                const rot_args = try proj.makeRotArgs(eff_k, k_pad, 1);
                const proj_args = try proj.makeProjArgs(tt.n_rt, tt.n_cb, eff_n, 1, tt.bpw_x2, cb);
                const pass = r.begin();
                pipes.encodeRotate(pass.e, .{ .buf = rx.buf, .off = rx.off }, .{ .buf = rsg.buf, .off = rsg.off }, .{ .buf = rxr.buf, .off = rxr.off }, rot_args);
                pass.e.barrier();
                pipes.encodeProject(pass.e, .{ .buf = rtw.buf, .off = rtw.off }, .{ .buf = rsc.buf, .off = rsc.off }, .{ .buf = rxr.buf, .off = rxr.off }, .{ .buf = rlut.buf, .off = rlut.off }, .{ .buf = ry.buf, .off = ry.off }, proj_args);
                try r.finish(pass);
                if (!try r.intact()) {
                    std.debug.print("FAIL core utq fixtures: {s} ({s} expert {d}) guard or input modified\n", .{ id, prefix, e });
                    return 1;
                }

                const got_bytes = try r.outputBytes();
                const x_rot_ref = try a.alloc(f32, k_pad);
                defer a.free(x_rot_ref);
                const y32_ref = try a.alloc(f32, eff_n);
                defer a.free(y32_ref);
                try utq.oracle.rotateInputBf16(x_in, sg, eff_k, k_pad, x_rot_ref);
                try utq.oracle.projectTrellisF32Ordered(tw, sc, x_rot_ref, tt.n_rt, tt.n_cb, eff_n, tt.bpw_x2, cb, .strided, y32_ref);

                const l2_y_arr = if (tt.is_moe)
                    tobj.get("l2_y_ref_f64_by_expert").?.array.items[e].array.items
                else
                    tobj.get("l2_y_ref_f64").?.array.items;

                for (0..eff_n) |i| {
                    const got_u32 = std.mem.readInt(u32, got_bytes[i * 4 ..][0..4], .little);
                    const ref_u32: u32 = @bitCast(y32_ref[i]);
                    if (got_u32 != ref_u32) {
                        std.debug.print("FAIL core utq fixtures: {s} ({s} e={d} idx={d}) bit mismatch 0x{x:0>8} != 0x{x:0>8}\n", .{ id, prefix, e, i, got_u32, ref_u32 });
                        return 1;
                    }
                    const got_f: f64 = @as(f32, @bitCast(got_u32));
                    const gold = try parseF64(l2_y_arr[i]);
                    const err = @abs(got_f - gold);
                    if (err > 2e-2) {
                        std.debug.print("FAIL core utq fixtures: {s} ({s} e={d} idx={d}) L2 abs err {e:.3} exceeds bound\n", .{ id, prefix, e, i, err });
                        return 1;
                    }
                    max_l2_err = @max(max_l2_err, err);
                    total_l2_outputs += 1;
                }
                total_experts += 1;
            }
            total_tensors += 1;
        }
    }

    std.debug.print(
        "PASS core utq fixtures: {d} tensors, {d} expert slices, {d} L2 outputs 0-ULP vs strided (max L2 abs err {e:.3})\n",
        .{ total_tensors, total_experts, total_l2_outputs, max_l2_err },
    );
    return 0;
}
