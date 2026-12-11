//! DeepSeek V4.1 Metal FSR GPU gate (#3667): uncached SSD expert pool equals resident 0-ULP on real Metal GPU.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const pkg = @import("dsv41_metal");

const testing = std.testing;
const ex = pkg.pipelines.experts;
const shared = mtl.ResourceOptions.shared;

const n_layers: u32 = 3;
const n_experts: u32 = 24;
const k_dim: u32 = 256;
const n_dim: u32 = 128;
const topk: u32 = 6;
const n_rows: u32 = 4;

fn testConfig() host.config.Config {
    return .{
        .format = .release_fp8,
        .layers = n_layers,
        .experts = n_experts,
        .topk = topk,
        .hidden = k_dim,
        .expert_width = n_dim,
    };
}

/// Writes a synthetic multi-layer MXFP4 checkpoint shard and returns raw per-expert component bytes for resident parity
fn writeSyntheticCheckpoint(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, c: *const host.config.Config) ![]u8 {
    var prng = std.Random.DefaultPrng.init(3667);
    const rng = prng.random();
    const strides = pkg.fsr.expertStrides(c);
    const total_keys: usize = @intCast(c.layers * c.experts);
    var per_expert: usize = 0;
    for (strides) |s| per_expert += @intCast(s);
    const raw = try a.alloc(u8, total_keys * per_expert);
    errdefer a.free(raw);

    var json: std.Io.Writer.Allocating = .init(a);
    defer json.deinit();
    try json.writer.writeAll("{\"__metadata__\":{\"format\":\"pt\"}");

    const projs = [_]host.names.ExpertProj{ .w1, .w3, .w2 };
    var off: usize = 0;
    for (0..c.layers) |l| {
        for (0..c.experts) |e| {
            for (projs, 0..) |proj, pi| {
                const kn = proj.kn(c);
                const wlen: usize = @intCast(strides[pi * 2]);
                const slen: usize = @intCast(strides[pi * 2 + 1]);
                for (raw[off..][0..wlen]) |*b| b.* = rng.int(u8);
                try json.writer.print(
                    ",\"layers.{d}.ffn.experts.{d}.{t}.weight\":{{\"dtype\":\"I8\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}",
                    .{ l, e, proj, kn[1], kn[0] / 2, off, off + wlen },
                );
                off += wlen;
                for (raw[off..][0..slen]) |*b| b.* = 123 + rng.uintLessThan(u8, 6);
                try json.writer.print(
                    ",\"layers.{d}.ffn.experts.{d}.{t}.scale\":{{\"dtype\":\"F8_E8M0\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}",
                    .{ l, e, proj, kn[1], kn[0] / 32, off, off + slen },
                );
                off += slen;
            }
        }
    }
    try json.writer.writeAll("}");
    const hdr = json.written();
    const file_bytes = try a.alloc(u8, 8 + hdr.len + raw.len);
    defer a.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], hdr.len, .little);
    @memcpy(file_bytes[8..][0..hdr.len], hdr);
    @memcpy(file_bytes[8 + hdr.len ..], raw);
    try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file_bytes });
    return raw;
}

fn runLayerGpu(
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    pipes: *const ex.Pipelines,
    table: mtl.Buffer,
    backing: []const mtl.Buffer,
    x_bf16: []const u16,
    ids: []const u32,
    wts: []const f32,
) ![]f32 {
    const call: ex.Call = .{ .rows = n_rows, .k = k_dim, .n = n_dim, .experts = n_experts, .topk = topk };
    try ex.check(call);
    const sz = ex.bytes(call);
    var sc: [6]mtl.Buffer = undefined;
    for (&sc, sz) |*b, n| b.* = try device.buffer(@max(n, 16), shared);
    defer for (sc) |b| b.deinit();

    const id_buf = try device.buffer(ids.len * 4, shared);
    defer id_buf.deinit();
    @memcpy(id_buf.slice(u32, ids.len), ids);
    const wt_buf = try device.buffer(wts.len * 4, shared);
    defer wt_buf.deinit();
    @memcpy(wt_buf.slice(f32, wts.len), wts);
    const x_buf = try device.buffer(x_bf16.len * 2, shared);
    defer x_buf.deinit();
    @memcpy(x_buf.slice(u16, x_bf16.len), x_bf16);
    const xq_buf = try device.buffer(2 * n_rows * k_dim, shared);
    defer xq_buf.deinit();
    const xqs_buf = try device.buffer(n_rows * (k_dim / 32) * 4, shared);
    defer xqs_buf.deinit();
    const ones_buf = try device.buffer(ids.len * 4, shared);
    defer ones_buf.deinit();
    @memset(ones_buf.slice(f32, ids.len), 1.0);
    const y_buf = try device.buffer(4 * n_rows * k_dim, shared);
    defer y_buf.deinit();

    const r: ex.Route = .{
        .ids = .{ .buf = id_buf },
        .weights = .{ .buf = wt_buf },
        .slots = .{ .buf = sc[0] },
        .nslots = .{ .buf = sc[1] },
        .pairs = .{ .buf = sc[2] },
        .where = .{ .buf = sc[3] },
    };
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    ex.use(e, backing);
    ex.plan(pipes, e, r, call);
    ex.quant(pipes, e, .{ .buf = x_buf }, .{ .buf = xq_buf }, .{ .buf = xqs_buf }, call);
    e.barrier();
    ex.upCoded(pipes, e, .{ .buf = xq_buf }, .{ .buf = xqs_buf }, .{ .buf = table }, r, .{ .buf = sc[4] }, call);
    e.barrier();
    ex.down(pipes, e, .{ .buf = sc[4] }, .{ .buf = table }, r, .{ .buf = sc[5] }, call);
    e.barrier();
    ex.combine(pipes, e, .{ .buf = sc[5] }, r, .{ .buf = ones_buf }, .{ .buf = y_buf }, true, call);
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.CommandBufferFailed;
    return try a.dupe(f32, y_buf.slice(f32, n_rows * k_dim));
}

test "dsv41 metal fsr gpu: bounded SSD pool with eviction and prefetch matches resident 0-ULP" {
    const a = testing.allocator;
    const io = testing.io;
    const c = testConfig();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const raw = try writeSyntheticCheckpoint(a, io, tmp.dir, &c);
    defer a.free(raw);
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir_path);

    var pack = try host.pack.Pack.open(a, io, dir_path);
    defer pack.deinit();

    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var pipes = try ex.Pipelines.load(a, device);
    defer pipes.deinit();

    // Build fully resident reference GPU buffer and per-layer ExpertPtrs tables.
    const strides = pkg.fsr.expertStrides(&c);
    var per_expert: usize = 0;
    for (strides) |s| per_expert += @intCast(s);
    const res_buf = try device.buffer(raw.len, shared);
    defer res_buf.deinit();
    @memcpy(res_buf.contents()[0..raw.len], raw);
    var res_tables: [n_layers]mtl.Buffer = undefined;
    for (0..n_layers) |l| {
        res_tables[l] = try device.buffer(n_experts * @sizeOf(ex.ExpertPtrs), shared);
        const dst = res_tables[l].slice(ex.ExpertPtrs, n_experts);
        for (0..n_experts) |e| {
            var base = res_buf.gpuAddress() + (l * n_experts + e) * per_expert;
            var addrs: [6]u64 = undefined;
            for (strides, 0..) |s, si| {
                addrs[si] = base;
                base += s;
            }
            dst[e] = .{ .w1p = addrs[0], .w1s = addrs[1], .w3p = addrs[2], .w3s = addrs[3], .w2p = addrs[4], .w2s = addrs[5] };
        }
    }
    defer for (res_tables) |t| t.deinit();

    // Fail-closed refusal when budget cannot hold max_union experts.
    try testing.expectError(error.ExpertPoolTooSmall, pkg.fsr.Pool.init(a, device, &pack, &c, per_expert * 5, 10));

    // Tight bounded pool: 12 slots out of 72 total experts (1/6th of checkpoint), forcing evictions across layers.
    var fsr_pool = try pkg.fsr.Pool.init(a, device, &pack, &c, per_expert * 12, 10);
    defer fsr_pool.deinit();

    // Deterministic bf16 activations, weights, and rotating picked experts (8 distinct experts per layer).
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    var x_bf16: [n_rows * k_dim]u16 = undefined;
    for (&x_bf16) |*v| {
        const f: f32 = (rng.float(f32) - 0.5) * 1.5;
        v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
    }
    var wts: [n_rows * topk]f32 = undefined;
    for (&wts) |*w| w.* = 0.08 + rng.float(f32) * 0.25;

    const layer_picks = [n_layers][n_rows * topk]u32{
        .{ 0, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 6, 2, 3, 4, 5, 6, 7, 0, 2, 4, 5, 6, 7 },
        .{ 4, 5, 6, 7, 8, 9, 5, 6, 7, 8, 9, 10, 6, 7, 8, 9, 10, 11, 4, 6, 8, 9, 10, 11 },
        .{ 12, 13, 14, 15, 16, 17, 13, 14, 15, 16, 17, 18, 14, 15, 16, 17, 18, 19, 12, 14, 16, 17, 18, 19 },
    };
    const next_hint = [n_layers][]const u32{
        &.{ 4, 5, 6, 7 },
        &.{ 12, 13, 14, 15 },
        &.{ 0, 1, 2, 3 },
    };

    // Two full passes over all 3 layers (24 unique experts > 12-slot pool) force evictions + disk re-reads + prefetch.
    for (0..2) |_| {
        for (0..n_layers) |l| {
            const ids = &layer_picks[l];
            const fsr_table = try fsr_pool.ensureLayer(@intCast(l), ids);
            try fsr_pool.forecastLayer(@intCast((l + 1) % n_layers), next_hint[l]);
            const got = try runLayerGpu(a, device, queue, &pipes, fsr_table, fsr_pool.backing(), &x_bf16, ids, &wts);
            defer a.free(got);
            const want = try runLayerGpu(a, device, queue, &pipes, res_tables[l], &.{res_buf}, &x_bf16, ids, &wts);
            defer a.free(want);
            for (want, got) |w_v, g_v| {
                try testing.expectEqual(@as(u32, @bitCast(w_v)), @as(u32, @bitCast(g_v)));
            }
        }
    }

    const st = fsr_pool.stats();
    try testing.expectEqual(@as(usize, 12), st.slots);
    try testing.expect(st.demand_misses > 0);
    try testing.expect(st.forecast_misses > 0);
    try testing.expect(st.read_bytes > 0);
    try testing.expectEqual(st.logical_bytes, st.read_bytes);
}
