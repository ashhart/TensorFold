//! Standalone GLM-5.4 Rank-1 Thunderbolt 5 RDMA MoE expert worker (layers split..layers or EP=2).
const std = @import("std");
const mtl = @import("metal");
const fabric = @import("fabric");
const gl = @import("glm_loop");
const metallib_mod = @import("glm_loop_metallib");

const GiB: u64 = 1 << 30;
const max_rows: u32 = gl.backend.gpu_rows;

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) {
        std.debug.print(
            "usage: tf-glm-loop-worker <model_dir> [--dev rdma_en3] [--bind 127.0.0.1] [--port 29540] [--split 39] [--gid 1] [--ep] [--rank-secret FILE]\n",
            .{},
        );
        return;
    }

    const dir = args[1];
    var dev: []const u8 = "rdma_en3";
    var bind_ip: []const u8 = "127.0.0.1";
    var secret_file: ?[]const u8 = null;
    var port: u16 = 29540;
    var split_layer: u32 = 39;
    var gid: u8 = 1;
    var ep_mode = false;
    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--ep")) {
            ep_mode = true;
        } else if (i + 1 < args.len) {
            if (std.mem.eql(u8, args[i], "--dev")) {
                i += 1;
                dev = args[i];
            } else if (std.mem.eql(u8, args[i], "--bind")) {
                i += 1;
                bind_ip = args[i];
            } else if (std.mem.eql(u8, args[i], "--rank-secret")) {
                i += 1;
                secret_file = args[i];
            } else if (std.mem.eql(u8, args[i], "--port")) {
                i += 1;
                port = try std.fmt.parseInt(u16, args[i], 10);
            } else if (std.mem.eql(u8, args[i], "--split")) {
                i += 1;
                split_layer = try std.fmt.parseInt(u32, args[i], 10);
            } else if (std.mem.eql(u8, args[i], "--gid")) {
                i += 1;
                gid = try std.fmt.parseInt(u8, args[i], 10);
            }
        }
    }

    const secret = try gl.rdma_moe.loadSecret(secret_file);
    const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(cfg_path);
    const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(16 << 20));
    defer gpa.free(cfg_bytes);
    const c = try gl.config.parse(gpa, cfg_bytes, null);

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const lib = try mtl.Library.fromBytes(device, metallib_mod.bytes);
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();

    const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
    const hi_layer = c.layers + c.mtp;
    const min_layer: u32 = if (ep_mode) c.dense_layers else split_layer;
    var shards = if (ep_mode)
        try gl.shards.Shards.openEpRank1(gpa, io, dir, c.dense_layers, hi_layer)
    else
        try gl.shards.Shards.openFiltered(gpa, io, dir, split_layer, hi_layer);
    defer shards.deinit();
    var experts = if (ep_mode)
        try gl.ep_split.initRank1(gpa, device, &shards, c)
    else
        try gl.expert_cache.ExpertCache.initRange(gpa, device, &shards, c, 0, .{ .lo = split_layer, .hi = hi_layer });
    const loaded_hi: u32 = if (c.mtp > 0 and (experts.pinned[c.layers].count > 0 or experts.locs[c.layers].len > 0)) c.layers + 1 else c.layers;
    defer experts.deinit();

    var res_list: std.ArrayList(mtl.Buffer) = .empty;
    defer res_list.deinit(gpa);
    for (shards.files.items) |f| if (f.buf) |b| try res_list.append(gpa, b);
    var resident = try mtl.resident.Resident.holdUnder(gpa, io, device, queue, res_list.items, "glm_loop_worker", 420 * GiB);
    defer if (resident) |*r| r.deinit();
    var warm = if (resident) |*r| r.target() else mtl.keepalive.Target{ .queue = queue };
    try warm.drain();
    const load_s = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).toNanoseconds() - t0)) / 1e9;
    std.debug.print("glm_loop worker ready: layers={d}..{d} pinned={d} mmap_gib={d:.2} dev={s} bind={s}:{d} in {d:.2}s\n", .{
        min_layer,                                                              loaded_hi - 1, experts.pinned_layers_count,
        @as(f64, @floatFromInt(experts.mmap_pinned_bytes)) / @as(f64, 1 << 30), dev,           bind_ip,
        port,                                                                   load_s,
    });

    const opt = mtl.ResourceOptions.shared;
    const x_buf = try device.buffer(@as(usize, max_rows) * c.hidden * 2, opt);
    defer x_buf.deinit();
    const wts_buf = try device.buffer(@as(usize, max_rows) * c.topk * 4, opt);
    defer wts_buf.deinit();
    const jobs_buf = try device.buffer(@as(usize, c.experts) * @sizeOf(gl.expert_cache.MoeJob), opt);
    defer jobs_buf.deinit();
    const pairs_buf = try device.buffer(@as(usize, max_rows) * c.topk * 4, opt);
    defer pairs_buf.deinit();
    const act_buf = try device.buffer(@as(usize, max_rows) * c.topk * c.moe_inter * 2, opt);
    defer act_buf.deinit();
    const routed_buf = try device.buffer(@as(usize, max_rows) * c.topk * c.hidden * 2, opt);
    defer routed_buf.deinit();
    const out_buf = try device.buffer(@as(usize, max_rows) * c.hidden * 2, opt);
    defer out_buf.deinit();
    const pick_host = try gpa.alloc(u32, @as(usize, max_rows) * c.topk);
    defer gpa.free(pick_host);
    const ep_pack = try gpa.alloc(u8, @as(usize, gl.ep_split.ep_chunk_rows) * c.topk * c.hidden * 2);
    defer gpa.free(ep_pack);

    var v = try fabric.verbs.Verbs.open(null);
    defer v.close();
    const lfd = try gl.rdma_moe.listenTcp(bind_ip, port);
    defer _ = std.c.close(lfd);

    while (true) {
        std.debug.print("glm_loop worker: waiting for Rank 0 on {s}:{d}...\n", .{ bind_ip, port });
        var conn = gl.rdma_moe.WorkerConn.accept(gpa, lfd, &secret, &v, dev, .uc, gid) catch |err| {
            std.debug.print("glm_loop worker: accept/handshake failed: {s}\n", .{@errorName(err)});
            continue;
        };
        defer conn.deinit();
        std.debug.print("glm_loop worker: RDMA session connected on {s}\n", .{dev});
        var served: u64 = 0;
        var last_work = fabric.words.nowNs();
        var last_tick = last_work;

        while (true) {
            const raw = (conn.peer.ring.next() catch |err| {
                std.debug.print("glm_loop worker: RDMA poll error ({s}) after {d} layers\n", .{ @errorName(err), served });
                break;
            }) orelse {
                const now = fabric.words.nowNs();
                if (now - last_tick >= 500 * std.time.ns_per_ms) {
                    if (conn.peerClosed()) {
                        std.debug.print("glm_loop worker: Rank 0 peer closed after {d} passes\n", .{served});
                        break;
                    }
                    mtl.keepalive.Target.tick(&warm);
                    last_tick = now;
                }
                if (now - last_work >= 5 * std.time.ns_per_ms) {
                    const ts: std.c.timespec = .{ .sec = 0, .nsec = 500_000 };
                    _ = std.c.nanosleep(&ts, null);
                } else std.atomic.spinLoopHint();
                continue;
            };
            last_work = fabric.words.nowNs();
            defer conn.peer.ring.release() catch {};
            if (raw.len < 1 + @sizeOf(gl.rdma_moe.ReqHdr)) break;
            const msg = raw[0 .. raw.len - 1];
            const hdr: *align(1) const gl.rdma_moe.ReqHdr = @ptrCast(msg.ptr);
            if (hdr.magic == gl.rdma_moe.magic_bye) {
                std.debug.print("glm_loop worker: Rank 0 disconnected cleanly after {d} remote MoE passes\n", .{served});
                break;
            }
            const req_ep = (hdr.flags & gl.rdma_moe.flag_ep) != 0;
            const allow_nax = (hdr.flags & gl.rdma_moe.flag_nax) != 0;
            const row_cap: u32 = if (ep_mode) gl.ep_split.ep_chunk_rows else max_rows;
            if (hdr.magic != gl.rdma_moe.magic_req or req_ep != ep_mode or
                hdr.rows == 0 or hdr.rows > row_cap or hdr.topk != c.topk or hdr.hidden != c.hidden or
                hdr.layer < min_layer or hdr.layer >= loaded_hi or @as(u64, hdr.rows) * c.topk > 65535)
            {
                std.debug.print("glm_loop worker: bad header magic=0x{x} layer={d} rows={d} flags=0x{x}\n", .{ hdr.magic, hdr.layer, hdr.rows, hdr.flags });
                break;
            }
            const pick_n = @as(usize, hdr.rows) * c.topk;
            const pick_bytes = pick_n * 4;
            const wts_bytes = pick_n * 4;
            const row_bytes = @as(usize, c.hidden) * 2;
            const x_bytes = @as(usize, hdr.rows) * row_bytes;
            if (msg.len != @sizeOf(gl.rdma_moe.ReqHdr) + pick_bytes + wts_bytes + x_bytes) {
                std.debug.print("glm_loop worker: bad payload len={d}\n", .{msg.len});
                break;
            }

            const p0 = @sizeOf(gl.rdma_moe.ReqHdr);
            @memcpy(std.mem.sliceAsBytes(pick_host[0..pick_n]), msg[p0..][0..pick_bytes]);
            var pick_ok = true;
            for (pick_host[0..pick_n]) |e| {
                if (e >= c.experts) {
                    pick_ok = false;
                    break;
                }
            }
            if (!pick_ok) {
                std.debug.print("glm_loop worker: out-of-range expert index in request\n", .{});
                break;
            }
            @memcpy(wts_buf.contents()[0..wts_bytes], msg[p0 + pick_bytes ..][0..wts_bytes]);
            @memcpy(x_buf.contents()[0..x_bytes], msg[p0 + pick_bytes + wts_bytes ..][0..x_bytes]);

            const jobs = jobs_buf.slice(gl.expert_cache.MoeJob, c.experts);
            const pairs = pairs_buf.slice(u32, pick_n);
            const n_jobs: u32 = if (ep_mode)
                gl.ep_split.prepareOwnedJobs(&experts, hdr.layer, pick_host[0..pick_n], hdr.rows, jobs, pairs)
            else
                experts.prepareLayerJobs(hdr.layer, pick_host[0..pick_n], hdr.rows, jobs, pairs) catch |err| {
                    std.debug.print("glm_loop worker: prepareLayerJobs error ({s})\n", .{@errorName(err)});
                    break;
                };

            var resp_slice: []const u8 = &.{};
            if (ep_mode) {
                if (n_jobs > 0) {
                    const ok_gpu = runWorkerGpu(&k, queue, &experts, hdr.layer, x_buf, jobs_buf, pairs_buf, act_buf, routed_buf, wts_buf, out_buf, n_jobs, hdr.rows, c.hidden, c.topk, false, allow_nax);
                    if (!ok_gpu) break;
                    const packed_len = gl.ep_split.packOwnedPairs(&experts, hdr.layer, pick_host[0..pick_n], routed_buf.contents()[0 .. pick_n * row_bytes], ep_pack) catch |err| {
                        std.debug.print("glm_loop worker: packOwnedPairs error ({s})\n", .{@errorName(err)});
                        break;
                    };
                    resp_slice = ep_pack[0..packed_len];
                }
            } else {
                if (n_jobs == 0) {
                    @memset(out_buf.contents()[0..x_bytes], 0);
                } else {
                    const ok_gpu = runWorkerGpu(&k, queue, &experts, hdr.layer, x_buf, jobs_buf, pairs_buf, act_buf, routed_buf, wts_buf, out_buf, n_jobs, hdr.rows, c.hidden, c.topk, true, allow_nax);
                    if (!ok_gpu) break;
                }
                resp_slice = out_buf.contents()[0..x_bytes];
            }

            conn.sendResp(hdr.seq, hdr.layer, hdr.rows, resp_slice) catch |err| {
                std.debug.print("glm_loop worker: sendResp error ({s})\n", .{@errorName(err)});
                break;
            };
            served += 1;
        }
    }
}

fn runWorkerGpu(
    k: *const gl.kernels.Kernels,
    queue: mtl.Queue,
    experts: *const gl.expert_cache.ExpertCache,
    layer: u32,
    x_buf: mtl.Buffer,
    jobs_buf: mtl.Buffer,
    pairs_buf: mtl.Buffer,
    act_buf: mtl.Buffer,
    routed_buf: mtl.Buffer,
    wts_buf: mtl.Buffer,
    out_buf: mtl.Buffer,
    n_jobs: u32,
    rows: u32,
    hidden: u32,
    topk: u32,
    do_combine: bool,
    allow_nax: bool,
) bool {
    const step_pool = mtl.objc.Pool.push();
    defer step_pool.pop();
    const cb = queue.commandBufferUnretained();
    const enc = cb.compute(.serial);
    var enc_open = true;
    defer if (enc_open) enc.end();
    k.encodeMoeExperts(enc, experts, layer, x_buf, jobs_buf, pairs_buf, act_buf, routed_buf, n_jobs, allow_nax) catch |err| {
        std.debug.print("glm_loop worker: encodeMoeExperts error ({s})\n", .{@errorName(err)});
        return false;
    };
    if (do_combine) {
        enc.barrier();
        k.encodeMoeCombine(enc, routed_buf, wts_buf, null, out_buf, rows, hidden, topk) catch |err| {
            std.debug.print("glm_loop worker: encodeMoeCombine error ({s})\n", .{@errorName(err)});
            return false;
        };
    }
    enc.end();
    enc_open = false;
    cb.commit();
    cb.wait();
    if (cb.failure() != null) {
        std.debug.print("glm_loop worker: GPU command buffer failed on layer {d}\n", .{layer});
        return false;
    }
    return true;
}
