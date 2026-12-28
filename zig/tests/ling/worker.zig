//! Standalone Ling-3.3 Rank-1 Thunderbolt 5 RDMA EP=2 FP8 MoE expert worker (experts [expert_lo, expert_hi)).
const std = @import("std");
const mtl = @import("metal");
const fabric = @import("fabric");
const ling = @import("ling");

const max_rows: u32 = ling.rdma_moe.rdma_chunk_rows;

fn align16(v: usize) usize {
    return std.mem.alignForward(usize, v, 16);
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) {
        std.debug.print(
            "usage: tf-ling-worker <model_dir> [--dev rdma_en3] [--bind 127.0.0.1] [--port 29541] [--expert-lo 256] [--expert-hi 512] [--gid 1] [--rank-secret FILE]\n",
            .{},
        );
        return;
    }

    const dir = args[1];
    var dev: []const u8 = "rdma_en3";
    var bind_ip: []const u8 = "127.0.0.1";
    var secret_file: ?[]const u8 = null;
    var port: u16 = 29541;
    var expert_lo: u32 = 256;
    var expert_hi: u32 = 512;
    var gid: u8 = 1;
    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        if (i + 1 < args.len) {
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
            } else if (std.mem.eql(u8, args[i], "--expert-lo")) {
                i += 1;
                expert_lo = try std.fmt.parseInt(u32, args[i], 10);
            } else if (std.mem.eql(u8, args[i], "--expert-hi")) {
                i += 1;
                expert_hi = try std.fmt.parseInt(u32, args[i], 10);
            } else if (std.mem.eql(u8, args[i], "--gid")) {
                i += 1;
                gid = try std.fmt.parseInt(u8, args[i], 10);
            }
        }
    }

    const secret = try ling.rdma_moe.loadSecret(secret_file);

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const keepalive_queue = try device.queue();
    defer keepalive_queue.deinit();
    const want_m4 = try ling.kernels.wantMetal4(device);
    var k = try ling.kernels.Kernels.init(gpa, device, want_m4);
    defer k.deinit();

    const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
    const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(cfg_path);
    const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(16 << 20));
    defer gpa.free(cfg_bytes);
    var cfg_hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(cfg_bytes, &cfg_hash, .{});
    var experts = try ling.graph.Graph.loadWorkerExperts(gpa, io, device, dir, expert_lo, expert_hi);
    defer experts.deinit();
    const c = experts.c;
    const eff_hi = if (expert_hi == 0) c.experts else expert_hi;
    if (!ling.kernels.validWorkerRange(c.quant == .fp8_block128, expert_lo, eff_hi, c.experts)) {
        return error.BadRdmaConfig;
    }
    const ep_meta: ling.rdma_moe.EpMeta = .{
        .layers = c.layers,
        .dense_layers = c.dense_layers,
        .hidden = c.hidden,
        .moe_inter = c.moe_inter,
        .experts = c.experts,
        .topk = c.topk,
        .expert_lo = expert_lo,
        .expert_hi = eff_hi,
        .fp8_path = if (k.usesFp8Nax()) ling.rdma_moe.fp8_path_nax else ling.rdma_moe.fp8_path_simd,
        .config_hash = cfg_hash,
    };

    const opt = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const P: usize = @as(usize, max_rows) * c.topk;
    const x_buf = try device.buffer(@as(usize, max_rows) * c.hidden * 2, opt);
    defer x_buf.deinit();
    const tids_buf = try device.buffer(P * 4, opt);
    defer tids_buf.deinit();
    const tw_buf = try device.buffer(P * 4, opt);
    defer tw_buf.deinit();
    const act_buf = try device.buffer(P * c.moe_inter * 2, opt);
    defer act_buf.deinit();
    const out_buf = try device.buffer(@as(usize, max_rows) * c.hidden * 4, opt);
    defer out_buf.deinit();
    const dummy_sh = try device.buffer(16, opt);
    defer dummy_sh.deinit();
    const max_tiles = @min(P, @as(usize, c.experts) + P / 16);
    const sc_bytes = align16(max_tiles * @sizeOf(ling.kernels.Fp8Tile)) + align16(P * 4) + 16 + align16(P * c.hidden * 2) + 256;
    const fp8_sc_buf = try device.buffer(sc_bytes, opt);
    defer fp8_sc_buf.deinit();
    const keepalive_buf = try device.buffer(64, mtl.ResourceOptions.shared);
    defer keepalive_buf.deinit();

    var res_list: std.ArrayList(mtl.Buffer) = .empty;
    defer res_list.deinit(gpa);
    try experts.buffers(&res_list, gpa);
    try res_list.appendSlice(gpa, &.{ x_buf, tids_buf, tw_buf, act_buf, out_buf, dummy_sh, fp8_sc_buf, keepalive_buf });
    const resident = try device.residencySet(res_list.items.len);
    defer {
        queue.removeResidencySet(resident);
        resident.deinit();
    }
    for (res_list.items) |b| resident.add(b);
    resident.commit();
    resident.requestResidency();
    queue.addResidencySet(resident);
    const sets = [_]mtl.ResidencySet{resident};
    var warm = mtl.keepalive.Target{ .queue = keepalive_queue, .sets = &sets, .scratch = keepalive_buf };
    mtl.keepalive.Target.tick(&warm);

    var total_bytes: u64 = 0;
    for (experts.owned.items) |b| total_bytes += b.length();
    const load_s = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).toNanoseconds() - t0)) / 1e9;
    std.debug.print(
        "ling worker ready: layers={d}..{d} experts=[{d}..{d}) wired_gib={d:.2} nax={} dev={s} bind={s}:{d} in {d:.2}s\n",
        .{
            c.dense_layers,
            c.layers - 1,
            expert_lo,
            expert_hi,
            @as(f64, @floatFromInt(total_bytes)) / @as(f64, 1 << 30),
            k.fp8_moe_gu_nax != null,
            dev,
            bind_ip,
            port,
            load_s,
        },
    );

    var v = try fabric.verbs.Verbs.open(null);
    defer v.close();
    const lfd = try ling.rdma_moe.listenTcp(bind_ip, port);
    defer _ = std.c.close(lfd);

    while (true) {
        std.debug.print("ling worker: waiting for Rank 0 on {s}:{d}...\n", .{ bind_ip, port });
        var conn = ling.rdma_moe.WorkerConn.accept(gpa, lfd, &secret, &v, dev, .uc, gid, ep_meta) catch |err| {
            std.debug.print("ling worker: accept/handshake failed: {s}\n", .{@errorName(err)});
            continue;
        };
        defer conn.deinit();
        std.debug.print("ling worker: RDMA session connected on {s}\n", .{dev});
        var served: u64 = 0;
        var last_work = fabric.words.nowNs();
        var last_tick = last_work;

        while (true) {
            const raw = (conn.peer.ring.next() catch |err| {
                std.debug.print("ling worker: RDMA poll error ({s}) after {d} layers\n", .{ @errorName(err), served });
                break;
            }) orelse {
                const now = fabric.words.nowNs();
                if (now - last_tick >= 500 * std.time.ns_per_ms) {
                    if (conn.peerClosed()) {
                        std.debug.print("ling worker: Rank 0 peer closed after {d} passes\n", .{served});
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
            if (raw.len < 1 + @sizeOf(ling.rdma_moe.ReqHdr)) break;
            const msg = raw[0 .. raw.len - 1];
            const hdr: *align(1) const ling.rdma_moe.ReqHdr = @ptrCast(msg.ptr);
            if (hdr.magic == ling.rdma_moe.magic_bye) {
                std.debug.print("ling worker: Rank 0 disconnected cleanly after {d} passes\n", .{served});
                break;
            }
            if (hdr.magic != ling.rdma_moe.magic_req or (hdr.flags & ling.rdma_moe.flag_ep) == 0 or
                hdr.rows == 0 or hdr.rows > max_rows or hdr.topk != c.topk or hdr.hidden != c.hidden or
                hdr.layer < c.dense_layers or hdr.layer >= c.layers)
            {
                std.debug.print("ling worker: bad header magic=0x{x} layer={d} rows={d} flags=0x{x}\n", .{ hdr.magic, hdr.layer, hdr.rows, hdr.flags });
                break;
            }
            const fp8 = experts.layers[hdr.layer] orelse {
                std.debug.print("ling worker: missing experts for layer {d}\n", .{hdr.layer});
                break;
            };
            const pick_n: usize = @as(usize, hdr.rows) * c.topk;
            const pick_bytes = pick_n * 4;
            const wts_bytes = pick_n * 4;
            const x_bytes = @as(usize, hdr.rows) * c.hidden * 2;
            const out_bytes = @as(usize, hdr.rows) * c.hidden * 4;
            if (msg.len != @sizeOf(ling.rdma_moe.ReqHdr) + pick_bytes + wts_bytes + x_bytes) {
                std.debug.print("ling worker: bad payload len={d}\n", .{msg.len});
                break;
            }

            const p0 = @sizeOf(ling.rdma_moe.ReqHdr);
            @memcpy(tids_buf.contents()[0..pick_bytes], msg[p0..][0..pick_bytes]);
            const picks = tids_buf.slice(u32, pick_n);
            var pick_ok = true;
            var any_local = false;
            for (picks) |e| {
                if (e >= c.experts) {
                    pick_ok = false;
                    break;
                }
                if (e >= fp8.expert_lo and e < fp8.expert_hi) any_local = true;
            }
            if (!pick_ok) {
                std.debug.print("ling worker: out-of-range expert index in request\n", .{});
                break;
            }
            if (!any_local) {
                @memset(out_buf.contents()[0..out_bytes], 0);
            } else {
                @memcpy(tw_buf.contents()[0..wts_bytes], msg[p0 + pick_bytes ..][0..wts_bytes]);
                @memcpy(x_buf.contents()[0..x_bytes], msg[p0 + pick_bytes + wts_bytes ..][0..x_bytes]);

                const step_pool = mtl.objc.Pool.push();
                defer step_pool.pop();
                const tiles_b = align16(@min(pick_n, @as(usize, c.experts) + pick_n / 16) * @sizeOf(ling.kernels.Fp8Tile));
                const members_off = tiles_b;
                const tc_off = members_off + align16(pick_n * 4);
                const slot_out_off = tc_off + 16;
                const fsc = ling.kernels.Kernels.Fp8Scratch{
                    .tiles = .{ .buf = fp8_sc_buf, .off = 0 },
                    .members = .{ .buf = fp8_sc_buf, .off = members_off },
                    .tile_count = .{ .buf = fp8_sc_buf, .off = tc_off },
                    .slot_out = .{ .buf = fp8_sc_buf, .off = slot_out_off },
                };
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                k.fp8Moe(
                    enc,
                    .{ .buf = x_buf },
                    fp8.slab,
                    .{ .buf = fp8.desc },
                    .{ .buf = tids_buf },
                    .{ .buf = tw_buf },
                    .{ .buf = act_buf },
                    .{ .buf = dummy_sh },
                    .{ .buf = out_buf },
                    fsc,
                    .{
                        .rows = hdr.rows,
                        .hidden = c.hidden,
                        .inter = c.moe_inter,
                        .num_experts = c.experts,
                        .expert_lo = fp8.expert_lo,
                        .expert_hi = fp8.expert_hi,
                        .top_k = c.topk,
                        .has_shared = 0,
                        .limit = c.layerLimits(hdr.layer).routed,
                        .ep_mid = fp8.expert_lo,
                    },
                    true,
                );
                enc.end();
                cb.commit();
                cb.wait();
                if (cb.failure() != null) {
                    std.debug.print("ling worker: GPU command buffer failed on layer {d}\n", .{hdr.layer});
                    break;
                }
            }

            conn.sendResp(hdr.seq, hdr.layer, hdr.rows, out_buf.contents()[0..out_bytes]) catch |err| {
                std.debug.print("ling worker: sendResp error ({s})\n", .{@errorName(err)});
                break;
            };
            served += 1;
        }
    }
}
