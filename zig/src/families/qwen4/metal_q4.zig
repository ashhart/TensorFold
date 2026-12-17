//! Opt-in on-the-fly affine Q4 (group-64/32, half2 scale+bias) dense backbone cache for Qwen4 Metal decode/verify.
const std = @import("std");
const wo = @import("core").weight_only;

pub const source: []const u8 = @embedFile("../../../kernels/metal/qwen4/q4_proj.metal");
pub const nax_source: []const u8 = @embedFile("../../../kernels/metal/qwen4/q4_nax.metal");

/// TF_QWEN4_Q4_BACKBONE modes (0 = off, default).
/// 1: Q4_g64 (4.5 bpw) on large dense (640 < n < 65536), shared_expert, and HC (keeps lm_head/routers/kv/indexer/inj higher precision).
/// 2: Q4_g64 on large dense and shared_expert only (keeps HC in Q8/BF16).
/// 3: Q4_g64 on linear_attn, shared_expert, and HC (keeps self_attn q_proj n=12288 in Q8/BF16).
/// 4: Q4_g32 (5.0 bpw) on same set as mode 1.
/// 5: Q4_g32 on HC and q_proj (n=12288), Q4_g64 on the rest of mode 1.
pub const env_name = "TF_QWEN4_Q4_BACKBONE";

const QuantArgs = extern struct { n: u32, k: u32, gshift: u32, pad0: u32 = 0 };
const Args = extern struct { rows: u32, n: u32, k: u32, ldy: u32, col_off: u32, act_mode: u32 = 0, streams: u32 = 1, gshift: u32 = 6 };
const HcDownArgs = extern struct { rows: u32, n_down: u32, n_inj: u32, k: u32, ldy_down: u32, ldy_inj: u32, streams: u32, gshift: u32 = 6 };
const HcUpArgs = extern struct { rows: u32, hidden: u32, k: u32, streams: u32, gshift: u32 = 6, pad0: u32 = 0 };
const NaxQuantArgs = extern struct { n: u32, k: u32, pad0: u32 = 0, pad1: u32 = 0 };
const NaxArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32, col_off: u32, pad0: u32 = 0, pad1: u32 = 0, pad2: u32 = 0 };
const NaxHcUpArgs = extern struct { rows: u32, hidden: u32, k: u32, streams: u32 };

fn rowSlot(rows: usize) usize {
    return if (rows <= 8) rows - 1 else 8;
}

pub fn Cache(comptime M: type) type {
    const supported = @hasDecl(M, "Device") and @hasDecl(M, "Buffer") and @hasDecl(M, "Library") and
        @hasDecl(M, "Pipeline") and @hasDecl(M, "ResourceOptions") and @hasDecl(M.Device, "buffer") and
        @hasDecl(M.Buffer, "gpuAddress") and @hasDecl(M.Library, "fromSourceNoLog") and @hasDecl(M.Pipeline, "initOptional");
    return struct {
        const Self = @This();
        const CacheKey = struct { addr: u64, n: u32, k: u32, gshift: u32 };
        const Entry = struct { wq: M.Buffer, sb: M.Buffer };
        const NaxEntry = struct { wlo: M.Buffer, sb: M.Buffer };
        const NaxPipes = struct {
            quant_g64: M.Pipeline,
            quant_g32: M.Pipeline,
            g64_sk4: M.Pipeline,
            g64_sk8: M.Pipeline,
            g64_sk16: ?M.Pipeline = null,
            g32_sk4: M.Pipeline,
            g32_sk8: M.Pipeline,
            g32_sk16: ?M.Pipeline = null,
            hc_up_g64: M.Pipeline,
            hc_up_g32: M.Pipeline,
            fn loadNax(device: M.Device) !@This() {
                if (comptime !@hasDecl(M.Device, "tensorUnits") or !@hasDecl(M, "CompileOptions") or
                    !@hasField(M.CompileOptions, "language") or !@hasField(M.CompileOptions, "math_functions"))
                    return error.Unsupported;
                if (!device.tensorUnits()) return error.Unsupported;
                const opts: M.CompileOptions = .{ .language = M.CompileOptions.mlx().language, .math_functions = .precise };
                const lib = try M.Library.fromSourceNoLog(device, nax_source, opts);
                defer lib.deinit();
                const q64 = try M.Pipeline.initOptional(device, lib, "qwen4_q4_quant_nax_g64", false);
                errdefer q64.deinit();
                const q32 = try M.Pipeline.initOptional(device, lib, "qwen4_q4_quant_nax_g32", false);
                errdefer q32.deinit();
                const s64_4 = try M.Pipeline.initOptional(device, lib, "qwen4_q4_nax_g64_sk4", false);
                errdefer s64_4.deinit();
                const s64_8 = try M.Pipeline.initOptional(device, lib, "qwen4_q4_nax_g64_sk8", false);
                errdefer s64_8.deinit();
                const s32_4 = try M.Pipeline.initOptional(device, lib, "qwen4_q4_nax_g32_sk4", false);
                errdefer s32_4.deinit();
                const s32_8 = try M.Pipeline.initOptional(device, lib, "qwen4_q4_nax_g32_sk8", false);
                errdefer s32_8.deinit();
                const hu64 = try M.Pipeline.initOptional(device, lib, "qwen4_q4_nax_hc_up_g64", false);
                errdefer hu64.deinit();
                const hu32 = try M.Pipeline.initOptional(device, lib, "qwen4_q4_nax_hc_up_g32", false);
                errdefer hu32.deinit();
                if (q64.simdWidth() != 32 or q64.maxThreads() < 32 or q32.simdWidth() != 32 or q32.maxThreads() < 32) return error.PipelineLimit;
                if (s64_4.simdWidth() != 32 or s64_4.maxThreads() < 128 or s32_4.simdWidth() != 32 or s32_4.maxThreads() < 128) return error.PipelineLimit;
                if (s64_8.simdWidth() != 32 or s64_8.maxThreads() < 256 or s32_8.simdWidth() != 32 or s32_8.maxThreads() < 256) return error.PipelineLimit;
                if (hu64.simdWidth() != 32 or hu64.maxThreads() < 128 or hu32.simdWidth() != 32 or hu32.maxThreads() < 128) return error.PipelineLimit;
                var out: @This() = .{
                    .quant_g64 = q64,
                    .quant_g32 = q32,
                    .g64_sk4 = s64_4,
                    .g64_sk8 = s64_8,
                    .g32_sk4 = s32_4,
                    .g32_sk8 = s32_8,
                    .hc_up_g64 = hu64,
                    .hc_up_g32 = hu32,
                };
                if (M.Pipeline.initOptional(device, lib, "qwen4_q4_nax_g64_sk16", false)) |p| {
                    if (p.simdWidth() == 32 and p.maxThreads() >= 512) out.g64_sk16 = p else p.deinit();
                } else |_| {}
                if (M.Pipeline.initOptional(device, lib, "qwen4_q4_nax_g32_sk16", false)) |p| {
                    if (p.simdWidth() == 32 and p.maxThreads() >= 512) out.g32_sk16 = p else p.deinit();
                } else |_| {}
                return out;
            }
            fn deinit(p: *@This()) void {
                if (p.g32_sk16) |x| x.deinit();
                if (p.g64_sk16) |x| x.deinit();
                p.hc_up_g32.deinit();
                p.hc_up_g64.deinit();
                p.g32_sk8.deinit();
                p.g32_sk4.deinit();
                p.g64_sk8.deinit();
                p.g64_sk4.deinit();
                p.quant_g32.deinit();
                p.quant_g64.deinit();
            }
        };
        const names = [_][]const u8{
            "qwen4_q4_quant_g64",
            "qwen4_q4_quant_g32",
            "qwen4_q4_gemv_r1",
            "qwen4_q4_gemv_r2",
            "qwen4_q4_gemv_r3",
            "qwen4_q4_gemv_r4",
            "qwen4_q4_gemv_r5",
            "qwen4_q4_gemv_r6",
            "qwen4_q4_gemv_r7",
            "qwen4_q4_gemv_r8",
            "qwen4_q4_gemv_r16",
            "qwen4_q4_hc_down_r1",
            "qwen4_q4_hc_down_r2",
            "qwen4_q4_hc_down_r3",
            "qwen4_q4_hc_down_r4",
            "qwen4_q4_hc_down_r5",
            "qwen4_q4_hc_down_r6",
            "qwen4_q4_hc_down_r7",
            "qwen4_q4_hc_down_r8",
            "qwen4_q4_hc_down_r16",
            "qwen4_q4_gu_swiglu_r1",
            "qwen4_q4_gu_swiglu_r2",
            "qwen4_q4_gu_swiglu_r3",
            "qwen4_q4_gu_swiglu_r4",
            "qwen4_q4_gu_swiglu_r5",
            "qwen4_q4_gu_swiglu_r6",
            "qwen4_q4_gu_swiglu_r7",
            "qwen4_q4_gu_swiglu_r8",
            "qwen4_q4_gu_swiglu_r16",
            "qwen4_q4_hc_up_r1",
            "qwen4_q4_hc_up_r4",
            "qwen4_q4_hc_up_r8",
            "qwen4_q4_hc_up_r16",
        };
        const tg_threads = [_]usize{
            32,  32,  128, 64,  64,  64,  64,  64,  64,  64,  64,
            256, 256, 256, 256, 256, 256, 256, 256, 256, 128, 128,
            128, 128, 128, 128, 128, 128, 128, 128, 64,  64,  64,
        };
        comptime {
            if (tg_threads.len != names.len) @compileError("q4 tg_threads length mismatch");
        }
        device: M.Device,
        a: std.mem.Allocator,
        pipes: [names.len]M.Pipeline = undefined,
        count: usize = 0,
        nax: ?NaxPipes = null,
        map: std.AutoHashMapUnmanaged(CacheKey, Entry) = .empty,
        nax_map: std.AutoHashMapUnmanaged(CacheKey, NaxEntry) = .empty,
        mode: u32 = 0,
        nax_mode: u32 = 0,

        pub fn load(a: std.mem.Allocator, device: M.Device, mode: u32, nax_mode: u32) ?Self {
            if (comptime !supported) return null;
            if (mode == 0 or mode > 5) return null;
            if (comptime @hasDecl(M, "objc") and @hasDecl(M.objc, "Pool")) {
                const pool = M.objc.Pool.push();
                defer pool.pop();
                return loadInner(a, device, mode, nax_mode) catch |err| {
                    std.log.warn("qwen4 q4: loadInner failed: {s}", .{@errorName(err)});
                    return null;
                };
            }
            return loadInner(a, device, mode, nax_mode) catch |err| {
                std.log.warn("qwen4 q4: loadInner failed: {s}", .{@errorName(err)});
                return null;
            };
        }

        fn loadInner(a: std.mem.Allocator, device: M.Device, mode: u32, nax_mode: u32) !Self {
            if (comptime !supported) return error.Unsupported;
            const lib = try M.Library.fromSourceNoLog(device, source, M.CompileOptions.mlx());
            defer lib.deinit();
            var out: Self = .{ .device = device, .a = a, .mode = mode, .nax_mode = nax_mode };
            errdefer out.deinit();
            for (names, tg_threads, 0..) |name, need, i| {
                const pipe = try M.Pipeline.initOptional(device, lib, name, false);
                out.pipes[i] = pipe;
                out.count += 1;
                if (pipe.simdWidth() != 32 or pipe.maxThreads() < need) return error.PipelineLimit;
            }
            if (nax_mode > 0) {
                out.nax = NaxPipes.loadNax(device) catch |err| blk: {
                    std.log.warn("qwen4 q4: NAX pipelines failed to load ({s}); staying on scalar Q4", .{@errorName(err)});
                    break :blk null;
                };
                if (out.nax) |np| std.log.info("qwen4 q4: Metal 4 NAX Q4 pipelines loaded (TF_QWEN4_Q4_NAX={d}, sk16={}, hc_up=true)", .{ nax_mode, np.g32_sk16 != null });
            }
            return out;
        }

        pub fn deinit(c: *Self) void {
            var it = c.map.valueIterator();
            while (it.next()) |e| {
                if (comptime @hasDecl(M.Buffer, "deinit")) {
                    e.sb.deinit();
                    e.wq.deinit();
                }
            }
            c.map.deinit(c.a);
            var nit = c.nax_map.valueIterator();
            while (nit.next()) |e| {
                if (comptime @hasDecl(M.Buffer, "deinit")) {
                    e.sb.deinit();
                    e.wlo.deinit();
                }
            }
            c.nax_map.deinit(c.a);
            if (c.nax) |*np| np.deinit();
            for (c.pipes[0..c.count]) |p| p.deinit();
            c.* = undefined;
        }

        fn denseGroupShift(c: *const Self, n: usize) ?u32 {
            if (c.mode == 0 or n <= 640 or n >= 65536) return null;
            if (c.mode == 3 and n == 12288) return null;
            if (c.mode == 4) return 5;
            if (c.mode == 5 and n == 12288) return 5;
            return 6;
        }

        fn hcGroupShift(c: *const Self) ?u32 {
            return switch (c.mode) {
                1, 3 => 6,
                4, 5 => 5,
                else => null,
            };
        }

        fn sharedGroupShift(c: *const Self) ?u32 {
            return switch (c.mode) {
                1, 2, 3, 5 => 6,
                4 => 5,
                else => null,
            };
        }

        fn getOrQuant(c: *Self, enc: M.ComputeEncoder, w_buf: M.Buffer, n: usize, k: usize, gshift: u32) ?Entry {
            if (comptime !supported) return null;
            if (c.mode == 0 or n == 0 or k < 256 or (k & 63) != 0) return null;
            if (gshift != 5 and gshift != 6) return null;
            const key: CacheKey = .{ .addr = w_buf.gpuAddress(), .n = @intCast(n), .k = @intCast(k), .gshift = gshift };
            if (c.map.get(key)) |e| return e;
            c.map.ensureUnusedCapacity(c.a, 1) catch return null;
            const groups = k >> @intCast(gshift);
            const wq = c.device.buffer(n * (k / 2), M.ResourceOptions.private) catch return null;
            const sb = c.device.buffer(n * groups * 4, M.ResourceOptions.private) catch {
                if (comptime @hasDecl(M.Buffer, "deinit")) wq.deinit();
                return null;
            };
            const qargs: QuantArgs = .{ .n = @intCast(n), .k = @intCast(k), .gshift = gshift };
            enc.setPipeline(c.pipes[if (gshift == 6) 0 else 1]);
            enc.setBuffer(w_buf, 0, 0);
            enc.setBuffer(wq, 0, 1);
            enc.setBuffer(sb, 0, 2);
            enc.setBytes(std.mem.asBytes(&qargs), 3);
            enc.dispatchGroups(M.Size.of(groups, n, 1), M.Size.of(32, 1, 1));
            enc.barrier();
            const entry: Entry = .{ .wq = wq, .sb = sb };
            c.map.putAssumeCapacity(key, entry);
            return entry;
        }

        fn getOrQuantNax(c: *Self, enc: M.ComputeEncoder, nax: NaxPipes, w_buf: M.Buffer, n: usize, k: usize, gshift: u32) ?NaxEntry {
            if (comptime !supported) return null;
            if (n == 0 or k < 256 or (k & 63) != 0) return null;
            if (gshift != 5 and gshift != 6) return null;
            const key: CacheKey = .{ .addr = w_buf.gpuAddress(), .n = @intCast(n), .k = @intCast(k), .gshift = gshift };
            if (c.nax_map.get(key)) |e| return e;
            c.nax_map.ensureUnusedCapacity(c.a, 1) catch return null;
            const nt = (n + 31) / 32;
            const kg = k / 64;
            const s_stride: usize = if (gshift == 5) 32 else 16;
            const wlo = c.device.buffer(nt * kg * 64 * 16, M.ResourceOptions.private) catch return null;
            const sb = c.device.buffer(nt * kg * s_stride * 8, M.ResourceOptions.private) catch {
                if (comptime @hasDecl(M.Buffer, "deinit")) wlo.deinit();
                return null;
            };
            const qargs: NaxQuantArgs = .{ .n = @intCast(n), .k = @intCast(k) };
            enc.setPipeline(if (gshift == 5) nax.quant_g32 else nax.quant_g64);
            enc.setBuffer(w_buf, 0, 0);
            enc.setBuffer(wlo, 0, 1);
            enc.setBuffer(sb, 0, 2);
            enc.setBytes(std.mem.asBytes(&qargs), 3);
            enc.dispatchGroups(M.Size.of(kg, nt, 1), M.Size.of(32, 1, 1));
            enc.barrier();
            const entry: NaxEntry = .{ .wlo = wlo, .sb = sb };
            c.nax_map.putAssumeCapacity(key, entry);
            return entry;
        }

        pub fn tryEncodeAct(
            c: *Self,
            enc: M.ComputeEncoder,
            p: wo.Params,
            x_buf: M.Buffer,
            x_off: usize,
            w_buf: M.Buffer,
            y_buf: M.Buffer,
            y_off: usize,
            ldy: usize,
            col_off: usize,
            act_mode: u32,
            streams: u32,
            with_barrier: bool,
        ) bool {
            if (comptime !supported) return false;
            const rows: usize = @intCast(p.rows);
            const n: usize = @intCast(p.n);
            const k: usize = @intCast(p.k);
            if (c.mode == 0 or act_mode != 0 or rows == 0 or rows > 16 or k < 256 or (k & 63) != 0 or (x_off & 15) != 0) return false;
            const gshift = c.denseGroupShift(n) orelse return false;
            if (c.nax) |nax| {
                if (k >= 512 and (n & 31) == 0) {
                    if (c.getOrQuantNax(enc, nax, w_buf, n, k, gshift)) |ne| {
                        // Choose split-K solely from (n, k) (never rows) so r=1 and r=2..16 share identical reduction order.
                        // nax_mode 1..4 = dense NAX only (scalar hc_up); 5..8 = dense NAX + NAX hc_up.
                        // sub = (nax_mode - 1) & 3: 0=sk8/sk4, 1=sk16/sk8/sk4, 2=sk16/sk8/sk8, 3=sk8/sk8/sk8.
                        const sub = (c.nax_mode - 1) & 3;
                        const sk16_pipe = if (gshift == 5) nax.g32_sk16 else nax.g64_sk16;
                        const use_sk16 = (sub == 1 or sub == 2) and n <= 2560 and k >= 2048 and sk16_pipe != null;
                        const use_sk8 = !use_sk16 and (n <= 6144 or ((sub == 2 or sub == 3) and k >= 2048));
                        const pipe = if (use_sk16)
                            sk16_pipe.?
                        else if (gshift == 5)
                            (if (use_sk8) nax.g32_sk8 else nax.g32_sk4)
                        else
                            (if (use_sk8) nax.g64_sk8 else nax.g64_sk4);
                        const thr: usize = if (use_sk16) 512 else if (use_sk8) 256 else 128;
                        const nargs: NaxArgs = .{ .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k), .ldy = @intCast(ldy), .col_off = @intCast(col_off) };
                        enc.setPipeline(pipe);
                        enc.setBuffer(x_buf, x_off, 0);
                        enc.setBuffer(ne.wlo, 0, 1);
                        enc.setBuffer(ne.sb, 0, 2);
                        enc.setBuffer(y_buf, y_off, 3);
                        enc.setBytes(std.mem.asBytes(&nargs), 4);
                        enc.dispatchGroups(M.Size.of(n / 32, 1, 1), M.Size.of(thr, 1, 1));
                        if (with_barrier) enc.barrier();
                        return true;
                    }
                }
            }
            const entry = c.getOrQuant(enc, w_buf, n, k, gshift) orelse return false;
            const args: Args = .{ .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k), .ldy = @intCast(ldy), .col_off = @intCast(col_off), .act_mode = act_mode, .streams = streams, .gshift = gshift };
            const pipe_idx: usize = 2 + rowSlot(rows);
            const wide_tg = rows > 1 and n >= 2560 and c.pipes[pipe_idx].maxThreads() >= 128;
            const tg_t: usize = if (rows == 1 or wide_tg) 128 else 64;
            const grid_x: usize = if (rows == 1) (n + 7) / 8 else if (wide_tg) (n + 3) / 4 else (n + 1) / 2;
            enc.setPipeline(c.pipes[pipe_idx]);
            enc.setBuffer(x_buf, x_off, 0);
            enc.setBuffer(entry.wq, 0, 1);
            enc.setBuffer(entry.sb, 0, 2);
            enc.setBuffer(y_buf, y_off, 3);
            enc.setBytes(std.mem.asBytes(&args), 4);
            enc.dispatchGroups(M.Size.of(grid_x, 1, 1), M.Size.of(tg_t, 1, 1));
            if (with_barrier) enc.barrier();
            return true;
        }

        pub fn tryHcDownInject(
            c: *Self,
            enc: M.ComputeEncoder,
            down_p: wo.Params,
            inj_p: wo.Params,
            x_buf: M.Buffer,
            x_off: usize,
            w_down: M.Buffer,
            w_inj: M.Buffer,
            y_down: M.Buffer,
            y_down_off: usize,
            ldy_down: usize,
            y_inj: M.Buffer,
            y_inj_off: usize,
            ldy_inj: usize,
            streams: u32,
        ) bool {
            if (comptime !supported) return false;
            const gshift = c.hcGroupShift() orelse return false;
            const rows: usize = @intCast(down_p.rows);
            const n_down: usize = @intCast(down_p.n);
            const n_inj: usize = @intCast(inj_p.n);
            const k: usize = @intCast(down_p.k);
            if (rows == 0 or rows > 16 or n_down > 640 or k < 1024 or (k & 63) != 0 or (x_off & 15) != 0) return false;
            const ed = c.getOrQuant(enc, w_down, n_down, k, gshift) orelse return false;
            const args: HcDownArgs = .{ .rows = @intCast(rows), .n_down = @intCast(n_down), .n_inj = @intCast(n_inj), .k = @intCast(k), .ldy_down = @intCast(ldy_down), .ldy_inj = @intCast(ldy_inj), .streams = streams, .gshift = gshift };
            enc.setPipeline(c.pipes[11 + rowSlot(rows)]);
            enc.setBuffer(x_buf, x_off, 0);
            enc.setBuffer(ed.wq, 0, 1);
            enc.setBuffer(ed.sb, 0, 2);
            enc.setBuffer(w_inj, 0, 3);
            enc.setBuffer(y_down, y_down_off, 4);
            enc.setBuffer(y_inj, y_inj_off, 5);
            enc.setBytes(std.mem.asBytes(&args), 6);
            enc.dispatchGroups(M.Size.of(n_down + n_inj, 1, 1), M.Size.of(256, 1, 1));
            enc.barrier();
            return true;
        }

        pub fn tryGuSwiglu(
            c: *Self,
            enc: M.ComputeEncoder,
            p: wo.Params,
            x_buf: M.Buffer,
            x_off: usize,
            wg_buf: M.Buffer,
            wu_buf: M.Buffer,
            act_buf: M.Buffer,
            act_off: usize,
            with_barrier: bool,
        ) bool {
            if (comptime !supported) return false;
            const gshift = c.sharedGroupShift() orelse return false;
            const rows: usize = @intCast(p.rows);
            const n: usize = @intCast(p.n);
            const k: usize = @intCast(p.k);
            if (rows == 0 or rows > 16 or k < 1024 or (k & 63) != 0 or (x_off & 15) != 0) return false;
            const eg = c.getOrQuant(enc, wg_buf, n, k, gshift) orelse return false;
            const eu = c.getOrQuant(enc, wu_buf, n, k, gshift) orelse return false;
            const args: Args = .{ .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k), .ldy = @intCast(n), .col_off = 0, .gshift = gshift };
            enc.setPipeline(c.pipes[20 + rowSlot(rows)]);
            enc.setBuffer(x_buf, x_off, 0);
            enc.setBuffer(eg.wq, 0, 1);
            enc.setBuffer(eg.sb, 0, 2);
            enc.setBuffer(eu.wq, 0, 3);
            enc.setBuffer(eu.sb, 0, 4);
            enc.setBuffer(act_buf, act_off, 5);
            enc.setBytes(std.mem.asBytes(&args), 6);
            enc.dispatchGroups(M.Size.of(n, 1, 1), M.Size.of(128, 1, 1));
            if (with_barrier) enc.barrier();
            return true;
        }

        pub fn tryHcUpMix(
            c: *Self,
            enc: M.ComputeEncoder,
            rows: usize,
            hidden: usize,
            k: usize,
            streams: usize,
            low_buf: M.Buffer,
            low_off: usize,
            w_buf: M.Buffer,
            normed_buf: M.Buffer,
            normed_off: usize,
            y_buf: M.Buffer,
            y_off: usize,
        ) bool {
            if (comptime !supported) return false;
            const gshift = c.hcGroupShift() orelse return false;
            if (rows == 0 or rows > 16 or k < 256 or k > 512 or (k & 63) != 0 or streams != 4 or (low_off & 15) != 0) return false;
            if (c.nax) |nax| {
                if (c.nax_mode >= 5 and (hidden & 31) == 0 and (normed_off & 7) == 0) {
                    if (c.getOrQuantNax(enc, nax, w_buf, streams * hidden, k, gshift)) |ne| {
                        const nargs: NaxHcUpArgs = .{ .rows = @intCast(rows), .hidden = @intCast(hidden), .k = @intCast(k), .streams = @intCast(streams) };
                        enc.setPipeline(if (gshift == 5) nax.hc_up_g32 else nax.hc_up_g64);
                        enc.setBuffer(low_buf, low_off, 0);
                        enc.setBuffer(ne.wlo, 0, 1);
                        enc.setBuffer(ne.sb, 0, 2);
                        enc.setBuffer(normed_buf, normed_off, 3);
                        enc.setBuffer(y_buf, y_off, 4);
                        enc.setBytes(std.mem.asBytes(&nargs), 5);
                        enc.dispatchGroups(M.Size.of(hidden / 32, 1, 1), M.Size.of(128, 1, 1));
                        enc.barrier();
                        return true;
                    }
                }
            }
            const entry = c.getOrQuant(enc, w_buf, streams * hidden, k, gshift) orelse return false;
            const args: HcUpArgs = .{ .rows = @intCast(rows), .hidden = @intCast(hidden), .k = @intCast(k), .streams = @intCast(streams), .gshift = gshift };
            const r_idx: usize = if (rows == 1) 0 else if (rows <= 4) 1 else if (rows <= 8) 2 else 3;
            const wide_tg = rows > 1 and hidden >= 2048 and c.pipes[29 + r_idx].maxThreads() >= 128;
            const tg_t: usize = if (rows == 1 or wide_tg) 128 else 64;
            const grid_x: usize = if (rows == 1) (hidden + 7) / 8 else if (wide_tg) (hidden + 3) / 4 else (hidden + 1) / 2;
            enc.setPipeline(c.pipes[29 + r_idx]);
            enc.setBuffer(low_buf, low_off, 0);
            enc.setBuffer(entry.wq, 0, 1);
            enc.setBuffer(entry.sb, 0, 2);
            enc.setBuffer(normed_buf, normed_off, 3);
            enc.setBuffer(y_buf, y_off, 4);
            enc.setBytes(std.mem.asBytes(&args), 5);
            enc.dispatchGroups(M.Size.of(grid_x, 1, 1), M.Size.of(tg_t, 1, 1));
            enc.barrier();
            return true;
        }
    };
}
