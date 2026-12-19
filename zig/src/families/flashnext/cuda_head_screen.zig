//! TF_FLASHNEXT_HEAD_SCREEN: certified-lossless 4-bit shadow head screen for unmasked greedy argmax.
const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        const std = @import("std");
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const affine = @import("cuda_draft_affine.zig");
        const environment = @import("sys").environment;

        const vocab = wt.vocab;
        const dims = wt.dims;

        /// Columns a block, and rows a pick (16, 32, 64 or 128 rows in one weight pass; rescore in 64-row masks).
        pub const block = 64;
        pub const chunk = 64;
        pub const screen_chunk = 128;
        pub const blocks = vocab / block;
        pub const screen16_smem: u32 =
            4 * ((16 * 64 * 2 + 64 * 64 * 4 / 8 + 2 * 64 * 2 + 16 * 4 + 127) / 128 * 128) + 16 * 4 * 4 * 2;
        pub const screen32_smem: u32 =
            4 * ((32 * 64 * 2 + 64 * 64 * 4 / 8 + 2 * 64 * 2 + 32 * 4 + 127) / 128 * 128) + 32 * 4 * 4 * 2;
        pub const screen64_smem: u32 =
            3 * ((64 * 64 * 2 + 64 * 64 * 4 / 8 + 2 * 64 * 2 + 64 * 4 + 127) / 128 * 128) + 64 * 4 * 4 * 2;
        pub const screen128_smem: u32 =
            3 * ((128 * 64 * 2 + 64 * 64 * 4 / 8 + 2 * 64 * 2 + 128 * 4 + 127) / 128 * 128) + 128 * 4 * 4 * 2;
        pub const rescore16_shared: u32 = 4 * (16 * 64 * 2 + 32 * 64 * 2);
        pub const rescore32_shared: u32 = 3 * (32 * 64 * 2 + 32 * 64 * 2);
        pub const rescore64_shared: u32 = 3 * (64 * 64 * 2 + 32 * 64 * 2);

        /// Binary32 unit roundoff u = 2^-24 (IEEE 754 round-to-nearest-even).
        pub const f32_unit_roundoff: f64 = 1.0 / @as(f64, 1 << 24);
        /// Higham's gamma_n = (n * u) / (1 - n * u) for n sequential binary32 operations.
        pub fn gamma32(comptime n: usize) f64 {
            const nu = @as(f64, @floatFromInt(n)) * f32_unit_roundoff;
            return nu / (1.0 - nu);
        }

        /// Exact BF16 MMA accumulation error factor over K dims: >= 2*gamma_K (floored at 1e-3).
        pub const gamma_mma: f64 = @max(2.0 * gamma32(dims), 1e-3);
        /// Shadow 4-bit GEMV + XS + 2*(K/64) FMA + UB FMA factor enclosing scale*q vs bias*XS cancellation.
        pub const gamma_q4: f64 = 2.0 * gamma32(64 + 2 * (dims / 64) + 2);
        /// Compensates downward rounding of XNORM = sqrtf(fl(sum x_k^2)) and final __fmaf_rn(err_norm, XNORM, q4).
        pub const norm_inflate: f64 = @max(
            1.0 / ((1.0 - f32_unit_roundoff) * (1.0 - 2.0 * f32_unit_roundoff) * (1.0 - gamma32(dims))),
            1.002,
        );
        /// Weight norm ceiling keeping finite-XNORM dots << FLT_MAX and x_k^2 underflow error < 1e-7 << 1e-6 floor.
        pub const max_row_norm_sum: f64 = 1e9;
        /// Additive floor covering low-magnitude rounding slack in err_norm.
        pub const bound_floor: f64 = 1e-4;

        /// Typed buffer for certified unmasked greedy argmax (`[rows, 4]` fp32); never carries full-vocab logits.
        pub const GreedyBestOut = struct {
            ptr: u64,

            pub fn init(ptr: u64) !GreedyBestOut {
                if (ptr == 0) return error.UnexpectedTensor;
                return .{ .ptr = ptr };
            }
        };

        /// Inputs to the typed unmasked greedy token-only verify screen gate.
        pub const GreedyVerifyGate = struct {
            shared: bool,
            rows: usize,
            single_rank: bool,
            screen_on: bool,
            verify_host: bool,
            draw_batch_on: bool,
            draw_batch_ptr: u64,
            any_penalties: bool,
            any_sampled: bool,
            any_masked: bool,
        };

        /// Returns a typed `GreedyBestOut` iff the entire batch is an unmasked, unpenalized greedy token-only consumer.
        pub fn selectGreedyBest(g: GreedyVerifyGate) ?GreedyBestOut {
            if (!g.shared or !g.single_rank or g.rows <= 16 or !g.screen_on or g.verify_host or !g.draw_batch_on) return null;
            if (g.any_penalties or g.any_sampled or g.any_masked) return null;
            if (g.draw_batch_ptr == 0) return null;
            return .{ .ptr = g.draw_batch_ptr };
        }

        /// Loads the head and registers its `errdefer free()` before any fallible screen construction.
        pub fn initWithHeadCleanup(comptime Head: type, comptime Sc: type, load_head: anytype, build_screen: anytype, want_screen: bool) !struct { head: Head, screen: ?Sc } {
            var head = try load_head.run();
            errdefer head.free();
            const screen: ?Sc = if (want_screen) try build_screen.run() else null;
            return .{ .head = head, .screen = screen };
        }

        /// Production BF16 head + optional shadow screen loader with head cleanup registered before screen init.
        pub fn initBf16Head(gpa: std.mem.Allocator, driver: *cuda.Driver, dense_tensor: anytype, full_bytes: []const u8, want_screen: bool) !struct { head: wt.Q4, screen: ?*Screen } {
            const Load = struct {
                gpa: std.mem.Allocator,
                driver: *cuda.Driver,
                tensor: @TypeOf(dense_tensor),
                fn run(l: @This()) !wt.Q4 {
                    return @import("cuda_projection.zig").dense(l.gpa, l.driver, l.tensor);
                }
            };
            const Build = struct {
                gpa: std.mem.Allocator,
                driver: *cuda.Driver,
                bytes: []const u8,
                fn run(b: @This()) !*Screen {
                    return Screen.init(b.gpa, b.driver, b.bytes);
                }
            };
            const loaded = try initWithHeadCleanup(
                wt.Q4,
                *Screen,
                Load{ .gpa = gpa, .driver = driver, .tensor = dense_tensor },
                Build{ .gpa = gpa, .driver = driver, .bytes = full_bytes },
                want_screen,
            );
            return .{ .head = loaded.head, .screen = loaded.screen };
        }

        const GemvPart = extern struct {
            w: u64,
            scales: u64,
            biases: u64,
            out: u64,
            n: c_int,
            npad: c_int,
            sk: c_int,
            tiles: c_int,
        };

        comptime {
            std.debug.assert(vocab % block == 0);
            std.debug.assert(dims % 64 == 0);
        }

        pub fn setting(raw: ?[]const u8) !bool {
            return environment.value(bool, "TF_FLASHNEXT_HEAD_SCREEN", raw, false);
        }

        /// Off by default; TF_FLASHNEXT_HEAD_SCREEN=1 builds the 4-bit screen at load (blank/malformed refused).
        pub fn enabled() !bool {
            return environment.read(bool, "TF_FLASHNEXT_HEAD_SCREEN", false);
        }

        /// The screen's code width: 4-bit group-64 affine shadow for tight Cauchy-Schwarz residual bounds.
        pub const bits: u8 = 4;

        /// The 4-bit shadow head and per-column certified L2 residual norms on affine8.cu's 16..128-row tiles.
        const Narrow = struct {
            mods: [3]cuda.Module,
            an: cuda.qlinear.AffineNKernels,
            screen16: cuda.Function,
            screen32: cuda.Function,
            screen64: cuda.Function,
            screen128: cuda.Function,
            blocks16: usize,
            blocks32: usize,
            blocks64: usize,
            blocks128: usize,
            rescore_grid: usize,
            q: cuda.qlinear.AffineN,
            bufs: [3]cuda.DeviceBuffer,
            err_norm: cuda.DeviceBuffer,
            xs: cuda.DeviceBuffer,

            fn init(gpa: std.mem.Allocator, driver: *cuda.Driver, rows: []const u8, width: u8) !Narrow {
                var nw: Narrow = undefined;
                const k = cuda.kernels;
                var loaded: usize = 0;
                errdefer for (nw.mods[0..loaded]) |*m| m.unload();
                for (&nw.mods, [_][]const u8{ k.affine8, k.affine_prefill, k.affine4_pack }) |*slot, image| {
                    slot.* = try cuda.Module.load(driver, image);
                    loaded += 1;
                }
                var sms: c_int = 0;
                var dev: cuda.abi.Device = 0;
                try driver.check(driver.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
                try driver.check(driver.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev), "cuDeviceGetAttribute");
                const gb10 = try driver.currentCapability() == 121;
                nw.an = try cuda.qlinear.AffineNKernels.resolve(driver, nw.mods[0], nw.mods[1], nw.mods[2], @intCast(sms), gb10);
                errdefer nw.an.deinit();
                nw.screen16 = try nw.mods[0].function("tf_affine4_screen16");
                try nw.screen16.allowDynamicShared(screen16_smem);
                nw.screen32 = try nw.mods[0].function("tf_affine4_screen32");
                try nw.screen32.allowDynamicShared(screen32_smem);
                nw.screen64 = try nw.mods[0].function("tf_affine4_screen64");
                try nw.screen64.allowDynamicShared(screen64_smem);
                nw.screen128 = try nw.mods[0].function("tf_affine4_screen128");
                try nw.screen128.allowDynamicShared(screen128_smem);
                const sm_u: usize = @intCast(@max(sms, 1));
                nw.blocks16 = @max(1, try nw.screen16.occupancy(128, screen16_smem)) * sm_u;
                nw.blocks32 = @max(1, try nw.screen32.occupancy(128, screen32_smem)) * sm_u;
                nw.blocks64 = @max(1, try nw.screen64.occupancy(128, screen64_smem)) * sm_u;
                nw.blocks128 = @max(1, try nw.screen128.occupancy(256, screen128_smem)) * sm_u;
                nw.rescore_grid = @min(blocks, sm_u * 4);

                const kw = dims * width / 32;
                const l = cuda.qlinear.AffineN.layout(vocab, dims, width);
                const words = try gpa.alloc(u32, vocab * kw);
                defer gpa.free(words);
                const tables = try gpa.alloc(u16, 2 * vocab * (dims / 64));
                defer gpa.free(tables);
                const scales = tables[0 .. vocab * (dims / 64)];
                const biases = tables[vocab * (dims / 64) ..];
                const err_norms = try gpa.alloc(f32, l.npad);
                defer gpa.free(err_norms);
                @memset(err_norms, 0);

                var failed = std.atomic.Value(bool).init(false);
                const Ctx = struct {
                    rows: []const u8,
                    width: u8,
                    kw: usize,
                    words: []u32,
                    scales: []u16,
                    biases: []u16,
                    err_norms: []f32,
                    failed: *std.atomic.Value(bool),
                };
                const ctx: Ctx = .{
                    .rows = rows,
                    .width = width,
                    .kw = kw,
                    .words = words,
                    .scales = scales,
                    .biases = biases,
                    .err_norms = err_norms,
                    .failed = &failed,
                };
                const nt: usize = 8;
                var handles: [8]?std.Thread = @splat(null);
                const Job = struct {
                    c: Ctx,
                    r0: usize,
                    r1: usize,
                    fn run(j: @This()) void {
                        for (j.r0..j.r1) |i| {
                            if (j.c.failed.load(.acquire)) return;
                            j.c.err_norms[i] = narrowRow(
                                j.c.rows[i * dims * 2 ..][0 .. dims * 2],
                                j.c.width,
                                j.c.words[i * j.c.kw ..][0..j.c.kw],
                                j.c.scales[i * (dims / 64) ..][0 .. dims / 64],
                                j.c.biases[i * (dims / 64) ..][0 .. dims / 64],
                            ) catch {
                                j.c.failed.store(true, .release);
                                return;
                            };
                        }
                    }
                };
                for (0..nt) |t| {
                    const r0 = vocab * t / nt;
                    const r1 = vocab * (t + 1) / nt;
                    if (t + 1 == nt) {
                        Job.run(.{ .c = ctx, .r0 = r0, .r1 = r1 });
                    } else {
                        handles[t] = std.Thread.spawn(.{}, Job.run, .{Job{ .c = ctx, .r0 = r0, .r1 = r1 }}) catch blk: {
                            Job.run(.{ .c = ctx, .r0 = r0, .r1 = r1 });
                            break :blk null;
                        };
                    }
                }
                for (handles) |h| if (h) |th| th.join();
                if (failed.load(.acquire)) return error.UnexpectedTensor;

                var raw: [3]cuda.DeviceBuffer = undefined;
                var staged: usize = 0;
                defer for (raw[0..staged]) |*b| b.free();
                for (&raw, [_][]const u8{ std.mem.sliceAsBytes(words), std.mem.sliceAsBytes(scales), std.mem.sliceAsBytes(biases) }) |*slot, host| {
                    slot.* = try cuda.DeviceBuffer.fromHost(driver, host);
                    staged += 1;
                }
                var held: usize = 0;
                errdefer for (nw.bufs[0..held]) |*b| b.free();
                for (&nw.bufs, [_]usize{ l.words, l.scales, l.scales }) |*slot, len| {
                    slot.* = try cuda.DeviceBuffer.alloc(driver, len);
                    held += 1;
                }
                nw.q = .{ .w = nw.bufs[0].ptr, .s = nw.bufs[1].ptr, .b = nw.bufs[2].ptr, .n = vocab, .k = dims, .npad = l.npad, .bits = width };
                const st: cuda.Stream = .{ .d = driver, .handle = null };
                const packn = try nw.mods[0].function("tf_affinen_pack");
                const kg = dims / 64;
                const total: u64 = @as(u64, l.npad / 64) * kg * 128 * width;
                var pa: cuda.Args = .{};
                pa.add(raw[0].ptr);
                for ([_]usize{ width, vocab, kw, kg }) |v| pa.add(@as(c_int, @intCast(v)));
                pa.add(nw.q.w);
                pa.add(@as(c_longlong, @intCast(total)));
                try cuda.launch.launch(packn, .{ .grid = .{ .x = @intCast((total + 255) / 256) }, .block = .{ .x = 256 } }, st, &pa);
                try nw.an.packTable(st, raw[1].ptr, vocab, dims, l.npad, nw.q.s);
                try nw.an.packTable(st, raw[2].ptr, vocab, dims, l.npad, nw.q.b);
                try driver.check(driver.api.cuCtxSynchronize(), "cuCtxSynchronize");
                nw.err_norm = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(err_norms));
                errdefer nw.err_norm.free();
                nw.xs = try cuda.DeviceBuffer.alloc(driver, screen_chunk * (dims / 64) * 4);
                return nw;
            }

            fn deinit(nw: *Narrow) void {
                nw.xs.free();
                nw.err_norm.free();
                for (&nw.bufs) |*b| b.free();
                nw.an.deinit();
                for (&nw.mods) |*m| m.unload();
            }
        };

        /// Group-64 affine codes of `width` bits; returns FP32 upper bound enclosing residual + norm/MMA/UB rounding.
        pub fn narrowRow(row: []const u8, width: u8, words: []u32, scales: []u16, biases: []u16) !f32 {
            const top: f32 = @floatFromInt((@as(u32, 1) << @intCast(width)) - 1);
            @memset(words, 0);
            var err_sq: f64 = 0;
            var w_sq: f64 = 0;
            var q_sq: f64 = 0;
            var b_sq: f64 = 0;
            for (0..dims / 64) |g| {
                var v: [64]f32 = undefined;
                var lo: f32 = std.math.inf(f32);
                var hi: f32 = -std.math.inf(f32);
                for (&v, 0..) |*x, i| {
                    x.* = @bitCast(@as(u32, std.mem.readInt(u16, row[(g * 64 + i) * 2 ..][0..2], .little)) << 16);
                    if (!std.math.isFinite(x.*)) return error.UnexpectedTensor;
                    lo = @min(lo, x.*);
                    hi = @max(hi, x.*);
                }
                var sc: f32 = (hi - lo) / top;
                var bi: f32 = lo;
                var q: [64]f32 = undefined;
                for (0..3) |pass| {
                    sc = bf(sc);
                    bi = bf(bi);
                    for (&q, v) |*c, x| c.* = if (sc > 0) std.math.clamp(@round((x - bi) / sc), 0, top) else 0;
                    if (pass == 2) break;
                    var sq: f32 = 0;
                    var sx: f32 = 0;
                    var sqq: f32 = 0;
                    var sqx: f32 = 0;
                    for (q, v) |c, x| {
                        sq += c;
                        sx += x;
                        sqq += c * c;
                        sqx += c * x;
                    }
                    const det = 64 * sqq - sq * sq;
                    if (det <= 0) break;
                    sc = (64 * sqx - sq * sx) / det;
                    bi = (sx - sc * sq) / 64;
                    if (!(sc > 0)) break;
                }
                sc = bf(sc);
                bi = bf(bi);
                if (!std.math.isFinite(sc) or !std.math.isFinite(bi)) return error.UnexpectedTensor;
                scales[g] = affine.bf16(sc);
                biases[g] = affine.bf16(bi);
                const sc64: f64 = sc;
                const bi64: f64 = bi;
                b_sq += 64.0 * bi64 * bi64;
                for (q, v, 0..) |c, x, i| {
                    const x64: f64 = x;
                    const sq_term = sc64 * @as(f64, c);
                    const d64 = x64 - (sq_term + bi64);
                    err_sq += d64 * d64;
                    w_sq += x64 * x64;
                    q_sq += sq_term * sq_term;
                    const bit = (g * 64 + i) * width;
                    const code: u64 = @intFromFloat(c);
                    const wide = code << @intCast(bit % 32);
                    words[bit / 32] |= @truncate(wide);
                    if (bit % 32 + width > 32) words[bit / 32 + 1] |= @truncate(wide >> 32);
                }
            }
            const err_n = @sqrt(err_sq);
            const w_n = @sqrt(w_sq);
            const q_n = @sqrt(q_sq);
            const b_n = @sqrt(b_sq);
            const norm_sum = err_n + w_n + q_n + b_n;
            if (!std.math.isFinite(norm_sum) or norm_sum > max_row_norm_sum) return error.UnexpectedTensor;
            const bound64 = norm_inflate * (err_n + gamma_mma * w_n + gamma_q4 * (q_n + b_n)) + bound_floor;
            if (!std.math.isFinite(bound64)) return error.UnexpectedTensor;
            var raw_bound: f32 = @floatCast(bound64);
            if (@as(f64, raw_bound) < bound64) raw_bound = std.math.nextAfter(f32, raw_bound, std.math.inf(f32));
            return std.math.nextAfter(f32, raw_bound, std.math.inf(f32));
        }

        fn bf(x: f32) f32 {
            return @bitCast(@as(u32, affine.bf16(x)) << 16);
        }

        pub const Screen = struct {
            pdl: bool,
            narrow: Narrow,
            hc_mod: cuda.Module,
            xs_norm: cuda.Function,
            seed_mask64: cuda.Function,
            cert_mask64: cuda.Function,
            compact_mask64: cuda.Function,
            rescore16_best: cuda.Function,
            rescore32_best: cuda.Function,
            rescore64_best: cuda.Function,
            unpack_best: cuda.Function,
            bmax: cuda.DeviceBuffer,
            ubmax: cuda.DeviceBuffer,
            xnorm: cuda.DeviceBuffer,
            seed_blk: cuda.DeviceBuffer,
            mark: cuda.DeviceBuffer,
            uni: cuda.DeviceBuffer,
            umask: cuda.DeviceBuffer,
            ucount: cuda.DeviceBuffer,
            best_u64: cuda.DeviceBuffer,

            /// Certified-lossless 4-bit shadow screen of a BF16 head [vocab, dims] for greedy token-only argmax.
            pub fn init(gpa: std.mem.Allocator, driver: *cuda.Driver, rows: []const u8) !*Screen {
                if (rows.len != vocab * dims * 2) return error.UnexpectedTensor;
                const sc = try gpa.create(Screen);
                errdefer gpa.destroy(sc);
                sc.pdl = try @import("cuda_pdl.zig").read(driver);
                sc.narrow = try Narrow.init(gpa, driver, rows, bits);
                errdefer sc.narrow.deinit();
                const hc_image = if (flashnext_geom.isQwen4Moe(S)) cuda.kernels.flashnext_hc_qwen4 else cuda.kernels.flashnext_hc;
                sc.hc_mod = try cuda.Module.load(driver, hc_image);
                errdefer sc.hc_mod.unload();
                sc.xs_norm = try sc.hc_mod.function("fn_head_xs_norm");
                sc.seed_mask64 = try sc.hc_mod.function("fn_head_seed_mask64");
                sc.cert_mask64 = try sc.hc_mod.function("fn_head_cert_mask64");
                sc.compact_mask64 = try sc.hc_mod.function("fn_head_compact_mask64");
                sc.rescore16_best = try sc.hc_mod.function("fn_head_rescore16_best");
                try sc.rescore16_best.allowDynamicShared(rescore16_shared);
                sc.rescore32_best = try sc.hc_mod.function("fn_head_rescore32_best");
                try sc.rescore32_best.allowDynamicShared(rescore32_shared);
                sc.rescore64_best = try sc.hc_mod.function("fn_head_rescore64_best");
                try sc.rescore64_best.allowDynamicShared(rescore64_shared);
                sc.unpack_best = try sc.hc_mod.function("fn_head_unpack_best");
                sc.bmax = try zeroed(driver, screen_chunk * blocks * 4);
                errdefer sc.bmax.free();
                sc.ubmax = try zeroed(driver, screen_chunk * blocks * 4);
                errdefer sc.ubmax.free();
                sc.xnorm = try zeroed(driver, screen_chunk * 4);
                errdefer sc.xnorm.free();
                sc.seed_blk = try zeroed(driver, chunk * 4);
                errdefer sc.seed_blk.free();
                sc.mark = try zeroed(driver, blocks * 8);
                errdefer sc.mark.free();
                // Full-vocab capacity guarantees certified fallback can rescore every block without overflow.
                sc.uni = try zeroed(driver, blocks * 4);
                errdefer sc.uni.free();
                sc.umask = try zeroed(driver, blocks * 8);
                errdefer sc.umask.free();
                sc.ucount = try zeroed(driver, 4);
                errdefer sc.ucount.free();
                sc.best_u64 = try zeroed(driver, chunk * 8);
                return sc;
            }

            fn zeroed(driver: *cuda.Driver, len: usize) !cuda.DeviceBuffer {
                var b = try cuda.DeviceBuffer.alloc(driver, len);
                errdefer b.free();
                try b.fill8(0, null);
                return b;
            }

            pub fn deinit(sc: *Screen, gpa: std.mem.Allocator) void {
                sc.narrow.deinit();
                sc.hc_mod.unload();
                inline for (.{ "bmax", "ubmax", "xnorm", "seed_blk", "mark", "uni", "umask", "ucount", "best_u64" }) |f| {
                    @field(sc, f).free();
                }
                gpa.destroy(sc);
            }

            /// Certified-lossless unmasked greedy argmax of `n` normed rows directly into `best_out` [n, 4] fp32.
            pub fn projectGreedyBest(sc: *const Screen, pass: anytype, head: wt.Q4, best_out: GreedyBestOut, n: usize) !void {
                return sc.projectGreedyBestRows(pass.stream, head, pass.s.mixed, best_out, n);
            }

            /// Certified-lossless unmasked greedy argmax of `n` normed rows at `x_base` into `best_out` [n, 4] fp32.
            pub fn projectGreedyBestRows(sc: *const Screen, stream: cuda.Stream, head: wt.Q4, x_base: u64, best_out: GreedyBestOut, n: usize) !void {
                const native = head.native orelse return error.UnexpectedTensor;
                if (native.mode != .bf16) return error.UnexpectedTensor;
                var r0: usize = 0;
                while (r0 < n) : (r0 += screen_chunk) {
                    const m: usize = @min(screen_chunk, n - r0);
                    try sc.runChunk(stream, native.codes, x_base + r0 * dims * 2, best_out.ptr + r0 * 16, m);
                }
            }

            fn runChunk(sc: *const Screen, stream: cuda.Stream, head_codes: u64, x: u64, best_out: u64, m: usize) !void {
                const nw = &sc.narrow;
                const tier: u2 = if (m <= 16) 0 else if (m <= 32) 1 else if (m <= 64) 2 else 3;
                try go(sc.xs_norm, sc.pdl, stream, .{ m, 1, 1 }, 256, 0, &.{ x, nw.xs.ptr, sc.xnorm.ptr }, &.{dims});
                // Never writes unrescored shadow logits: `out` is always null (0); only `bmax`/`ubmax` feed Stage 1/2.
                const part: GemvPart = .{
                    .w = nw.q.w,
                    .scales = nw.q.s,
                    .biases = nw.q.b,
                    .out = 0,
                    .n = @intCast(vocab),
                    .npad = @intCast(nw.q.npad),
                    .sk = 1,
                    .tiles = @intCast(blocks),
                };
                var ga: cuda.Args = .{};
                ga.add(x);
                ga.add(nw.xs.ptr);
                ga.add(part);
                for ([_]usize{ m, dims, dims }) |v| ga.add(@as(c_int, @intCast(v)));
                ga.add(nw.err_norm.ptr);
                ga.add(sc.xnorm.ptr);
                ga.add(sc.bmax.ptr);
                ga.add(sc.ubmax.ptr);
                const gfn = switch (tier) {
                    0 => nw.screen16,
                    1 => nw.screen32,
                    2 => nw.screen64,
                    3 => nw.screen128,
                };
                const gblk = @min(blocks, switch (tier) {
                    0 => nw.blocks16,
                    1 => nw.blocks32,
                    2 => nw.blocks64,
                    3 => nw.blocks128,
                });
                const gsmem = switch (tier) {
                    0 => screen16_smem,
                    1 => screen32_smem,
                    2 => screen64_smem,
                    3 => screen128_smem,
                };
                const gthr: u32 = if (tier == 3) 256 else 128;
                try cuda.launch.launch(gfn, .{ .pdl = sc.pdl, .grid = .{ .x = @intCast(gblk) }, .block = .{ .x = gthr }, .shared = gsmem }, stream, &ga);

                // Rescore in <=64-row masks reusing the single-pass bmax/ubmax from screen128.
                var sub: usize = 0;
                while (sub < m) : (sub += chunk) {
                    const sm: usize = @min(chunk, m - sub);
                    const stier: u2 = if (sm <= 16) 0 else if (sm <= 32) 1 else 2;
                    const x_sub = x + sub * dims * 2;
                    const bmax_sub = sc.bmax.ptr + sub * blocks * 4;
                    const ubmax_sub = sc.ubmax.ptr + sub * blocks * 4;
                    const xnorm_sub = sc.xnorm.ptr + sub * 4;
                    const best_sub = best_out + sub * 16;

                    // Stage 1: rescore top-1 seed block per row in exact BF16 to obtain certified lower bound L_best.
                    try go(sc.seed_mask64, sc.pdl, stream, .{ sm, 1, 1 }, 1024, 0, &.{ bmax_sub, sc.mark.ptr, sc.seed_blk.ptr }, &.{blocks});
                    try go(sc.compact_mask64, sc.pdl, stream, .{ 1, 1, 1 }, 1024, 0, &.{ sc.mark.ptr, sc.uni.ptr, sc.umask.ptr, sc.ucount.ptr, sc.best_u64.ptr }, &.{blocks});
                    const rsmem = switch (stier) {
                        0 => rescore16_shared,
                        1 => rescore32_shared,
                        else => rescore64_shared,
                    };
                    const rfn = switch (stier) {
                        0 => sc.rescore16_best,
                        1 => sc.rescore32_best,
                        else => sc.rescore64_best,
                    };
                    const seed_grid = @min(blocks, sm);
                    try go(rfn, sc.pdl, stream, .{ seed_grid, 2, 1 }, 128, rsmem, &.{ x_sub, head_codes, sc.uni.ptr, sc.umask.ptr, sc.ucount.ptr, sc.best_u64.ptr }, &.{ sm, vocab, dims });

                    // Stage 2: mark blocks with ub >= L_best - max(|L_best|/128, 1e-6), then rescore.
                    try go(sc.cert_mask64, sc.pdl, stream, .{ sm, 1, 1 }, 1024, 0, &.{ ubmax_sub, sc.seed_blk.ptr, sc.best_u64.ptr, xnorm_sub, sc.mark.ptr }, &.{blocks});
                    try go(sc.compact_mask64, sc.pdl, stream, .{ 1, 1, 1 }, 1024, 0, &.{ sc.mark.ptr, sc.uni.ptr, sc.umask.ptr, sc.ucount.ptr, 0 }, &.{blocks});
                    try go(rfn, sc.pdl, stream, .{ nw.rescore_grid, 2, 1 }, 128, rsmem, &.{ x_sub, head_codes, sc.uni.ptr, sc.umask.ptr, sc.ucount.ptr, sc.best_u64.ptr }, &.{ sm, vocab, dims });
                    try go(sc.unpack_best, sc.pdl, stream, .{ 1, 1, 1 }, 64, 0, &.{ sc.best_u64.ptr, best_sub }, &.{sm});
                }
            }
        };

        /// One of flashnext_head_screen.cuh's kernels over `grid` with its pointers, then its counts as ints.
        fn go(f: cuda.Function, pdl: bool, s: cuda.Stream, grid: [3]usize, threads: u32, shared: u32, ptrs: []const u64, ints: []const usize) !void {
            var a: cuda.Args = .{};
            for (ptrs) |x| a.add(x);
            for (ints) |x| a.add(@as(c_int, @intCast(x)));
            const cfg: cuda.Config = .{ .pdl = pdl, .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) }, .block = .{ .x = threads }, .shared = shared };
            try cuda.launch.launch(f, cfg, s, &a);
        }

        test {
            _ = @import("cuda_head_screen_test.zig").NS(S);
        }
    };
}
