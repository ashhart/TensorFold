//! AGX Thor's (sm_110) routed NVFP4 experts on tcgen05 (thor_experts.cu): production's sm_110 formula, W4A16, on the
//! packed blocks every NVFP4 kernel reads. It takes every call of a layer it qualifies for, decode and prompt alike, so a
//! row's bits never depend on the call; `TF_THOR_EXPERTS=0` keeps the portable kernels, and any other GPU never loads it.
const std = @import("std");
const experts = @import("experts.zig");
const grouped = @import("grouped.zig");
const kernels = @import("kernels.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const memory = @import("memory.zig");
const stream_ = @import("stream.zig");
const driver_ = @import("driver.zig");

const Function = module.Function;
const Module = module.Module;
const Stream = stream_.Stream;

pub const Thor = struct {
    mod: Module,
    fns: [4]Function, // gate-up and fp32 down on 16-pair items, then on 64-pair items
    sms: usize,
    parts: usize,
    smem16: u32 = smem(16), // dynamic shared bytes of the 16-pair entries (a variant's own stages and stage size)
    smem64: u32 = smem(64), // dynamic shared bytes of the 64-pair entries (useTwoTiles: smemTwo())
    tiles64: usize = 1, // channel tiles a unit of the 64-pair entries (useTwoTiles: 2)
    variant: Variant = .base, // the p1 kernel's variant (parts 1); base on parts 2
    /// Its 64-pair entries gather their rows by TMA (useTma): each prompt call passes the rows' tensor map, encoded here.
    rows_map: ?Encode = null,
    /// meb (keepOne): mea's one-tile 64-pair entries, for prompt calls under `two_items` items (twoFrom); `fns` takes two
    /// channel tiles a unit. null: every prompt call takes `fns`.
    one: ?[2]Function = null,
    two_items: usize = 0,
    /// useY16: the variant's 64-pair fp32 down entries with the sums stored as bf16 slots (V_Y16): [0] one-tile, [1] fns.
    y16: ?[2]Function = null,
    y16_store: Y16Store = default_y16_store,
    /// useEkStore: the store of the two-tile gate-up entry in `fns` (mek: _ekp or _ek); null: the variant's own entry.
    ek_store: ?EkStore = null,
    /// Expert-persistent lossless W4A16 entries (chunked per-expert items, TPU=4 N=96 UP, TPU=8 N=128 DOWN, L2-cached W).
    exp: ?Exp = null,
    /// Native sm_110a tcgen05 W4A4 entries (kind::mxf4nvf4.block_scale.block16, 1,030 TFLOPS); gated on --mxfp8 / TF_THOR_MOE_W4A4.
    w4a4: ?W4A4 = null,
    /// High-batch G=8/PARTS=2 (KPP=8 bit-exact) 36 KiB bulk + dynamic work-stealing W4A16 entries (NMAX=32 and NMAX=64).
    b36_32: ?B36 = null,
    b36_64: ?B36 = null,
    /// 256-byte zero-initialized self-resetting dynamic CTA work-stealing counter `[next_u, done_ctas]`.
    dyn_ctr: ?memory.DeviceBuffer = null,
    /// Max tokens per grouped expert item for Exp (caps Zipfian hot-expert tail stragglers; default 384 = lcm(64,96,128)).
    exp_tile: usize = default_exp_tile,
    /// Max tokens per grouped expert item for W4A4 (default 512 = 4 full N=128 chunks -> balanced Zipfian load + high W_up reuse).
    w4_tile: usize = default_w4_tile,
    /// Optional override for tf_thor_down_w4a4_sum_dyn channel-group TPU (0: L2-adaptive from M).
    w4_sum_tpu: i32 = 0,

    pub const Exp = struct { up: Function, down: Function, down16: Function };
    pub const B36 = struct { up: Function, down: Function, down16: Function };
    pub const W4A4 = struct {
        quant: Function,
        up: Function,
        down: Function,
        down16: Function,
        up_dyn: ?Function = null,
        down_dyn: ?Function = null,
        down16_dyn: ?Function = null,
        down_sum_dyn: ?Function = null,
    };

    pub const exp_env = "TF_THOR_EXPERTS_EXP";
    pub const w4a4_env = "TF_THOR_MOE_W4A4";
    pub const b36_env = "TF_THOR_EXPERTS_B36";
    pub const exp_tile_env = "TF_THOR_EXP_TILE";
    pub const w4_tile_env = "TF_THOR_W4_TILE";
    pub const w4_sum_tpu_env = "TF_THOR_W4_SUM_TPU";
    pub const default_exp_tile: usize = 384;
    pub const default_w4_tile: usize = 768;
    pub const exp_min_rows: usize = 2048;
    pub const w4a4_min_rows: usize = 1024;
    pub const b36_min_rows: usize = 32;
    pub const b36_max_rows: usize = 256;
    pub const b36_32_threads: u32 = 736;
    pub const b36_64_threads: u32 = 864;
    pub const b36_up32_smem: u32 = 196608;
    pub const b36_dn32_smem: u32 = 217088;
    pub const b36_64_smem: u32 = 212992;
    pub const exp_threads: u32 = 608;
    pub const exp_up_smem: u32 = 172032; // 8 * 12288 + 16 * 4608
    pub const exp_dn_smem: u32 = 204800; // 8 * 16384 + 16 * 4608
    pub const w4_up_threads: u32 = 768;
    pub const w4_dn_threads: u32 = 480;
    pub const w4_up_smem: u32 = 227328; // 8*16384 + 3*(16384+2048) + 2*2048 + 2*18432 (222 KiB exact ABI)
    pub const w4_dn_smem: u32 = 184320; // 2 * 2 * 18432 + 2 * 18432 + 4 * 18432
    pub const w4_dn_dyn_smem: u32 = 221184; // 2 * 2 * 18432 + 2 * 2 * 18432 + 4 * 18432

    /// The entries of a variant: D parts a stage (1: the tensor core sums 128 inputs a part, 2: 64).
    pub fn symbols(parts: usize) [4][:0]const u8 {
        return if (parts == 1)
            .{ "tf_thor_up16_p1", "tf_thor_down16_p1", "tf_thor_up64_p1", "tf_thor_down64_p1" }
        else
            .{ "tf_thor_up16_p2", "tf_thor_down16_p2", "tf_thor_up64_p2", "tf_thor_down64_p2" };
    }
    pub const threads = 896; // 16 decode warps, 8 sum + epilogue warps, a weight copy warp, two row gather warps, an MMA warp
    pub const capability = 110;
    pub const env = "TF_THOR_EXPERTS";
    pub const parts_env = "TF_THOR_EXPERTS_PARTS";
    pub const default_parts = 1;
    pub const variant_env = "TF_THOR_EXPERTS_VARIANT";

    /// Variants of the parts-1 kernel (thor_experts.cu VAR). mek (default): meb's decode plans and calls under
    /// default_two_rows rows, two-tile prompt calls with gate-up summed over all of K (V_KA, paired store _ekp).
    /// TF_THOR_EXPERTS_VARIANT=meb keeps base's bits on every call; =mea keeps one tile a unit; =me keeps cp.async.
    pub const Variant = enum { base, x, g, m, gm, e, ge, me, gme, mea, meb, mek };
    pub const default_variant: Variant = .mek;
    pub const two_rows_env = "TF_THOR_EXPERTS_TWO_ROWS";
    pub const default_two_rows = 2048;

    pub fn twoRowsFrom(value: ?[]const u8) !usize {
        const v = value orelse return default_two_rows;
        return std.fmt.parseInt(usize, v, 10) catch error.BadThorTwoRows;
    }

    pub fn twoItems(rows: usize, slots: usize, buckets: usize) usize {
        return if (rows == 0) 0 else grouped.maxItems(rows * slots, buckets, 64);
    }

    pub fn twoFrom(t: *Thor, slots: usize, buckets: usize) !usize {
        const rows = try twoRowsFrom(if (std.c.getenv(two_rows_env)) |v| std.mem.span(v) else null);
        t.two_items = twoItems(rows, slots, buckets);
        return rows;
    }

    pub fn oneTile(t: *const Thor, tile: usize, items: usize) bool {
        return t.one != null and tile == 64 and items < t.two_items;
    }

    pub fn variantFrom(value: ?[]const u8) !Variant {
        const v = value orelse return default_variant;
        return std.meta.stringToEnum(Variant, v) orelse error.BadThorVariant;
    }

    pub fn variantSymbols(v: Variant) [4][:0]const u8 {
        return switch (v) {
            .base => symbols(1),
            .x => .{ "tf_thor_up16_p1_x", "tf_thor_down16_p1_x", "tf_thor_up64_p1_x", "tf_thor_down64_p1_x" },
            .g => .{ "tf_thor_up16_p1_g", "tf_thor_down16_p1_g", "tf_thor_up64_p1_x", "tf_thor_down64_p1_x" },
            .m => .{ "tf_thor_up16_p1_m", "tf_thor_down16_p1_m", "tf_thor_up64_p1_x", "tf_thor_down64_p1_x" },
            .gm => .{ "tf_thor_up16_p1_gm", "tf_thor_down16_p1_gm", "tf_thor_up64_p1_x", "tf_thor_down64_p1_x" },
            .e => .{ "tf_thor_up16_p1_e", "tf_thor_down16_p1_e", "tf_thor_up64_p1_e", "tf_thor_down64_p1_e" },
            .ge => .{ "tf_thor_up16_p1_ge", "tf_thor_down16_p1_ge", "tf_thor_up64_p1_e", "tf_thor_down64_p1_e" },
            .me => .{ "tf_thor_up16_p1_me", "tf_thor_down16_p1_me", "tf_thor_up64_p1_e", "tf_thor_down64_p1_e" },
            .gme => .{ "tf_thor_up16_p1_gme", "tf_thor_down16_p1_gme", "tf_thor_up64_p1_e", "tf_thor_down64_p1_e" },
            .mea => .{ "tf_thor_up16_p1_me", "tf_thor_down16_p1_me", "tf_thor_up64_p1_ea", "tf_thor_down64_p1_ea" },
            .meb => .{ "tf_thor_up16_p1_me", "tf_thor_down16_p1_me", "tf_thor_up64_p1_eb", "tf_thor_down64_p1_eb" },
            .mek => .{ "tf_thor_up16_p1_me", "tf_thor_down16_p1_me", "tf_thor_up64_p1_ek", "tf_thor_down64_p1_eb" },
        };
    }

    pub fn variantTma(v: Variant) bool {
        return v == .mea or v == .meb or v == .mek;
    }

    pub fn variantTwo(v: Variant) bool {
        return v == .meb or v == .mek;
    }

    pub fn useTwoTiles(t: *Thor) !void {
        t.smem64 = smemTwo();
        t.tiles64 = 2;
        for (t.fns[2..]) |*f| try f.allowDynamicShared(t.smem64);
    }

    pub fn keepOne(t: *Thor) !void {
        const names = variantSymbols(.mea);
        var one: [2]Function = .{ try t.mod.function(names[2]), try t.mod.function(names[3]) };
        for (&one) |*f| try f.allowDynamicShared(smem(64));
        t.one = one;
    }

    pub const y16_store_env = "TF_THOR_Y16_STORE";
    pub const Y16Store = enum { pairs, lanes };
    pub const default_y16_store: Y16Store = .pairs;

    pub fn y16StoreFrom(value: ?[]const u8) !Y16Store {
        const v = value orelse return default_y16_store;
        return std.meta.stringToEnum(Y16Store, v) orelse error.BadThorY16Store;
    }

    pub fn y16Symbols(v: Variant, store: Y16Store) ?[2][:0]const u8 {
        const one: [:0]const u8 = if (store == .pairs) "tf_thor_down64_p1_ea16p" else "tf_thor_down64_p1_ea16";
        const two: [:0]const u8 = if (store == .pairs) "tf_thor_down64_p1_eb16p" else "tf_thor_down64_p1_eb16";
        return switch (v) {
            .mea => .{ one, one },
            .meb, .mek => .{ one, two },
            else => null,
        };
    }

    pub fn useY16(t: *Thor) !bool {
        return t.useY16Store(try y16StoreFrom(if (std.c.getenv(y16_store_env)) |v| std.mem.span(v) else null));
    }

    pub fn useY16Store(t: *Thor, store: Y16Store) !bool {
        if (t.parts != 1) return false;
        const names = y16Symbols(t.variant, store) orelse return false;
        var f: [2]Function = .{ try t.mod.function(names[0]), try t.mod.function(names[1]) };
        try f[0].allowDynamicShared(smem(64));
        try f[1].allowDynamicShared(t.smem64);
        t.y16 = f;
        t.y16_store = store;
        return true;
    }

    pub const ek_store_env = "TF_THOR_EK_STORE";
    pub const EkStore = enum { pairs, cols };
    pub const default_ek_store: EkStore = .pairs;

    pub fn ekStoreFrom(value: ?[]const u8) !EkStore {
        const v = value orelse return default_ek_store;
        return std.meta.stringToEnum(EkStore, v) orelse error.BadThorEkStore;
    }

    pub fn ekSymbol(v: Variant, store: EkStore) ?[:0]const u8 {
        if (v != .mek) return null;
        return if (store == .pairs) "tf_thor_up64_p1_ekp" else "tf_thor_up64_p1_ek";
    }

    pub fn useEkStore(t: *Thor, store: EkStore) !bool {
        if (t.parts != 1 or t.tiles64 != 2) return false;
        const name = ekSymbol(t.variant, store) orelse return false;
        var f = try t.mod.function(name);
        try f.allowDynamicShared(t.smem64);
        t.fns[2] = f;
        t.ek_store = store;
        return true;
    }

    /// Dynamic shared bytes of the two-tile 64-pair entries (_eb): 6 stages of 2 x (4 x 4 x 576) weight bytes + 64 x 256 rows.
    pub fn smemTwo() u32 {
        return 6 * @as(u32, 2 * 4 * 4 * 576 + 64 * 256);
    }

    /// A CUtensorMap (cuda.h: 16 opaque words, 128-byte aligned), passed by value to a V_TMA entry.
    pub const TensorMap = extern struct { words: [16]u64 align(128) };
    pub const Encode = *const fn (*TensorMap, c_uint, u32, ?*anyopaque, [*]const u64, [*]const u64, [*]const u32, [*]const u32, c_uint, c_uint, c_uint, c_uint) callconv(.c) c_int;
    pub const map_rows: u64 = 1 << 20;

    pub fn useTma(t: *Thor, d: *const driver_.Driver) !void {
        var lib = d.lib;
        t.rows_map = lib.lookup(Encode, "cuTensorMapEncodeTiled") orelse return error.MissingSymbol;
    }

    pub fn rowsMap(enc: Encode, x: u64, stride: usize, k: usize) !TensorMap {
        var m: TensorMap = undefined;
        const dims = [2]u64{ k, map_rows };
        const strides = [1]u64{stride * 2};
        const box = [2]u32{ 64, 1 };
        const step = [2]u32{ 1, 1 };
        // CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 9, INTERLEAVE_NONE 0, SWIZZLE_128B 3, L2_PROMOTION_L2_256B 3, OOB_FILL_NONE 0
        if (enc(&m, 9, 2, @ptrFromInt(x), &dims, &strides, &box, &step, 0, 3, 3, 0) != 0) return error.TensorMapRefused;
        return m;
    }

    pub fn rowsMapFp4(enc: Encode, xq: u64, row_bytes: usize) !TensorMap {
        var m: TensorMap = undefined;
        const dims = [2]u64{ row_bytes, map_rows };
        const strides = [1]u64{row_bytes};
        const box = [2]u32{ 128, 1 };
        const step = [2]u32{ 1, 1 };
        // CU_TENSOR_MAP_DATA_TYPE_UINT8 0, INTERLEAVE_NONE 0, SWIZZLE_128B 3, L2_PROMOTION_L2_256B 3, OOB_FILL_NONE 0
        if (enc(&m, 0, 2, @ptrFromInt(xq), &dims, &strides, &box, &step, 0, 3, 3, 0) != 0) return error.TensorMapRefused;
        return m;
    }

    /// 2D TMA box={128,128} tensor map for contiguous permuted act_q [rows, row_bytes] (2 ops/chunk vs 64 gather4s!).
    pub fn rowsMapFp4Box128(enc: Encode, xq: u64, row_bytes: usize, rows: usize) !TensorMap {
        var m: TensorMap = undefined;
        const dims = [2]u64{ row_bytes, @max(rows, 1) };
        const strides = [1]u64{row_bytes};
        const box = [2]u32{ 128, 128 };
        const step = [2]u32{ 1, 1 };
        // CU_TENSOR_MAP_DATA_TYPE_UINT8 0, INTERLEAVE_NONE 0, SWIZZLE_128B 3, L2_PROMOTION_L2_256B 3, OOB_FILL_NONE 0
        if (enc(&m, 0, 2, @ptrFromInt(xq), &dims, &strides, &box, &step, 0, 3, 3, 0) != 0) return error.TensorMapRefused;
        return m;
    }

    pub fn w4a4Wanted() bool {
        if (std.c.getenv(w4a4_env)) |v| return enabled(std.mem.span(v));
        // Default ON when --mxfp8 (TF_THOR_DENSE_MXFP8=1), OFF on --exact (strictly lossless BF16/W4A16).
        const mx = if (std.c.getenv("TF_THOR_DENSE_MXFP8")) |v| std.mem.span(v) else return false;
        return enabled(mx) and !std.mem.eql(u8, mx, "");
    }

    fn align256(x: usize) usize {
        return (x + 255) & ~@as(usize, 255);
    }

    pub fn w4ScratchBytes(n: usize, pairs: usize, dims: usize, width: usize) usize {
        return align256(pairs * (width / 2)) + align256(pairs * (width / 16)) +
            align256(n * (dims / 2)) + align256(n * (dims / 16)) + align256(n * 4);
    }

    pub fn variantSmem16(v: Variant) u32 {
        return switch (v) {
            .g, .gm, .ge, .gme => 8 * (4 * 8 * 576 + 16 * 8 * 64),
            else => smem(16),
        };
    }

    pub fn partsFrom(value: ?[]const u8) !usize {
        const v = value orelse return default_parts;
        if (std.mem.eql(u8, v, "1")) return 1;
        if (std.mem.eql(u8, v, "2")) return 2;
        return error.BadThorParts;
    }

    pub fn smem(rows: usize) u32 {
        const stages: u32 = if (rows == 16) 10 else 7;
        return stages * @as(u32, @intCast(4 * 4 * 576 + rows * 256));
    }

    pub fn enabled(value: ?[]const u8) bool {
        const v = value orelse return true;
        for ([_][]const u8{ "0", "off", "false", "no" }) |off| if (std.ascii.eqlIgnoreCase(v, off)) return false;
        return true;
    }

    fn loadB36(mod: Module, names: [3][:0]const u8, up_smem: u32, dn_smem: u32) !?B36 {
        const up_f = mod.function(names[0]) catch return null;
        const dn_f = mod.function(names[1]) catch return null;
        const dn16_f = mod.function(names[2]) catch return null;
        var b: B36 = .{ .up = up_f, .down = dn_f, .down16 = dn16_f };
        try b.up.allowDynamicShared(up_smem);
        try b.down.allowDynamicShared(dn_smem);
        try b.down16.allowDynamicShared(dn_smem);
        return b;
    }

    /// The kernels on compute capability 11.0 unless switched off; null on every other GPU or build.
    pub fn load(d: *const driver_.Driver, sms: usize) !?Thor {
        if (!enabled(if (std.c.getenv(env)) |v| std.mem.span(v) else null)) return null;
        const parts = try partsFrom(if (std.c.getenv(parts_env)) |v| std.mem.span(v) else null);
        if (parts == 2) return loadParts(d, sms, 2);
        const v = try variantFrom(if (std.c.getenv(variant_env)) |x| std.mem.span(x) else null);
        var t = (try loadNamed(d, sms, 1, variantSymbols(v), variantSmem16(v))) orelse return null;
        t.variant = v;
        if (variantTma(v)) try t.useTma(d);
        if (variantTwo(v)) {
            try t.useTwoTiles();
            try t.keepOne();
            _ = try t.useEkStore(try ekStoreFrom(if (std.c.getenv(ek_store_env)) |x| std.mem.span(x) else null));
        }
        if (v == .mek and t.rows_map != null) {
            if (std.c.getenv(exp_tile_env)) |x| {
                const parsed = std.fmt.parseInt(usize, std.mem.span(x), 10) catch default_exp_tile;
                t.exp_tile = @max(@as(usize, 64), parsed);
            }
            if (std.c.getenv(w4_tile_env)) |x| {
                const parsed = std.fmt.parseInt(usize, std.mem.span(x), 10) catch default_w4_tile;
                t.w4_tile = @max(@as(usize, 128), (parsed + 127) & ~@as(usize, 127));
            } else if (std.c.getenv(exp_tile_env) != null) {
                t.w4_tile = t.exp_tile;
            }
            if (std.c.getenv(w4_sum_tpu_env)) |x| {
                const parsed = std.fmt.parseInt(i32, std.mem.span(x), 10) catch 0;
                t.w4_sum_tpu = @max(@as(i32, 0), parsed);
            }
            if (enabled(if (std.c.getenv(exp_env)) |x| std.mem.span(x) else null)) {
                if (try loadB36(t.mod, .{ "tf_thor_up_exp", "tf_thor_down_exp", "tf_thor_down_exp16" }, exp_up_smem, exp_dn_smem)) |e| {
                    t.exp = .{ .up = e.up, .down = e.down, .down16 = e.down16 };
                }
            }
            if (enabled(if (std.c.getenv(b36_env)) |x| std.mem.span(x) else null)) {
                t.b36_32 = try loadB36(t.mod, .{ "tf_thor_up32_b36", "tf_thor_down32_c36", "tf_thor_down32_c36_16" }, b36_up32_smem, b36_dn32_smem);
                t.b36_64 = try loadB36(t.mod, .{ "tf_thor_up64_b36", "tf_thor_down64_c36", "tf_thor_down64_c36_16" }, b36_64_smem, b36_64_smem);
            }
            if (w4a4Wanted()) {
                if (t.mod.function("tf_thor_quant_nvfp4_rows")) |q_f| {
                    if (try loadB36(t.mod, .{ "tf_thor_up_w4a4", "tf_thor_down_w4a4", "tf_thor_down_w4a4_16" }, w4_up_smem, w4_dn_smem)) |b| {
                        var w4: W4A4 = .{ .quant = q_f, .up = b.up, .down = b.down, .down16 = b.down16 };
                        if (enabled(if (std.c.getenv(b36_env)) |x| std.mem.span(x) else null)) {
                            if (try loadB36(t.mod, .{ "tf_thor_up_w4a4_dyn", "tf_thor_down_w4a4_dyn", "tf_thor_down_w4a4_16_dyn" }, w4_up_smem, w4_dn_dyn_smem)) |wd| {
                                w4.up_dyn = wd.up;
                                w4.down_dyn = wd.down;
                                w4.down16_dyn = wd.down16;
                                if (t.mod.function("tf_thor_down_w4a4_sum_dyn")) |ds| {
                                    try ds.allowDynamicShared(w4_dn_dyn_smem);
                                    w4.down_sum_dyn = ds;
                                } else |_| {}
                            }
                        }
                        t.w4a4 = w4;
                    }
                } else |_| {}
            }
            if (t.b36_32 != null or t.b36_64 != null or (t.w4a4 != null and t.w4a4.?.up_dyn != null)) {
                var ctr = try memory.DeviceBuffer.alloc(d, 256);
                errdefer ctr.free();
                try ctr.fill8(0, null);
                t.dyn_ctr = ctr;
            }
        }
        return t;
    }

    pub fn loadParts(d: *const driver_.Driver, sms: usize, parts: usize) !?Thor {
        if (parts != 1 and parts != 2) return error.BadThorParts;
        return loadNamed(d, sms, parts, symbols(parts), smem(16));
    }

    pub fn loadNamed(d: *const driver_.Driver, sms: usize, parts: usize, names: [4][:0]const u8, smem16: u32) !?Thor {
        if (!kernels.available or kernels.thor_experts.len == 0) return null;
        if ((try d.capability(0)) != capability) return null;
        var mod = try Module.load(d, kernels.thor_experts);
        errdefer mod.unload();
        var t: Thor = .{ .mod = mod, .fns = undefined, .sms = sms, .parts = parts, .smem16 = smem16 };
        for (names, &t.fns, 0..) |name, *f, i| {
            f.* = try mod.function(name);
            try f.allowDynamicShared(if (i < 2) smem16 else smem(64));
        }
        return t;
    }

    pub fn unload(t: *Thor) void {
        if (t.dyn_ctr) |*c| c.free();
        t.mod.unload();
    }

    /// The layers it qualifies for: NVFP4 SwiGLU without a clamp, 64-channel gate-up tiles and 128-channel down tiles.
    pub fn takes(l: experts.Layer, epi: experts.Epi) bool {
        if (l.format != .nvfp4 or l.relu2 or l.limit != 0 or epi == .down_bf16) return false;
        return l.width % 64 == 0 and l.dims % 128 == 0 and l.width >= 64;
    }

    pub fn run(t: *const Thor, s: Stream, epi: experts.Epi, in: experts.Rows, l: experts.Layer, p: grouped.Plan, out: u64, items: usize, skip: i32, tile: usize) !void {
        return t.call(s, epi, in, l, p, out, items, skip, tile, false);
    }

    pub fn runY16(t: *const Thor, s: Stream, in: experts.Rows, l: experts.Layer, p: grouped.Plan, out: u64, items: usize, skip: i32, tile: usize) !void {
        if ((tile != 64 or t.y16 == null) and (tile != 32 or t.b36_32 == null)) return error.OptionNotBuilt;
        return t.call(s, .down_f32, in, l, p, out, items, skip, tile, true);
    }

    pub fn takesB36_32(t: *const Thor, l: experts.Layer, n: usize) bool {
        return t.b36_32 != null and t.dyn_ctr != null and t.rows_map != null and n >= b36_min_rows and
            n <= b36_max_rows and takes(l, .up) and l.width <= 512;
    }

    pub fn takesB36_64(t: *const Thor, l: experts.Layer) bool {
        return t.b36_64 != null and t.dyn_ctr != null and t.rows_map != null and takes(l, .up) and l.width <= 512;
    }

    pub fn takesExp(t: *const Thor, l: experts.Layer, n: usize) bool {
        return t.exp != null and t.rows_map != null and n >= exp_min_rows and takes(l, .up) and
            l.dims <= 2048 and l.width <= 512 and l.width % 256 == 0 and l.dims % 128 == 0;
    }

    pub fn takesW4A4(t: *const Thor, l: experts.Layer, n: usize, slots: usize) bool {
        if (t.w4a4 == null or t.rows_map == null or n < w4a4_min_rows or !takes(l, .up)) return false;
        if (l.dims > 2048 or l.width > 512 or l.dims % 256 != 0 or l.width % 256 != 0) return false;
        return w4ScratchBytes(n, n * slots, l.dims, l.width) <= n * slots * l.width * 2;
    }

    pub fn hasW4A4Sum(t: *const Thor) bool {
        return t.w4a4 != null and t.w4a4.?.up_dyn != null and t.w4a4.?.down_sum_dyn != null and t.dyn_ctr != null and t.rows_map != null;
    }

    pub fn runExp(t: *const Thor, s: Stream, epi: experts.Epi, in: experts.Rows, l: experts.Layer, p: grouped.Plan, out: u64, items: usize, skip: i32, y16: bool) !void {
        const exp = t.exp orelse return error.OptionNotBuilt;
        const enc = t.rows_map orelse return error.OptionNotBuilt;
        const gate = epi == .up;
        const nb = (if (gate) l.width else l.dims) / 32;
        const kg = (if (gate) l.dims else l.width) / 32;
        const tiles = if (gate) nb / 2 else nb / 4;
        const per: usize = if (gate) 4 else 8;
        const units = items * ((tiles + per - 1) / per);
        if (units == 0) return;
        var a: launch_.Args = .{};
        a.add(in.x);
        a.add(@as(i32, @intCast(in.stride)));
        a.add(@as(i32, @intCast(if (gate) in.slots else 0)));
        a.add(if (gate) l.up else l.down);
        a.add(if (gate) l.up_scale else l.down_scale);
        a.add(@as(i32, @intCast(kg)));
        a.add(@as(i32, @intCast(nb)));
        a.add(p.items);
        a.add(p.counts);
        a.add(p.members);
        a.add(out);
        a.add(@as(i32, @intCast(if (gate) l.width else l.dims)));
        a.add(@as(f32, 0.0));
        a.add(skip);
        a.add(@as(i32, @intCast(items)));
        a.add(try rowsMap(enc, in.x, in.stride, @as(usize, kg) * 32));
        const grid: u32 = @intCast(@min(units, t.sms));
        const cfg: launch_.Config = .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = exp_threads, .y = 1, .z = 1 }, .shared = if (gate) exp_up_smem else exp_dn_smem };
        const f = if (gate) exp.up else if (y16) exp.down16 else exp.down;
        try launch_.launch(f, cfg, s, &a);
    }

    pub fn runW4A4(t: *const Thor, s: Stream, x_bf16: u64, l: experts.Layer, p: grouped.Plan, moe_act_scratch: u64, out_y: u64, n: usize, slots: usize, items: usize, skip: i32, y16: bool) !void {
        const w4 = t.w4a4 orelse return error.OptionNotBuilt;
        const enc = t.rows_map orelse return error.OptionNotBuilt;
        const use_dyn = w4.up_dyn != null and w4.down_dyn != null and w4.down16_dyn != null and t.dyn_ctr != null;
        const pairs = n * slots;
        const act_q = moe_act_scratch;
        const act_sf = act_q + align256(pairs * (l.width / 2));
        const x_q = act_sf + align256(pairs * (l.width / 16));
        const x_sf = x_q + align256(n * (l.dims / 2));
        const x_invgs = x_sf + align256(n * (l.dims / 16));

        // 1. Per-row dynamic NVFP4 quantization of X [n, dims] -> (x_q, x_sf, x_invgs)
        {
            var qa: launch_.Args = .{};
            qa.add(x_bf16);
            qa.add(@as(i32, @intCast(l.dims)));
            qa.add(@as(i32, @intCast(n)));
            qa.add(@as(i32, @intCast(l.dims)));
            qa.add(x_q);
            qa.add(x_sf);
            qa.add(x_invgs);
            const qgrid: u32 = @intCast((n + 3) / 4);
            try launch_.launch(w4.quant, .{ .grid = .{ .x = qgrid, .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &qa);
        }
        // 2. Native tcgen05 W4A4 UP (W-resident TPU=1, 0-conflict unpack, fused SwiGLU + coalesced NVFP4 out)
        {
            const nb = l.width / 32;
            const kg = l.dims / 32;
            const tiles_up = nb / 2;
            const units = items * tiles_up;
            if (units > 0) {
                var ua: launch_.Args = .{};
                ua.add(x_sf);
                ua.add(x_invgs);
                ua.add(@as(i32, @intCast(l.dims / 16)));
                ua.add(@as(i32, @intCast(slots)));
                ua.add(l.up);
                ua.add(l.up_scale);
                ua.add(@as(i32, @intCast(kg)));
                ua.add(@as(i32, @intCast(nb)));
                ua.add(p.items);
                ua.add(p.counts);
                ua.add(p.members);
                ua.add(act_q);
                ua.add(act_sf);
                ua.add(@as(i32, @intCast(l.width)));
                ua.add(@as(f32, 0.0));
                ua.add(skip);
                ua.add(@as(i32, @intCast(items)));
                ua.add(try rowsMapFp4(enc, x_q, l.dims / 2));
                if (use_dyn) ua.add(t.dyn_ctr.?.ptr);
                const ugrid: u32 = @intCast(@min(units, t.sms));
                const uf = if (use_dyn) w4.up_dyn.? else w4.up;
                try launch_.launch(uf, .{ .grid = .{ .x = ugrid, .y = 1, .z = 1 }, .block = .{ .x = w4_up_threads, .y = 1, .z = 1 }, .shared = w4_up_smem }, s, &ua);
            }
        }
        // 3. Native tcgen05 W4A4 DOWN (TPU=8, double-buffered contiguous B_fp4, Y16 streaming stores)
        {
            const nb = l.dims / 32;
            const kg = l.width / 32;
            const tiles = nb / 4;
            const units = items * ((tiles + 7) / 8);
            if (units > 0) {
                var da: launch_.Args = .{};
                da.add(act_sf);
                da.add(@as(i32, @intCast(l.width / 16)));
                da.add(l.down);
                da.add(l.down_scale);
                da.add(@as(i32, @intCast(kg)));
                da.add(@as(i32, @intCast(nb)));
                da.add(p.items);
                da.add(p.counts);
                da.add(p.members);
                da.add(out_y);
                da.add(@as(i32, @intCast(l.dims)));
                da.add(skip);
                da.add(@as(i32, @intCast(items)));
                da.add(try rowsMapFp4(enc, act_q, l.width / 2));
                if (use_dyn) da.add(t.dyn_ctr.?.ptr);
                const dgrid: u32 = @intCast(@min(units, t.sms));
                const df = if (use_dyn) (if (y16) w4.down16_dyn.? else w4.down_dyn.?) else (if (y16) w4.down16 else w4.down);
                const dsmem = if (use_dyn) w4_dn_dyn_smem else w4_dn_smem;
                try launch_.launch(df, .{ .grid = .{ .x = dgrid, .y = 1, .z = 1 }, .block = .{ .x = w4_dn_threads, .y = 1, .z = 1 }, .shared = dsmem }, s, &da);
            }
        }
    }

    /// Native sm_110a W4A4 routed MoE with 100%-coalesced fused weighted red.global.add.f32 into zeroed `out_sum` [n, dims] FP32.
    pub fn runW4A4Sum(t: *const Thor, s: Stream, x_bf16: u64, l: experts.Layer, p: grouped.Plan, moe_act_scratch: u64, wts: u64, out_sum: u64, n: usize, slots: usize, items: usize, skip: i32) !void {
        const w4 = t.w4a4 orelse return error.OptionNotBuilt;
        const enc = t.rows_map orelse return error.OptionNotBuilt;
        const uf = w4.up_dyn orelse return error.OptionNotBuilt;
        const df = w4.down_sum_dyn orelse return error.OptionNotBuilt;
        const ctr = t.dyn_ctr orelse return error.OptionNotBuilt;
        const pairs = n * slots;
        const act_q = moe_act_scratch;
        const act_sf = act_q + align256(pairs * (l.width / 2));
        const x_q = act_sf + align256(pairs * (l.width / 16));
        const x_sf = x_q + align256(n * (l.dims / 2));
        const x_invgs = x_sf + align256(n * (l.dims / 16));

        // 1. Per-row dynamic NVFP4 quantization of X [n, dims] -> (x_q, x_sf, x_invgs)
        {
            var qa: launch_.Args = .{};
            qa.add(x_bf16);
            qa.add(@as(i32, @intCast(l.dims)));
            qa.add(@as(i32, @intCast(n)));
            qa.add(@as(i32, @intCast(l.dims)));
            qa.add(x_q);
            qa.add(x_sf);
            qa.add(x_invgs);
            const qgrid: u32 = @intCast((n + 3) / 4);
            try launch_.launch(w4.quant, .{ .grid = .{ .x = qgrid, .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &qa);
        }
        // 2. Native tcgen05 W4A4 UP (W-resident TPU=1, 0-conflict unpack, coalesced NVFP4 out)
        {
            const nb = l.width / 32;
            const kg = l.dims / 32;
            const tiles_up = nb / 2;
            const units = items * tiles_up;
            if (units > 0) {
                var ua: launch_.Args = .{};
                ua.add(x_sf);
                ua.add(x_invgs);
                ua.add(@as(i32, @intCast(l.dims / 16)));
                ua.add(@as(i32, @intCast(slots)));
                ua.add(l.up);
                ua.add(l.up_scale);
                ua.add(@as(i32, @intCast(kg)));
                ua.add(@as(i32, @intCast(nb)));
                ua.add(p.items);
                ua.add(p.counts);
                ua.add(p.members);
                ua.add(act_q);
                ua.add(act_sf);
                ua.add(@as(i32, @intCast(l.width)));
                ua.add(@as(f32, 0.0));
                ua.add(skip);
                ua.add(@as(i32, @intCast(items)));
                ua.add(try rowsMapFp4(enc, x_q, l.dims / 2));
                ua.add(ctr.ptr);
                const ugrid: u32 = @intCast(@min(units, t.sms));
                try launch_.launch(uf, .{ .grid = .{ .x = ugrid, .y = 1, .z = 1 }, .block = .{ .x = w4_up_threads, .y = 1, .z = 1 }, .shared = w4_up_smem }, s, &ua);
            }
        }
        // 3. Native tcgen05 W4A4 DOWN with 100%-coalesced fused weighted red.global.add.f32 into out_sum [n, dims]
        {
            const nb = l.dims / 32;
            const kg = l.width / 32;
            const tiles = nb / 4;
            const tile_bytes = @max(n, 1) * 512;
            const auto_tpu: usize = if (n > 4096) 1 else if (tile_bytes * 8 <= (28 << 20)) 8 else if (tile_bytes * 4 <= (32 << 20)) 4 else if (tile_bytes * 2 <= (32 << 20)) 2 else 1;
            const tpu_eff: usize = @min(tiles, if (t.w4_sum_tpu > 0) @as(usize, @intCast(t.w4_sum_tpu)) else auto_tpu);
            const tpu_arg: i32 = if (t.w4_sum_tpu > 0) t.w4_sum_tpu else if (n > 4096) 1 else 0;
            const units = items * ((tiles + tpu_eff - 1) / tpu_eff);
            if (units > 0) {
                var da: launch_.Args = .{};
                da.add(act_sf);
                da.add(@as(i32, @intCast(l.width / 16)));
                da.add(l.down);
                da.add(l.down_scale);
                da.add(@as(i32, @intCast(kg)));
                da.add(@as(i32, @intCast(nb)));
                da.add(p.items);
                da.add(p.counts);
                da.add(p.members);
                da.add(wts);
                da.add(@as(i32, @intCast(slots)));
                da.add(out_sum);
                da.add(@as(i32, @intCast(n)));
                da.add(@as(i32, @intCast(l.dims)));
                da.add(skip);
                da.add(@as(i32, @intCast(items)));
                da.add(try rowsMapFp4Box128(enc, act_q, l.width / 2, pairs));
                da.add(ctr.ptr);
                da.add(tpu_arg);
                const dgrid: u32 = @intCast(@min(units, t.sms));
                try launch_.launch(df, .{ .grid = .{ .x = dgrid, .y = 1, .z = 1 }, .block = .{ .x = w4_dn_threads, .y = 1, .z = 1 }, .shared = w4_dn_dyn_smem }, s, &da);
            }
        }
    }

    fn call(t: *const Thor, s: Stream, epi: experts.Epi, in: experts.Rows, l: experts.Layer, p: grouped.Plan, out: u64, items: usize, skip: i32, tile: usize, y16: bool) !void {
        if (!takes(l, epi)) return error.OptionNotBuilt;
        const gate = epi == .up;
        const nb = (if (gate) l.width else l.dims) / 32;
        const kg = (if (gate) l.dims else l.width) / 32;
        const tiles = if (gate) nb / 2 else nb / 4;
        const one = t.oneTile(tile, items);
        const use_b36_32 = tile == 32;
        const use_b36_64 = tile == 64 and one and t.takesB36_64(l);
        if (use_b36_32 and (t.b36_32 == null or t.dyn_ctr == null or t.rows_map == null or l.width > 512)) return error.OptionNotBuilt;
        const wide: usize = switch (tile) {
            16 => 0,
            32, 64 => 2,
            else => return error.UnsupportedTile,
        };
        const per = if (tile == 64 and !one) t.tiles64 else 1;
        const units = items * ((tiles + per - 1) / per);
        if (units == 0) return;
        var a: launch_.Args = .{};
        a.add(in.x);
        a.add(@as(i32, @intCast(in.stride)));
        a.add(@as(i32, @intCast(if (gate) in.slots else 0)));
        a.add(if (gate) l.up else l.down);
        a.add(if (gate) l.up_scale else l.down_scale);
        a.add(@as(i32, @intCast(kg)));
        a.add(@as(i32, @intCast(nb)));
        a.add(p.items);
        a.add(p.counts);
        a.add(p.members);
        a.add(out);
        a.add(@as(i32, @intCast(if (gate) l.width else l.dims)));
        a.add(@as(f32, 0.0));
        a.add(skip);
        a.add(@as(i32, @intCast(items)));
        if (use_b36_32 or use_b36_64) {
            const b36 = (if (use_b36_32) t.b36_32 else t.b36_64).?;
            a.add(try rowsMap(t.rows_map.?, in.x, in.stride, @as(usize, kg) * 32));
            a.add(t.dyn_ctr.?.ptr);
            const grid: u32 = @intCast(@min(units, t.sms));
            const shared = if (use_b36_32) (if (gate) b36_up32_smem else b36_dn32_smem) else b36_64_smem;
            const block_t: u32 = if (use_b36_32) b36_32_threads else b36_64_threads;
            const f = if (gate) b36.up else if (y16) b36.down16 else b36.down;
            return launch_.launch(f, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = block_t, .y = 1, .z = 1 }, .shared = shared }, s, &a);
        }
        if (tile == 64) if (t.rows_map) |enc| a.add(try rowsMap(enc, in.x, in.stride, @as(usize, kg) * 32));
        const grid: u32 = @intCast(@min(units, t.sms));
        const shared = if (tile == 16) t.smem16 else if (one) smem(64) else t.smem64;
        const cfg: launch_.Config = .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = threads, .y = 1, .z = 1 }, .shared = shared };
        const f = if (y16) t.y16.?[@intFromBool(!one)] else if (one) t.one.?[@intFromBool(!gate)] else t.fns[wide + @intFromBool(!gate)];
        try launch_.launch(f, cfg, s, &a);
    }
};

test "D parts: 1 or 2, the default when unset" {
    try std.testing.expectEqual(@as(usize, 1), try Thor.partsFrom(null));
    try std.testing.expectEqual(@as(usize, 1), try Thor.partsFrom("1"));
    try std.testing.expectEqual(@as(usize, 2), try Thor.partsFrom("2"));
    try std.testing.expectError(error.BadThorParts, Thor.partsFrom("4"));
}

test "variants: mek unless set, every name known" {
    try std.testing.expectEqual(Thor.Variant.mek, try Thor.variantFrom(null));
    try std.testing.expectEqual(Thor.Variant.mea, try Thor.variantFrom("mea"));
    try std.testing.expectEqual(Thor.Variant.me, try Thor.variantFrom("me"));
    try std.testing.expectEqual(Thor.Variant.base, try Thor.variantFrom("base"));
    try std.testing.expectEqual(Thor.Variant.gm, try Thor.variantFrom("gm"));
    try std.testing.expectError(error.BadThorVariant, Thor.variantFrom("fast"));
    try std.testing.expectEqual(@as(u32, 212992), Thor.variantSmem16(.gm));
    try std.testing.expectEqualStrings("tf_thor_up64_p1_x", Thor.variantSymbols(.m)[2]);
    try std.testing.expectEqualStrings("tf_thor_down64_p1_ea", Thor.variantSymbols(.mea)[3]);
    try std.testing.expectEqualStrings("tf_thor_up16_p1_me", Thor.variantSymbols(.mea)[0]);
    try std.testing.expect(Thor.variantTma(.mea) and !Thor.variantTma(.me));
    try std.testing.expectEqual(Thor.Variant.meb, try Thor.variantFrom("meb"));
    try std.testing.expectEqualStrings("tf_thor_up64_p1_eb", Thor.variantSymbols(.meb)[2]);
    try std.testing.expectEqualStrings("tf_thor_down64_p1_eb", Thor.variantSymbols(.meb)[3]);
    try std.testing.expectEqualStrings("tf_thor_down16_p1_me", Thor.variantSymbols(.meb)[1]);
    try std.testing.expect(Thor.variantTma(.meb) and Thor.variantTwo(.meb) and !Thor.variantTwo(.mea));
    try std.testing.expectEqual(Thor.Variant.mek, try Thor.variantFrom("mek"));
    try std.testing.expectEqualStrings("tf_thor_up64_p1_ek", Thor.variantSymbols(.mek)[2]);
    try std.testing.expectEqualStrings("tf_thor_down16_p1_me", Thor.variantSymbols(.mek)[1]);
    try std.testing.expectEqualStrings("tf_thor_down64_p1_eb", Thor.variantSymbols(.mek)[3]);
    try std.testing.expect(Thor.variantTma(.mek) and Thor.variantTwo(.mek));
    try std.testing.expectEqualStrings("tf_thor_down64_p1_eb16", Thor.y16Symbols(.mek, .lanes).?[1]);
    try std.testing.expectEqualStrings("tf_thor_down64_p1_ea16", Thor.y16Symbols(.meb, .lanes).?[0]);
    try std.testing.expectEqualStrings("tf_thor_down64_p1_eb16p", Thor.y16Symbols(.mek, .pairs).?[1]);
    try std.testing.expectEqualStrings("tf_thor_down64_p1_ea16p", Thor.y16Symbols(.meb, .pairs).?[0]);
    try std.testing.expect(Thor.y16Symbols(.me, .pairs) == null and Thor.y16Symbols(.base, .lanes) == null);
    try std.testing.expectEqual(Thor.Y16Store.pairs, try Thor.y16StoreFrom(null));
    try std.testing.expectEqual(Thor.Y16Store.lanes, try Thor.y16StoreFrom("lanes"));
    try std.testing.expectError(error.BadThorY16Store, Thor.y16StoreFrom("wide"));
    try std.testing.expectEqual(@as(u32, 6 * (2 * 9216 + 16384)), Thor.smemTwo());
    try std.testing.expect(Thor.smemTwo() <= 232448 - 1024);
    try std.testing.expectEqual(@as(usize, 128), @sizeOf(Thor.TensorMap));
    try std.testing.expectEqual(@as(usize, 128), @alignOf(Thor.TensorMap));
    try std.testing.expectEqual(Thor.EkStore.pairs, try Thor.ekStoreFrom(null));
    try std.testing.expectEqual(Thor.EkStore.cols, try Thor.ekStoreFrom("cols"));
    try std.testing.expectError(error.BadThorEkStore, Thor.ekStoreFrom("lanes"));
    try std.testing.expectEqualStrings("tf_thor_up64_p1_ekp", Thor.ekSymbol(.mek, .pairs).?);
    try std.testing.expectEqualStrings("tf_thor_up64_p1_ek", Thor.ekSymbol(.mek, .cols).?);
    try std.testing.expect(Thor.ekSymbol(.meb, .pairs) == null);
}

test "meb's prompt calls: two tiles a unit from 2,048 rows, mea's one-tile entries below" {
    try std.testing.expectEqual(@as(usize, 2048), try Thor.twoRowsFrom(null));
    try std.testing.expectEqual(@as(usize, 0), try Thor.twoRowsFrom("0"));
    try std.testing.expectEqual(@as(usize, 4096), try Thor.twoRowsFrom("4096"));
    try std.testing.expectError(error.BadThorTwoRows, Thor.twoRowsFrom("many"));
    var t: Thor = .{ .mod = undefined, .fns = undefined, .sms = 20, .parts = 1, .tiles64 = 2, .two_items = Thor.twoItems(2048, 11, 513) };
    t.one = @as([2]Function, undefined);
    for ([_]usize{ 2048, 2049, 4096, 7680, 8192 }) |n| try std.testing.expect(!t.oneTile(64, grouped.maxItems(n * 11, 513, 64)));
    for ([_]usize{ 64, 128, 512, 1536, 2047 }) |n| try std.testing.expect(t.oneTile(64, grouped.maxItems(n * 11, 513, 64)));
    try std.testing.expect(!t.oneTile(16, grouped.maxItems(6 * 11, 513, 16)));
    t.two_items = Thor.twoItems(0, 11, 513);
    try std.testing.expect(!t.oneTile(64, grouped.maxItems(64 * 11, 513, 64)));
    t.two_items = Thor.twoItems(2048, 11, 513);
    t.one = null;
    try std.testing.expect(!t.oneTile(64, grouped.maxItems(512 * 11, 513, 64)));
}

test "the switch reads off only from its off words" {
    try std.testing.expect(Thor.enabled(null));
    try std.testing.expect(Thor.enabled("1"));
    try std.testing.expect(!Thor.enabled("0"));
    try std.testing.expect(!Thor.enabled("OFF"));
    try std.testing.expect(!Thor.enabled("no"));
}

test "qualified layers: NVFP4 SwiGLU without a clamp on whole tiles" {
    const base: experts.Layer = .{ .format = .nvfp4, .up = 1, .down = 2, .width = 640, .dims = 2560, .experts = 512 };
    try std.testing.expect(Thor.takes(base, .up));
    try std.testing.expect(Thor.takes(base, .down_f32));
    try std.testing.expect(!Thor.takes(base, .down_bf16));
    var clamp = base;
    clamp.limit = 7;
    try std.testing.expect(!Thor.takes(clamp, .up));
    var relu = base;
    relu.relu2 = true;
    try std.testing.expect(!Thor.takes(relu, .up));
    var odd = base;
    odd.width = 160;
    try std.testing.expect(!Thor.takes(odd, .up));
    try std.testing.expectEqual(@as(u32, 10 * (9216 + 4096)), Thor.smem(16));
    try std.testing.expectEqual(@as(u32, 7 * (9216 + 16384)), Thor.smem(64));
}

test "b36 high-batch kernels: shared limits and row/width gating" {
    try std.testing.expect(Thor.b36_up32_smem <= 232448 - 1024);
    try std.testing.expect(Thor.b36_dn32_smem <= 232448 - 1024);
    try std.testing.expect(Thor.b36_64_smem <= 232448 - 1024);
    try std.testing.expect(Thor.w4_up_smem == 227328 and Thor.w4_up_smem <= 232448 - 4096);
    try std.testing.expect(Thor.w4_dn_dyn_smem <= 232448 - 4096);
    var t: Thor = .{ .mod = undefined, .fns = undefined, .sms = 20, .parts = 1 };
    const layer: experts.Layer = .{ .format = .nvfp4, .up = 1, .down = 2, .width = 512, .dims = 2048, .experts = 256 };
    try std.testing.expect(!t.takesB36_32(layer, 64));
    try std.testing.expect(!t.hasW4A4Sum());
    try std.testing.expectEqual(@as(usize, 768), t.w4_tile);
    t.b36_32 = @as(Thor.B36, undefined);
    t.b36_64 = @as(Thor.B36, undefined);
    t.dyn_ctr = @as(memory.DeviceBuffer, undefined);
    t.rows_map = undefined;
    t.w4a4 = .{
        .quant = undefined,
        .up = undefined,
        .down = undefined,
        .down16 = undefined,
        .up_dyn = @as(Function, undefined),
        .down_sum_dyn = @as(Function, undefined),
    };
    try std.testing.expect(t.hasW4A4Sum());
    try std.testing.expect(!t.takesB36_32(layer, 16));
    try std.testing.expect(!t.takesB36_32(layer, 31));
    for ([_]usize{ 32, 64, 128, 256 }) |n| try std.testing.expect(t.takesB36_32(layer, n));
    try std.testing.expect(!t.takesB36_32(layer, 257));
    try std.testing.expect(t.takesB36_64(layer));
    var wide = layer;
    wide.width = 640;
    try std.testing.expect(!t.takesB36_32(wide, 64));
    try std.testing.expect(!t.takesB36_64(wide));
}
