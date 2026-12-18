// ! One-shot TP mailbox transport over pinned host or IPC device inboxes (2 to 8 ranks).
const std = @import("std");
const abi = @import("mailbox_abi.zig");
const cuda = abi.cuda;
const bootstrap = abi.bootstrap;
const sock = abi.sock;
const collective = abi.collective;
const config = abi.config;
const layout = abi.layout;
const log = abi.log;
const Bootstrap = abi.Bootstrap;
const DevicePtr = abi.DevicePtr;
const threads = abi.threads;
const ctrl_abort = abi.ctrl_abort;
const ctrl_rank = abi.ctrl_rank;
const DType = abi.DType;
const Error = abi.Error;
const Layout = abi.Layout;
const Mode = abi.Mode;
const Rows = abi.Rows;
const MailArgs = abi.MailArgs;
const MailMoeArgs = abi.MailMoeArgs;
const MailMoeWbArgs = abi.MailMoeWbArgs;
const MailArgsN = abi.MailArgsN;
const Places = abi.Places;
const pairArgs = abi.pairArgs;
const llArgs = abi.llArgs;
const ceArgs = abi.ceArgs;
const CeFns = abi.CeFns;
const tableArgs = abi.tableArgs;
const Region = abi.Region;
const Direct = abi.Direct;
const Parts = abi.Parts;
pub const max_blocks = abi.max_blocks;
pub const max_world = abi.max_world;
pub const Inbox = abi.Inbox;
pub const HostRegister = abi.HostRegister;
pub const blocksFor = abi.blocksFor;
pub const Peers = abi.Peers;
pub const possible = abi.possible;
pub const Options = abi.Options;

pub const Mailbox = struct {
    d: *const cuda.Driver,
    me: u32,
    world: u32,
    lay: Layout,
    slot_bytes: usize,
    timeout_ns: u64,
    region: Region,
    places: Places,
    /// Device inboxes, when they passed the probe; null: the region holds every inbox.
    direct: ?Direct = null,
    hr: HostRegister,
    state: cuda.DeviceBuffer,
    module: cuda.Module,
    func: cuda.Function,
    /// Optional fused masked MoE slot sum + 2-rank FP32 sum (`tp_mailbox_moe_sum`, null on older fatbins or world > 2).
    moe_sum_fn: ?cuda.Function = null,
    /// Optional fused masked MoE slot sum + 2-rank all-reduce + HC writeback (`tp_mailbox_moe_wb`).
    moe_wb_fn: ?cuda.Function = null,
    /// Optional lossless BF16 packed kGatherRows (`tp_mailbox_gather_ep32`, 2 ranks, row_bytes % 1024 == 0).
    gather_ep32_fn: ?cuda.Function = null,
    /// Optional Q16 packer (`tp_ce_pack_q16`, 2 ranks, 256-col slices -> 528 B/slice) for CE/flag `sumQ16`.
    pack_q16_fn: ?cuda.Function = null,
    /// Optional fused masked MoE slot sum + vectorized Q16 packer (`tp_ce_moe_pack_q16_fast`).
    moe_pack_q16_fn: ?cuda.Function = null,
    /// The LL kernel, for two ranks' small calls (null: an image without it, more ranks, or ll_max_bytes 0).
    ll: ?cuda.Function,
    /// The copy-engine kernels, for two ranks' large calls (null: an image without them, more ranks, or ce_min_bytes...
    ce: ?CeFns,
    /// Two-rank calls of at least this many bytes take the copy engines (0 with `ce` null).
    ce_min: usize,
    /// The image takes gatherRows, pick and launches past a slot (it exports tp_mailbox_rows_abi).
    rows: bool,
    /// Calls of at least `ce_min` bytes take the copy engines only while this is set (setCopyEngineScope): the copy...
    ce_scope: bool = false,
    ce_parity: u1 = 0,
    aborted: std.atomic.Value(bool) = .init(false),

    /// Every rank calls it after the bootstrap (2 to `max_world` ranks, one host); `image` is mailbox.cu's fatbin.
    pub fn init(d: *const cuda.Driver, b: *Bootstrap, image: []const u8, opts: Options) !Mailbox {
        return initWith(d, Peers.ofBootstrap(b), image, opts);
    }

    /// Every rank calls it with the same options, reaching the others through `peers`.
    pub fn initWith(d: *const cuda.Driver, peers: Peers, image: []const u8, requested: Options) !Mailbox {
        var opts = requested;
        if (try cuda.peer_fabric_policy.forceHost()) opts.inbox = .host;
        if (image.len == 0) return error.NoKernel;
        var hr = try HostRegister.open();
        errdefer hr.lib.close();
        var state = try cuda.DeviceBuffer.alloc(d, 32);
        errdefer state.free();
        try state.fill8(0, null);
        var module = try cuda.Module.load(d, image);
        errdefer module.unload();
        // an image built before the N-rank kernel still serves two ranks
        const func = try module.function(if (peers.world == 2) "tp_mailbox" else "tp_mailbox_n");
        const moe_sum_fn: ?cuda.Function = if (peers.world == 2) module.function("tp_mailbox_moe_sum") catch null else null;
        const moe_wb_fn: ?cuda.Function = if (peers.world == 2) module.function("tp_mailbox_moe_wb") catch null else null;
        const gather_ep32_fn: ?cuda.Function = if (peers.world == 2) module.function("tp_mailbox_gather_ep32") catch null else null;
        const pack_q16_fn: ?cuda.Function = if (peers.world == 2) module.function("tp_ce_pack_q16") catch null else null;
        const moe_pack_q16_fn: ?cuda.Function = if (peers.world == 2) module.function("tp_ce_moe_pack_q16_fast") catch null else null;
        const rows = if (module.function("tp_mailbox_rows_abi")) |_| true else |_| false;
        const ll: ?cuda.Function = if (peers.world != 2 or opts.ll_max_bytes == 0) null else module.function("tp_mailbox_ll") catch null;
        const ll_max: usize = if (ll != null) opts.ll_max_bytes else 0;
        const ce: ?CeFns = if (peers.world != 2 or opts.ce_min_bytes == 0) null else CeFns.load(&module);
        const ce_min: usize = if (ce != null) opts.ce_min_bytes else 0;
        const lay = try Layout.initFull(peers.world, opts.max_bytes, ll_max, ce != null);
        // the inboxes' layout (slot size, LL and CE slots or not) and the inbox kind must be every rank's
        var agreed: [26]u8 = undefined;
        agreed[0] = @backingInt(opts.inbox);
        agreed[1] = @intFromBool(opts.plant_probe_fault);
        std.mem.writeInt(u64, agreed[2..10], ll_max, .little);
        std.mem.writeInt(u64, agreed[10..18], ce_min, .little);
        std.mem.writeInt(u64, agreed[18..26], lay.slot_bytes, .little);
        try peers.same(&agreed, "TF_TP_INBOX, TF_TP_MAILBOX_LL_KB, TF_TP_MAILBOX_CE_KB, slot size or the mailbox image");
        var m: Mailbox = .{ .d = d, .me = peers.rank, .world = peers.world, .lay = lay, .slot_bytes = lay.slot_bytes, .timeout_ns = opts.timeout_ns, .region = undefined, .places = undefined, .hr = hr, .state = state, .module = module, .func = func, .moe_sum_fn = moe_sum_fn, .moe_wb_fn = moe_wb_fn, .gather_ep32_fn = gather_ep32_fn, .pack_q16_fn = pack_q16_fn, .moe_pack_q16_fn = moe_pack_q16_fn, .ll = ll, .ce = ce, .ce_min = ce_min, .rows = rows };
        if (opts.inbox != .host) {
            if (try m.openDirect(peers, opts)) {
                errdefer m.closeDirect();
                try @import("mailbox_peer_probe.zig").verify(&m, peers);
                try peers.same("ready", "mailbox setup");
                return m;
            }
            if (opts.inbox == .device) return error.DirectWritesFailed;
        }
        m.region = try Region.map(d, &hr, peers, lay.len());
        errdefer m.region.unmap(&hr);
        m.places = Places.region(lay, m.region.dev);
        try @import("mailbox_peer_probe.zig").verify(&m, peers);
        try peers.same("ready", "mailbox setup");
        return m;
    }

    /// Device inboxes and a control-only region, kept only when every rank's probe passed. False (logged, every rank...
    fn openDirect(m: *Mailbox, peers: Peers, opts: Options) !bool {
        var x = Direct.open(m.d, peers, m.lay) catch |e| {
            log.warn("tp mailbox: rank {d}: its card-memory inbox did not open ({t})", .{ m.me, e });
            _ = try peers.every(false);
            return m.directRefused("an inbox did not open (CUDA IPC or peer access refused)");
        };
        if (!try peers.every(true)) {
            x.close(m.d, m.me);
            return m.directRefused("an inbox did not open (CUDA IPC or peer access refused)");
        }
        m.region = Region.map(m.d, &m.hr, peers, layout.ctrl_bytes) catch |e| {
            x.close(m.d, m.me);
            return e;
        };
        m.places = x.places(m.region.dev, m.world, m.me);
        m.direct = x;
        const ok = @import("mailbox_peer_probe.zig").legacy(m, opts, Mailbox.probe) catch |e| blk: {
            log.warn("tp mailbox: rank {d}: the direct-write probe could not run ({t})", .{ m.me, e });
            break :blk false;
        };
        if (try peers.every(ok)) {
            log.info("tp mailbox: rank {d} of {d}: inboxes in card memory ({d} KiB a slot), direct writes checked byte for byte at every probe size", .{ m.me, m.world, m.slot_bytes / 1024 });
            return true;
        }
        m.closeDirect();
        // the probe's failed waits poisoned this rank's state: the host inboxes start from a clean epoch
        try m.state.fill8(0, null);
        return m.directRefused("the probe's patterns did not arrive intact on every rank");
    }

    fn directRefused(m: *const Mailbox, why: []const u8) bool {
        log.err("tp mailbox: rank {d} of {d}: DIRECT CARD-TO-CARD WRITES REFUSED: {s}; every rank uses host-memory inboxes (TF_TP_INBOX=host, slower)", .{ m.me, m.world, why });
        return false;
    }

    fn closeDirect(m: *Mailbox) void {
        if (m.direct) |*x| {
            _ = m.d.api.cuCtxSynchronize(); // no launch may still write a peer's inbox
            x.close(m.d, m.me);
            m.region.unmap(&m.hr);
            m.direct = null;
        }
    }

    pub fn deinit(m: *Mailbox) void {
        m.module.unload();
        m.state.free();
        if (m.direct != null) m.closeDirect() else m.region.unmap(&m.hr);
        m.hr.lib.close();
    }

    /// Whether two-rank prompt-size calls go through the copy engines (the image has them and TF_TP_MAILBOX_CE_KB is...
    pub fn copyEngine(m: *const Mailbox) bool {
        return m.ce != null;
    }

    /// The copy-engine exchange for calls from `ce_min` bytes on while `on` (a prompt pass whose exchanges overlap o...
    pub fn setCopyEngineScope(m: *Mailbox, on: bool) void {
        m.ce_scope = on;
    }

    /// Whether the inboxes are in card memory (the probe passed on every rank).
    pub fn isDirect(m: *const Mailbox) bool {
        return m.direct != null;
    }

    fn ctrlWord(m: *const Mailbox, i: usize) *std.atomic.Value(u32) {
        return @ptrCast(@alignCast(m.region.mem[4 * i ..].ptr));
    }

    /// Whether `n` bytes a rank fit one slot (one launch).
    pub fn fits(m: *const Mailbox, n: usize) bool {
        return n <= m.slot_bytes;
    }

    /// One call through the copy engines (with 2-slot ping-pong and full-SM fast consume).
    fn launchCe(m: *Mailbox, mode: Mode, in: DevicePtr, out: DevicePtr, n: usize, rows: Rows, stream: collective.Stream) Error!void {
        return abi.launchCe(m.d, m.ce.?, m.lay, m.places, m.me, m.state.ptr, m.timeout_ns, m.slot_bytes, &m.ce_parity, mode, in, out, n, rows, stream);
    }

    fn launch(m: *Mailbox, mode: Mode, in: DevicePtr, out: DevicePtr, n: usize, rows: Rows, stream: collective.Stream) Error!void {
        if (m.aborted.load(.acquire)) return error.Aborted;
        if (n > m.slot_bytes) return error.Unsupported;
        if (n == 0) return;
        var two: MailArgs = undefined;
        var many: MailArgsN = undefined;
        var params = [1]?*anyopaque{undefined};
        var func = m.func;
        var grid = blocksFor(n);
        if (m.world == 2 and m.ce != null and m.ce_scope and n >= m.ce_min) return m.launchCe(mode, in, out, n, rows, stream);
        if (m.world == 2) {
            two = pairArgs(m.lay, m.places, m.me);
            if (llTakes(m.ll != null, m.lay, mode, n, rows, in, out)) {
                // the LL slots instead of the data slots; no flags
                llArgs(&two, m.lay, m.places, m.me);
                func = m.ll.?;
                grid = blocksFor(2 * n);
            }
            two.in = in;
            two.out = out;
            two.state = m.state.ptr;
            two.nbytes = n;
            two.timeout_ns = m.timeout_ns;
            two.mode = @backingInt(mode);
            two.row_bytes = rows.row_bytes;
            two.out_pitch = rows.pitch;
            two.rank_stride = rows.rank_stride;
            params[0] = @ptrCast(&two);
        } else {
            many = tableArgs(m.lay, m.places, m.me);
            many.in = in;
            many.out = out;
            many.state = m.state.ptr;
            many.nbytes = n;
            many.timeout_ns = m.timeout_ns;
            many.mode = @backingInt(mode);
            many.row_bytes = rows.row_bytes;
            many.out_pitch = rows.pitch;
            many.rank_stride = rows.rank_stride;
            params[0] = @ptrCast(&many);
        }
        const r = m.d.api.cuLaunchKernel(func.handle, grid, 1, 1, threads, 1, 1, 0, stream, &params, null);
        m.d.check(r, "cuLaunchKernel tp_mailbox") catch return error.BackendFailed;
    }

    /// Whether a two-rank call of `n` bytes a rank goes to the LL kernel: it fits an LL slot and moves whole 8-byte...
    pub fn llTakes(has_ll: bool, lay: Layout, mode: Mode, n: usize, rows: Rows, in: DevicePtr, out: DevicePtr) bool {
        if (!has_ll or mode == .sum_q16 or lay.ll_bytes == 0 or 2 * n > lay.ll_bytes or n % 8 != 0 or in % 8 != 0 or out % 8 != 0) return false;
        return mode != .gather_rows or (rows.row_bytes % 8 == 0 and rows.pitch % 8 == 0 and rows.rank_stride % 8 == 0);
    }

    /// Every rank's `n` bytes into `r` in rank order (world * n there). Past a slot it needs an image with the row g...
    pub fn allGatherBytes(m: *Mailbox, s: DevicePtr, r: DevicePtr, n: usize, stream: collective.Stream) Error!void {
        if (n <= m.slot_bytes) return m.launch(.gather, s, r, n, .{}, stream);
        if (!m.rows) return error.Unsupported;
        var it: Parts = .{ .total = n, .unit = 1, .slot = m.slot_bytes };
        while (it.next()) |p| try m.launch(.gather_rows, s + p.at, r + p.at, p.len, .{ .row_bytes = p.len, .pitch = p.len, .rank_stride = n }, stream);
    }

    /// Rows into columns: rank q's `rows` x `row_bytes` at `src` land at byte column q * row_bytes of every rank's `...
    pub fn gatherRows(m: *Mailbox, dst: DevicePtr, src: DevicePtr, rows: usize, row_bytes: usize, stream: collective.Stream) Error!void {
        if (!m.rows or row_bytes == 0 or row_bytes > m.slot_bytes) return error.Unsupported;
        const wide = m.world * row_bytes;
        if (src < dst + rows * wide and dst < src + rows * row_bytes) return error.Invalid;
        var it: Parts = .{ .total = rows * row_bytes, .unit = row_bytes, .slot = m.slot_bytes };
        while (it.next()) |p| try m.launch(.gather_rows, src + p.at, dst + p.at / row_bytes * wide, p.len, .{ .row_bytes = row_bytes, .pitch = wide, .rank_stride = row_bytes }, stream);
    }

    /// The peer's `n` bytes into `r`: two ranks only (above two, a pair exchange leaves the other ranks' epochs behi...
    pub fn exchangeBytes(m: *Mailbox, s: DevicePtr, r: DevicePtr, n: usize, stream: collective.Stream) Error!void {
        if (!m.exchanges()) return error.Unsupported;
        var it: Parts = .{ .total = n, .unit = 1, .slot = m.slot_bytes };
        while (it.next()) |p| try m.launch(.exchange, s + p.at, r + p.at, p.len, .{}, stream);
    }

    /// Whether `exchangeBytes` is served (two ranks); the hybrid route sends the rest to NCCL.
    pub fn exchanges(m: *const Mailbox) bool {
        return m.world == 2;
    }

    /// Sums only, f32 or bf16 (what the model's partials are), every rank's shard added in rank order in fp32 and ro...
    pub fn sum(m: *Mailbox, s: DevicePtr, r: DevicePtr, count: usize, t: DType, stream: collective.Stream) Error!void {
        const mode: Mode = switch (t) {
            .f32 => .sum_f32,
            .bf16 => .sum_bf16,
            else => return error.Unsupported,
        };
        const n = count * t.size();
        var it: Parts = .{ .total = n, .unit = 16, .slot = m.slot_bytes };
        while (it.next()) |p| try m.launch(mode, s + p.at, r + p.at, p.len, .{}, stream);
    }

    /// Whether `sumQ16` can run for `count` FP32 values (2 ranks, 256-col slices -> 528 B/slice).
    pub fn canSumQ16(m: *const Mailbox, count: usize) bool {
        return m.world == 2 and m.pack_q16_fn != null and count > 0 and count % 256 == 0 and m.slot_bytes >= 528;
    }

    /// Two-rank FP32 all-reduce over per-256-col block-scaled int16 (528 B/slice = 48.4% fewer PCIe bytes). Packs `i...
    pub fn sumQ16(m: *Mailbox, in_f32: DevicePtr, out_f32: DevicePtr, q16_scratch: DevicePtr, count: usize, stream: collective.Stream) Error!void {
        if (m.aborted.load(.acquire)) return error.Aborted;
        const pack_fn = m.pack_q16_fn orelse return error.Unsupported;
        if (!m.canSumQ16(count)) return error.Unsupported;
        const n_slices: u64 = count / 256;
        const q16_bytes: usize = @intCast(n_slices * 528);
        const f32_bytes: usize = count * 4;
        if ((q16_scratch < in_f32 + f32_bytes and in_f32 < q16_scratch + q16_bytes) or
            (q16_scratch < out_f32 + f32_bytes and out_f32 < q16_scratch + q16_bytes)) return error.Invalid;
        var p_in = in_f32;
        var p_out = q16_scratch;
        var p_ns = n_slices;
        var params = [3]?*anyopaque{ @ptrCast(&p_in), @ptrCast(&p_out), @ptrCast(&p_ns) };
        const pack_grid: u32 = @intCast(@min(@as(u64, 256), (n_slices + 1) / 2));
        const r = m.d.api.cuLaunchKernel(pack_fn.handle, pack_grid, 1, 1, threads, 1, 1, 0, stream, &params, null);
        m.d.check(r, "cuLaunchKernel tp_ce_pack_q16") catch return error.BackendFailed;
        var it: Parts = .{ .total = q16_bytes, .unit = 528, .slot = m.slot_bytes };
        while (it.next()) |p| try m.launch(.sum_q16, q16_scratch + p.at, out_f32 + (p.at / 528) * 1024, p.len, .{}, stream);
    }

    pub fn canPackMoeQ16(m: *const Mailbox, rows: usize, dims: usize) bool {
        return m.world == 2 and m.moe_pack_q16_fn != null and rows > 0 and dims > 0 and dims % 256 == 0 and m.slot_bytes >= 528;
    }

    pub fn packMoeQ16(m: *Mailbox, y: DevicePtr, wts: DevicePtr, picks_ep: DevicePtr, shared_bf16: DevicePtr, out_q16: DevicePtr, rows: usize, dims: usize, slots: usize, skip: i32, has_shared: bool, stream: collective.Stream) Error!void {
        if (m.aborted.load(.acquire)) return error.Aborted;
        const f = m.moe_pack_q16_fn orelse return error.Unsupported;
        if (!m.canPackMoeQ16(rows, dims)) return error.Unsupported;
        var a: abi.MailCeMoePackArgs = .{ .y = y, .wts = wts, .picks_ep = picks_ep, .shared_bf16 = shared_bf16, .out_q16 = out_q16, .rows = @intCast(rows), .dims = @intCast(dims), .slots = @intCast(slots), .skip = skip, .has_shared = @intFromBool(has_shared) };
        var params = [1]?*anyopaque{@ptrCast(&a)};
        const n_slices: u64 = @intCast(rows * (dims / 256));
        const grid: u32 = @intCast((n_slices + 3) / 4);
        const r = m.d.api.cuLaunchKernel(f.handle, grid, 1, 1, 256, 1, 1, 0, stream, &params, null);
        m.d.check(r, "cuLaunchKernel tp_ce_moe_pack_q16_fast") catch return error.BackendFailed;
    }

    pub fn sumQ16Packed(m: *Mailbox, q16_in: DevicePtr, out_f32: DevicePtr, count: usize, stream: collective.Stream) Error!void {
        if (m.aborted.load(.acquire)) return error.Aborted;
        if (m.world != 2 or count == 0 or count % 256 != 0 or m.slot_bytes < 528) return error.Unsupported;
        const q16_bytes: usize = (count / 256) * 528;
        if (q16_in < out_f32 + count * 4 and out_f32 < q16_in + q16_bytes) return error.Invalid;
        var it: Parts = .{ .total = q16_bytes, .unit = 528, .slot = m.slot_bytes };
        while (it.next()) |p| try m.launch(.sum_q16, q16_in + p.at, out_f32 + (p.at / 528) * 1024, p.len, .{}, stream);
    }

    /// The ranks' best of each of `rows` (f32 value, u32 id) pairs at `pairs`, in place: a later rank's pair only wh...
    pub fn pick(m: *Mailbox, pairs: DevicePtr, rows: usize, stream: collective.Stream) Error!void {
        if (!m.rows) return error.Unsupported;
        var it: Parts = .{ .total = rows * 8, .unit = 16, .slot = m.slot_bytes };
        while (it.next()) |p| try m.launch(.pick, pairs + p.at, pairs + p.at, p.len, .{}, stream);
    }

    /// Whether `sumMoeMasked` can run in one fused launch for `rows` × `dims` FP32 outputs.
    pub fn canSumMoeMasked(m: *const Mailbox, rows: usize, dims: usize) bool {
        return m.world == 2 and m.moe_sum_fn != null and rows > 0 and dims > 0 and dims % 4 == 0 and rows * dims * 4 <= m.slot_bytes;
    }

    /// Fused masked MoE slot sum + 2-rank FP32 all-reduce (`tp_mailbox_moe_sum`): eliminates the standalone `fn_moe_...
    pub fn sumMoeMasked(m: *Mailbox, y: DevicePtr, wts: DevicePtr, picks_ep: DevicePtr, shared_bf16: DevicePtr, out: DevicePtr, rows: usize, dims: usize, slots: usize, skip: i32, has_shared: bool, stream: collective.Stream) Error!void {
        if (m.aborted.load(.acquire)) return error.Aborted;
        const f = m.moe_sum_fn orelse return error.Unsupported;
        const nbytes = rows * dims * 4;
        if (!m.canSumMoeMasked(rows, dims)) return error.Unsupported;
        const base = pairArgs(m.lay, m.places, m.me);
        var a: MailMoeArgs = .{
            .y = y,
            .wts = wts,
            .picks_ep = picks_ep,
            .shared_bf16 = shared_bf16,
            .out = out,
            .peer_slots = base.peer_slots,
            .peer_flags = base.peer_flags,
            .my_slots = base.my_slots,
            .my_flags = base.my_flags,
            .state = m.state.ptr,
            .ctrl = base.ctrl,
            .slot_bytes = base.slot_bytes,
            .timeout_ns = m.timeout_ns,
            .rank = m.me,
            .rows = @intCast(rows),
            .dims = @intCast(dims),
            .slots = @intCast(slots),
            .skip = skip,
            .has_shared = @intFromBool(has_shared),
        };
        var params = [1]?*anyopaque{@ptrCast(&a)};
        // Spread small-M MoE sums across >= 4 CTAs (up to max_blocks) so L2 reads run in parallel instead of on 1 SM.
        const grid: u32 = @intCast(@min(max_blocks, @max(blocksFor(nbytes), 4)));
        const r = m.d.api.cuLaunchKernel(f.handle, grid, 1, 1, threads, 1, 1, 0, stream, &params, null);
        m.d.check(r, "cuLaunchKernel tp_mailbox_moe_sum") catch return error.BackendFailed;
    }

    /// Whether `gatherRowsEp32` can run in one lossless BF16-EP32 packed launch for `rows` × `row_bytes`.
    pub fn canGatherRowsEp32(m: *const Mailbox, rows: usize, row_bytes: usize) bool {
        if (m.world != 2 or m.gather_ep32_fn == null or rows == 0 or row_bytes == 0 or row_bytes % 1024 != 0) return false;
        const total_tiles = (rows * row_bytes) / 1024;
        const grid = @min(max_blocks, total_tiles);
        const max_tiles_cta = (total_tiles + grid - 1) / grid;
        return grid * max_tiles_cta * 1232 <= m.slot_bytes;
    }

    /// Lossless BF16-EP32 packed `gatherRows` (2 ranks, 100% bit-exact BF16, ~26-28% fewer PCIe bytes).
    pub fn gatherRowsEp32(m: *Mailbox, dst: DevicePtr, src: DevicePtr, rows: usize, row_bytes: usize, stream: collective.Stream) Error!void {
        if (m.aborted.load(.acquire)) return error.Aborted;
        const f = m.gather_ep32_fn orelse return error.Unsupported;
        if (!m.canGatherRowsEp32(rows, row_bytes)) return error.Unsupported;
        const wide = 2 * row_bytes;
        if (src < dst + rows * wide and dst < src + rows * row_bytes) return error.Invalid;
        const nbytes = rows * row_bytes;
        const total_tiles = nbytes / 1024;
        const grid: u32 = @intCast(@min(max_blocks, total_tiles));
        var two = pairArgs(m.lay, m.places, m.me);
        two.in = src;
        two.out = dst;
        two.state = m.state.ptr;
        two.nbytes = nbytes;
        two.timeout_ns = m.timeout_ns;
        two.mode = @backingInt(Mode.gather_rows);
        two.row_bytes = row_bytes;
        two.out_pitch = wide;
        two.rank_stride = row_bytes;
        var params = [1]?*anyopaque{@ptrCast(&two)};
        const r = m.d.api.cuLaunchKernel(f.handle, grid, 1, 1, threads, 1, 1, 0, stream, &params, null);
        m.d.check(r, "cuLaunchKernel tp_mailbox_gather_ep32") catch return error.BackendFailed;
    }

    /// Wire precision for `sumMoeWb`: 0 = f32 (1024 B/slice), 1 = q16 (528 B/slice), 2 = bf16 (512 B/slice), 3 = bf1...
    pub const WireMode = enum(c_int) { f32 = 0, q16 = 1, bf16 = 2, bf16_ep32 = 3 };

    /// Whether `sumMoeWb` can fuse masked MoE sum + 2-rank all-reduce (+ optional HC writeback when `h != 0`).
    pub fn canSumMoeWb(m: *const Mailbox, rows: usize, dims: usize, streams: usize) bool {
        if (m.world != 2 or m.moe_wb_fn == null or rows == 0 or dims == 0 or dims % 256 != 0 or streams == 0 or streams > 8) return false;
        if (rows * dims * 4 > m.slot_bytes) return false;
        const total_tiles = (rows * (dims / 256) + 1) / 2;
        const grid = @min(max_blocks, @max(total_tiles, 1));
        const max_tiles_cta = (total_tiles + grid - 1) / grid;
        return grid * max_tiles_cta * 1232 <= m.slot_bytes;
    }

    /// Fused masked MoE slot sum + 2-rank all-reduce (+ optional HC writeback when `h != 0`) (`tp_mailbox_moe_wb`).
    pub fn sumMoeWb(m: *Mailbox, y: DevicePtr, wts: DevicePtr, picks_ep: DevicePtr, shared_bf16: DevicePtr, out: DevicePtr, h: DevicePtr, pss: DevicePtr, inj: DevicePtr, rows: usize, dims: usize, streams: usize, slots: usize, skip: i32, has_shared: bool, wire: WireMode, stream: collective.Stream) Error!void {
        if (m.aborted.load(.acquire)) return error.Aborted;
        const f = m.moe_wb_fn orelse return error.Unsupported;
        if (!m.canSumMoeWb(rows, dims, streams)) return error.Unsupported;
        const base = pairArgs(m.lay, m.places, m.me);
        var a: MailMoeWbArgs = .{
            .y = y,
            .wts = wts,
            .picks_ep = picks_ep,
            .shared_bf16 = shared_bf16,
            .out = out,
            .h = h,
            .pss = pss,
            .inj = inj,
            .peer_slots = base.peer_slots,
            .peer_flags = base.peer_flags,
            .my_slots = base.my_slots,
            .my_flags = base.my_flags,
            .state = m.state.ptr,
            .ctrl = base.ctrl,
            .slot_bytes = base.slot_bytes,
            .timeout_ns = m.timeout_ns,
            .rank = m.me,
            .rows = @intCast(rows),
            .dims = @intCast(dims),
            .streams = @intCast(streams),
            .slots = @intCast(slots),
            .skip = skip,
            .has_shared = @intFromBool(has_shared),
            .wire_mode = @backingInt(wire),
        };
        var params = [1]?*anyopaque{@ptrCast(&a)};
        // 2 half-blocks (256-col slices) per CTA: M=1 (10 slices) -> 5 CTAs = 1 slice/half-block, 0 loops!
        const total_slices = rows * (dims / 256);
        const grid: u32 = @intCast(@min(max_blocks, @max((total_slices + 1) / 2, 1)));
        const r = m.d.api.cuLaunchKernel(f.handle, grid, 1, 1, threads, 1, 1, 0, stream, &params, null);
        m.d.check(r, "cuLaunchKernel tp_mailbox_moe_wb") catch return error.BackendFailed;
    }

    /// Ends pending and later exchanges on every rank (the abort word is shared); this rank's launches stop.
    pub fn abort(m: *Mailbox) void {
        m.aborted.store(true, .release);
        m.ctrlWord(ctrl_abort).store(1, .release);
    }

    /// A wait that timed out or was aborted on any rank.
    pub fn check(m: *Mailbox) Error!void {
        for (0..m.world) |r| {
            const rec = ctrl_rank + 8 * r;
            if (m.ctrlWord(rec).load(.acquire) != 0) {
                // the N-rank kernel names the rank it waited on (word 6); the two-rank one has a single peer
                const from: usize = if (m.world == 2) 1 - r else m.ctrlWord(rec + 6).load(.acquire);
                log.warn("tp mailbox: rank {d}'s wait for seq {d} from rank {d} failed ({s} after {d} us; block {d}, flag held {d})", .{ r, m.ctrlWord(rec + 1).load(.acquire), from, if (m.ctrlWord(rec + 4).load(.acquire) == 1) "aborted" else "timed out", m.ctrlWord(rec + 5).load(.acquire), m.ctrlWord(rec + 3).load(.acquire), m.ctrlWord(rec + 2).load(.acquire) });
                return error.PeerFailed;
            }
        }
        if (m.aborted.load(.acquire) or m.ctrlWord(ctrl_abort).load(.acquire) != 0) return error.Aborted;
    }

    /// Byte `i` of rank `rank`'s probe shard of `n` bytes: every rank computes every rank's.
    pub fn pattern(rank: u32, n: usize, i: usize) u8 {
        var x: u64 = (@as(u64, i) *% 0x9E3779B97F4A7C15) ^ (@as(u64, rank + 1) *% 0xC2B2AE3D27D4EB4F) ^ (@as(u64, n) *% 0x165667B19E3779F9);
        x ^= x >> 29;
        x *%= 0xBF58476D1CE4E5B9;
        x ^= x >> 32;
        return @truncate(x);
    }

    /// Sizes the probe sends: small, a page, past one block's 16 KiB, and a whole slot (every one at most a slot).
    pub fn probeSizes(slot: usize, out: *[4]usize) []const usize {
        var n: usize = 0;
        for ([_]usize{ 16, 4096, 64 * 1024 + 16, slot }) |s| {
            const v = @min(s, slot);
            if (n == 0 or out[n - 1] < v) {
                out[n] = v;
                n += 1;
            }
        }
        return out[0..n];
    }

    /// Every rank's patterns gathered through the inboxes and every peer's compared here byte for byte; false names...
    fn probe(m: *Mailbox, opts: Options) !bool {
        const gpa = std.heap.page_allocator;
        const keep = m.timeout_ns;
        m.timeout_ns = opts.probe_timeout_ns;
        defer m.timeout_ns = keep;
        var sizes_buf: [4]usize = undefined;
        const sizes = probeSizes(m.slot_bytes, &sizes_buf);
        var dev = try cuda.DeviceBuffer.alloc(m.d, (m.world + 1) * m.slot_bytes);
        defer dev.free();
        var stream = try cuda.Stream.init(m.d, true);
        defer stream.deinit();
        const host = try gpa.alloc(u8, (m.world + 1) * m.slot_bytes);
        defer gpa.free(host);
        var ok = true;
        for (sizes) |n| {
            const mine = host[0..n];
            for (mine, 0..) |*b, i| b.* = pattern(m.me, n, i);
            if (opts.plant_probe_fault and m.me == 0) mine[n / 2] ^= 0x10; // the planted corruption: one bit of one byte
            try dev.upload(0, mine);
            const out = dev.ptr + m.slot_bytes;
            try m.launch(.gather, dev.ptr, out, n, .{}, stream.handle);
            try stream.synchronize();
            m.check() catch |e| {
                log.warn("tp mailbox: rank {d}: direct-write probe of {d} bytes: {t}", .{ m.me, n, e });
                return false;
            };
            const got = host[m.slot_bytes..][0 .. m.world * n];
            try dev.download(m.slot_bytes, got);
            for (0..m.world) |q| {
                if (q == m.me) continue;
                for (got[q * n ..][0..n], 0..) |b, i| if (b != pattern(@intCast(q), n, i)) {
                    log.warn("tp mailbox: rank {d}: direct-write probe of {d} bytes from rank {d}: byte {d} is 0x{x:0>2}, sent 0x{x:0>2}", .{ m.me, n, q, i, b, pattern(@intCast(q), n, i) });
                    ok = false;
                    break;
                };
            }
        }
        return ok;
    }
};

test {
    _ = @import("mailbox_test.zig");
}
