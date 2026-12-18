//! Opt-in Qwen4 KV pages (TF_QWEN4_KV_PAGES): page layout, switch parse, and a plan whose pool is sized last; unused.
const std = @import("std");
const cfg = @import("config.zig");
const state_layout = @import("state_layout.zig");
const admission = @import("native_admission.zig");

pub const switch_name = "TF_QWEN4_KV_PAGES";

/// A page table entry is a u32 page id.
pub const table_entry_bytes: usize = @sizeOf(u32);

pub const Part = enum { key, value, index, pooled };

/// One page: `tokens` rows of every full-attention layer, then the MTP head's when it pages; key, value, index, pooled.
pub const Page = struct {
    tokens: usize,
    ratio: usize,
    /// Full-attention layers a page holds, in model order, as physical layer ids.
    layers: [cfg.max_layers]u16 = undefined,
    count: usize = 0,
    /// 1: the MTP head's one attention layer follows the model's in every page (slot `count`); 0: no head layer.
    head: usize = 0,
    /// Bytes of each part in one layer's share, from state_layout's ranges at `tokens` rows.
    part: [4]usize = @splat(0),

    /// `head_layers` 1 adds the MTP head's layer: the head runs the target's attention geometry as one indexed layer.
    pub fn of(c: *const cfg.Config, tokens: usize, head_layers: u1, p: *cfg.Problem) !Page {
        try checkTokens(c, tokens, p);
        const l = try state_layout.Layout.of(c, tokens);
        if (head_layers == 1 and c.mtp_layers == 0) return refuse(p, "{s}: the model has no MTP head to page", .{switch_name});
        var out: Page = .{ .tokens = tokens, .ratio = c.index_ratio, .head = head_layers };
        for (l.layers[0..c.layers], 0..) |r, i| {
            if (r.key.bytes == 0) continue;
            const part = [4]usize{ r.key.bytes, r.value.bytes, r.index.bytes, r.pooled.bytes };
            if (out.count > 0 and !std.mem.eql(usize, &out.part, &part)) return refuse(p, "{s}: full-attention layers differ in KV shape", .{switch_name});
            out.part = part;
            out.layers[out.count] = @intCast(i);
            out.count += 1;
        }
        if (out.count == 0) return refuse(p, "{s}: the model has no full-attention layer to page", .{switch_name});
        return out;
    }

    /// Bytes one full-attention layer's share of a page takes.
    pub fn layerBytes(pg: *const Page) usize {
        return pg.part[0] + pg.part[1] + pg.part[2] + pg.part[3];
    }

    /// Layer shares a page holds: the model's full-attention layers and the head's.
    pub fn slots(pg: *const Page) usize {
        return pg.count + pg.head;
    }

    pub fn pageBytes(pg: *const Page) usize {
        return pg.slots() * pg.layerBytes();
    }

    /// Bytes one position adds across every paged layer (a page holds whole pooled blocks, so this divides exactly).
    pub fn tokenBytes(pg: *const Page) usize {
        return pg.pageBytes() / pg.tokens;
    }

    /// Rows of `part` a page holds: a position's row, or a pooled block's.
    pub fn rows(pg: *const Page, part: Part) usize {
        return if (part == .pooled) pg.tokens / pg.ratio else pg.tokens;
    }

    pub fn rowBytes(pg: *const Page, part: Part) usize {
        return pg.part[@backingInt(part)] / pg.rows(part);
    }

    /// Where `part` of the page's `at_slot`-th full-attention layer starts inside a page.
    pub fn offset(pg: *const Page, at_slot: usize, part: Part) usize {
        var at = at_slot * pg.layerBytes();
        for (pg.part[0..@backingInt(part)]) |bytes| at += bytes;
        return at;
    }

    /// The page slot of physical layer `layer`, or null when it is not a full-attention layer.
    pub fn slot(pg: *const Page, layer: usize) ?usize {
        for (pg.layers[0..pg.count], 0..) |id, i| if (id == layer) return i;
        return null;
    }

    /// The MTP head's page slot, after the model's layers, or null when the head does not page.
    pub fn headSlot(pg: *const Page) ?usize {
        return if (pg.head == 1) pg.count else null;
    }

    /// Logical page and row inside it of `part`'s row `row`: a position, or a pooled block for `.pooled`.
    pub fn locate(pg: *const Page, part: Part, row: usize) struct { page: usize, row: usize } {
        const per = pg.rows(part);
        return .{ .page = row / per, .row = row % per };
    }

    /// Pages that `positions` rows take.
    pub fn pagesFor(pg: *const Page, positions: usize) usize {
        return positions / pg.tokens + @intFromBool(positions % pg.tokens != 0);
    }

    /// Whole pages `bytes` take as one run, as core kv_groups.state rounds a stream's run_bytes.
    pub fn runFor(pg: *const Page, bytes: usize) usize {
        return bytes / pg.pageBytes() + @intFromBool(bytes % pg.pageBytes() != 0);
    }
};

/// Writes the switch's refusal into `p` and returns the named error.
fn refuse(p: *cfg.Problem, comptime fmt: []const u8, args: anytype) error{BadQwen4KvPages} {
    const text = std.fmt.bufPrint(&p.bytes, fmt, args) catch p.bytes[0..];
    p.len = text.len;
    return error.BadQwen4KvPages;
}

/// A page size the paged kernels take: whole pooled blocks, at most the context and an i32.
fn checkTokens(c: *const cfg.Config, n: usize, p: *cfg.Problem) !void {
    if (c.index_ratio == 0 or n == 0 or n % c.index_ratio != 0 or n > c.context or n > std.math.maxInt(i32))
        return refuse(p, "{s}={d}: a page size must be a multiple of {d} from {d} to the context ({d})", .{ switch_name, n, c.index_ratio, c.index_ratio, c.context });
}

/// TF_QWEN4_KV_PAGES's value: 0 (off) when unset, empty or "0"; else positions a page, refused by name when malformed.
pub fn parse(raw: ?[]const u8, c: *const cfg.Config, p: *cfg.Problem) !usize {
    const text = raw orelse return 0;
    if (text.len == 0) return 0;
    const shown = text[0..@min(text.len, 32)];
    for (text) |ch| if (!std.ascii.isDigit(ch))
        return refuse(p, "{s}=\"{s}\": not a whole number; use 0 (off) or a page size, a multiple of {d}", .{ switch_name, shown, c.index_ratio });
    const n = std.fmt.parseInt(usize, text, 10) catch
        return refuse(p, "{s}=\"{s}\": too large; a page size is at most the context ({d})", .{ switch_name, shown, c.context });
    if (n == 0) return 0;
    try checkTokens(c, n, p);
    return n;
}

/// Paths the paged kernels do not cover refuse the switch by name: Metal, Vulkan, --loops, HC cascade, other shapes.
pub fn refusal(c: *const cfg.Config, backend: admission.Backend, o: admission.Options, p: *cfg.Problem) !void {
    if (backend != .cuda) return refuse(p, "{s}: CUDA only; unset it on {s}", .{ switch_name, @tagName(backend) });
    if (o.loops != null) return refuse(p, "{s}: not with --loops; unset one of them", .{switch_name});
    if (o.hc_cascade != null) return refuse(p, "{s}: not with the HC cascade; unset one of them", .{switch_name});
    if (c.index_heads != 4 or c.head_dim != 256 or c.index_dim != 128)
        return refuse(p, "{s}: the paged kernels take 4 indexer heads of 128 and head_dim 256 (this model: {d}, {d}, {d})", .{ switch_name, c.index_heads, c.index_dim, c.head_dim });
}

/// Where a lane's (window + 2) frames live: per lane from open (A), or a pool-page run a live stream holds (B).
pub const Frames = enum { lane, run };

/// The MTP head's bytes, fixed before the pool is sized: the same at every budget. A head that cannot load refuses.
pub const Head = struct {
    /// 1: the head's attention KV is a page layer after the model's; 0: no head.
    layers: u1 = 0,
    weights: u64 = 0,
    /// The head's own prompt-pass scratch past a window (mtp_drafter.zig), 0 when it uses the engine's.
    scratch: u64 = 0,
    /// Bytes a lane's head holds outside the pages (its last row and anything else not KV).
    lane: u64 = 0,
};

/// What the paged load fixes before it reads the budget. Every field is a setting, never a function of free memory.
pub const Policy = struct {
    tokens: usize,
    frames: Frames = .lane,
    head: Head = .{},
    /// True when --prompt-cache-gib is given: the default cache, room / 10, would vary with free memory.
    cache_fixed: bool = false,
};

/// The paged plan: fixed lanes, the reserved plan's rows and scratch, and a pool of whole pages sized from the rest.
pub const Paged = struct {
    lanes: usize,
    rows: usize,
    scratch: usize,
    /// One stream's recurrent, convolution and lexical frames: (window + 2) frames, as the reserved plan holds.
    frames: usize,
    frames_at: Frames,
    last_logits: usize,
    /// One lane's page table: a u32 for each page a full window and one more forward take.
    table: usize,
    auxiliary: usize,
    ane: u64,
    weights: u64,
    head: Head,
    /// Everything but the pool: auxiliary, ANE, weights, scratch, the head, then the lanes' own bytes.
    fixed: u64,
    page_tokens: usize,
    page_bytes: usize,
    /// KV pages one stream maps at most.
    lane_pages: usize,
    /// Consecutive pages one live stream's frames take under `.run`; 0 under `.lane`.
    run_pages: usize,
    /// The pool: the only part sized from the budget, capped at every lane's most pages.
    pages: usize,
    pool: u64,
    device: u64,
    embedding: @import("input_embedding.zig").Bytes = .{},

    /// Pages a request promises at admission, as core kv_pool.Layout.need: its rows, one verify window and its run.
    pub fn need(pl: *const Paged, prompt: usize, max_tokens: usize, window: usize) usize {
        const rows = prompt + max_tokens + window;
        return rows / pl.page_tokens + @intFromBool(rows % pl.page_tokens != 0) + pl.run_pages;
    }
};

/// `o.budget`: room read once at load less cache and draw; the head is charged here, not from a second reading.
pub fn plan(c: *const cfg.Config, backend: admission.Backend, weights: u64, o: admission.Options, policy: Policy, p: *cfg.Problem) !Paged {
    try refusal(c, backend, o, p);
    const tokens = policy.tokens;
    if (!policy.cache_fixed) return refuse(p, "{s}: needs --prompt-cache-gib; the default cache follows free memory", .{switch_name});
    const page = try Page.of(c, tokens, policy.head.layers, p);
    // The reserved plan without a budget: its rows, scratch and auxiliaries never read the budget.
    var unbounded = o;
    unbounded.budget = std.math.maxInt(u64);
    const base = try admission.Plan.make(c, backend, weights, unbounded, p);
    const l = try state_layout.Layout.of(c, o.capacity);
    const frames = try std.math.mul(usize, o.window + 2, l.state_bytes);
    const lane_pages = page.pagesFor(try std.math.add(usize, o.capacity, o.window));
    const table = try std.math.mul(usize, lane_pages, table_entry_bytes);
    const own = if (policy.frames == .lane) frames else 0;
    const each = try std.math.add(u64, try std.math.add(usize, own, try std.math.add(usize, base.last_logits, table)), policy.head.lane);
    const lanes_bytes = try std.math.mul(u64, o.streams, each);
    const head = try std.math.add(u64, policy.head.weights, policy.head.scratch);
    var fixed: u64 = 0;
    for ([_]u64{ base.auxiliary, base.ane, weights, base.scratch, head, lanes_bytes }) |bytes| fixed = try std.math.add(u64, fixed, bytes);
    const admitted = try std.math.add(u64, fixed, if (o.shared_pool) o.embedding.pinned else 0);
    const page_bytes = page.pageBytes();
    const run_pages = if (policy.frames == .run) page.runFor(frames) else 0;
    const stream = try std.math.add(usize, lane_pages, run_pages);
    // At least one full-length stream must fit, or every request at the full context would wait forever.
    const one = try std.math.mul(u64, stream, page_bytes);
    if (admitted > o.budget or o.budget - admitted < one) {
        const hint = std.fmt.bufPrint(&p.fit_hint, "{s}={d}: fixed {d} B and one full-context stream's {d} pages of {d} B exceed the budget {d} B", .{ switch_name, tokens, admitted, stream, page_bytes, o.budget }) catch p.fit_hint[0..];
        p.fit_hint_len = hint.len;
        return error.Qwen4PathDoesNotFit;
    }
    const most = try std.math.mul(usize, o.streams, stream);
    const pages: usize = @intCast(@min((o.budget - admitted) / page_bytes, most, std.math.maxInt(u32)));
    const pool = try std.math.mul(u64, pages, page_bytes);
    return .{ .lanes = o.streams, .rows = base.rows, .scratch = base.scratch, .frames = frames, .frames_at = policy.frames, .last_logits = base.last_logits, .table = table, .auxiliary = base.auxiliary, .ane = base.ane, .weights = weights, .head = policy.head, .fixed = fixed, .page_tokens = tokens, .page_bytes = page_bytes, .lane_pages = lane_pages, .run_pages = run_pages, .pages = pages, .pool = pool, .device = try std.math.add(u64, fixed, pool), .embedding = o.embedding };
}

/// The plan a load takes: 0 page tokens (switch unset) is Plan.make's reserved plan, untouched. Nothing calls it yet.
pub const Choice = union(enum) { reserved: admission.Plan, paged: Paged };

pub fn choose(c: *const cfg.Config, backend: admission.Backend, weights: u64, o: admission.Options, policy: Policy, p: *cfg.Problem) !Choice {
    if (policy.tokens == 0) return .{ .reserved = try admission.Plan.make(c, backend, weights, o, p) };
    return .{ .paged = try plan(c, backend, weights, o, policy, p) };
}
