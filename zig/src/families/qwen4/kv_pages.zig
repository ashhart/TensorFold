//! Authoritative Qwen4 paged-KV geometry and TF_QWEN4_KV_PAGES numeric switch parsing.
const std = @import("std");
const cfg = @import("config.zig");

pub const switch_name = "TF_QWEN4_KV_PAGES";

/// A page table entry is a u32 page id.
pub const table_entry_bytes: usize = @sizeOf(u32);

pub const Part = enum { key, value, index, pooled };

pub const Component = Part;

/// A component's rows inside one physical page. Pooled rows are index blocks, not token rows.
pub const Segment = struct {
    offset: usize = 0,
    row_bytes: usize = 0,
    rows: usize = 0,

    pub fn present(s: Segment) bool {
        return s.rows != 0;
    }
};

pub const LayerLayout = struct {
    key: Segment = .{},
    value: Segment = .{},
    index: Segment = .{},
    pooled: Segment = .{},
};

pub const Location = struct { page: usize, offset: usize, bytes: usize };

/// One page: `tokens` rows of every full-attention layer, then the MTP head's when it pages; key, value, index, pooled.
pub const Page = struct {
    tokens: usize,
    page_tokens: u32,
    ratio: usize,
    index_ratio: usize,
    /// Full-attention layers a page holds, in model order, as physical layer ids.
    layers: [cfg.max_layers]u16 = @splat(0),
    count: usize = 0,
    /// 1: the MTP head's one attention layer follows the model's in every page (slot `count`); 0: no head layer.
    head: usize = 0,
    /// Bytes of each part in one layer's share, from state_layout's ranges at `tokens` rows.
    part: [4]usize = @splat(0),
    /// Authoritative component geometry, indexed by physical model layer.
    component_layers: [cfg.max_layers + 1]LayerLayout = @splat(.{}),
    token_bytes: u64 = 0,
    page_bytes: u64 = 0,

    /// `head_layers` 1 adds the MTP head's layer: the head runs the target's attention geometry as one indexed layer.
    pub fn of(c: *const cfg.Config, tokens: usize, head_layers: u1, p: *cfg.Problem) !Page {
        try checkTokens(c, tokens, p);
        if (head_layers == 1 and c.mtp_layers == 0) return refuse(p, "{s}: the model has no MTP head to page", .{switch_name});
        if (c.layers > cfg.max_layers) return refuse(p, "{s}: model layer count exceeds the page catalog", .{switch_name});
        const kv_row = try std.math.mul(usize, try std.math.mul(usize, c.kv_heads, c.head_dim), 2);
        const index_row = try std.math.mul(usize, c.index_dim, 2);
        if (index_row % c.index_ratio != 0) return refuse(p, "{s}: index row bytes do not align to the compression ratio", .{switch_name});
        var out: Page = .{ .tokens = tokens, .page_tokens = @intCast(tokens), .ratio = c.index_ratio, .index_ratio = c.index_ratio, .head = head_layers };
        var end: usize = 0;
        for (c.kinds[0..c.layers], 0..) |kind, i| {
            if (kind != .indexed_attention) continue;
            const part = [4]usize{
                try std.math.mul(usize, tokens, kv_row),
                try std.math.mul(usize, tokens, kv_row),
                try std.math.mul(usize, tokens, index_row),
                try std.math.mul(usize, tokens / c.index_ratio, index_row),
            };
            if (out.count > 0 and !std.mem.eql(usize, &out.part, &part)) return refuse(p, "{s}: full-attention layers differ in KV shape", .{switch_name});
            out.part = part;
            out.layers[out.count] = @intCast(i);
            out.component_layers[i] = .{
                .key = try append(&end, tokens, kv_row),
                .value = try append(&end, tokens, kv_row),
                .index = try append(&end, tokens, index_row),
                .pooled = try append(&end, tokens / c.index_ratio, index_row),
            };
            out.count += 1;
        }
        if (out.count == 0) return refuse(p, "{s}: the model has no full-attention layer to page", .{switch_name});
        if (head_layers == 1) {
            const head_index = cfg.max_layers;
            out.component_layers[head_index] = .{
                .key = try append(&end, tokens, out.part[0] / tokens),
                .value = try append(&end, tokens, out.part[1] / tokens),
                .index = try append(&end, tokens, out.part[2] / tokens),
                .pooled = try append(&end, tokens / c.index_ratio, out.part[3] / (tokens / c.index_ratio)),
            };
        }
        if (end % tokens != 0) return refuse(p, "{s}: page bytes are not token aligned", .{switch_name});
        out.page_bytes = end;
        out.token_bytes = end / tokens;
        return out;
    }

    /// Layout constructor for page consumers that have no startup Problem buffer to populate.
    pub fn layout(c: *const cfg.Config, tokens: usize) !Page {
        var problem: cfg.Problem = .{};
        return of(c, tokens, 0, &problem);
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
        return @intCast(pg.page_bytes);
    }

    /// Bytes one position adds across every paged layer (a page holds whole pooled blocks, so this divides exactly).
    pub fn tokenBytes(pg: *const Page) usize {
        return @intCast(pg.token_bytes);
    }

    /// Rows of `part` a page holds: a position's row, or a pooled block's.
    pub fn rows(pg: *const Page, part: Part) usize {
        return if (part == .pooled) pg.tokens / pg.index_ratio else pg.tokens;
    }

    pub fn rowBytes(pg: *const Page, part: Part) usize {
        return pg.part[@backingInt(part)] / pg.rows(part);
    }

    /// Where `part` of the page's `at_slot`-th full-attention layer starts inside a page.
    pub fn offset(pg: *const Page, at_slot: usize, part: Part) usize {
        if (at_slot >= pg.slots()) return 0;
        const layer = if (at_slot < pg.count) pg.component_layers[pg.layers[at_slot]] else pg.component_layers[cfg.max_layers];
        return switch (part) {
            .key => layer.key.offset,
            .value => layer.value.offset,
            .index => layer.index.offset,
            .pooled => layer.pooled.offset,
        };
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

    pub fn pages(pg: *const Page, positions: u64) usize {
        const page: u64 = pg.page_tokens;
        return @intCast(positions / page + @intFromBool(positions % page != 0));
    }

    pub fn pooledRows(pg: *const Page, tokens: u64) u64 {
        return tokens / pg.index_ratio;
    }

    pub fn location(pg: *const Page, layer_index: usize, component: Part, row: usize) !Location {
        if (layer_index > cfg.max_layers or (layer_index == cfg.max_layers and pg.head == 0)) return error.Qwen4PagedLayer;
        const layer = pg.component_layers[layer_index];
        const segment = switch (component) {
            .key => layer.key,
            .value => layer.value,
            .index => layer.index,
            .pooled => layer.pooled,
        };
        if (!segment.present()) return error.Qwen4PagedComponent;
        const page = row / segment.rows;
        const in_page = row % segment.rows;
        const offset_ = try std.math.add(usize, segment.offset, try std.math.mul(usize, in_page, segment.row_bytes));
        return .{ .page = page, .offset = offset_, .bytes = segment.row_bytes };
    }

    pub fn poolLayout(pg: *const Page, fixed_bytes: u64, snap_bytes: u64, run_bytes: u64) @import("core").kv_pool.Layout {
        return .{ .fixed_bytes = fixed_bytes, .token_bytes = pg.token_bytes, .page_tokens = pg.page_tokens, .snap_bytes = snap_bytes, .run_bytes = run_bytes };
    }

    /// Whole pages `bytes` take as one run, as core kv_groups.state rounds a stream's run_bytes.
    pub fn runFor(pg: *const Page, bytes: usize) usize {
        return bytes / pg.pageBytes() + @intFromBool(bytes % pg.pageBytes() != 0);
    }
};

fn append(end: *usize, rows: usize, row_bytes: usize) !Segment {
    const aligned = (try std.math.add(usize, end.*, 15)) & ~@as(usize, 15);
    const bytes = try std.math.mul(usize, rows, row_bytes);
    const segment = Segment{ .offset = aligned, .row_bytes = row_bytes, .rows = rows };
    end.* = try std.math.add(usize, aligned, bytes);
    return segment;
}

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
