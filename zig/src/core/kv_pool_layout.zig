//! Resource geometry for shared paged KV pools and their load budgets.
const groups = @import("kv_groups.zig");

/// Per-stream fixed bytes, per-token page costs, snapshot slots, recurrent runs and owner classes.
pub const Layout = struct {
    /// Bytes a stream holds regardless of token length.
    fixed_bytes: u64,
    /// Bytes one token adds across paged caches and layers.
    token_bytes: u64,
    /// Tokens held by one page.
    page_tokens: u32,
    /// Bytes of one kept snapshot slot outside the page pool.
    snap_bytes: u64,
    /// Bytes a running stream reserves as a contiguous page run.
    run_bytes: u64 = 0,
    /// Layer count represented by `token_bytes`; zero means unnamed rows.
    full_layers: u32 = 0,
    /// Sliding-window rows held outside the page pool.
    window: ?groups.Group = null,
    /// Number of interleaved owner classes; one is the ordinary pool.
    classes: u32 = 1,

    /// Create a layout whose full group is `full`.
    pub fn ofRows(full: groups.Group, page_tokens: u32, fixed_bytes: u64, snap_bytes: u64) Layout {
        return .{ .fixed_bytes = fixed_bytes, .token_bytes = full.bytes(), .page_tokens = page_tokens, .snap_bytes = snap_bytes, .full_layers = full.layers };
    }

    /// Return the pool's group of paged layers.
    pub fn group(l: Layout) groups.Group {
        const n = @max(l.full_layers, 1);
        return .{ .kind = .full, .row = l.token_bytes / n, .layers = n };
    }

    /// Return the pool, window, state-run and snapshot groups shown in load reports.
    pub fn shape(l: Layout) groups.Shape {
        return .{ .full = l.group(), .named = l.full_layers > 0, .page_rows = l.page_tokens, .window = l.window, .run = l.run_bytes, .snap = l.snap_bytes };
    }

    pub fn pageBytes(l: Layout) u64 {
        return l.token_bytes * l.page_tokens;
    }

    /// Return the pages needed for `tokens` rows.
    pub fn pages(l: Layout, tokens: u64) usize {
        return @intCast((tokens + l.page_tokens - 1) / l.page_tokens);
    }

    /// Return the pages admission reserves for a prompt, reply, verify window and state run.
    pub fn need(l: Layout, prompt: u64, max_tokens: u64, window: u64) usize {
        return l.pages(prompt + max_tokens + window) + l.runPages();
    }

    /// Return contiguous pages reserved by a stream's `run_bytes`.
    pub fn runPages(l: Layout) usize {
        return @intCast(groups.state(l.run_bytes, l.pageBytes()).pages);
    }
};
