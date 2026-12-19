const rows_ask = @import("rows_ask.zig");
const api = @import("engine_api.zig");

/// A family's shared store keeps prompts as the cache does, using salted identity so Recall skips salted requests.
pub const ShareStore = struct {
    salted: bool,
    query_policy: ?rows_ask.SharedPolicy = null,
};

/// Add the family's shared store to the cache and reuse capabilities exposed by the host.
pub fn info(base: api.Info, cache_present: bool, store: ?ShareStore) api.Info {
    var out = base;
    out.prompt_cache = out.prompt_cache or store != null;
    out.cache_salt = out.cache_salt or cache_present or (if (store) |x| x.salted else false);
    return out;
}
