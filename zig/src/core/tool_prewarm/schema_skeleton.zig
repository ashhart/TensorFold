//! Deterministic bounded JSON-schema tool skeleton compiler for zero-drift tool-call boilerplate pre-warming.
const std = @import("std");

pub const Error = error{
    InvalidSchema,
    InvalidUtf8,
    InvalidConfig,
    DuplicateToolName,
    DuplicatePropertyName,
    DepthLimitExceeded,
    TooManyTools,
    TooManyProperties,
    TooManySegments,
    SkeletonTooLarge,
    StreamLimitExceeded,
    TokenCapacityExceeded,
    BufferSizeMismatch,
    OutOfMemory,
};

pub const Limits = struct {
    max_tools: usize = 64,
    max_depth: usize = 8,
    max_properties: usize = 32,
    max_name_bytes: usize = 128,
    max_literal_bytes: usize = 256,
    max_skeleton_bytes: usize = 4096,
    max_segments: usize = 96,
    max_tokens_per_segment: usize = 512,

    pub fn validate(self: Limits) Error!void {
        if (self.max_tools == 0 or self.max_depth == 0 or self.max_properties == 0) return error.InvalidConfig;
        if (self.max_name_bytes == 0 or self.max_literal_bytes == 0) return error.InvalidConfig;
        if (self.max_skeleton_bytes == 0 or self.max_segments == 0) return error.InvalidConfig;
        if (self.max_tokens_per_segment == 0) return error.InvalidConfig;
    }
};

pub const ValueKind = enum {
    string,
    integer,
    number,
    boolean,
    null_val,
    array,
    object,
    literal,
};

/// One property declaration in a tool argument schema (ordered; required fields drive deterministic prefixes).
pub const PropertySpec = struct {
    name: []const u8,
    kind: ValueKind,
    required: bool = true,
    const_json: ?[]const u8 = null,
    enum_json: []const []const u8 = &.{},
    children: []const PropertySpec = &.{},
    additional_properties: bool = false,
};

/// Top-level JSON tool declaration compiled into an unambiguous boilerplate prefix skeleton.
pub const ToolSpec = struct {
    name: []const u8,
    properties: []const PropertySpec = &.{},
    additional_properties: bool = false,
};

pub const SegmentTag = enum {
    boilerplate,
    value_slot,
};

pub const Segment = struct {
    tag: SegmentTag,
    bytes_start: usize = 0,
    bytes_len: usize = 0,
    tokens_start: usize = 0,
    tokens_len: usize = 0,
    slot_kind: ValueKind = .string,
};

/// Optional pluggable encoder mapping boilerplate UTF-8 bytes into model token IDs.
pub const TokenEncoder = struct {
    ctx: ?*anyopaque = null,
    encodeFn: *const fn (ctx: ?*anyopaque, bytes: []const u8, out: []u32) Error!usize,

    pub const byte_level: TokenEncoder = .{
        .ctx = null,
        .encodeFn = encodeBytesDirect,
    };
};

fn encodeBytesDirect(_: ?*anyopaque, bytes: []const u8, out: []u32) Error!usize {
    if (bytes.len > out.len) return error.TokenCapacityExceeded;
    for (bytes, 0..) |b, i| out[i] = b;
    return bytes.len;
}

/// Compiled immutable boilerplate skeleton for one tool declaration.
pub const ToolSkeleton = struct {
    name: []u8,
    bytes: []u8,
    tokens: []u32,
    segments: []Segment,
    closed: bool,
    is_byte_level: bool,

    pub fn deinit(self: *ToolSkeleton, allocator: std.mem.Allocator) void {
        allocator.free(self.name);
        allocator.free(self.bytes);
        allocator.free(self.tokens);
        allocator.free(self.segments);
        self.* = undefined;
    }

    pub fn segmentBytes(self: *const ToolSkeleton, idx: usize) []const u8 {
        const s = self.segments[idx];
        return self.bytes[s.bytes_start .. s.bytes_start + s.bytes_len];
    }

    pub fn segmentTokens(self: *const ToolSkeleton, idx: usize) []const u32 {
        const s = self.segments[idx];
        return self.tokens[s.tokens_start .. s.tokens_start + s.tokens_len];
    }
};

/// Validated collection of compiled tool skeletons with unique tool names.
pub const ToolRegistry = struct {
    limits: Limits,
    tools: std.ArrayList(ToolSkeleton) = .empty,

    pub fn init(limits: Limits) Error!ToolRegistry {
        try limits.validate();
        return .{ .limits = limits };
    }

    pub fn deinit(self: *ToolRegistry, allocator: std.mem.Allocator) void {
        for (self.tools.items) |*t| t.deinit(allocator);
        self.tools.deinit(allocator);
        self.* = undefined;
    }

    pub fn addTool(
        self: *ToolRegistry,
        allocator: std.mem.Allocator,
        spec: ToolSpec,
        encoder: TokenEncoder,
    ) Error!usize {
        if (self.tools.items.len >= self.limits.max_tools) return error.TooManyTools;
        for (self.tools.items) |existing| {
            if (std.mem.eql(u8, existing.name, spec.name)) return error.DuplicateToolName;
        }
        var compiled = try compileTool(allocator, spec, self.limits, encoder);
        errdefer compiled.deinit(allocator);
        try self.tools.append(allocator, compiled);
        return self.tools.items.len - 1;
    }
};

const Builder = struct {
    allocator: std.mem.Allocator,
    limits: Limits,
    encoder: TokenEncoder,
    bytes: std.ArrayList(u8) = .empty,
    tokens: std.ArrayList(u32) = .empty,
    segments: std.ArrayList(Segment) = .empty,
    cur_start: usize = 0,

    fn deinit(self: *Builder) void {
        self.bytes.deinit(self.allocator);
        self.tokens.deinit(self.allocator);
        self.segments.deinit(self.allocator);
    }

    fn appendRaw(self: *Builder, slice: []const u8) Error!void {
        const next_len = std.math.add(usize, self.bytes.items.len, slice.len) catch return error.SkeletonTooLarge;
        if (next_len > self.limits.max_skeleton_bytes) return error.SkeletonTooLarge;
        try self.bytes.appendSlice(self.allocator, slice);
    }

    fn appendJsonString(self: *Builder, raw: []const u8) Error!void {
        if (!std.unicode.utf8ValidateSlice(raw)) return error.InvalidUtf8;
        try self.appendRaw("\"");
        for (raw) |c| {
            switch (c) {
                '"' => try self.appendRaw("\\\""),
                '\\' => try self.appendRaw("\\\\"),
                0x08 => try self.appendRaw("\\b"),
                0x0C => try self.appendRaw("\\f"),
                '\n' => try self.appendRaw("\\n"),
                '\r' => try self.appendRaw("\\r"),
                '\t' => try self.appendRaw("\\t"),
                else => {
                    if (c < 0x20) {
                        const hex = "0123456789abcdef";
                        const esc = [6]u8{ '\\', 'u', '0', '0', hex[c >> 4], hex[c & 0x0F] };
                        try self.appendRaw(&esc);
                    } else {
                        try self.appendRaw(&.{c});
                    }
                },
            }
        }
        try self.appendRaw("\"");
    }

    fn flushBoilerplate(self: *Builder) Error!void {
        if (self.bytes.items.len == self.cur_start) return;
        if (self.segments.items.len >= self.limits.max_segments) return error.TooManySegments;
        const span = self.bytes.items[self.cur_start..];
        const tmp = try self.allocator.alloc(u32, self.limits.max_tokens_per_segment);
        defer self.allocator.free(tmp);
        const tok_count = try self.encoder.encodeFn(self.encoder.ctx, span, tmp);
        if (tok_count > self.limits.max_tokens_per_segment) return error.TokenCapacityExceeded;
        const tok_start = self.tokens.items.len;
        try self.tokens.appendSlice(self.allocator, tmp[0..tok_count]);
        try self.segments.append(self.allocator, .{
            .tag = .boilerplate,
            .bytes_start = self.cur_start,
            .bytes_len = span.len,
            .tokens_start = tok_start,
            .tokens_len = tok_count,
        });
        self.cur_start = self.bytes.items.len;
    }

    fn emitSlot(self: *Builder, kind: ValueKind) Error!void {
        try self.flushBoilerplate();
        if (self.segments.items.len >= self.limits.max_segments) return error.TooManySegments;
        try self.segments.append(self.allocator, .{
            .tag = .value_slot,
            .slot_kind = kind,
        });
    }
};

fn resolveSingleLiteral(prop: PropertySpec, limits: Limits) Error!?[]const u8 {
    if (prop.const_json != null and prop.enum_json.len > 0) return error.InvalidSchema;
    if (prop.const_json) |lit| {
        if (lit.len == 0 or lit.len > limits.max_literal_bytes) return error.InvalidSchema;
        if (!std.unicode.utf8ValidateSlice(lit)) return error.InvalidUtf8;
        return lit;
    }
    if (prop.enum_json.len > 0) {
        for (prop.enum_json, 0..) |item, i| {
            if (item.len == 0 or item.len > limits.max_literal_bytes) return error.InvalidSchema;
            if (!std.unicode.utf8ValidateSlice(item)) return error.InvalidUtf8;
            for (prop.enum_json[0..i]) |prev| {
                if (std.mem.eql(u8, prev, item)) return error.InvalidSchema;
            }
        }
        if (prop.enum_json.len == 1) return prop.enum_json[0];
        return null;
    }
    if (prop.kind == .literal) return error.InvalidSchema;
    return null;
}

fn validateObjectProps(props: []const PropertySpec, limits: Limits, depth: usize) Error!void {
    if (depth > limits.max_depth) return error.DepthLimitExceeded;
    if (props.len > limits.max_properties) return error.TooManyProperties;
    for (props, 0..) |p, i| {
        if (p.name.len == 0 or p.name.len > limits.max_name_bytes) return error.InvalidSchema;
        if (!std.unicode.utf8ValidateSlice(p.name)) return error.InvalidUtf8;
        for (props[0..i]) |prev| {
            if (std.mem.eql(u8, prev.name, p.name)) return error.DuplicatePropertyName;
        }
        if (p.children.len > 0 and p.kind != .object) return error.InvalidSchema;
        _ = try resolveSingleLiteral(p, limits);
        if (p.kind == .object and p.children.len > 0) {
            try validateObjectProps(p.children, limits, depth + 1);
        }
    }
}

/// Compiles object properties into deterministic boilerplate segments; returns true iff closing `}` is certain.
fn compileObjectBody(
    b: *Builder,
    props: []const PropertySpec,
    additional_properties: bool,
    depth: usize,
) Error!bool {
    var emitted: usize = 0;
    var has_optional = false;
    for (props) |p| {
        if (!p.required) {
            has_optional = true;
            break;
        }
        if (emitted > 0) try b.appendRaw(",");
        try b.appendJsonString(p.name);
        try b.appendRaw(":");
        emitted += 1;

        if (try resolveSingleLiteral(p, b.limits)) |lit| {
            try b.appendRaw(lit);
            continue;
        }
        switch (p.kind) {
            .string => {
                try b.appendRaw("\"");
                try b.emitSlot(.string);
            },
            .array => {
                try b.appendRaw("[");
                try b.emitSlot(.array);
            },
            .object => {
                try b.appendRaw("{");
                if (p.children.len > 0) {
                    const child_closed = try compileObjectBody(b, p.children, p.additional_properties, depth + 1);
                    if (child_closed) {
                        try b.appendRaw("}");
                    } else {
                        // Optional child keys remain: stop closing-brace speculation cleanly.
                        return false;
                    }
                } else {
                    try b.emitSlot(.object);
                }
            },
            .integer, .number, .boolean, .null_val => try b.emitSlot(p.kind),
            .literal => return error.InvalidSchema,
        }
    }
    return !has_optional and !additional_properties;
}

/// Compiles one validated `ToolSpec` into an immutable boilerplate skeleton (bytes + token IDs).
pub fn compileTool(
    allocator: std.mem.Allocator,
    spec: ToolSpec,
    limits: Limits,
    encoder: TokenEncoder,
) Error!ToolSkeleton {
    try limits.validate();
    if (spec.name.len == 0 or spec.name.len > limits.max_name_bytes) return error.InvalidSchema;
    if (!std.unicode.utf8ValidateSlice(spec.name)) return error.InvalidUtf8;
    try validateObjectProps(spec.properties, limits, 1);

    var b: Builder = .{ .allocator = allocator, .limits = limits, .encoder = encoder };
    defer b.deinit();

    try b.appendRaw("{\"name\":");
    try b.appendJsonString(spec.name);
    try b.appendRaw(",\"arguments\":{");

    const args_closed = try compileObjectBody(&b, spec.properties, spec.additional_properties, 1);
    if (args_closed) {
        try b.appendRaw("}}");
    }
    try b.flushBoilerplate();

    const name_copy = try allocator.dupe(u8, spec.name);
    errdefer allocator.free(name_copy);
    const bytes_copy = try b.bytes.toOwnedSlice(allocator);
    errdefer allocator.free(bytes_copy);
    const tokens_copy = try b.tokens.toOwnedSlice(allocator);
    errdefer allocator.free(tokens_copy);
    const segs_copy = try b.segments.toOwnedSlice(allocator);
    errdefer allocator.free(segs_copy);

    return .{
        .name = name_copy,
        .bytes = bytes_copy,
        .tokens = tokens_copy,
        .segments = segs_copy,
        .closed = args_closed,
        .is_byte_level = (encoder.encodeFn == TokenEncoder.byte_level.encodeFn),
    };
}
