const std = @import("std");
const Allocator = std.mem.Allocator;
const boundary = @import("boundary.zig");

pub const max_stops = 8;
pub const max_slots = 4 + max_stops;
pub const max_attr = 64;
pub const max_key = 16;

pub const Config = struct {
    stop_sequences: []const []const u8 = &.{},
    think: bool = true,
    /// The prompt already opened `<think>`, so output starts inside thinking.
    starts_in_thinking: bool = false,
    /// Delta scratch; text, thinking and arguments are emitted in pieces of at most this many bytes.
    scratch_bytes: usize = 1024,
    /// Bytes held for a tool header before its call is committed; past this the header is plain text.
    max_header_bytes: usize = 512,
    max_name_bytes: usize = 128,
    max_argument_bytes: usize = 1024 * 1024,
    /// Types `<parameter=K>` values, which carry no type of their own; null keeps every one a JSON string.
    typer: ?Typer = null,
};

/// The caller's reading of a `<parameter=K>` value by the offered tool's schema.
pub const Typer = struct {
    ctx: *anyopaque,
    /// Whether the value of `key` in tool `name` is held whole and given to `encodeFn` instead of streamed as a string.
    typedFn: *const fn (ctx: *anyopaque, name: []const u8, key: []const u8) Allocator.Error!bool,
    /// One strict JSON value for the value `typedFn` accepted last, valid until the next call; else the call drops.
    encodeFn: *const fn (ctx: *anyopaque, value: []const u8) Allocator.Error![]const u8,
};

pub const InitError = Allocator.Error || error{
    TooManyStops,
    EmptyStop,
    StopTooLong,
    InvalidStopUtf8,
    ScratchTooSmall,
    HeaderTooSmall,
    NameLimitInvalid,
};

pub const Fire = enum(u8) {
    think_open,
    think_close,
    block_open,
    block_close,
    invoke_open,
    invoke_close,
    param_open,
    param_close,
    stop,
};

pub const Slot = struct { fire: Fire, arg: u8 = 0 };

pub const State = enum {
    text,
    thinking,
    idle,
    json_head,
    json_args,
    json_tail,
    inv_name,
    inv_attrs,
    body,
    key,
    key_attrs,
    value,
    discard,
    done,
};

pub const Head = enum { key1_open, key1, colon1, name_open, name, after_name, key2_open, key2, colon2, value_start };

pub const Step = enum { consumed, retry };

pub const Active = struct {
    pats: [max_slots][]const u8 = undefined,
    slots: [max_slots]Slot = undefined,
    n: usize = 0,

    pub fn add(a: *Active, pat: []const u8, slot: Slot) void {
        a.pats[a.n] = pat;
        a.slots[a.n] = slot;
        a.n += 1;
    }
};
