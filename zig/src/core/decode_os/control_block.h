// The shader side of control_block.zig, for Metal, CUDA and C; layout_test.zig holds the two layouts together.
#ifndef TF_DECODE_OS_CONTROL_BLOCK_H
#define TF_DECODE_OS_CONTROL_BLOCK_H

typedef unsigned int tf_decode_u32;
#ifdef __METAL_VERSION__
typedef ulong tf_decode_u64;
#else
typedef unsigned long long tf_decode_u64;
#endif

enum {
    TF_DECODE_ABI = 1,
    TF_DECODE_BLOCK_BYTES = 512,
    TF_DECODE_MAX_STOPS = 32,
    TF_DECODE_END_FLAG = 1 << 24,
    TF_DECODE_LAP_SHIFT = 25
};

enum {
    TF_DECODE_IDLE = 0,
    TF_DECODE_RUNNING = 1,
    TF_DECODE_BURST_DONE = 2,
    TF_DECODE_RING_FULL = 3,
    TF_DECODE_KV_FULL = 4,
    TF_DECODE_YIELDED = 5,
    TF_DECODE_EOS = 16,
    TF_DECODE_LENGTH = 17,
    TF_DECODE_CANCELLED = 18,
    TF_DECODE_FAULT = 19
};

enum {
    TF_DECODE_FAULT_NONE = 0,
    TF_DECODE_FAULT_NONFINITE = 1,
    TF_DECODE_FAULT_BAD_TREE = 2,
    TF_DECODE_FAULT_BAD_PICK = 3,
    TF_DECODE_FAULT_BAD_RESULT = 4
};

typedef struct TfDecodeSetup {
    tf_decode_u32 abi;
    tf_decode_u32 bytes;
    tf_decode_u64 ring;
    tf_decode_u64 kv_table;
    tf_decode_u64 seed;
    tf_decode_u32 ring_slots;
    tf_decode_u32 vocab;
    tf_decode_u32 page_rows;
    tf_decode_u32 kv_pages;
    tf_decode_u32 budget;
    tf_decode_u32 burst_rounds;
    tf_decode_u32 window;
    tf_decode_u32 stop_count;
    tf_decode_u32 reserved[16];
    tf_decode_u32 stops[TF_DECODE_MAX_STOPS];
} TfDecodeSetup;

typedef struct TfDecodeMatch {
    tf_decode_u32 rows;
    tf_decode_u32 vocab;
    tf_decode_u32 budget;
    tf_decode_u32 eos_count;
} TfDecodeMatch;

typedef struct TfDecodeDevice {
    tf_decode_u32 state;
    tf_decode_u32 head;
    tf_decode_u32 emitted;
    tf_decode_u32 rounds;
    tf_decode_u64 draw_at;
    tf_decode_u64 accept_mask;
    tf_decode_u32 kv_rows;
    tf_decode_u32 pending;
    tf_decode_u32 fault;
    tf_decode_u32 undrafted;
    tf_decode_u32 retries;
    tf_decode_u32 reserved[3];
    TfDecodeMatch round;
    tf_decode_u32 reserved_round[12];
} TfDecodeDevice;

typedef struct TfDecodeHost {
    tf_decode_u32 tail;
    tf_decode_u32 yield;
    tf_decode_u32 cancel;
    tf_decode_u32 reserved[29];
} TfDecodeHost;

// `dev` is the Zig block's `device`, a word that Metal reserves for an address space.
typedef struct TfDecodeControlBlock {
    TfDecodeSetup setup;
    TfDecodeDevice dev;
    TfDecodeHost host;
} TfDecodeControlBlock;

#endif
