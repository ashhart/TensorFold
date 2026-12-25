// What a C compiler makes of control_block.h, one number at a time, for layout_test.zig to hold against Zig's.
#include "control_block.h"
#include <stddef.h>

#define AT(type, field) (unsigned int)offsetof(type, field)

static const unsigned int numbers[] = {
    sizeof(TfDecodeControlBlock),
    AT(TfDecodeControlBlock, setup),
    AT(TfDecodeControlBlock, dev),
    AT(TfDecodeControlBlock, host),
    sizeof(TfDecodeSetup),
    AT(TfDecodeSetup, abi),
    AT(TfDecodeSetup, bytes),
    AT(TfDecodeSetup, ring),
    AT(TfDecodeSetup, kv_table),
    AT(TfDecodeSetup, seed),
    AT(TfDecodeSetup, ring_slots),
    AT(TfDecodeSetup, vocab),
    AT(TfDecodeSetup, page_rows),
    AT(TfDecodeSetup, kv_pages),
    AT(TfDecodeSetup, budget),
    AT(TfDecodeSetup, burst_rounds),
    AT(TfDecodeSetup, window),
    AT(TfDecodeSetup, stop_count),
    AT(TfDecodeSetup, reserved),
    AT(TfDecodeSetup, stops),
    sizeof(TfDecodeDevice),
    AT(TfDecodeDevice, state),
    AT(TfDecodeDevice, head),
    AT(TfDecodeDevice, emitted),
    AT(TfDecodeDevice, rounds),
    AT(TfDecodeDevice, draw_at),
    AT(TfDecodeDevice, accept_mask),
    AT(TfDecodeDevice, kv_rows),
    AT(TfDecodeDevice, pending),
    AT(TfDecodeDevice, fault),
    AT(TfDecodeDevice, undrafted),
    AT(TfDecodeDevice, retries),
    AT(TfDecodeDevice, reserved),
    AT(TfDecodeDevice, round),
    AT(TfDecodeDevice, reserved_round),
    sizeof(TfDecodeMatch),
    AT(TfDecodeMatch, rows),
    AT(TfDecodeMatch, vocab),
    AT(TfDecodeMatch, budget),
    AT(TfDecodeMatch, eos_count),
    sizeof(TfDecodeHost),
    AT(TfDecodeHost, tail),
    AT(TfDecodeHost, yield),
    AT(TfDecodeHost, cancel),
    AT(TfDecodeHost, reserved),
    TF_DECODE_ABI,
    TF_DECODE_BLOCK_BYTES,
    TF_DECODE_MAX_STOPS,
    TF_DECODE_IDLE,
    TF_DECODE_RUNNING,
    TF_DECODE_BURST_DONE,
    TF_DECODE_RING_FULL,
    TF_DECODE_KV_FULL,
    TF_DECODE_YIELDED,
    TF_DECODE_EOS,
    TF_DECODE_LENGTH,
    TF_DECODE_CANCELLED,
    TF_DECODE_FAULT,
    TF_DECODE_FAULT_NONE,
    TF_DECODE_FAULT_NONFINITE,
    TF_DECODE_FAULT_BAD_TREE,
    TF_DECODE_FAULT_BAD_PICK,
    TF_DECODE_FAULT_BAD_RESULT,
};

unsigned int tf_decode_layout_count(void) {
    return sizeof(numbers) / sizeof(numbers[0]);
}

unsigned int tf_decode_layout_number(unsigned int index) {
    return numbers[index];
}

unsigned int tf_decode_layout_record(unsigned int lap, unsigned int end, unsigned int low) {
    return lap << TF_DECODE_LAP_SHIFT | (end ? TF_DECODE_END_FLAG : 0) | low;
}
