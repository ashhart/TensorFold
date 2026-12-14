// One-shot TP mailbox kernels (split across mailbox_*.cuh); compiled into tp_mailbox.fatbin.
#include "mailbox_common.cuh"

using namespace tftp;

// Present in images whose MailArgs / MailArgsN carry the row fields and whose kernels take kGatherRows and kPick (ma...
extern "C" __global__ void tp_mailbox_rows_abi() {}

extern "C" __global__ void __launch_bounds__(512) tp_mailbox(MailArgs a) {
    __shared__ uint32_t s_head[2];  // poison, seq
    __shared__ uint32_t s_bad;
    const uint32_t tid = threadIdx.x;
    const uint32_t gdim = gridDim.x;
    const uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid;
    const uint64_t stride = static_cast<uint64_t>(gdim) * blockDim.x;

    // a poisoned transport does nothing (the host raises on its next check); poison and epoch in one round trip
    if (tid == 0) {
        s_head[0] = ld_relaxed_gpu(a.state + 2);
        s_head[1] = ld_relaxed_gpu(a.state) + 1u;
        s_bad = 0u;
    }
    __syncthreads();
    if (s_head[0] != 0u) {
        return;
    }
    const uint32_t seq = s_head[1];
    const uint64_t slot = seq & 1u;
    const uint64_t flag_at = (slot * kMaxBlocks + blockIdx.x) * kFlagStride;

    // 1. this block's share of the shard into the peer's inbox, then its flag after it (system-scope release)
    if (a.mode == kPick) {
        stage_pairs(a.peer_slots + slot * a.slot_bytes, a.in, a.nbytes, index, stride);
    } else if (a.mode == kSumQ16) {
        copy_q16_slices(a.peer_slots + slot * a.slot_bytes, a.in, a.nbytes, index, stride);
    } else {
        copy_bytes<false>(a.peer_slots + slot * a.slot_bytes, a.in, a.nbytes, index, stride);
    }
    // The release is cumulative: bar.sync has ordered every thread's stores before thread 0's, so st.release.sys mak...
    __syncthreads();
    if (tid == 0) {
        st_release_sys(a.peer_flags + flag_at, seq);
    }
    // the local shard while the peer's writes travel
    if (a.mode == kGather) {
        copy_bytes<false>(a.out + static_cast<uint64_t>(a.rank) * a.nbytes, a.in, a.nbytes, index, stride);
    } else if (a.mode == kGatherRows) {
        copy_rows<false>(a.out + a.rank * a.rank_stride, a.out_pitch, a.in, a.row_bytes, a.nbytes, index, stride);
    }

    // 2. the peer's block of the same index (it wrote exactly the bytes this block reads)
    if (tid == 0) {
        uint32_t seen = 0u, why = 0u, waited = 0u;
        if (!wait_flag(a.my_flags + flag_at, seq, a.ctrl, a.timeout_ns, &seen, &why, &waited)) {
            s_bad = 1u;
            fail_record(a.state + 2, a.ctrl + kCtrlRank + 8u * a.rank, seq, seen, blockIdx.x, why, waited);
        }
    }
    __syncthreads();

    // 3. copy out, gated by this block's own wait
    if (s_bad == 0u) {
        const uint8_t *inbox = a.my_slots + slot * a.slot_bytes;
        switch (a.mode) {
            case kGather:
                copy_bytes<true>(a.out + static_cast<uint64_t>(1u - a.rank) * a.nbytes, inbox, a.nbytes, index,
                                 stride);
                break;
            case kExchange:
                copy_bytes<true>(a.out, inbox, a.nbytes, index, stride);
                break;
            case kSumF32:
                sum_bytes<false>(a.out, a.in, inbox, a.nbytes, a.rank, index, stride);
                break;
            case kGatherRows:
                copy_rows<true>(a.out + (1u - a.rank) * a.rank_stride, a.out_pitch, inbox, a.row_bytes, a.nbytes,
                                index, stride);
                break;
            case kPick:
                pick_pairs(a.out, a.in, inbox, a.nbytes, a.rank, index, stride);
                break;
            case kSumQ16:
                sum_q16_bytes(a.out, a.in, inbox, a.nbytes, a.rank, index, stride);
                break;
            default:
                sum_bytes<true>(a.out, a.in, inbox, a.nbytes, a.rank, index, stride);
                break;
        }
    }

    // 4. the last block publishes the epoch, unless a wait of this launch failed (later launches stay no-ops)
    __syncthreads();
    if (tid == 0) {
        // the counter is back at 0 for the next launch (stream order), whatever its grid
        const bool last = gdim == 1u || atom_add_acq_rel_gpu(a.state + 1, 1u) == gdim - 1u;
        const bool ok = gdim == 1u ? s_bad == 0u : ld_relaxed_gpu(a.state + 2) == 0u;
        if (last && gdim > 1u) {
            st_release_gpu(a.state + 1, 0u);
        }
        if (last && ok) {
            st_release_gpu(a.state, seq);
        }
    }
}

#include "mailbox_ep32.cuh"
#include "mailbox_moe_wb.cuh"
#include "mailbox_ce.cuh"
#include "roce_device.cuh"
#include "mailbox_n.cuh"
