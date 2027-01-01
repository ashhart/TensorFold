// tf_index_scores' bits for one query row a block: an image of its own, so sparse_index.cu's stays as it is.
#include "common/index_tiles.cuh"
#include "common/qmm_frag.cuh"

// grid (ceil(ld / 128), rows), 128 threads, (128 + H) * 4 bytes of dynamic shared memory.
extern "C" __global__ void __launch_bounds__(128)
    tf_index_scores_r1(const __nv_bfloat16* q, const __nv_bfloat16* k, int64_t ks, const float* w, const int* counts,
                       float* out, int64_t ld, int n, int H, int hk, float scale, int relu, int max, int rows) {
  qmm_frag::grid_launch();
  qmm_frag::grid_wait();
  tf_iscore::scores_rows<1>(q, k, ks, w, counts, out, ld, n, H, hk, scale, relu, max, rows);
}
