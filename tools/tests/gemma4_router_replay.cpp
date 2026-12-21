// Host execution of the actual router body, with synchronized warp shuffles and a bounds-checking scale table.
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

using __nv_bfloat16 = float;
struct Index { int x; };
static thread_local Index threadIdx;
static const Index blockIdx = {0};
static pthread_barrier_t barrier;
static uint32_t shuffle[32];

template <class T> static T exchange(T value, int source) {
  const int lane = threadIdx.x;
  memcpy(&shuffle[lane], &value, 4);
  pthread_barrier_wait(&barrier);
  T result;
  memcpy(&result, &shuffle[source], 4);
  pthread_barrier_wait(&barrier);
  return result;
}
template <class T> static T __shfl_xor_sync(unsigned, T value, int offset) {
  return exchange(value, threadIdx.x ^ offset);
}
static float __shfl_sync(unsigned, float value, int source) { return exchange(value, source); }
static float __bfloat162float(float value) { return value; }
static float __fadd_rn(float a, float b) { return a + b; }
static float __fsub_rn(float a, float b) { return a - b; }
static float __fdiv_rn(float a, float b) { return a / b; }
static float __fmul_rn(float a, float b) { return a * b; }

struct Scale {
  float values[128];
  int experts;
  mutable int oob = 0;
  float operator[](int index) const {
    if (index < 0 || index >= experts) {
      __atomic_fetch_add(&oob, 1, __ATOMIC_RELAXED);
      return NAN;
    }
    return values[index];
  }
};

#include "router.inc"

struct Result {
  int picks[8], members[8], items[24], counts[2];
  float weights[8];
  int oob;
};
struct Launch {
  bool fixed;
  const float* scores;
  Scale* scale;
  Result* out;
  int experts, top, rows, lane;
};
static void* laneMain(void* context) {
  const Launch& a = *static_cast<Launch*>(context);
  threadIdx.x = a.lane;
  auto kernel = a.fixed ? candidate : original;
  kernel(a.scores, *a.scale, a.out->picks, a.out->weights, a.out->members,
         a.out->items, a.out->counts, a.rows, a.experts, a.top);
  return nullptr;
}
static Result run(bool fixed, const float* scores, int experts, int top, int rows) {
  Result result;
  memset(&result, 0xa5, sizeof(result));
  Scale scale = {};
  scale.experts = experts;
  for (int e = 0; e < experts; ++e) scale.values[e] = 0.5f + e / 128.0f;
  Launch args[32];
  pthread_t threads[32];
  assert(pthread_barrier_init(&barrier, nullptr, 32) == 0);
  for (int lane = 0; lane < 32; ++lane) {
    args[lane] = {fixed, scores, &scale, &result, experts, top, rows, lane};
    assert(pthread_create(&threads[lane], nullptr, laneMain, &args[lane]) == 0);
  }
  for (auto thread : threads) assert(pthread_join(thread, nullptr) == 0);
  assert(pthread_barrier_destroy(&barrier) == 0);
  result.oob = scale.oob;
  return result;
}
static float bf16(uint16_t value) {
  const uint32_t word = uint32_t(value) << 16;
  float result;
  memcpy(&result, &word, 4);
  return result;
}
static void legal(const Result& a, int experts, int top, int rows) {
  assert(a.oob == 0);
  for (int k = 0; k < top; ++k) {
    assert(a.picks[k] >= 0 && a.picks[k] < experts);
    for (int j = 0; j < k; ++j) assert(a.picks[j] != a.picks[k]);
    if (rows == 1) {
      assert(a.members[k] == k);
      assert(a.items[3*k] == a.picks[k]);
      assert(a.items[3*k+1] == k && a.items[3*k+2] == 1);
    }
  }
  if (rows == 1) assert(a.counts[0] == top && a.counts[1] == top);
  else {
    const unsigned char* start = reinterpret_cast<const unsigned char*>(a.members);
    const unsigned char* end = reinterpret_cast<const unsigned char*>(a.counts + 2);
    for (auto p = start; p < end; ++p) assert(*p == 0xa5);
  }
}

int main() {
  int finite = 0, nonfinite = 0, baseline_oob = 0;
  const int expert_cases[] = {8, 31, 32, 33, 64, 127, 128};
  const int row_cases[] = {1, 2};
  for (int experts : expert_cases) {
    for (int top = 1; top <= 8; ++top) {
      for (int rows : row_cases) {
        for (int kind = 0; kind < 9; ++kind) {
          float scores[128];
          uint32_t random = 12345;
          for (int e = 0; e < experts; ++e) {
            random = random * 1664525u + 1013904223u;
            scores[e] = kind == 0 ? 0.0f : kind == 1 ? float(e % 4) : kind == 2 ? float(e) / 8 :
                        kind == 3 ? bf16(uint16_t((random >> 16) & 0xfeffu)) :
                        kind == 4 ? bf16(e == 0 ? 0x7f7f : 0xff7f) :
                        kind == 5 ? bf16(e & 1 ? 0x8000 : 0) : float(e % 7) / 4;
          }
          if (kind >= 6) scores[kind == 6 ? 0 : kind == 7 ? experts / 2 : experts - 1] = -INFINITY;
          const Result old = run(false, scores, experts, top, rows);
          const Result fixed = run(true, scores, experts, top, rows);
          legal(old, experts, top, rows);
          legal(fixed, experts, top, rows);
          assert(memcmp(old.picks, fixed.picks, sizeof(old.picks)) == 0);
          assert(memcmp(old.weights, fixed.weights, sizeof(old.weights)) == 0);
          assert(memcmp(old.members, fixed.members, sizeof(old.members)) == 0);
          assert(memcmp(old.items, fixed.items, sizeof(old.items)) == 0);
          assert(memcmp(old.counts, fixed.counts, sizeof(old.counts)) == 0);
          if (kind == 0 || kind == 5) for (int k = 0; k < top; ++k) assert(fixed.picks[k] == k);
          ++finite;
        }
        for (int kind = 0; kind < 7; ++kind) {
          float scores[128];
          for (int e = 0; e < experts; ++e) scores[e] = kind == 6 ? -INFINITY : float(e % 5);
          if (kind < 6) scores[kind % 3 == 0 ? 0 : kind % 3 == 1 ? experts / 2 : experts - 1] =
              kind < 3 ? NAN : INFINITY;
          const Result old = run(false, scores, experts, top, rows);
          const Result fixed = run(true, scores, experts, top, rows);
          assert(old.oob == top);
          baseline_oob += old.oob;
          legal(fixed, experts, top, rows);
          for (int k = 0; k < top; ++k) {
            assert(old.picks[k] == 0x7fffffff);
            assert(fixed.picks[k] == k);
            assert(isnan(fixed.weights[k]));
          }
          ++nonfinite;
        }
      }
    }
  }
  printf("PASS: %d finite/tie/single--Inf bit-exact replays; %d nonfinite replays; "
         "%d original OOB scale reads; 0 candidate OOB reads; legal distinct picks and fused plans; NaN retained\n",
         finite, nonfinite, baseline_oob);
}
