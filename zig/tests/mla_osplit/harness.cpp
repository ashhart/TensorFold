// The host simulator's C ABI: tf_mla_chunks_r16, tf_mla_chunks_osplit_r32 or a planted fault over a block range.
#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include "sim.h"
#include "mla_osplit_gen.inc"

struct TfMlaLaunch {
  const uint16_t* qa;
  const uint16_t* lc;
  const int* pos;
  const int* tok;
  const int* cnt;
  float* po;
  float* pm;
  float* pl;
  int64_t rows, heads, w;
  float scale;
  int sparse;
  const int* pt;
  int64_t pstep;
  int z0, z1;
};

static const TfMlaLaunch* launch_now;
static int form_now;

static void thunk() {
  const TfMlaLaunch& l = *launch_now;
  auto* qa = reinterpret_cast<const __nv_bfloat16*>(l.qa);
  auto* lc = reinterpret_cast<const __nv_bfloat16*>(l.lc);
  if (form_now == 0)
    tf_mla_chunks_r16(qa, lc, l.pos, l.tok, l.cnt, l.po, l.pm, l.pl, l.rows, l.heads, l.w, l.scale, l.sparse, l.pt, l.pstep);
  else if (form_now == 1)
    tf_mla_chunks_osplit_r32(qa, lc, l.pos, l.tok, l.cnt, l.po, l.pm, l.pl, l.rows, l.heads, l.w, l.scale, l.sparse, l.pt,
                             l.pstep);
  else
    tf_mla_fault(form_now - 2, qa, lc, l.pos, l.tok, l.cnt, l.po, l.pm, l.pl, l.rows, l.heads, l.w, l.scale, l.sparse, l.pt,
                 l.pstep);
}

// Form 0: the 16-head tiles; 1: the 32-head tiles; 2 + k: planted fault k. Blocks (row, head tile, chunk in [z0, z1)).
extern "C" void tf_mla_host_run(int form, const TfMlaLaunch* l) {
  const int hb = form == 0 ? 16 : 32;
  launch_now = l;
  form_now = form;
  for (int z = l->z0; z < l->z1; ++z)
    for (int64_t y = 0; y < (l->heads + hb - 1) / hb; ++y)
      for (int64_t x = 0; x < l->rows; ++x) {
        sim::block_at = {(unsigned)x, (unsigned)y, (unsigned)z};
        sim::run_block(256, thunk);
      }
}

extern "C" int tf_mla_host_faults() { return tf_mla_faults; }

// A fault in a child process: 0 when it ran to the end, 1 when it crashed, aborted or overran its 120 s.
extern "C" int tf_mla_host_isolated(int form, const TfMlaLaunch* l) {
  const pid_t child = fork();
  if (child < 0) return -1;
  if (child == 0) {
    const int quiet[] = {SIGSEGV, SIGBUS, SIGABRT, SIGFPE, SIGILL};
    for (int sig : quiet) signal(sig, SIG_DFL);
    alarm(120);
    tf_mla_host_run(form, l);
    _exit(0);
  }
  int status = 0;
  if (waitpid(child, &status, 0) != child) return -1;
  return WIFEXITED(status) && WEXITSTATUS(status) == 0 ? 0 : 1;
}

// Bytes another process's writes reach: a fault's outputs, compared by the parent.
extern "C" void* tf_mla_host_shared(size_t bytes) {
  void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  return p == MAP_FAILED ? nullptr : p;
}

// `bytes` ending on an inaccessible page and starting after one: a read past either edge faults.
extern "C" void* tf_mla_host_guarded(size_t bytes) {
  const size_t page = (size_t)sysconf(_SC_PAGESIZE), span = (bytes + page - 1) / page * page;
  auto* base = static_cast<unsigned char*>(mmap(nullptr, span + 2 * page, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  if (base == MAP_FAILED) return nullptr;
  if (mprotect(base + page, span, PROT_READ | PROT_WRITE) != 0) return nullptr;
  return base + page + span - bytes;
}
