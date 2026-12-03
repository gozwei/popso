#include "milp/core/heap_count.hpp"

#include <cstddef>
#include <cstdlib>
#include <mutex>
#include <new>

#if defined(__APPLE__)
#include <malloc/malloc.h>
#define POPSO_BLOCK_SIZE(p) static_cast<long long>(malloc_size(p))
#elif defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#define POPSO_BLOCK_SIZE(p) static_cast<long long>(malloc_usable_size(p))
#elif defined(_WIN32)
#include <malloc.h>
#define POPSO_BLOCK_SIZE(p) static_cast<long long>(_msize(p))
#endif

namespace milp::heap {

namespace {

// A thread's cell: written by its thread only, summed by counted() under g_mu. Linked while the thread lives; at its
// end the value goes to g_retired.
struct Cell {
  std::atomic<long long> v{0};
  Cell* prev = nullptr;
  Cell* next = nullptr;
};

std::atomic<bool> g_on{false};
std::atomic<long long> g_retired{0};
std::mutex g_mu;
Cell* g_head = nullptr;

// Trivial thread-locals only on the counting path (an allocation can come during a thread's teardown).
thread_local Cell* tl_cell = nullptr;
thread_local int tl_state = 0;  // 0 no cell yet, 1 cell being made or live, 2 thread ending
thread_local std::atomic<long long>* tl_to = nullptr;

struct CellOwner {
  Cell cell;
  CellOwner() {
    std::lock_guard<std::mutex> lk(g_mu);
    cell.next = g_head;
    if (g_head) g_head->prev = &cell;
    g_head = &cell;
  }
  ~CellOwner() {
    {
      std::lock_guard<std::mutex> lk(g_mu);
      if (cell.prev) cell.prev->next = cell.next;
      else g_head = cell.next;
      if (cell.next) cell.next->prev = cell.prev;
      g_retired.fetch_add(cell.v.load(std::memory_order_relaxed), std::memory_order_relaxed);
    }
    tl_cell = nullptr;
    tl_state = 2;
  }
};

void add(long long d) {
  if (std::atomic<long long>* to = tl_to) {
    to->fetch_add(d, std::memory_order_relaxed);
    return;
  }
  if (!tl_cell) {
    if (tl_state != 0) {  // the cell is being made (an allocation inside) or the thread is ending
      g_retired.fetch_add(d, std::memory_order_relaxed);
      return;
    }
    tl_state = 1;
    static thread_local CellOwner owner;
    tl_cell = &owner.cell;
  }
  // One writer: no read-modify-write needed.
  tl_cell->v.store(tl_cell->v.load(std::memory_order_relaxed) + d, std::memory_order_relaxed);
}

inline void on_alloc(void* p) {
#ifdef POPSO_BLOCK_SIZE
  if (p && g_on.load(std::memory_order_relaxed)) add(POPSO_BLOCK_SIZE(p));
#else
  (void)p;
#endif
}

inline void on_free(void* p) {
#ifdef POPSO_BLOCK_SIZE
  if (p && g_on.load(std::memory_order_relaxed)) add(-POPSO_BLOCK_SIZE(p));
#else
  (void)p;
#endif
}

}  // namespace

bool enable() {
#ifdef POPSO_BLOCK_SIZE
  g_on.store(true);
  return true;
#else
  return false;
#endif
}

bool enabled() { return g_on.load(std::memory_order_relaxed); }

long long counted() {
  std::lock_guard<std::mutex> lk(g_mu);
  long long s = g_retired.load(std::memory_order_relaxed);
  for (const Cell* c = g_head; c; c = c->next) s += c->v.load(std::memory_order_relaxed);
  return s;
}

Redirect::Redirect(std::atomic<long long>* to) : prev_(tl_to) { tl_to = to; }
Redirect::~Redirect() { tl_to = prev_; }

}  // namespace milp::heap

// Replacements of the global (unaligned) allocation functions: malloc / free as the standard library's, plus the
// count. The aligned forms stay the library's (they are not counted).
namespace {

void* counted_alloc(std::size_t n) {
  for (;;) {
    void* p = std::malloc(n ? n : 1);
    if (p) {
      milp::heap::on_alloc(p);
      return p;
    }
    std::new_handler h = std::get_new_handler();
    if (!h) throw std::bad_alloc();
    h();
  }
}

void* counted_alloc_nothrow(std::size_t n) noexcept {
  try {
    return counted_alloc(n);
  } catch (...) {
    return nullptr;
  }
}

void counted_free(void* p) noexcept {
  milp::heap::on_free(p);
  std::free(p);
}

}  // namespace

void* operator new(std::size_t n) { return counted_alloc(n); }
void* operator new[](std::size_t n) { return counted_alloc(n); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept { return counted_alloc_nothrow(n); }
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept { return counted_alloc_nothrow(n); }
void operator delete(void* p) noexcept { counted_free(p); }
void operator delete[](void* p) noexcept { counted_free(p); }
void operator delete(void* p, std::size_t) noexcept { counted_free(p); }
void operator delete[](void* p, std::size_t) noexcept { counted_free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { counted_free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { counted_free(p); }
