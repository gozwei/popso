#pragma once
// Counted heap: the bytes of the blocks C++ code holds (operator new / delete, replaced in heap_count.cpp), for a
// memory limit that does not depend on the machine (deterministic mode, T-0063). The resident size counts what the
// allocator keeps of freed blocks, the pages it has not handed back, thread stacks and the binary: it differs between
// machines and runs, so a run near its limit stopped at other points. The counted bytes are the allocator's block
// sizes (malloc_size / malloc_usable_size / _msize) of the live blocks: a function of what the program allocated.
//
// Off until enable() (one load and a branch per allocation): the default search is untouched. Blocks allocated
// before and freed after are subtracted, so the count is "net since enable()" plus what was freed of the earlier
// blocks (negative contributions; deterministic like the rest). A thread's counts go to its own cell (summed by
// counted()), or, inside a Redirect, to the given counter: work beside the deterministic rounds (sub-MIP jobs, the FJ
// helper) runs in its own counter, so what the rounds see at a barrier does not depend on how far that work got.

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <vector>

namespace milp::heap {

// An allocator past the count (malloc and free, not operator new): for thread_local scratch buffers. They keep their
// high-water mark per OS thread, and which OS thread runs which virtual worker or sub-MIP job is a race, so their
// summed size would make the count depend on the run (T-0063: two outcomes on one machine).
template <class T>
struct Uncounted {
  using value_type = T;
  Uncounted() noexcept = default;
  template <class U>
  Uncounted(const Uncounted<U>&) noexcept {}
  T* allocate(std::size_t n) {
    if (void* p = std::malloc(n * sizeof(T) != 0 ? n * sizeof(T) : 1)) return static_cast<T*>(p);
    throw std::bad_alloc();
  }
  void deallocate(T* p, std::size_t) noexcept { std::free(p); }
  template <class U>
  bool operator==(const Uncounted<U>&) const noexcept { return true; }
  template <class U>
  bool operator!=(const Uncounted<U>&) const noexcept { return false; }
};
template <class T>
using scratch_vector = std::vector<T, Uncounted<T>>;

// Counts from now on (process-wide; stays on). Returns false where the block size cannot be read (then counted()
// stays 0).
bool enable();
bool enabled();

// Net counted bytes of all threads outside a Redirect (threads that ended included).
long long counted();

// While alive, this thread's counts go to *to (restored at the end; nests).
class Redirect {
 public:
  explicit Redirect(std::atomic<long long>* to);
  ~Redirect();
  Redirect(const Redirect&) = delete;
  Redirect& operator=(const Redirect&) = delete;

 private:
  std::atomic<long long>* prev_;
};

// This thread's counts go to *to from now until it has ended, with what its thread_local buffers free at its end (a
// Redirect in the thread's function is gone by then, and some of those buffers grew past the count). *to must live until
// the thread is joined. null: nothing changes. For a thread whose progress depends on the clock (lp/work_race.cpp).
void redirect_thread(std::atomic<long long>* to);
// The counter that this thread was given so (null: none): a helper thread it starts takes it over,
// redirect_thread(thread_redirect() of the starting thread).
std::atomic<long long>* thread_redirect();

}  // namespace milp::heap
