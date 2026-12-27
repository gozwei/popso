#include "milp/core/memory.hpp"

#include <algorithm>
#include <fstream>
#include <string>

#if defined(__APPLE__)
// Recent macOS SDKs use C11 _Static_assert in the Mach headers, which g++ does not accept in C++.
#if defined(__GNUC__) && !defined(__clang__) && !defined(_Static_assert)
#define _Static_assert static_assert
#define POPSO_DEFINED_STATIC_ASSERT
#endif
#include <mach/mach.h>
#include <malloc/malloc.h>
#include <sys/sysctl.h>
#ifdef POPSO_DEFINED_STATIC_ASSERT
#undef _Static_assert
#undef POPSO_DEFINED_STATIC_ASSERT
#endif
#elif defined(__linux__)
#include <unistd.h>

#include <cstdio>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#if defined(_MSC_VER)
#pragma comment(lib, "psapi.lib")  // also linked by CMake; keeps other build systems working
#endif
#endif

namespace milp {

namespace {

constexpr long long kMinDefaultMb = 4096;

// Lowers *best (0: none yet) to the number in a control group's limit file. No file, or "max": no limit there.
void take_limit(const std::string& file, long long* best) {
  std::ifstream in(file);
  long long v = 0;
  if (in >> v && v > 0 && (*best == 0 || v < *best)) *best = v;
}

}  // namespace

long long cgroup_memory_limit(const std::string& membership, const std::string& mount) {
  std::ifstream in(membership);
  long long best = 0;
  std::string line;
  while (std::getline(in, line)) {  // "0::/path" (version 2) or "5:memory:/path" (version 1, maybe "5:cpu,memory:/path")
    const size_t a = line.find(':');
    const size_t b = a == std::string::npos ? a : line.find(':', a + 1);
    if (b == std::string::npos) continue;
    const std::string controllers = "," + line.substr(a + 1, b - a - 1) + ",";
    const bool v2 = controllers == ",,";
    if (!v2 && controllers.find(",memory,") == std::string::npos) continue;
    const std::string base = v2 ? mount : mount + "/memory";
    const char* file = v2 ? "/memory.max" : "/memory.limit_in_bytes";
    // Every ancestor's limit holds too. In a container the path can be the host's, which does not exist here: the
    // walk then ends at the mount's root, the container's own group.
    std::string group = line.substr(b + 1);
    while (!group.empty()) {
      if (group.back() != '/') take_limit(base + group + file, &best);
      group.resize(group.rfind('/') == std::string::npos ? 0 : group.rfind('/'));
    }
    take_limit(base + file, &best);
  }
  return best;
}

long long physical_memory_mb() {
#if defined(__APPLE__)
  long long bytes = 0;
  size_t size = sizeof(bytes);
  if (sysctlbyname("hw.memsize", &bytes, &size, nullptr, 0) != 0) return 0;
  return bytes >> 20;
#elif defined(__linux__)
  const long long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGESIZE);
  const long long machine = pages > 0 && page > 0 ? pages * page : 0;
  const long long group = cgroup_memory_limit("/proc/self/cgroup", "/sys/fs/cgroup");
  return (machine > 0 && group > 0 ? std::min(machine, group) : std::max(machine, group)) >> 20;
#elif defined(_WIN32)
  MEMORYSTATUSEX status;
  status.dwLength = sizeof(status);
  if (!GlobalMemoryStatusEx(&status)) return 0;
  return static_cast<long long>(status.ullTotalPhys >> 20);
#else
  return 0;
#endif
}

long long default_mem_limit_mb(long long physical_mb) { return std::max(kMinDefaultMb, physical_mb / 2); }

long long default_mem_limit_mb() {
  static const long long mb = default_mem_limit_mb(physical_memory_mb());
  return mb;
}

long long resident_bytes() {
#if defined(__APPLE__)
  // The physical footprint: what the OS charges the process. The resident size also counts pages
  // malloc has freed and marked reusable (they stay resident until reused or reclaimed), so after
  // large frees it overstates the memory in use by up to the freed amount.
  task_vm_info_data_t vm;
  mach_msg_type_number_t vcount = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm), &vcount) == KERN_SUCCESS) {
    return static_cast<long long>(vm.phys_footprint);
  }
  mach_task_basic_info_data_t info;
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS) {
    return 0;
  }
  return static_cast<long long>(info.resident_size);
#elif defined(__linux__)
  std::FILE* f = std::fopen("/proc/self/statm", "r");
  if (!f) return 0;
  long long pages = 0, resident = 0;
  const int n = std::fscanf(f, "%lld %lld", &pages, &resident);
  std::fclose(f);
  return n == 2 ? resident * static_cast<long long>(sysconf(_SC_PAGESIZE)) : 0;
#elif defined(_WIN32)
  PROCESS_MEMORY_COUNTERS pmc;
  if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) return 0;
  return static_cast<long long>(pmc.WorkingSetSize);
#else
  return 0;
#endif
}

void release_free_memory() {
#if defined(__APPLE__)
  malloc_zone_pressure_relief(nullptr, 0);
#elif defined(__linux__) && defined(__GLIBC__)
  malloc_trim(0);
#endif
}

}  // namespace milp
