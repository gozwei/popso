#pragma once
// Resident memory of this process, for enforcing --mem-limit on everything the
// solver allocates (estimates of individual structures miss some of it), and the
// machine's memory, from which that limit's default comes.

#include <string>

namespace milp {

// The physical memory this process can use, in MB: the machine's, or on Linux the limit of its control group (a
// container, a batch job) where that is smaller. 0 where it cannot be read.
long long physical_memory_mb();

// The default of --mem-limit on a machine with that much memory: half of it, at least 4096 MB (0, unknown: 4096).
long long default_mem_limit_mb(long long physical_mb);

// The same for this machine, read once per process.
long long default_mem_limit_mb();

// The smallest memory limit in bytes on the way from a process's control group up to the root, versions 1 and 2; 0:
// none. membership: the file that names the groups (/proc/self/cgroup); mount: where they are (/sys/fs/cgroup).
// Used on Linux only; plain file reading, so the tests run it everywhere.
long long cgroup_memory_limit(const std::string& membership, const std::string& mount);

// Memory charged to this process in bytes (resident set; macOS: physical footprint), or 0 where it
// cannot be measured.
long long resident_bytes();

// Asks the allocator to return freed memory it keeps cached to the OS (macOS: malloc pressure
// relief; glibc: malloc_trim). A no-op elsewhere.
void release_free_memory();

}  // namespace milp
