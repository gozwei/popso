// The default of --mem-limit: half of the machine's memory, at least 4096 MB (core/memory.hpp, T-1216).
#include <filesystem>
#include <fstream>
#include <random>
#include <string>

#include "milp/core/memory.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

TEST(mem_limit_default_rule) {
  CHECK_EQ(default_mem_limit_mb(0), 4096);  // unknown
  CHECK_EQ(default_mem_limit_mb(2048), 4096);
  CHECK_EQ(default_mem_limit_mb(8192), 4096);
  CHECK_EQ(default_mem_limit_mb(16384), 8192);
  CHECK_EQ(default_mem_limit_mb(65536), 32768);
}

TEST(mem_limit_default_in_effect) {
#if defined(__APPLE__) || defined(__linux__) || defined(_WIN32)
  CHECK(physical_memory_mb() > 0);
#endif
  const SolverParams params;
  CHECK(params.mem_limit_mb >= 4096);
  CHECK_EQ(params.mem_limit_mb, default_mem_limit_mb(physical_memory_mb()));
}

TEST(mem_limit_control_groups) {
  namespace fs = std::filesystem;
  // Its own directory per run: the tests of several builds may run at the same time.
  const fs::path root = fs::temp_directory_path() / ("milp_test_cgroup_" + std::to_string(std::random_device{}()));
  auto write = [&](const std::string& file, const std::string& text) {
    const fs::path p = root / file;
    fs::create_directories(p.parent_path());
    std::ofstream(p) << text << "\n";
  };
  auto limit = [&](const std::string& groups) {
    write("groups", groups);
    return cgroup_memory_limit((root / "groups").string(), (root / "fs").string());
  };
  CHECK_EQ(cgroup_memory_limit((root / "absent").string(), (root / "fs").string()), 0);
  CHECK_EQ(limit("0::/"), 0);  // no limit file
  // Version 2: the smallest on the way up; "max" is none.
  write("fs/job/step/memory.max", "max");
  CHECK_EQ(limit("0::/job/step"), 0);
  write("fs/job/memory.max", "3000000000");
  CHECK_EQ(limit("0::/job/step"), 3000000000LL);
  write("fs/job/step/memory.max", "2000000000");
  CHECK_EQ(limit("0::/job/step"), 2000000000LL);
  CHECK_EQ(limit("0::/job"), 3000000000LL);
  // A container: its own limit at the root, also where the path is the host's.
  write("fs/memory.max", "1000000000");
  CHECK_EQ(limit("0::/"), 1000000000LL);
  CHECK_EQ(limit("0::/docker/0123"), 1000000000LL);
  fs::remove(root / "fs/memory.max");
  // Version 1: the memory controller's line only.
  write("fs/memory/memory.limit_in_bytes", "9223372036854771712");
  write("fs/memory/box/memory.limit_in_bytes", "1500000000");
  CHECK_EQ(limit("7:cpu,cpuacct:/box\n5:memory:/box"), 1500000000LL);
  CHECK_EQ(limit("7:cpu,cpuacct:/box"), 0);
  CHECK_EQ(limit("5:hugetlb,memory:/other"), 9223372036854771712LL);
  fs::remove_all(root);
}
