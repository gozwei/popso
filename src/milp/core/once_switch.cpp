#include "milp/core/once_switch.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdlib>

namespace milp {
namespace {

constexpr size_t kCount = static_cast<size_t>(OnceSwitch::Count);

std::atomic<bool> g_overridden[kCount]{};
std::atomic<double> g_override[kCount]{};

double number(const char* name, double def) {
  const char* v = std::getenv(name);
  return v ? std::atof(v) : def;
}

double present(const char* name) { return std::getenv(name) != nullptr ? 1.0 : 0.0; }

double enabled(const char* name) {
  const char* v = std::getenv(name);
  return v && *v && *v != '0' ? 1.0 : 0.0;
}

double from_env(OnceSwitch s) {
  switch (s) {
    case OnceSwitch::Lmip: return number("MILP_LMIP", 3e9);
    case OnceSwitch::NoDive: return present("MILP_NO_DIVE");
    case OnceSwitch::NoFj: return present("MILP_NO_FJ");
    case OnceSwitch::NoLocalSearch: return present("MILP_NO_LOCALSEARCH");
    case OnceSwitch::NoNodeCuts: return present("MILP_NO_NODECUTS");
    case OnceSwitch::NoRootLns: return present("MILP_NO_ROOT_LNS");
    case OnceSwitch::NoSubMip: return present("MILP_NO_SUBMIP");
    case OnceSwitch::RltCliques: return enabled("MILP_RLT_CLIQUES");
    case OnceSwitch::RltImplied: return enabled("MILP_RLT_IMPLIED");
    case OnceSwitch::TreeRestart: return number("MILP_TREE_RESTART", 0.1);
    case OnceSwitch::TreeRestartNodes: return number("MILP_TREE_RESTART_NODES", 5000);
    case OnceSwitch::QpWork: return enabled("MILP_QP_WORK");
    case OnceSwitch::Count: break;
  }
  return 0.0;
}

}  // namespace

double once_switch(OnceSwitch s) {
  static const std::array<double, kCount> env = [] {
    std::array<double, kCount> a{};
    for (size_t i = 0; i < kCount; ++i) a[i] = from_env(static_cast<OnceSwitch>(i));
    return a;
  }();
  const size_t i = static_cast<size_t>(s);
  return g_overridden[i].load(std::memory_order_acquire) ? g_override[i].load(std::memory_order_relaxed) : env[i];
}

std::optional<double> set_once_switch(OnceSwitch s, std::optional<double> value) {
  const size_t i = static_cast<size_t>(s);
  std::optional<double> before;
  if (g_overridden[i].load(std::memory_order_relaxed)) before = g_override[i].load(std::memory_order_relaxed);
  if (value) g_override[i].store(*value, std::memory_order_relaxed);
  g_overridden[i].store(value.has_value(), std::memory_order_release);
  return before;
}

}  // namespace milp
