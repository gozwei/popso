#pragma once

#include <optional>
#include <utility>
#include <vector>

#include "milp/core/once_switch.hpp"
#include "milp/search/obj_step.hpp"
#include "test_framework.hpp"

namespace milp_test {

// Settings the solver reads once a process (core/once_switch.hpp) at a value for the time of the scope; scopes nest. In
// the environment (ScopedEnv) they would be ignored whenever an earlier test of the process has read them.
class ScopedSwitch {
 public:
  ScopedSwitch() = default;
  ScopedSwitch(milp::OnceSwitch s, std::optional<double> value) { set(s, value); }
  ScopedSwitch(const ScopedSwitch&) = delete;
  ScopedSwitch& operator=(const ScopedSwitch&) = delete;
  ~ScopedSwitch() {
    for (auto it = saved_.rbegin(); it != saved_.rend(); ++it) milp::set_once_switch(it->first, it->second);
  }
  // nullopt: the environment's value. A value that the solver does not read back fails the test.
  ScopedSwitch& set(milp::OnceSwitch s, std::optional<double> value) {
    saved_.emplace_back(s, milp::set_once_switch(s, value));
    if (value) CHECK(milp::once_switch(s) == *value);
    return *this;
  }

 private:
  std::vector<std::pair<milp::OnceSwitch, std::optional<double>>> saved_;
};

// MILP_OBJ_STEP, read once a process too (search/obj_step.hpp), at a value for the time of the scope; no nesting.
class ScopedObjStep {
 public:
  explicit ScopedObjStep(int mode) { milp::set_obj_step(mode); }
  ScopedObjStep(const ScopedObjStep&) = delete;
  ScopedObjStep& operator=(const ScopedObjStep&) = delete;
  ~ScopedObjStep() { milp::set_obj_step(-1); }
};

}  // namespace milp_test
