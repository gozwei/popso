#pragma once
// MILP_DEBUG_CRASH=<phase> (T-0630): a deliberate crash at a named place, to test the popso program's crash report
// (MILP_CRASH_TRACE, apps/crash_trace.cpp). It acts only when MILP_CRASH_TRACE=1 is set as well, so that no single
// variable crashes a solve. Phases:
//   root_heur        a write through a null pointer in a root heuristic lane's thread (SIGSEGV)
//   root_heur_stack  unbounded recursion in the same thread (a stack overflow, SIGSEGV or SIGBUS)
// Anything else, or the variable unset: nothing.

namespace milp {

// Crashes as MILP_DEBUG_CRASH asks when it names `phase` (and MILP_CRASH_TRACE=1); otherwise returns at once.
void debug_crash(const char* phase);

}  // namespace milp
