#pragma once
// MILP_CRASH_TRACE=1 (T-0630; off by default, benchmarks/run.py sets it): a report of a fatal signal on stderr.
// See crash_trace.cpp.

namespace popso {

// With MILP_CRASH_TRACE=1 in the environment, installs the handler for SIGSEGV, SIGBUS, SIGFPE, SIGILL and SIGABRT
// and an alternate signal stack for this thread and for every thread the solver starts; otherwise does nothing.
// `version` is printed in the report. Nothing on Windows.
void install_crash_trace(const char* version);

}  // namespace popso
