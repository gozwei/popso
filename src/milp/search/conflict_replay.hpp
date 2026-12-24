#pragma once
// MILP_CONFLICT_REPLAY (off): a clause learned from a propagation failure, without the literals that its other
// literals imply.
//
// A clause forbids a conjunction of bounds. If the bounds a and c alone imply b, then forbidding a, b and c forbids a
// and c already. The implications come from the node's trail: a literal's bound was set by an entry with a reason, and
// where that reason is a clause or a stored implication of a 0-1 column, the bound follows from the reason's other
// bounds; those have to be global, a literal the clause keeps, or follow in the same way from strictly earlier
// entries. Rows, linear conflicts and branching decisions justify nothing here.
//
// Literals are tried from the latest on the trail to the earliest. The entries that justify what was dropped are then
// checked once more, in trail order, against the clause that is left (check_replay); without that the original clause
// stays. The shorter clause holds where the original and every clause used hold: below the smallest of their cutoffs.
// Stored implications hold below the cutoff of the search at the time of the call (impl_store.hpp): the caller takes
// the minimum with it, as for any clause of analyze_propagation_conflict.

#include <atomic>
#include <vector>

#include "milp/core/types.hpp"
#include "milp/search/conflict.hpp"
#include "milp/search/trail.hpp"

namespace milp {

// A search shortens clauses once its propagation failures have given this many: a tree that hardly fails that way has
// nothing to gain.
inline constexpr long long kReplayOpenAt = 32;

// The limit of one call, and counts that add up over calls.
struct ConflictReplay {
  long long limit = 2000;  // entries read per clause: bounds of reasons and steps along the trail, failed tries and the
                           // final check included; reading stops within a reason
  std::vector<int>* steps = nullptr;  // if set: the trail entries that justify the last shortened clause, ascending

  long long clauses = 0;    // clauses given
  long long eligible = 0;   // those with a literal below the top level whose own reason is a clause or an implication
  long long shrunk = 0;     // those shortened
  long long lits_in = 0;    // literals of the clauses given
  long long dropped = 0;    // literals dropped
  long long scoped = 0;     // shortened clauses with a smaller cutoff than the original
  long long entries = 0;    // entries read (the work)
  // Tries that failed, by the reason they met that justifies nothing.
  long long at_row = 0, at_linear = 0, at_decision = 0, at_other = 0;
  long long stops = 0;      // clauses whose tries ended at the limit
  long long rejected = 0;   // clauses kept because the final check failed

  void add(const ConflictReplay& o) {
    clauses += o.clauses, eligible += o.eligible, shrunk += o.shrunk, lits_in += o.lits_in, dropped += o.dropped;
    scoped += o.scoped, entries += o.entries, at_row += o.at_row, at_linear += o.at_linear;
    at_decision += o.at_decision, at_other += o.at_other, stops += o.stops, rejected += o.rejected;
  }
};

// Every search of this process with the switch on so far (tests).
struct ConflictReplayTotals {
  std::atomic<long long> clauses{0}, shrunk{0}, used{0};  // given, shortened, and uses of shortened ones in a pool
};
inline ConflictReplayTotals& conflict_replay_totals() {
  static ConflictReplayTotals t;
  return t;
}

// Shortens clause c, which the analysis of the failure on `trail` gave (literals sorted by column and side, every one
// holding on the trail), into `out`. False: c stays as it is (nothing dropped, or not proved within the limit). c is
// not changed.
bool replay_clause(const BoundTrail& trail, const std::vector<char>& is_int, const std::vector<double>& glb,
                   const std::vector<double>& gub, const Conflict& c, ConflictReplay& r, Conflict& out);

// Whether the entries `steps` (ascending) prove that the literals of `shorter`, a part of c's, imply all of c's: each
// step from global bounds, literals of `shorter` and earlier steps. Reads at most `limit` entries, added to *entries.
// Sets the cutoff of `shorter`: the smallest of c's and those of the clauses used.
bool check_replay(const BoundTrail& trail, const std::vector<char>& is_int, const std::vector<double>& glb,
                  const std::vector<double>& gub, const Conflict& c, const std::vector<int>& steps, long long limit,
                  long long* entries, Conflict& shorter);

}  // namespace milp
