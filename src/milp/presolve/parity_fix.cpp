#include "milp/presolve/parity_fix.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>

#include "milp/core/timer.hpp"

namespace milp {

namespace {

using Word = std::uint64_t;

// Is row i an equation with an integer side? (Beyond 2^53 a double no longer says whether it is odd.)
bool integer_equation(const MipProblem& p, Index i) {
  const double b = p.row_lb[i];
  return b == p.row_ub[i] && std::abs(b) <= 0x1p53 && b == std::floor(b);
}

bool odd_side(double b, int broken) {
  if (broken == 3 && b < 0.0) return false;
  return std::fmod(b, 2.0) != 0.0;
}

enum class Kind : char { Other, Binary, Auxiliary };

// By the column alone. Its entries as a binary are checked in the scan; an auxiliary has only the one.
Kind column_kind(const MipProblem& p, Index j, int broken) {
  const Index first = p.A.begin(j), count = p.A.end(j) - first;
  if (count == 1 && std::abs(p.A.value[first]) == 2.0 && (p.is_int[j] || broken == 1)) return Kind::Auxiliary;
  if (count > 0 && p.is_int[j] && p.col_lb[j] == 0.0 && p.col_ub[j] == 1.0) return Kind::Binary;
  return Kind::Other;
}

struct RowScan {
  Index binaries = 0, auxiliaries = 0;
  Index last = -1;  // the last column read in this row: an entry stored twice makes the row ineligible
  bool ok = false;
};

// a ^= b over the words [from, to).
void add_row(Word* a, const Word* b, size_t from, size_t to) {
  for (size_t k = from; k < to; ++k) a[k] ^= b[k];
}

bool bit(const Word* a, Index k) { return (a[k >> 6] >> (k & 63)) & 1U; }
void flip(Word* a, Index k) { a[k >> 6] ^= Word{1} << (k & 63); }

template <class T>
long long bytes(const std::vector<T>& v) {
  return static_cast<long long>(v.capacity() * sizeof(T));
}

// One component: its rows and columns (global indices, ascending), and the place of each row in it.
struct Component {
  const Index* rows;
  const Index* cols;
  Index m, n;
};

class Elimination {
 public:
  Elimination(const MipProblem& p, const ParityFixOptions& opt, const Component& c, const std::vector<Index>& place,
              const std::vector<Index>& owner, Index self, long long budget)
      : p_(p), opt_(opt), c_(c), place_(place), owner_(owner), self_(self), budget_(budget) {}

  ParityOutcome run(ParityComponent& info);

  long long word_ops = 0;
  std::vector<char> value;                  // per column of the component
  std::vector<std::vector<Index>> witness;  // per column: local rows

  long long scratch() const { return bytes(work_) + bytes(input_) + bytes(at_) + bytes(pivot_) + bytes(sum_) + bytes(parity_); }

 private:
  bool within() const { return word_ops <= budget_; }
  Word* row(Index k) { return work_.data() + static_cast<size_t>(at_[k]) * stride_; }
  void pack();
  bool check_witnesses(Index rank, bool& in_budget);
  bool check_equations();

  const MipProblem& p_;
  const ParityFixOptions& opt_;
  const Component& c_;
  const std::vector<Index>& place_;
  const std::vector<Index>& owner_;
  const Index self_;
  const long long budget_;
  // A row: the binaries' bits, the side's bit (number n), then from word left_ on the witness, a bit per row.
  size_t left_ = 0, stride_ = 0;
  std::vector<Word> work_, input_;  // the reduced rows; the rows as packed (their left_ words)
  std::vector<Index> at_;           // the stored row at each position: rows are exchanged here
  std::vector<Index> pivot_;        // the pivot column of each position below the rank
  std::vector<Word> sum_;
  std::vector<char> parity_;
};

void Elimination::pack() {
  left_ = static_cast<size_t>(c_.n) / 64 + 1;  // n + 1 bits
  stride_ = left_ + (static_cast<size_t>(c_.m) + 63) / 64;
  work_.assign(static_cast<size_t>(c_.m) * stride_, 0);
  for (Index k = 0; k < c_.n; ++k) {
    const Index j = c_.cols[k];
    for (Index e = p_.A.begin(j); e < p_.A.end(j); ++e) {
      const Index i = p_.A.index[e];
      if (owner_[i] == self_) flip(&work_[static_cast<size_t>(place_[i]) * stride_], k);
    }
  }
  input_.resize(static_cast<size_t>(c_.m) * left_);
  for (Index r = 0; r < c_.m; ++r) {
    Word* w = &work_[static_cast<size_t>(r) * stride_];
    if (odd_side(p_.row_lb[c_.rows[r]], opt_.broken)) flip(w, c_.n);
    std::copy(w, w + left_, &input_[static_cast<size_t>(r) * left_]);
    flip(w + left_, r);
  }
  word_ops += static_cast<long long>(c_.m) * static_cast<long long>(stride_ + left_);
  at_.resize(static_cast<size_t>(c_.m));
  for (Index r = 0; r < c_.m; ++r) at_[r] = r;
}

ParityOutcome Elimination::run(ParityComponent& info) {
  pack();
  pivot_.reserve(static_cast<size_t>(c_.n));
  Index rank = 0;
  for (Index k = 0; k < c_.n && rank < c_.m; ++k) {
    Index t = rank;
    while (t < c_.m && !bit(row(t), k)) ++t;
    word_ops += c_.m - rank;
    if (t == c_.m) continue;  // the rank is deficient; it is computed to the end for the report
    std::swap(at_[rank], at_[t]);
    const size_t from = static_cast<size_t>(k) / 64;
    const Word* pivot = row(rank);
    for (Index r = t + 1; r < c_.m; ++r) {  // the positions between have no bit k
      if (!bit(row(r), k)) continue;
      add_row(row(r), pivot, from, stride_);
      word_ops += static_cast<long long>(stride_ - from);
    }
    pivot_.push_back(k);
    ++rank;
    if (!within()) return ParityOutcome::Budget;
  }
  info.rank = rank;
  if (rank < c_.n && opt_.broken != 2) return ParityOutcome::Deficient;
  for (Index r = rank; r < c_.m; ++r) {  // no binary is left in these
    if (bit(row(r), c_.n)) return ParityOutcome::Inconsistent;
  }
  for (Index r = rank - 1; r > 0; --r) {
    const size_t from = static_cast<size_t>(pivot_[r]) / 64;
    const Word* pivot = row(r);
    for (Index q = 0; q < r; ++q) {
      if (!bit(row(q), pivot_[r])) continue;
      add_row(row(q), pivot, from, stride_);
      word_ops += static_cast<long long>(stride_ - from);
    }
    word_ops += r;
    if (!within()) return ParityOutcome::Budget;
  }
  value.assign(static_cast<size_t>(c_.n), 0);
  for (Index r = 0; r < rank; ++r) value[pivot_[r]] = bit(row(r), c_.n);
  bool in_budget = true;
  if (!check_witnesses(rank, in_budget)) return in_budget ? ParityOutcome::Refused : ParityOutcome::Budget;
  return check_equations() ? ParityOutcome::Fixed : ParityOutcome::Refused;
}

// Is the sum of each witness' rows, as packed, the one binary and its value?
bool Elimination::check_witnesses(Index rank, bool& in_budget) {
  if (opt_.broken == 2 && rank < c_.n) return true;  // there are none: the control's fault
  sum_.resize(left_);
  if (opt_.witnesses) witness.assign(static_cast<size_t>(c_.n), {});
  for (Index r = 0; r < rank; ++r) {
    const Word* w = row(r) + left_;
    std::fill(sum_.begin(), sum_.end(), Word{0});
    for (Index q = 0; q < c_.m; ++q) {
      if (!bit(w, q)) continue;
      add_row(sum_.data(), &input_[static_cast<size_t>(q) * left_], 0, left_);
      word_ops += static_cast<long long>(left_);
      if (opt_.witnesses) witness[pivot_[r]].push_back(q);
    }
    word_ops += c_.m;
    in_budget = within();
    if (!in_budget) return false;
    flip(sum_.data(), pivot_[r]);
    if (value[pivot_[r]]) flip(sum_.data(), c_.n);
    if (std::any_of(sum_.begin(), sum_.end(), [](Word v) { return v != 0; })) return false;
  }
  return true;
}

// Do the values together meet every row of the component modulo two? Read from the matrix, not the packed rows.
bool Elimination::check_equations() {
  parity_.assign(static_cast<size_t>(c_.m), 0);
  for (Index k = 0; k < c_.n; ++k) {
    const Index j = c_.cols[k];
    word_ops += p_.A.end(j) - p_.A.begin(j);
    if (!value[k]) continue;
    for (Index e = p_.A.begin(j); e < p_.A.end(j); ++e) {
      const Index i = p_.A.index[e];
      if (owner_[i] == self_) parity_[place_[i]] ^= 1;
    }
  }
  for (Index r = 0; r < c_.m; ++r) {
    if ((parity_[r] != 0) != odd_side(p_.row_lb[c_.rows[r]], opt_.broken)) return false;
  }
  return true;
}

// The scan and the split into components; the eliminations are run from here. `scanned`: called when they begin.
template <class F>
void run_pass(const MipProblem& p, const ParityFixOptions& opt, ParityFixResult& r, F&& scanned) {
  using Reject = ParityFixResult::Reject;
  const Index m = p.num_rows(), n = p.num_cols();
  if (m > opt.max_rows || n > opt.max_cols || p.A.nnz() > opt.max_entries) {
    r.reject = Reject::Size;
    return;
  }
  Index equations = 0;
  for (Index i = 0; i < m; ++i) equations += integer_equation(p, i);
  r.work += m;
  if (equations < opt.min_rows) {
    r.reject = Reject::Equations;
    return;
  }
  Index auxiliaries = 0, candidates = 0;
  for (Index j = 0; j < n; ++j) {
    const Kind k = column_kind(p, j, opt.broken);
    auxiliaries += k == Kind::Auxiliary;
    candidates += k == Kind::Binary;
  }
  r.work += n;
  if (auxiliaries < opt.min_rows || candidates < opt.min_binaries) {
    r.reject = Reject::Columns;
    return;
  }

  std::vector<RowScan> row(static_cast<size_t>(m));
  for (Index i = 0; i < m; ++i) row[i].ok = integer_equation(p, i);
  for (const MipProblem::LiftedRow& lr : p.lifted_rows) row[lr.row].ok = false;  // not a linear row
  for (Index j = 0; j < n; ++j) {
    const Kind k = column_kind(p, j, opt.broken);
    for (Index e = p.A.begin(j); e < p.A.end(j); ++e) {
      RowScan& s = row[p.A.index[e]];
      if (s.last == j) s.ok = false;
      s.last = j;
      if (k == Kind::Auxiliary) {
        ++s.auxiliaries;
      } else if (k == Kind::Binary && std::abs(p.A.value[e]) == 1.0) {
        ++s.binaries;
      } else {
        s.ok = false;
      }
    }
  }
  r.work += 2LL * m + n + p.A.nnz();
  for (RowScan& s : row) {
    s.ok = s.ok && s.auxiliaries == 1 && s.binaries > 0;
    r.rows += s.ok;
  }
  r.scratch = bytes(row);
  if (r.rows < opt.min_rows) {
    r.reject = Reject::Rows;
    return;
  }

  // Rows that share a binary: union-find, the least row the root.
  std::vector<Index> root(static_cast<size_t>(m)), first(static_cast<size_t>(n), -1);  // first: a column's eligible row
  for (Index i = 0; i < m; ++i) root[i] = i;
  auto find = [&root](Index i) {
    while (root[i] != i) i = root[i] = root[root[i]];
    return i;
  };
  for (Index j = 0; j < n; ++j) {
    if (column_kind(p, j, opt.broken) != Kind::Binary) continue;
    for (Index e = p.A.begin(j); e < p.A.end(j); ++e) {
      const Index i = p.A.index[e];
      if (!row[i].ok) continue;
      if (first[j] < 0) {
        first[j] = i;
        ++r.binaries;
        continue;
      }
      const Index a = find(first[j]), b = find(i);
      if (a != b) root[std::max(a, b)] = std::min(a, b);
    }
  }
  r.work += m + n + p.A.nnz();
  r.scratch += bytes(root) + bytes(first);
  if (r.binaries < opt.min_binaries) {
    r.reject = Reject::Rows;
    return;
  }

  // Components numbered by their first rows; their rows and columns listed one after another.
  std::vector<Index> owner(static_cast<size_t>(m), -1), place(static_cast<size_t>(m), 0);
  for (Index i = 0; i < m; ++i) {
    if (!row[i].ok) continue;
    const Index t = find(i);
    if (t == i) {
      owner[i] = static_cast<Index>(r.components.size());
      r.components.emplace_back();
    }
    owner[i] = owner[t];
    place[i] = r.components[owner[i]].rows++;
  }
  for (Index j = 0; j < n; ++j) {
    if (first[j] >= 0) ++r.components[owner[first[j]]].binaries;
  }
  const size_t count = r.components.size();
  std::vector<Index> row_start(count + 1, 0), col_start(count + 1, 0);
  for (size_t c = 0; c < count; ++c) {
    row_start[c + 1] = row_start[c] + r.components[c].rows;
    col_start[c + 1] = col_start[c] + r.components[c].binaries;
  }
  std::vector<Index> rows(static_cast<size_t>(r.rows)), cols(static_cast<size_t>(r.binaries)), next = col_start;
  for (Index i = 0; i < m; ++i) {
    if (owner[i] >= 0) rows[row_start[owner[i]] + place[i]] = i;
  }
  for (Index j = 0; j < n; ++j) {
    if (first[j] >= 0) cols[next[owner[first[j]]]++] = j;
  }
  r.work += 2LL * m + 2LL * n + 2LL * static_cast<long long>(count);
  r.scratch += bytes(owner) + bytes(place) + bytes(row_start) + bytes(col_start) + bytes(next) + bytes(rows) + bytes(cols);
  r.scratch += bytes(r.components);
  const long long lists = r.scratch;

  scanned();
  bool stopped = false;
  for (size_t c = 0; c < count; ++c) {
    ParityComponent& info = r.components[c];
    if (info.rows < info.binaries && opt.broken != 2) {
      info.outcome = ParityOutcome::Underdetermined;
      continue;
    }
    if (info.rows > opt.max_component_rows || info.binaries > opt.max_component_binaries) {
      info.outcome = ParityOutcome::Capped;
      continue;
    }
    stopped = stopped || (opt.stop && opt.stop());
    if (stopped || r.word_ops > opt.max_word_ops) {
      info.outcome = ParityOutcome::Budget;
      continue;
    }
    const Component part{&rows[row_start[c]], &cols[col_start[c]], info.rows, info.binaries};
    Elimination e(p, opt, part, place, owner, static_cast<Index>(c), opt.max_word_ops - r.word_ops);
    info.outcome = e.run(info);
    r.word_ops += e.word_ops;
    r.scratch = std::max(r.scratch, lists + e.scratch());
    if (info.outcome != ParityOutcome::Fixed) continue;
    for (Index k = 0; k < part.n; ++k) {
      r.fixed.emplace_back(part.cols[k], e.value[k] ? 1.0 : 0.0);
      if (!opt.witnesses) continue;
      r.witness.emplace_back();
      if (e.witness.empty()) continue;
      for (Index q : e.witness[k]) r.witness.back().push_back(part.rows[q]);
    }
  }
  r.work += r.word_ops;
}

std::mutex g_mutex;
ParityFixCounts g_counts;

}  // namespace

ParityFixResult parity_fix(const MipProblem& p, const ParityFixOptions& opt) {
  Timer timer;
  ParityFixResult r;
  double scan = -1.0;
  run_pass(p, opt, r, [&] { scan = timer.elapsed(); });
  const double all = timer.elapsed();
  r.scan_time = scan < 0.0 ? all : scan;
  r.action_time = all - r.scan_time;
  return r;
}

int parity_fix_broken() {
  const char* v = std::getenv("MILP_DEBUG_PARITY_FIX");
  return v ? std::atoi(v) : 0;
}

const char* parity_reject_name(ParityFixResult::Reject r) {
  using Reject = ParityFixResult::Reject;
  switch (r) {
    case Reject::None: return "read in full";
    case Reject::Size: return "rejected: size";
    case Reject::Equations: return "rejected: too few integer equations";
    case Reject::Columns: return "rejected: too few auxiliaries or binaries";
    case Reject::Rows: return "rejected: too few parity equations";
  }
  return "?";
}

const char* parity_outcome_name(ParityOutcome o) {
  switch (o) {
    case ParityOutcome::Fixed: return "fixed";
    case ParityOutcome::Underdetermined: return "fewer equations than binaries";
    case ParityOutcome::Capped: return "over the size limit";
    case ParityOutcome::Budget: return "over the work limit";
    case ParityOutcome::Deficient: return "rank deficient";
    case ParityOutcome::Inconsistent: return "inconsistent";
    case ParityOutcome::Refused: return "refused by its check";
  }
  return "?";
}

ParityFixCounts parity_fix_counts() {
  const std::lock_guard<std::mutex> lock(g_mutex);
  return g_counts;
}

void parity_fix_count(const ParityFixResult& r) {
  bool full = false, built = false, over = false;
  for (const ParityComponent& c : r.components) {
    full = full || (c.binaries > 0 && c.rank == c.binaries);
    built = built || c.outcome == ParityOutcome::Fixed || c.outcome == ParityOutcome::Refused;
    over = over || c.outcome == ParityOutcome::Capped || c.outcome == ParityOutcome::Budget;
  }
  const std::lock_guard<std::mutex> lock(g_mutex);
  ParityFixCounts& g = g_counts;
  const bool rejected = r.reject != ParityFixResult::Reject::None;
  ++g.attempts;
  g.early_rejects += rejected;
  g.recognized += full;
  g.constructed += built;
  g.budget_exhausted += over;
  g.accepted += !r.fixed.empty();
  g.fallbacks += !rejected && r.fixed.empty();
  g.rows += r.rows;
  g.binaries += r.binaries;
  for (const ParityComponent& c : r.components) ++g.outcome[static_cast<int>(c.outcome)];
  g.fixed += static_cast<long long>(r.fixed.size());
  g.scan_time += r.scan_time;
  g.action_time += r.action_time;
  g.work += r.work;
  g.scratch = std::max(g.scratch, r.scratch);
}

}  // namespace milp
