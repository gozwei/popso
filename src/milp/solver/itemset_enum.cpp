#include "milp/solver/itemset_enum.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>

#include "milp/core/exact_sum.hpp"
#include "milp/core/interrupt.hpp"
#include "milp/core/memory.hpp"
#include "milp/core/work.hpp"
#include "milp/heuristics/submip.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/recogniser_log.hpp"

namespace milp {

namespace {

std::atomic<long long> g_looked{0}, g_recognized{0}, g_proven{0}, g_passed{0}, g_no_point{0}, g_stopped{0}, g_capped{0},
    g_raised{0}, g_completions{0};

std::vector<double> read_point(const char* file) {
  std::vector<double> x;
  if (std::FILE* fp = std::fopen(file, "r")) {
    double v;
    while (std::fscanf(fp, "%lf", &v) == 1) x.push_back(v);
    std::fclose(fp);
  }
  return x;
}

bool zero_or_one(double v) { return v == 0.0 || v == 1.0; }
// An integer column whose bounds are 0 or 1 each (equal ones: fixed).
bool is_binary(const Model& m, Index j) {
  return is_integral_type(m.col_type[j]) && zero_or_one(m.col_lb[j]) && zero_or_one(m.col_ub[j]) &&
         m.col_lb[j] <= m.col_ub[j];
}

double next_up(double v) { return std::nextafter(v, kInf); }

// c b / a, exact or a double above it.
double ratio_up(double c, double b, double a) {
  const double p = c * b, q = p / a;
  const bool exact = std::fma(c, b, -p) == 0.0 && std::fma(q, a, -p) == 0.0;
  return exact ? q : q + std::abs(q) * 0x1p-51;
}

// The sum of a and b, or the next double above it where that is not one.
double sum_up(double a, double b) {
  ExactSum s(a);
  s.add(b);
  return s.value_error() > 0.0 ? next_up(s.value()) : s.value();
}

}  // namespace

int itemset_enum_mode() {
  const char* v = std::getenv("MILP_ITEMSET_ENUM");
  return !v || !*v ? 2 : std::clamp(std::atoi(v), 0, 2);  // 2 by default since T-0993
}

int itemset_enum_break() {
  const char* v = std::getenv("MILP_DEBUG_ITEMSET_ENUM");
  return !v || !*v ? 0 : std::atoi(v);
}

long long itemset_enum_debug_work() {
  const char* v = std::getenv("MILP_DEBUG_ITEMSET_ENUM_WORK");
  return !v || !*v ? 0 : std::max(0LL, std::atoll(v));
}

ItemsetCounts itemset_enum_counts() {
  return {g_looked.load(),  g_recognized.load(), g_proven.load(), g_passed.load(),     g_no_point.load(),
          g_stopped.load(), g_capped.load(),     g_raised.load(), g_completions.load()};
}

double ItemsetInstance::value(int64_t u) const {
  double v = static_cast<double>(u);
  if (static_cast<int64_t>(v) < u) v = next_up(v);
  return sum_up(base, std::ldexp(v, unit));
}

int64_t ItemsetInstance::total(const std::vector<char>& chosen) const {
  int64_t u = constant;
  for (Index s = 0; s < sets(); ++s) {
    bool hit = false;
    for (Index k = set_start[s]; k < set_start[s + 1] && !hit; ++k) hit = chosen[set_item[k]] != 0;
    if (!hit) u += set_weight[s];
  }
  return u;
}

long long ItemsetInstance::bytes() const {
  return static_cast<long long>(item.size() * (sizeof(Index) + 1) + (set_start.size() + set_item.size()) * sizeof(Index) +
                                set_weight.size() * sizeof(int64_t) + transaction.size() * sizeof(Transaction));
}

bool itemset_enum_read(const Model& model, ItemsetInstance* out, const char** reason, long long* looked,
                       long long* scratch, long long budget, int broken) {
  long long seen = 0;
  *scratch = 0;
  auto no = [&](const char* why) {
    *reason = why;
    *looked = seen;
    return false;
  };
  const Index cols = model.num_cols(), rows = model.num_rows();
  if (!model.objectives.empty() || model.has_quadratic() || model.has_quadratic_rows() || model.has_logical()) {
    return no("not a linear model with one objective");
  }

  // The costs, without the matrix: one column that is no binary, or binaries alone.
  Index costs = 0, binaries = 0, z = -1;
  for (Index j = 0; j < cols; ++j) {
    const bool binary = is_binary(model, j);
    binaries += binary;
    if (model.obj[j] == 0.0) continue;
    ++costs;
    if (!binary) z = j;
    if (z >= 0 && costs > 1) {
      seen += j;
      return no("costs on more than one column, not all of them binary");
    }
  }
  seen += cols;
  const Index least = ItemsetInstance::kMinTransactions;
  if (z < 0 && costs < least) return no("fewer than 100 binaries with a cost");
  if (binaries <= (z < 0 ? costs : least)) return no("no binaries beside the transactions");
  if (rows < least) return no("fewer rows than transactions");

  ItemsetInstance in;
  in.sign = model.sense == ObjSense::Maximize ? 1.0 : -1.0;
  // Per row what the scan notes, per column its transaction or item.
  long long need = static_cast<long long>(rows) * (2 * sizeof(Index) + 1) + static_cast<long long>(cols) * sizeof(Index);
  *scratch = need;
  if (need > budget) return no(kItemsetMemory);
  std::vector<Index> number(static_cast<size_t>(cols), -1);  // of the transaction, or -1
  std::vector<double> weight;                                // w_t, exact or rounded up
  auto add_transaction = [&](Index j, double entry, double w) {
    number[j] = static_cast<Index>(in.transaction.size());
    in.transaction.push_back({.col = j, .entry = entry});
    weight.push_back(w);
  };
  if (z >= 0) {
    // z's equation: the first with at least 100 other columns, all binary. others: how many a row has, for z's equations.
    const char* const none = "one column with a cost, but no equation of it with 100 or more binaries";
    constexpr Index kNoEquation = -1, kUnfit = -2;
    std::vector<Index> others(static_cast<size_t>(rows), kNoEquation);
    bool any = false;
    for (Index k = model.A.begin(z); k < model.A.end(z); ++k) {
      const Index r = model.A.index[k];
      const double a = model.A.value[k];
      if (!(model.row_lb[r] == model.row_ub[r]) || !is_finite(model.row_lb[r]) || !is_finite(a) || a == 0.0) continue;
      others[r] = others[r] == kNoEquation ? 0 : kUnfit;  // an entry twice: not this row
      any = true;
    }
    seen += model.A.end(z) - model.A.begin(z);
    if (!any) return no(none);
    for (Index j = 0; j < cols; ++j) {
      if (j == z) continue;
      const bool binary = is_binary(model, j);
      for (Index k = model.A.begin(j); k < model.A.end(j); ++k) {
        Index& n = others[model.A.index[k]];
        if (n >= 0) n = binary ? n + 1 : kUnfit;
      }
    }
    seen += model.A.nnz();
    for (Index k = model.A.begin(z); k < model.A.end(z) && in.objective_row < 0; ++k) {
      const Index r = model.A.index[k];
      if (others[r] >= least) in.objective_col = z, in.objective_row = r, in.objective_entry = model.A.value[k];
    }
    if (in.objective_row < 0) return no(none);
    const double c = in.sign * model.obj[z], a = in.objective_entry;
    for (Index j = 0; j < cols; ++j) {
      if (j == z) continue;
      for (Index k = model.A.begin(j); k < model.A.end(j); ++k) {
        if (model.A.index[k] != in.objective_row || model.A.value[k] == 0.0) continue;
        if (number[j] >= 0) return no("a column twice in the objective's equation");
        add_transaction(j, model.A.value[k], ratio_up(-c, model.A.value[k], a));
      }
    }
    seen += model.A.nnz();
    if (static_cast<Index>(in.transaction.size()) < least) return no(none);
    in.base = sum_up(in.sign * model.obj_offset, ratio_up(c, model.row_lb[in.objective_row], a));
  } else {
    for (Index j = 0; j < cols; ++j) {
      if (model.obj[j] != 0.0) add_transaction(j, model.obj[j], in.sign * model.obj[j]);
    }
    in.base = in.sign * model.obj_offset;
  }
  const Index count = static_cast<Index>(in.transaction.size());
  double sum = 0.0;
  for (const double w : weight) {
    if (!(std::abs(w) <= 1e15 && std::abs(w) >= 1e-100)) return no("a weight that is too large or too small");
    sum += std::abs(w);
  }
  if (!is_finite(in.base)) return no("an objective constant that is not finite");
  if (binaries <= count) return no("no binaries beside the transactions");

  // Which rows have one transaction and otherwise binaries, at most 512 of them.
  constexpr Index kNone = -1, kSeveral = -2;
  std::vector<Index> row_t(static_cast<size_t>(rows), kNone), row_len(static_cast<size_t>(rows), 0);
  std::vector<char> row_bad(static_cast<size_t>(rows), 0);
  for (Index j = 0; j < cols; ++j) {
    const bool bad = !is_binary(model, j);
    const Index t = number[j];
    for (Index k = model.A.begin(j); k < model.A.end(j); ++k) {
      const Index r = model.A.index[k];
      ++row_len[r];
      if (bad) row_bad[r] = 1;
      if (t >= 0) row_t[r] = row_t[r] == kNone ? t : kSeveral;
    }
  }
  seen += rows + model.A.nnz();
  std::vector<Index> candidate;  // rows
  std::vector<char> has_row(static_cast<size_t>(count), 0);
  long long entries = 0;
  Index with_row = 0;
  for (Index r = 0; r < rows; ++r) {
    if (row_t[r] < 0 || row_bad[r] || row_len[r] < 2 || row_len[r] > ItemsetInstance::kMaxItems + 1) {
      row_t[r] = kNone;
      continue;
    }
    with_row += !has_row[row_t[r]];
    has_row[row_t[r]] = 1;
    entries += row_len[r];
    candidate.push_back(r);
  }
  const double least_paired = ItemsetInstance::kPaired * count - 1e-9 * count;  // 99 of 110 are enough
  if (with_row < least_paired) return no("transactions without a row over binaries of their own");

  // Those rows, read as implications. The memory: their entries twice (here, and as sets), and what the search holds,
  // with as many items as there can be: a bit set of the sets for each item and for each level, and a bound for each
  // item at each level.
  const long long most_items = std::min<long long>({ItemsetInstance::kMaxItems, binaries - count, count / 5 + 1});
  need += entries * static_cast<long long>(2 * sizeof(Index) + sizeof(double)) +
          count * static_cast<long long>(sizeof(ItemsetInstance::Transaction) + 64) +
          most_items * (count / 4 + 16 + most_items * 8);
  *scratch = need;
  if (need > budget) return no(kItemsetMemory);
  std::vector<Index> first(candidate.size() + 1, 0);
  {
    std::vector<Index>& slot = row_len;  // from here on: the candidate's place, or -1
    for (Index& s : slot) s = -s;        // the lengths, out of the way of the places
    for (size_t c = 0; c < candidate.size(); ++c) {
      first[c + 1] = first[c] - slot[candidate[c]];
      slot[candidate[c]] = static_cast<Index>(c);
    }
  }
  std::vector<Index> entry_col(static_cast<size_t>(entries));
  std::vector<double> entry_val(static_cast<size_t>(entries));
  {
    std::vector<Index> put(first.begin(), first.end() - 1);
    for (Index j = 0; j < cols; ++j) {
      for (Index k = model.A.begin(j); k < model.A.end(j); ++k) {
        const Index r = model.A.index[k];
        if (row_t[r] < 0) continue;
        const Index p = put[row_len[r]]++;
        entry_col[p] = j;
        entry_val[p] = model.A.value[k];
      }
    }
  }
  seen += model.A.nnz();

  struct Reading {
    Index t = 0;
    bool reverse = false;
    Index c = 0;  // the candidate row
  };
  std::vector<Reading> readings;
  for (size_t c = 0; c < candidate.size(); ++c) {
    const Index r = candidate[c], t = row_t[r];
    double x = 0.0, size = 1.0, lo = kInf, hi = -kInf, total = 0.0;
    for (Index p = first[c]; p < first[c + 1]; ++p) {
      const double v = entry_val[p];
      size += std::abs(v);
      if (number[entry_col[p]] >= 0) {
        x = v;
      } else {
        lo = std::min(lo, v), hi = std::max(hi, v), total += v;
      }
    }
    if (!is_finite(size)) continue;
    const double margin = ItemsetInstance::kMargin * size, slack = 1e-9 * size;
    // sgn (x T + sum b y) <= u, with the entries' least and largest and their sum turned as well.
    auto read = [&](double u, double xs, double least_b, double most_b, double sum_b) {
      if (!is_finite(u)) return;
      if (least_b > 0.0 && least_b - (u - xs) >= margin && u >= sum_b - slack) {
        readings.push_back({t, false, static_cast<Index>(c)});
      }
      if (most_b < 0.0 && -u >= margin && u >= most_b - slack && u >= xs - slack) {
        readings.push_back({t, true, static_cast<Index>(c)});
      }
    };
    read(model.row_ub[r], x, lo, hi, total);
    read(-model.row_lb[r], -x, -hi, -lo, -total);
  }
  std::stable_sort(readings.begin(), readings.end(), [](const Reading& a, const Reading& b) {
    return a.t != b.t ? a.t < b.t : a.reverse < b.reverse;
  });

  // Per transaction the union of its forward sets, and its reverse sets; paired where a reverse one is the union or one
  // of the forward ones. The items are the columns of the pairs.
  auto set_of = [&](Index c) {
    std::vector<Index> s;
    for (Index p = first[c]; p < first[c + 1]; ++p) {
      if (number[entry_col[p]] < 0) s.push_back(entry_col[p]);
    }
    return s;  // ascending, as the columns were read in their order
  };
  struct Sets {
    std::vector<Index> forward;               // empty: none
    std::vector<std::vector<Index>> reverse;  // the pair's first
  };
  std::vector<char> is_item(static_cast<size_t>(cols), 0);
  auto sets_of = [&](size_t from, size_t to, bool* paired) {
    Sets s;
    std::vector<std::vector<Index>> forward;
    for (size_t k = from; k < to; ++k) {
      (readings[k].reverse ? s.reverse : forward).push_back(set_of(readings[k].c));
    }
    for (const auto& f : forward) s.forward.insert(s.forward.end(), f.begin(), f.end());
    std::sort(s.forward.begin(), s.forward.end());
    s.forward.erase(std::unique(s.forward.begin(), s.forward.end()), s.forward.end());
    const auto pair = std::find_if(s.reverse.begin(), s.reverse.end(), [&](const std::vector<Index>& r) {
      return !forward.empty() && (r == s.forward || std::find(forward.begin(), forward.end(), r) != forward.end());
    });
    *paired = pair != s.reverse.end();
    if (*paired) std::iter_swap(s.reverse.begin(), pair);
    return s;
  };
  // f(t, its sets, whether it is paired) for each transaction.
  auto for_transactions = [&](auto f) {
    size_t k = 0;
    for (Index t = 0; t < count; ++t) {
      const size_t from = k;
      while (k < readings.size() && readings[k].t == t) ++k;
      bool paired = false;
      const Sets s = sets_of(from, k, &paired);
      f(t, s, paired);
    }
    seen += entries;
  };
  Index items = 0;
  for_transactions([&](Index t, const Sets& s, bool paired) {
    in.transaction[t].paired = paired;
    in.paired += paired;
    if (!paired) return;
    for (const Index j : s.reverse[0]) {
      items += !is_item[j];
      is_item[j] = 1;
    }
  });
  if (in.paired < least_paired) return no("too few transactions with a row pair over one set of binaries");
  if (items > ItemsetInstance::kMaxItems || items > ItemsetInstance::kItemShare * in.paired) return no("too many items");

  std::vector<Index> item_no(static_cast<size_t>(cols), -1);
  for (Index j = 0; j < cols; ++j) {
    if (!is_item[j]) continue;
    item_no[j] = static_cast<Index>(in.item.size());
    in.item.push_back(j);
    in.fixed.push_back(static_cast<int8_t>(model.col_lb[j] == model.col_ub[j] ? model.col_lb[j] : -1.0));
  }

  // The weights in units of 2^unit: their sizes add up to 2^60 at most, before the rounding up.
  int exponent = 0;
  std::frexp(sum * (1.0 + 0x1p-30), &exponent);
  in.unit = exponent - 60;
  std::map<std::vector<Index>, Index> known;
  bool conflict = false;
  for_transactions([&](Index t, const Sets& s, bool paired) {
    ItemsetInstance::Transaction& T = in.transaction[t];
    const int64_t w = static_cast<int64_t>(std::ceil(std::ldexp(weight[t], -in.unit)));
    // The items of a forward set: T_t = 1 excludes these whatever else it excludes.
    std::vector<Index> forward;
    for (const Index j : s.forward) {
      if (item_no[j] >= 0) forward.push_back(item_no[j]);
    }
    if (model.col_lb[T.col] == model.col_ub[T.col]) {
      T.counted = model.col_lb[T.col] == 1.0;
      if (T.counted) {
        in.constant += w;
        for (const Index i : forward) {
          conflict |= in.fixed[i] == 1;
          in.fixed[i] = 0;
        }
      }
      return;
    }
    // A reverse set has to be whole: the pair's, or the smallest one whose columns are all items.
    const std::vector<Index>* back = nullptr;
    for (const auto& r : s.reverse) {
      if (!std::all_of(r.begin(), r.end(), [&](Index j) { return item_no[j] >= 0; })) continue;
      if (!back || r.size() < back->size()) back = &r;
      if (paired) break;
    }
    std::vector<Index> reverse;
    if (back) {
      for (const Index j : *back) reverse.push_back(item_no[j]);
    }
    const bool up = weight[t] > 0.0;
    std::vector<Index>& use = up ? forward : reverse;
    if (broken == 3 && use.empty()) use = up ? reverse : forward;
    if (use.empty()) {
      T.counted = up;
      if (up) in.constant += w;
      return;
    }
    const auto [at, fresh] = known.try_emplace(use, in.sets());
    if (fresh) {
      in.set_item.insert(in.set_item.end(), use.begin(), use.end());
      in.set_start.push_back(static_cast<Index>(in.set_item.size()));
      in.set_weight.push_back(0);
    }
    in.set_weight[at->second] += w;
    T.set = at->second;
  });
  if (conflict) return no("a transaction fixed at 1 beside one of its items");

  // What is left out: the rows without a reading, and the columns that are none of the above.
  std::vector<char> read_row(candidate.size(), 0);
  for (const Reading& k : readings) read_row[k.c] = 1;
  in.left_rows = rows - static_cast<Index>(std::count(read_row.begin(), read_row.end(), 1)) - (z >= 0);
  in.left_cols = cols - count - items - (z >= 0);
  *out = std::move(in);
  *reason = "";
  *looked = seen;
  return true;
}

namespace {

class Search {
 public:
  Search(const ItemsetInstance& in, const ItemsetOptions& options) : opt_(options), chosen_(in.item.size(), 0) {
    constant_ = in.constant;
    for (size_t i = 0; i < chosen_.size(); ++i) chosen_[i] = in.fixed[i] == 1;
    // The sets that an item fixed at 1 hits are gone, those without a free item are missed for good. The others, by
    // weight, so that most words of a bit set have one weight.
    std::vector<Index> sets;
    for (Index s = 0; s < in.sets(); ++s) {
      bool hit = false, open = false;
      for (Index k = in.set_start[s]; k < in.set_start[s + 1]; ++k) {
        hit |= in.fixed[in.set_item[k]] == 1;
        open |= in.fixed[in.set_item[k]] < 0;
      }
      if (hit || in.set_weight[s] == 0) continue;
      if (open) sets.push_back(s);
      else constant_ += in.set_weight[s];
    }
    std::stable_sort(sets.begin(), sets.end(), [&](Index a, Index b) { return in.set_weight[a] > in.set_weight[b]; });
    words_ = (sets.size() + 63) / 64;
    weight_.reserve(sets.size());
    for (const Index s : sets) weight_.push_back(in.set_weight[s]);
    same_.assign(words_, 1);
    for (size_t b = 0; b < sets.size(); ++b) same_[b / 64] &= weight_[b] == weight_[b / 64 * 64];
    all_.assign(words_, ~uint64_t{0});
    if (sets.size() % 64) all_.back() = (uint64_t{1} << (sets.size() % 64)) - 1;
    std::vector<Index> place(in.item.size(), -1);
    for (size_t b = 0; b < sets.size(); ++b) {
      for (Index k = in.set_start[sets[b]]; k < in.set_start[sets[b] + 1]; ++k) {
        const Index i = in.set_item[k];
        if (in.fixed[i] >= 0) continue;
        if (place[i] < 0) {
          place[i] = static_cast<Index>(item_.size());
          item_.push_back(i);
          miss_.push_back(all_);
        }
        miss_[place[i]][b / 64] &= ~(uint64_t{1} << (b % 64));
      }
    }
    // The items in the order of what the first state's children could still reach, the least first: these have the most
    // items after them.
    std::vector<int64_t> reach(item_.size());
    for (size_t d = 0; d < item_.size(); ++d) reach[d] = sums(miss_[d]).first;
    std::vector<size_t> order(item_.size());
    for (size_t d = 0; d < order.size(); ++d) order[d] = d;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return reach[a] != reach[b] ? reach[a] < reach[b] : item_[a] < item_[b];
    });
    std::vector<Index> item(item_.size());
    std::vector<std::vector<uint64_t>> miss(item_.size());
    for (size_t d = 0; d < order.size(); ++d) item[d] = item_[order[d]], miss[d] = std::move(miss_[order[d]]);
    item_ = std::move(item), miss_ = std::move(miss);
    child_.assign(words_, 0);
  }

  ItemsetResult run() {
    r_.end = asked() ? ItemsetEnd::Stopped : search();
    if (opt_.broken == 4 && r_.end == ItemsetEnd::Capped) r_.end = ItemsetEnd::Complete;
    charge();
    for (Kept& k : kept_) r_.best.push_back(std::move(k.state));
    return std::move(r_);
  }

 private:
  struct Kept {
    ItemsetState state;
    std::vector<uint64_t> family;
  };
  struct Level {
    std::vector<uint64_t> family;
    std::vector<int64_t> bound;  // per item from `from` on, INT64_MIN: it hits nothing here
    size_t from = 0, next = 0;
  };

  bool asked() const { return opt_.stop && opt_.stop(); }
  void charge() {
    work::add(r_.work - charged_);
    charged_ = r_.work;
  }

  // The sums of the positive and of all weights of a family.
  std::pair<int64_t, int64_t> sums(const std::vector<uint64_t>& family) {
    int64_t up = 0, all = 0;
    for (size_t w = 0; w < words_; ++w) {
      uint64_t bits = family[w];
      if (same_[w]) {
        const int64_t v = weight_[w * 64] * std::popcount(bits);
        all += v;
        up += std::max<int64_t>(v, 0);
        continue;
      }
      for (; bits; bits &= bits - 1) {
        const int64_t v = weight_[w * 64 + static_cast<size_t>(std::countr_zero(bits))];
        all += v;
        up += std::max<int64_t>(v, 0);
      }
    }
    r_.work += static_cast<long long>(words_) + 1;
    return {constant_ + up, constant_ + all};
  }

  // What a state has to be better than.
  int64_t threshold() const { return kept_.size() < static_cast<size_t>(opt_.keep) ? INT64_MIN : kept_.back().state.value; }

  // The state of the items on the path, and `extra` (-1: none).
  void take(int64_t value, const std::vector<uint64_t>& family, Index extra) {
    if (value <= threshold()) return;
    for (const Kept& k : kept_) {
      if (k.state.value == value && k.family == family) return;
    }
    Kept fresh{{value, chosen_}, family};
    for (const size_t d : path_) fresh.state.chosen[item_[d]] = 1;
    if (extra >= 0) fresh.state.chosen[extra] = 1;
    const auto at = std::find_if(kept_.begin(), kept_.end(), [&](const Kept& k) { return k.state.value < value; });
    kept_.insert(at, std::move(fresh));
    if (kept_.size() > static_cast<size_t>(opt_.keep)) kept_.pop_back();
  }

  // Prices the children of the last level.
  void price() {
    Level& l = levels_[depth_];
    ++r_.states;
    l.bound.assign(item_.size() - l.from, INT64_MIN);
    for (size_t d = l.from; d < item_.size(); ++d) {
      const std::vector<uint64_t>& miss = miss_[d];
      uint64_t hit = 0;
      for (size_t w = 0; w < words_; ++w) {
        child_[w] = l.family[w] & miss[w];
        hit |= child_[w] ^ l.family[w];
      }
      ++r_.priced;
      r_.work += static_cast<long long>(words_);
      if (!hit) continue;
      const auto [up, all] = sums(child_);
      l.bound[d - l.from] = opt_.broken == 1 ? all : up;
      take(all, child_, item_[d]);
    }
  }

  ItemsetEnd search() {
    levels_.resize(1);
    levels_[0].family = all_;
    take(sums(all_).second, all_, -1);
    long long poll = ItemsetOptions::kPoll;
    price();
    for (;;) {
      Level& l = levels_[depth_];
      while (l.next < l.bound.size() && l.bound[l.next] <= threshold()) ++l.next;
      if (l.next == l.bound.size()) {
        if (depth_ == 0) return ItemsetEnd::Complete;
        --depth_;
        path_.pop_back();
        continue;
      }
      if (r_.work >= opt_.work) return ItemsetEnd::Capped;
      if (r_.work >= poll) {
        poll = r_.work + ItemsetOptions::kPoll;
        charge();
        if (asked()) return ItemsetEnd::Stopped;
      }
      const size_t d = l.from + l.next++;
      if (++depth_ == levels_.size()) levels_.emplace_back();
      Level& below = levels_[depth_];
      const Level& above = levels_[depth_ - 1];  // l may have moved
      below.family.resize(words_);
      for (size_t w = 0; w < words_; ++w) below.family[w] = above.family[w] & miss_[d][w];
      below.from = d + 1;
      below.next = 0;
      path_.push_back(d);
      price();
    }
  }

  const ItemsetOptions& opt_;
  std::vector<char> chosen_;  // the items fixed at 1
  int64_t constant_ = 0;
  size_t words_ = 0;
  std::vector<int64_t> weight_;             // per set of the bit sets, descending
  std::vector<char> same_;                  // per word: its sets have one weight
  std::vector<uint64_t> all_, child_;
  std::vector<Index> item_;                 // the free items, in the search's order
  std::vector<std::vector<uint64_t>> miss_;  // per free item, the sets without it
  std::vector<Level> levels_;
  size_t depth_ = 0;
  std::vector<size_t> path_;
  std::vector<Kept> kept_;  // the best first
  ItemsetResult r_;
  long long charged_ = 0;
};

// A copy of the model that holds f <= bound: as a bound of z, or as a row over the transactions. None where that says
// nothing new, or would leave z no value.
std::optional<Model> with_bound(const Model& model, const ItemsetInstance& in, double bound) {
  const double most = sum_up(bound, -in.sign * model.obj_offset);  // sign (c x) <= most
  if (!is_finite(most)) return std::nullopt;
  Model m = model;
  if (in.objective_col < 0) {
    const Index row = m.num_rows();
    SparseMatrix a;
    a.num_major = m.num_cols();
    a.num_minor = row + 1;
    a.start.reserve(static_cast<size_t>(m.num_cols()) + 1);
    a.index.reserve(static_cast<size_t>(m.A.nnz()) + in.transaction.size());
    a.value.reserve(a.index.capacity());
    for (Index j = 0; j < m.num_cols(); ++j) {
      a.index.insert(a.index.end(), m.A.index.begin() + m.A.begin(j), m.A.index.begin() + m.A.end(j));
      a.value.insert(a.value.end(), m.A.value.begin() + m.A.begin(j), m.A.value.begin() + m.A.end(j));
      if (m.obj[j] != 0.0) {
        a.index.push_back(row);
        a.value.push_back(m.obj[j]);
      }
      a.start.push_back(static_cast<Index>(a.index.size()));
    }
    m.A = std::move(a);
    if (m.row_names.size() == static_cast<size_t>(row)) m.row_names.push_back("itemset_bound");
    m.row_lb.push_back(in.sign > 0.0 ? -kInf : -most);
    m.row_ub.push_back(in.sign > 0.0 ? most : kInf);
    return m;
  }
  const Index z = in.objective_col;
  const double c = in.sign * m.obj[z];
  const bool above = c > 0.0;
  double v = most / c;
  const double size = std::max(1.0, std::abs(v));
  if (is_integral_type(m.col_type[z])) v = above ? std::floor(v + 1e-9 * size) : std::ceil(v - 1e-9 * size);
  else if (std::fma(v, c, -most) != 0.0) v += (above ? size : -size) * 0x1p-51;
  if (above ? v >= m.col_ub[z] || v < m.col_lb[z] : v <= m.col_lb[z] || v > m.col_ub[z]) return std::nullopt;
  (above ? m.col_ub[z] : m.col_lb[z]) = v;
  return m;
}

// Points of the model for the search's sets, by sub-MIPs over its columns that share one budget.
class Completion {
 public:
  Completion(const Model& model, const ItemsetInstance& in, const SolverParams& params, const Timer& timer)
      : model_(model), in_(in), params_(params), timer_(timer) {
    ok_ = MipProblem::from_model(model, &p_);
  }

  // The transactions at the values that U counts for `chosen` (with free: the unpaired ones as they are). Empty: none
  // found. The integers are integers, and z is what its equation says.
  std::vector<double> run(const std::vector<char>& chosen, bool free) {
    if (!ok_ || iterations_ <= 0) return {};
    std::vector<double> lb = p_.col_lb, ub = p_.col_ub;
    const std::vector<char> value = values(chosen);
    for (size_t t = 0; t < value.size(); ++t) {
      const Index j = in_.transaction[t].col;
      if (free && !in_.transaction[t].paired) continue;
      if (value[t] < lb[j] || value[t] > ub[j]) return {};
      lb[j] = ub[j] = value[t];
    }
    SubMipLimits lim;
    SubMipStats stats;
    lim.stats = &stats;
    lim.label = "itemset completion";
    lim.node_limit = 1000;
    lim.min_fixed_fraction = 0.0;
    lim.mem_limit_mb = static_cast<int>(std::clamp<long long>(params_.mem_limit_mb, 1, 256));
    // As a start's completion (start.cpp): five seconds, a tenth of what is left of the solve; a deterministic solve
    // counts iterations instead.
    const double left = params_.time_limit - timer_.elapsed();
    lim.time_limit = params_.deterministic ? left : std::min(seconds_, 0.1 * left);
    if (params_.deterministic) lim.iteration_limit = iterations_, lim.deterministic = true;
    if (!(lim.time_limit > 0.0)) return {};
    const Timer running;
    std::vector<double> x;
    ++g_completions;
    ++solved;
    const bool found = solve_sub_mip(p_, lb, ub, kInf, lim, x);
    seconds_ -= running.elapsed();
    iterations_ -= stats.lp_iterations + 1;
    if (!found || x.size() != static_cast<size_t>(p_.num_cols())) return {};
    settle(x);
    return x;
  }

  // The item set as it stands: its transactions, z, and nothing else (MILP_DEBUG_ITEMSET_ENUM=2).
  std::vector<double> raw(const std::vector<char>& chosen) const {
    std::vector<double> x(static_cast<size_t>(model_.num_cols()), 0.0);
    for (size_t i = 0; i < chosen.size(); ++i) x[in_.item[i]] = chosen[i];
    const std::vector<char> value = values(chosen);
    for (size_t t = 0; t < value.size(); ++t) x[in_.transaction[t].col] = value[t];
    settle(x);
    return x;
  }

  int solved = 0;

 private:
  std::vector<char> values(const std::vector<char>& chosen) const {
    std::vector<char> missed(static_cast<size_t>(in_.sets()), 1), value;
    for (Index s = 0; s < in_.sets(); ++s) {
      for (Index k = in_.set_start[s]; k < in_.set_start[s + 1]; ++k) missed[s] &= !chosen[in_.set_item[k]];
    }
    value.reserve(in_.transaction.size());
    for (const auto& t : in_.transaction) value.push_back(t.set >= 0 ? missed[t.set] : static_cast<char>(t.counted));
    return value;
  }
  void settle(std::vector<double>& x) const {
    for (Index j = 0; j < model_.num_cols(); ++j) {
      if (is_integral_type(model_.col_type[j])) x[j] = std::round(x[j]);
    }
    if (in_.objective_col < 0) return;
    ExactSum s(model_.row_lb[in_.objective_row]);
    for (const auto& t : in_.transaction) s.add_product(-t.entry, x[t.col]);
    x[in_.objective_col] = s.value() / in_.objective_entry;
  }

  const Model& model_;
  const ItemsetInstance& in_;
  const SolverParams& params_;
  const Timer& timer_;
  MipProblem p_;
  bool ok_ = false;
  double seconds_ = 5.0;
  long long iterations_ = 200000;
};

}  // namespace

ItemsetResult itemset_search(const ItemsetInstance& in, const ItemsetOptions& options) { return Search(in, options).run(); }

ItemsetAttempt itemset_enum_solve(const Model& model, const SolverParams& params, const std::vector<double>& start,
                                  const Timer& timer, const Logger& log,
                                  const std::function<void(const std::vector<double>&, double)>& found,
                                  ItemsetRecord* record) {
  const int mode = itemset_enum_mode(), broken = itemset_enum_break();
  const long long work_start = work::now();
  ItemsetAttempt out;
  out.work_limit = params.work_limit;
  record->attempts = record->early_rejects = 1;
  // What the attempt has no answer for goes to the ordinary solve, by name.
  const char* reason = !start.empty()                ? "a start is given"
                       : std::getenv("MILP_CUTOFF") ? "MILP_CUTOFF is set"
                       : params.presolve && (std::getenv("MILP_PRESOLVE_ONLY") || std::getenv("MILP_PRESOLVE_DUMP") ||
                                             std::getenv("MILP_PRESOLVE_CHECK")) ? "a tool of the presolve is asked for"
                       : params.duals >= 2    ? "duals are asked for"
                       : params.node_limit >= 0 ? "a node limit, which the search's states have no count in"
                                                : "";
  if (*reason) {
    log.log(recogniser_level("MILP_ITEMSET_ENUM", false), "Itemset enumeration (MILP_ITEMSET_ENUM=%d): not tried: %s\n", mode,
            reason);
    return out;
  }
  ++g_looked;
  const Timer reading;
  // The memory limit as the search reads it: deterministic mode by what the solve holds, not by what is resident.
  const long long limit = static_cast<long long>(params.mem_limit_mb) * (1LL << 20) / 20 * 19;
  const long long budget = limit - (params.deterministic ? 0 : resident_bytes());
  ItemsetInstance in;
  long long looked = 0, scratch = 0;
  const bool eligible = itemset_enum_read(model, &in, &reason, &looked, &scratch, budget, broken);
  work::add(looked);
  record->scan_s = reading.elapsed();
  record->work = work::now() - work_start;
  record->peak_scratch_bytes = scratch;
  if (!eligible) {
    if (reason == kItemsetMemory) record->budget_exhausted = 1, record->peak_scratch_bytes = 0;
    log.log(recogniser_level("MILP_ITEMSET_ENUM", false),
            "Itemset enumeration (MILP_ITEMSET_ENUM=%d): not tried: %s; %lld columns, rows and entries looked at in "
            "%.1f us\n",
            mode, reason, looked, 1e6 * record->scan_s);
    return out;
  }
  ++g_recognized;
  record->early_rejects = 0, record->recognized = 1;
  log.log(1, "Itemset enumeration (MILP_ITEMSET_ENUM=%d): %zu transactions (%d paired) in %d sets over %zu items; left out "
             "of the search: %d rows, %d columns; %lld columns, rows and entries looked at in %.1f us\n",
          mode, in.transaction.size(), in.paired, in.sets(), in.item.size(), in.left_rows, in.left_cols, looked,
          1e6 * record->scan_s);

  const Timer searching;
  const double work_limit = params.deterministic && params.work_limit >= 0.0 ? params.work_limit : kInf;
  Status stopped = Status::Unknown;
  ItemsetOptions options;
  options.broken = broken;
  if (const long long n = itemset_enum_debug_work(); n > 0) options.work = n;
  options.stop = [&] {  // the limits of the solve, in the search's order
    stopped = interrupted()                          ? Status::Interrupted
              : timer.elapsed() >= params.time_limit ? Status::TimeLimit
              : static_cast<double>(work::now() - work_start) >= work_limit ? Status::IterationLimit
                                                                            : Status::Unknown;
    return stopped != Status::Unknown;
  };
  ItemsetResult s = itemset_search(in, options);
  auto stop_answer = [&](double f_bound) {
    ++g_stopped;
    record->action_s = searching.elapsed();
    record->work = work::now() - work_start;
    log.log(1, "Itemset enumeration: %s\n", to_string(stopped));
    SolveResult r;
    r.status = stopped;
    r.bound = r.stats.root_bound = in.sign * f_bound;
    r.stats.time = timer.elapsed();
    out.answer = std::move(r);
    return out;
  };
  if (s.end == ItemsetEnd::Stopped) return stop_answer(kInf);
  const bool complete = s.end == ItemsetEnd::Complete;
  const double bound = in.value(s.best[0].value);  // of f, with the whole search done
  if (!complete) ++g_capped, record->budget_exhausted = 1;
  log.log(1, "Itemset enumeration: %s; the best set of items %.17g, %lld states, %lld children, %.3g s\n",
          complete ? "every set of items is covered" : "the cap on the work, no bound", in.sign * bound, s.states, s.priced,
          searching.elapsed());

  // A known point of the model as read (without presolve MILP_DEBUG_SOL's is one too): what the reading and the search
  // say about it.
  const char* debug_point = std::getenv("MILP_DEBUG_SOL_ORIG");
  if (!debug_point && !params.presolve) debug_point = std::getenv("MILP_DEBUG_SOL");
  if (debug_point) {
    const std::vector<double> x = read_point(debug_point);
    if (x.size() == static_cast<size_t>(model.num_cols()) && model.violation(x).max() <= 1e-6) {
      std::vector<char> chosen(in.item.size());
      for (size_t i = 0; i < chosen.size(); ++i) chosen[i] = x[in.item[i]] > 0.5;
      const double f = in.sign * model.objective_value(x), slack = 1e-6 * std::max(1.0, std::abs(f));
      const char* lost = f > in.value(in.total(chosen)) + slack ? "reading of the model"
                         : complete && f > bound + slack        ? "search"
                                                                : nullptr;
      if (lost) log.log(0, "DEBUG-SOL: the debug point is cut off by the itemset enumeration's %s\n", lost);
    }
  }

  // The point: of the best set, else of the next ones, else with the unpaired transactions free.
  Completion completion(model, in, params, timer);
  std::vector<double> best;
  double best_f = -kInf;
  bool exact = false;  // best holds to 1e-9: only then is it an answer; to 1e-6 it is a start
  bool above = false;  // a point better than the bound: one of the two is wrong
  auto closes = [&](double f) { return std::abs(bound - f) <= 1e-9 * std::max(1.0, std::abs(f)); };
  auto offer = [&](std::vector<double> x) {
    if (x.empty()) return false;
    work::add(2LL * model.num_cols() + model.num_rows() + model.A.nnz());
    const double miss = broken == 2 ? 0.0 : model.violation(x).max();
    if (!(miss <= 1e-6)) return false;
    const double f = in.sign * model.objective_value(x);
    if (complete && f > bound && !closes(f)) above = true;
    if (f > best_f) best_f = f, exact = miss <= 1e-9, best = std::move(x);
    return true;
  };
  if (broken == 2) {
    offer(completion.raw(s.best[0].chosen));
  } else if (!offer(completion.run(s.best[0].chosen, false))) {
    if (complete) {
      options.keep = kItemsetCovers;
      options.work = std::max(1LL, options.work - s.work);
      const ItemsetResult more = itemset_search(in, options);
      if (more.end == ItemsetEnd::Stopped) return stop_answer(mode >= 2 ? bound : kInf);
      for (const ItemsetState& next : more.best) {
        if (next.chosen == s.best[0].chosen) continue;
        if (options.stop() || offer(completion.run(next.chosen, false))) break;
      }
    }
    if (best.empty() && in.paired < static_cast<Index>(in.transaction.size())) offer(completion.run(s.best[0].chosen, true));
  }
  record->constructed = !best.empty();
  record->action_s = searching.elapsed();
  record->work = work::now() - work_start;

  const bool proving = mode >= 2 && complete && !above;
  char point[64] = "no point of the model found";
  if (!best.empty()) std::snprintf(point, sizeof point, "a point of %.17g", in.sign * best_f);
  if (proving && exact && closes(best_f)) {
    ++g_proven;
    record->accepted = 1;
    log.log(1, "Itemset enumeration: %s (%d completions), it is optimal; %.3g s\n", point, completion.solved,
            record->action_s);
    SolveResult r;
    r.status = Status::Optimal;
    r.has_solution = true;
    r.objective = model.objective_value(best);
    r.bound = r.stats.root_bound = in.sign * std::max(bound, best_f);
    found(best, r.objective);
    r.x = std::move(best);
    r.stats.time = timer.elapsed();
    out.answer = std::move(r);
    return out;
  }
  record->fallbacks = 1;
  ++(best.empty() ? g_no_point : g_passed);
  if (proving) out.raised = with_bound(model, in, bound);
  if (out.raised) ++g_raised;
  log.log(1, "Itemset enumeration: %s (%d completions)%s%s, the ordinary solve goes on; %.3g s\n", point, completion.solved,
          above ? ", better than the bound: that is given up" : "", out.raised ? ", with the bound" : "", record->action_s);
  if (is_finite(work_limit)) out.work_limit = std::max(0.0, work_limit - static_cast<double>(record->work));
  out.point = std::move(best);
  return out;
}

}  // namespace milp
