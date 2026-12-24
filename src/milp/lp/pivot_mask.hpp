#pragma once
// The pivot row's scatter without the basic columns (MILP_LP_PIVOT_MASK, T-1074).
//
// The dual ratio test and the reduced cost updates read the pivot row of the nonbasic columns only, but the row-wise
// scatter (row += rho_i * a_i over the rows i of rho) also adds up the entries of basic columns: testing every entry cost
// more than the sums. Here a row is a list of pieces, in the order of its entries:
//
//   a strip: entries next to each other, their columns strictly increasing within one word of 64 columns. It is a mask of
//     these columns and the place of its first value; "mask & ~basic" drops all basic columns of the word at once, and the
//     value of a column left is found by the number of mask bits below it. Strips of fewer than kMinStrip entries cannot
//     pay for their word and stay
//   single entries (a run of them, up to the next strip), added up as in the ordinary loop, basic columns included. A
//     column that repeats, or one smaller than its neighbour before it, ends the strip, so any order of a row is kept.
//
// The result is the ordinary loop's: the list of the nonbasic columns touched in the order of their first touch (also
// where the sum cancels to zero), their values by the same statements in the same order, and the number of columns touched
// with the basic ones (the work count): each word keeps the columns touched so far, the ones skipped too, with the
// generation of the row that set them. The value and the mark of a basic column are not defined.

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "milp/core/types.hpp"

namespace milp::pivotmask {

inline constexpr Index kMinRows = 512;  // the size rule (eligible)
inline constexpr Index kMinStrip = 4;
inline constexpr long long kMaxBytes = 16LL << 20;  // of one LP's masks

// The size rule, on the first presolved problem of a solve; 0 rows or columns: not known, never.
inline bool eligible(Index rows, Index cols, long long nonzeros) {
  return rows >= kMinRows && cols > 0 && cols <= 2 * static_cast<long long>(rows) &&
         nonzeros >= 3 * static_cast<long long>(cols);
}

// The memory one LP's masks may take: each of `workers` LPs gets an equal part of an eighth of what the solver's limit
// leaves beside `resident`, the bytes held already that count against it (limit 0: none), and at most kMaxBytes.
inline long long memory_cap(long long limit, long long resident, int workers) {
  if (limit <= 0) return kMaxBytes;
  return std::clamp((limit - resident) / (8LL * std::max(workers, 1)), 0LL, kMaxBytes);
}

// f(begin, end) for each longest strip of the entries [begin, end), in their order.
template <class F>
void for_each_strip(const Index* index, Index begin, Index end, F&& f) {
  for (Index p = begin; p < end;) {
    Index e = p + 1;
    while (e < end && index[e] > index[e - 1] && (index[e] >> 6) == (index[p] >> 6)) ++e;
    f(p, e);
    p = e;
  }
}

// For the tests: SkippedUncounted leaves the basic columns it drops out of the count of columns touched, StripsFirst takes
// a row's strips before its single entries. Both are wrong.
enum class Variant { Right, SkippedUncounted, StripsFirst };

// What the scatter did: strips taken (one word each) and those of them without a nonbasic column, their entries added up
// and dropped, single entries added up.
struct Tally {
  long long words = 0, cleared = 0, kept = 0, dropped = 0, singles = 0;
};

// The counts of MILP_DEBUG_LP_PIVOT_MASK over the pivot rows of the simplex loops.
struct Counts {
  struct Rows {
    long long rows = 0, entries = 0, basics = 0;  // entries of structural columns, each an update of the ordinary scatter
  };
  Rows scattered;  // the rows made by the row-wise scatter, with masks or without
  Rows sized;      // of those, the rows of LPs marked by the size rule
  long long dense = 0, dense_entries = 0;  // rows made by the dense paths; the entries of the rows of their rho
  // The strips of `sized` by their length: 1, 2, 3, 4 to 7, 8 to 15, 16 to 64 entries.
  static constexpr int kLengths = 6;
  struct Length {
    long long strips = 0, entries = 0, basics = 0, cleared = 0;  // cleared: strips of basic columns only
  };
  Length length[kLengths];
  static int length_class(Index entries) {
    return entries < 4 ? static_cast<int>(entries) - 1 : entries < 8 ? 3 : entries < 16 ? 4 : 5;
  }
  long long used = 0;  // rows scattered with masks (MILP_LP_PIVOT_MASK), and what that did
  Tally done;
  long long builds = 0, built_entries = 0, basis_reads = 0;  // RowMasks::builds, entries_read, basis_reads
  long long over = 0;                                        // rows without masks because the cap was too small
  long long bytes = 0;                                       // the largest masks of an LP

  void add(const Counts& o, long long sign = 1) {
    const auto rows = [sign](Rows& a, const Rows& b) {
      a.rows += sign * b.rows, a.entries += sign * b.entries, a.basics += sign * b.basics;
    };
    rows(scattered, o.scattered), rows(sized, o.sized);
    dense += sign * o.dense, dense_entries += sign * o.dense_entries;
    for (int k = 0; k < kLengths; ++k) {
      length[k].strips += sign * o.length[k].strips, length[k].entries += sign * o.length[k].entries;
      length[k].basics += sign * o.length[k].basics, length[k].cleared += sign * o.length[k].cleared;
    }
    used += sign * o.used;
    done.words += sign * o.done.words, done.cleared += sign * o.done.cleared, done.kept += sign * o.done.kept;
    done.dropped += sign * o.done.dropped, done.singles += sign * o.done.singles;
    builds += sign * o.builds, built_entries += sign * o.built_entries, basis_reads += sign * o.basis_reads;
    over += sign * o.over;
    if (sign > 0) bytes = std::max(bytes, o.bytes);
  }
  long long updates() const { return done.kept + done.singles; }  // made by the rows with masks
};

class RowMasks {
 public:
  // The rows changed otherwise than by new ones at the end: every strip is made again. Values are not kept here, so a
  // scaling needs nothing.
  void clear() {
    release();
    cols_ = 0;
    over_ = false;
  }
  void set_cap(long long bytes) {
    if (bytes != cap_) clear();
    cap_ = bytes;
  }
  long long cap() const { return cap_; }

  // The basic bits: read from the states again before the next row, or changed by one pivot.
  void basis_changed() { basis_ok_ = false; }
  void swap(Index entering, Index leaving) {
    if (!basis_ok_) return;
    if (entering < cols_) words_[word(entering)].basic |= bit(entering);
    if (leaving < cols_) words_[word(leaving)].basic &= ~bit(leaving);
  }
  // The rows' generation starts again from 1.
  void new_stamps() {
    for (Word& w : words_) w.gen = 0;
  }

  // Brings strips and basic bits up to date with the rows (start, index) and the basis (basic(j): column j is in it).
  // False, with nothing changed that the ordinary loop reads: no strip, or more memory than the cap.
  template <class Basic>
  bool ready(Index rows, Index cols, const Index* start, const Index* index, Basic&& basic) {
    if (cols != cols_ || rows < rows_) {
      clear();
      cols_ = cols;
    }
    if (over_) return false;
    if (rows > rows_ && !extend(rows, start, index)) return false;
    if (strips_ == 0) return false;
    if (!basis_ok_) read_basis(basic);
    return true;
  }

  // Row i times r onto `row`. listed: the length of `list`, the nonbasic columns touched; all: the columns touched; mark:
  // gen for every column listed. gen is not 0 and new for every pivot row.
  template <bool Count = false, Variant V = Variant::Right>
  void scatter(Index i, double r, std::uint32_t gen, const Index* index, const double* value, double* row,
               std::uint32_t* mark, Index* list, Index& listed, Index& all, Tally* tally = nullptr) {
    const Item* const first = items_.data() + first_[static_cast<std::size_t>(i)];
    const Item* const last = items_.data() + first_[static_cast<std::size_t>(i) + 1];
    if constexpr (V == Variant::StripsFirst) {
      for (const Item* it = first; it != last; ++it)
        if (it->mask != 0) strip<Count, V>(*it, r, gen, value, row, mark, list, listed, all, tally);
      for (const Item* it = first; it != last; ++it)
        if (it->mask == 0) singles<Count>(*it, r, gen, index, value, row, mark, list, listed, all, tally);
    } else {
      for (const Item* it = first; it != last; ++it) {
        if (it->mask != 0) strip<Count, V>(*it, r, gen, value, row, mark, list, listed, all, tally);
        else singles<Count>(*it, r, gen, index, value, row, mark, list, listed, all, tally);
      }
    }
  }

  bool basic(Index j) const { return (words_[word(j)].basic & bit(j)) != 0; }
  long long strips() const { return strips_; }
  long long bytes() const {
    return bytes_for(static_cast<long long>(first_.capacity()), static_cast<long long>(items_.capacity()),
                     static_cast<long long>(words_.capacity()));
  }
  bool over() const { return over_; }  // the cap was too small
  // Since the start: times all strips were made, entries read for strips, times the basic bits were read from the states.
  long long builds() const { return builds_; }
  long long entries_read() const { return entries_read_; }
  long long basis_reads() const { return basis_reads_; }

 private:
  struct Item {
    std::uint64_t mask;  // 0: single entries
    Index word;          // of a strip; else the number of entries
    Index begin;         // the first entry
  };
  struct Word {
    std::uint64_t basic = 0;
    std::uint64_t touched = 0;  // in the row of generation gen
    std::uint32_t gen = 0;
  };
  static std::size_t word(Index j) { return static_cast<std::size_t>(j) >> 6; }
  static std::uint64_t bit(Index j) { return std::uint64_t{1} << (j & 63); }
  static long long bytes_for(long long starts, long long items, long long words) {
    return starts * static_cast<long long>(sizeof(Index)) + items * static_cast<long long>(sizeof(Item)) +
           words * static_cast<long long>(sizeof(Word));
  }

  template <bool Count, Variant V>
  void strip(const Item& it, double r, std::uint32_t gen, const double* value, double* row, std::uint32_t* mark,
             Index* list, Index& listed, Index& all, Tally* tally) {
    Word& w = words_[static_cast<std::size_t>(it.word)];
    const std::uint64_t before = w.gen == gen ? w.touched : 0;
    std::uint64_t left = it.mask & ~w.basic;
    all += static_cast<Index>(std::popcount((V == Variant::SkippedUncounted ? left : it.mask) & ~before));
    w.touched = before | it.mask;
    w.gen = gen;
    if constexpr (Count) {
      const int kept = std::popcount(left);
      ++tally->words, tally->cleared += left == 0, tally->kept += kept;
      tally->dropped += std::popcount(it.mask) - kept;
    }
    const double* const val = value + it.begin;
    const Index base = it.word << 6;
    Index n = listed;
    for (; left != 0; left &= left - 1) {
      const int b = std::countr_zero(left);
      const Index j = base + b;
      const std::uint64_t seen = (before >> b) & 1;
      list[n] = j;
      n += seen == 0;
      mark[j] = gen;
      // The ordinary loop's statement: a column not touched yet starts from +0.0.
      row[j] = std::bit_cast<double>(std::bit_cast<std::uint64_t>(row[j]) & (std::uint64_t{0} - seen)) +
               r * val[std::popcount(it.mask & ((std::uint64_t{1} << b) - 1))];
    }
    listed = n;
  }

  template <bool Count>
  void singles(const Item& it, double r, std::uint32_t gen, const Index* index, const double* value, double* row,
               std::uint32_t* mark, Index* list, Index& listed, Index& all, Tally* tally) {
    if constexpr (Count) tally->singles += it.word;
    Index n = listed, touched = all;
    for (Index p = it.begin, e = it.begin + it.word; p < e; ++p) {
      const Index j = index[p];
      Word& w = words_[word(j)];
      const std::uint64_t before = w.gen == gen ? w.touched : 0;
      const std::uint64_t seen = (before >> (j & 63)) & 1, nonbasic = (~w.basic >> (j & 63)) & 1;
      w.touched = before | bit(j);
      w.gen = gen;
      list[n] = j;
      n += static_cast<Index>((seen ^ 1) & nonbasic);
      touched += static_cast<Index>(seen ^ 1);
      mark[j] = gen;
      // A basic column that a strip dropped before holds an old value: it starts from zero each time.
      row[j] = std::bit_cast<double>(std::bit_cast<std::uint64_t>(row[j]) & (std::uint64_t{0} - (seen & nonbasic))) +
               r * value[p];
    }
    listed = n, all = touched;
  }

  // f(mask, word or number of entries, first entry) for each piece of the entries [begin, end).
  template <class F>
  static void split(const Index* index, Index begin, Index end, F&& f) {
    Index from = begin;  // of the single entries not handed over yet
    for_each_strip(index, begin, end, [&](Index b, Index e) {
      if (e - b < kMinStrip) return;
      if (from < b) f(std::uint64_t{0}, b - from, from);
      std::uint64_t mask = 0;
      for (Index p = b; p < e; ++p) mask |= bit(index[p]);
      f(mask, index[b] >> 6, b);
      from = e;
    });
    if (from < end) f(std::uint64_t{0}, end - from, from);
  }

  void release() {
    std::vector<Index>().swap(first_);
    std::vector<Item>().swap(items_);
    std::vector<Word>().swap(words_);
    rows_ = 0;
    strips_ = 0;
    basis_ok_ = false;
  }

  bool extend(Index rows, const Index* start, const Index* index) {
    long long items = static_cast<long long>(items_.size());
    for (Index i = rows_; i < rows; ++i)
      split(index, start[i], start[i + 1], [&](std::uint64_t, Index, Index) { ++items; });
    entries_read_ += start[rows] - start[rows_];
    const long long starts = static_cast<long long>(rows) + 1;
    const long long words = (static_cast<long long>(cols_) + 63) / 64;
    if (bytes_for(starts, items, words) > cap_) {
      release();
      over_ = true;
      return false;
    }
    if (rows_ > 0 && (items > static_cast<long long>(items_.capacity()) ||
                      starts > static_cast<long long>(first_.capacity()))) {
      release();  // larger arrays beside the old ones could pass the cap: made again without them
      return extend(rows, start, index);
    }
    if (rows_ == 0) {  // room for some new rows, if the cap has it
      const bool spare = bytes_for(starts + starts / 8, items + items / 8, words) <= cap_;
      first_.reserve(static_cast<std::size_t>(spare ? starts + starts / 8 : starts));
      items_.reserve(static_cast<std::size_t>(spare ? items + items / 8 : items));
      first_.push_back(0);
      words_.assign(static_cast<std::size_t>(words), Word{});
      ++builds_;
    }
    for (Index i = rows_; i < rows; ++i) {
      split(index, start[i], start[i + 1], [&](std::uint64_t mask, Index what, Index begin) {
        items_.push_back({mask, what, begin});
        strips_ += mask != 0;
      });
      first_.push_back(static_cast<Index>(items_.size()));
    }
    entries_read_ += start[rows] - start[rows_];
    rows_ = rows;
    return true;
  }

  template <class Basic>
  void read_basis(Basic& basic) {
    for (std::size_t k = 0; k < words_.size(); ++k) {
      const Index b = static_cast<Index>(k << 6), e = std::min<Index>(cols_, b + 64);
      std::uint64_t in = 0;
      for (Index j = b; j < e; ++j) in |= std::uint64_t{basic(j)} << (j & 63);
      words_[k].basic = in;
    }
    basis_ok_ = true;
    ++basis_reads_;
  }

  std::vector<Index> first_;  // the first piece of each row, and the end
  std::vector<Item> items_;
  std::vector<Word> words_;
  Index rows_ = 0, cols_ = 0;
  long long strips_ = 0;
  long long cap_ = kMaxBytes;
  bool basis_ok_ = false;
  bool over_ = false;
  long long builds_ = 0, entries_read_ = 0, basis_reads_ = 0;
};

}  // namespace milp::pivotmask
