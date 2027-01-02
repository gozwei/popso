#pragma once
// MILP_ORBIT_PROOF (T-1418; default 1 since T-1422, 0 off; read per search): infeasible by symmetry. Ahead of the root LP,
// where the problem has a symmetry group and no point is known, a short cut loop runs on the LP folded over the group's
// column orbits, with cuts averaged over those orbits. If that small LP becomes infeasible, its ray is checked on the
// problem's own rows and the averaged cuts, and the search ends INFEASIBLE. Nothing else of the loop is used: no cut of it
// reaches the root LP or the tree, and without a proof the search goes on as if the loop had not run.
//
// Why. An LP optimum averaged over the group is an LP optimum too, so ordinary cuts at a vertex do not move the bound of a
// model of many equal parts: they cut off the values of one part, and the LP moves the same load to another. Only where the
// average itself is cut off does the bound move, and there all parts are equal and one cut holds for all of them.
// neos-3988577-wolgan: 130 persons, and the first and the last period of a day together ask for 131. Nobody can work in
// both; one person's clique x_first + x_last <= 1, averaged, is the sum over all 130.
//
// Why an averaged cut is valid. Let G be a group of permutations of the columns that maps the problem's feasible set onto
// itself, and a x <= b valid for every feasible point. For a feasible x and g in G the image of x is feasible, so the cut
// holds there; adding up over all g and dividing by |G| gives a' x <= b, where a'_j is the mean of a over j's orbit O (each
// column of O is the image of j equally often). Written in z_O = sum of x_j over O:  sum_O (sum_{j in O} a_j / |O|) z_O <= b.
//
// What that rests on:
//   - The classes are orbits of true symmetries: of generators that the detection checked on the matrix, the costs, the
//     bounds and the sides (Detector::verify in symmetry.cpp). The cells of a refinement (an equitable partition) are not
//     enough, although the folded LP without cuts has the same value over them: a cut is valid for the points, and no
//     symmetry need map the members of a cell onto each other. At most one end of each edge, on a ring of 6 nodes beside
//     two triangles: every node has two neighbours, so the refinement leaves one cell of 12. A triangle's clique
//     x_1 + x_2 + x_3 <= 1 averaged over the cell says that all twelve add up to at most 4; 3 + 1 + 1 = 5 is feasible. Over
//     the orbits (the ring, the triangles) it says at most 2 on the triangles, which holds.
//   - The cuts are valid for every feasible point of the same problem, not only for those below a cutoff or for one
//     representative of each orbit. So the loop runs only where no point is known and no cutoff was given, and not with
//     MILP_ORB_ROOT_FIX, which puts the representatives' bounds on the root LP. Feasible is what the solver takes, rows
//     missed by 1e-6 included: a clique carries what that is worth (Cut::tol; MILP_CUT_ROWTOL, without which the loop stays
//     out), a zero-half cut is made of whole sides only, which whole points cannot miss by so little.
// The folded LP, its rounds and its row aging only search. The verdict rests on those two and on the ray's margin over the
// problem's own rows and bounds, which must exceed what the feasibility tolerance is worth on the ray.

#include <cstddef>
#include <functional>
#include <vector>

#include "milp/core/types.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

struct Symmetry;

// The columns' orbits under a group.
struct OrbitClasses {
  std::vector<Index> of;     // column -> its orbit
  std::vector<Index> size;   // orbit -> how many columns it has
  std::vector<Index> first;  // orbit -> its smallest column
  Index num() const { return static_cast<Index>(size.size()); }
};

// Of the group that the detection's generators give, whether it ended or was stopped (a part of the group is a group).
OrbitClasses orbit_classes(const Symmetry& sym, Index n);

// The problem's LP over the orbits' sums z_O: the bounds times |O|, the cost of a member. Rows with the same sum of
// coefficients on every orbit and the same sides are one row, their sum: such a set is closed under the group, so its sum
// has one coefficient on each orbit, and nothing is lost for a point that is constant on the orbits.
struct FoldedProblem {
  MipProblem p;
  std::vector<Index> row_of;      // row -> its folded row (-1: its coefficients cancel on every orbit)
  std::vector<double> row_scale;  // folded row = the sum of its rows times this
};
FoldedProblem fold_problem(const MipProblem& p, const OrbitClasses& c);

// The average of `cut` (a x <= b, valid for every point) over the group as a row over the orbits' sums, scaled by the
// smallest orbit that it meets; Cut::tol with it. An orbit whose coefficients cancel up to rounding leaves the row, its side
// moved by the most that the term can be worth within the folded bounds; false: that bound is infinite, there is no cut.
bool fold_cut(const OrbitClasses& c, const MipProblem& folded, const Cut& cut, Cut* out);

// The margin by which `ray` (a multiplier for each row of p, then for each cut) proves that no x meets p's rows, bounds and
// the cuts: DualSimplex::farkas_bound, the better of the two signs (farkas_proof leaves the sign open). Above 0 no point meets
// them exactly; the proof asks for more (orbit_ray_tolerance).
double orbit_ray_margin(const MipProblem& p, const std::vector<Cut>& cuts, std::vector<double> ray);

// What the points that the solver takes may miss those rows by, added up along the ray, by the rule of
// DualSimplex::ray_tolerance: the feasibility tolerance (1e-6, or the solve's if larger) on every row and continuous column,
// the integrality tolerance on the integer ones; a cut's row is the sum of several images of the cut, and each counts.
// Rounding is farkas_bound's part. A ray proves a model infeasible only with a margin above this. The folded LP adds alike rows
// up, and their misses with them: 40 persons who each miss a row by 1e-7 are a margin of 1.2e-5, and the plan exists (found in
// T-1418's review).
double orbit_ray_tolerance(const MipProblem& p, const OrbitClasses& c, const std::vector<Cut>& cuts,
                           const std::vector<double>& ray, const Tolerances& tol);

// Where the loop asks whether to stop.
enum class OrbitPoll {
  None,
  Detection,  // ahead of the second symmetry detection (Search::orbit_proof_classes)
  Round,      // ahead of a round
  Separator,  // behind a separator
  FoldedLp,   // at every iteration of a folded LP
};

struct OrbitProofOptions {
  Tolerances tol;
  long long max_work = 0;      // of the whole loop; 0: orbit_proof_work_limit
  std::function<bool()> stop;  // true: the loop ends without a verdict
  double shift = 0.0;          // tests only: every averaged cut is this much too strong, which their references must notice
};

struct OrbitProofStats {
  bool ran = false, proved = false;
  bool lp_infeasible = false;         // the folded LP ended infeasible (proved: and margin > tolerance)
  Index orbits = 0, rows = 0;         // the folded LP's columns and rows, without cuts
  int generators = 0;                 // of the group used
  bool detected_again = false;        // that group is the second detection's
  long long detect_work = 0;          // the second detection's work (0: there was none)
  int rounds = 0;                     // rounds that added cuts
  size_t added = 0;                   // averaged cuts added over all rounds
  size_t cuts = 0, entries = 0;       // those in the infeasible folded LP, and their entries on the problem's columns
  double first = -kInf, last = -kInf;  // the folded LP's value before the cuts, and the best one with them
  double margin = -kInf;              // orbit_ray_margin
  double tolerance = 0.0;             // orbit_ray_tolerance
  long long work = 0;                 // the loop's work, the ray's check included
  const char* end = "";               // what ended the loop
};

struct OrbitProof {
  OrbitProofStats stats;
  // Where the folded LP was infeasible: its cuts over the problem's columns, and the ray over its rows and these.
  std::vector<Cut> cuts;
  std::vector<double> ray;
};

// 400 (columns + rows + 2 nonzeros) + 3e7, at most 5e8.
long long orbit_proof_work_limit(const MipProblem& p);

// The loop and the check of its ray; the caller's conditions are at Search::orbit_proof_root.
OrbitProof orbit_proof(const MipProblem& p, const OrbitClasses& c, const OrbitProofOptions& opt);

// Tests only: from the `from`-th poll of the kind `at` on (1: the first; counted from this call over the whole process) a
// stop is seen there. None: no more. orbit_proof_stop_seen: counts a poll.
void set_orbit_proof_stop(OrbitPoll at, int from = 1);
bool orbit_proof_stop_seen(OrbitPoll at);

}  // namespace milp
