// Tests for the MPS reader and writer.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "milp/io/mps_reader.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

Index col(const Model& m, const std::string& name) {
  for (Index j = 0; j < m.num_cols(); ++j)
    if (m.col_names[j] == name) return j;
  return -1;
}

Index row(const Model& m, const std::string& name) {
  for (Index i = 0; i < m.num_rows(); ++i)
    if (m.row_names[i] == name) return i;
  return -1;
}

double coef(const Model& m, const std::string& r, const std::string& c) {
  const Index i = row(m, r), j = col(m, c);
  if (i < 0 || j < 0) return std::nan("");
  for (Index p = m.A.begin(j); p < m.A.end(j); ++p)
    if (m.A.index[p] == i) return m.A.value[p];
  return 0.0;
}

bool error_contains(const std::string& text, const std::string& needle) {
  try {
    read_mps_string(text);
  } catch (const MpsError& e) {
    const std::string msg = e.what();
    if (msg.find(needle) != std::string::npos) return true;
    std::fprintf(stderr, "  error message was: %s\n", msg.c_str());
    return false;
  }
  return false;
}

// Classic example (fixed format, from the lp_solve / IBM documentation).
const char* kTestProb =
    "NAME          TESTPROB\n"
    "ROWS\n"
    " N  COST\n"
    " L  LIM1\n"
    " G  LIM2\n"
    " E  MYEQN\n"
    "COLUMNS\n"
    "    XONE      COST                 1   LIM1                 1\n"
    "    XONE      LIM2                 1\n"
    "    YTWO      COST                 2   LIM1                 1\n"
    "    YTWO      MYEQN               -1\n"
    "    ZTHREE    COST                -1   LIM2                 1\n"
    "    ZTHREE    MYEQN                1\n"
    "RHS\n"
    "    RHS       LIM1                 4   LIM2                 1\n"
    "    RHS       MYEQN                7\n"
    "BOUNDS\n"
    " UP BND       XONE                 4\n"
    " LO BND       YTWO                -1\n"
    " UP BND       YTWO                 1\n"
    "ENDATA\n";

}  // namespace

TEST(mps_fixed_testprob) {
  std::vector<std::string> warnings;
  Model m = read_mps_string(kTestProb, &warnings);
  CHECK(warnings.empty());
  CHECK_EQ(m.name, "TESTPROB");
  CHECK(m.sense == ObjSense::Minimize);
  REQUIRE(m.num_rows() == 3);
  REQUIRE(m.num_cols() == 3);
  CHECK_EQ(m.num_nonzeros(), 6);
  CHECK_EQ(m.num_integers(), 0);
  CHECK((m.obj == std::vector<double>{1, 2, -1}));
  CHECK_EQ(m.row_lb[row(m, "LIM1")], -kInf);
  CHECK_EQ(m.row_ub[row(m, "LIM1")], 4.0);
  CHECK_EQ(m.row_lb[row(m, "LIM2")], 1.0);
  CHECK_EQ(m.row_ub[row(m, "LIM2")], kInf);
  CHECK_EQ(m.row_lb[row(m, "MYEQN")], 7.0);
  CHECK_EQ(m.row_ub[row(m, "MYEQN")], 7.0);
  CHECK_EQ(coef(m, "MYEQN", "YTWO"), -1.0);
  CHECK_EQ(coef(m, "LIM2", "YTWO"), 0.0);
  CHECK_EQ(m.col_lb[col(m, "XONE")], 0.0);
  CHECK_EQ(m.col_ub[col(m, "XONE")], 4.0);
  CHECK_EQ(m.col_lb[col(m, "YTWO")], -1.0);
  CHECK_EQ(m.col_ub[col(m, "YTWO")], 1.0);
  CHECK_EQ(m.col_lb[col(m, "ZTHREE")], 0.0);
  CHECK_EQ(m.col_ub[col(m, "ZTHREE")], kInf);
  CHECK_EQ(m.obj_offset, 0.0);
}

TEST(mps_free_format_equivalent) {
  const char* text =
      "NAME TESTPROB\n"
      "ROWS\n N COST\n L LIM1\n G LIM2\n E MYEQN\n"
      "COLUMNS\n"
      " XONE COST 1 LIM1 1\n XONE LIM2 1\n"
      "\tYTWO COST 2 LIM1 1\n YTWO MYEQN -1\n"
      " ZTHREE COST -1 LIM2 1\n ZTHREE MYEQN 1\n"
      "RHS\n RHS LIM1 4 LIM2 1\n RHS MYEQN 7\n"
      "BOUNDS\n UP BND XONE 4\n LO BND YTWO -1\n UP BND YTWO 1\n"
      "ENDATA\n";
  Model a = read_mps_string(kTestProb);
  Model b = read_mps_string(text);
  CHECK(a.obj == b.obj);
  CHECK(a.col_lb == b.col_lb);
  CHECK(a.col_ub == b.col_ub);
  CHECK(a.row_lb == b.row_lb);
  CHECK(a.row_ub == b.row_ub);
  CHECK(a.A.index == b.A.index);
  CHECK(a.A.value == b.A.value);
  CHECK(a.col_names == b.col_names);
  CHECK(a.row_names == b.row_names);
}

TEST(mps_fixed_blank_set_names) {
  // Fixed-format files may leave the RHS/RANGES/BOUNDS set-name field blank.
  const char* text =
      "NAME\n"
      "ROWS\n N  obj\n L  c1\n E  c2\n"
      "COLUMNS\n"
      "    x         obj             1.0   c1              1.0\n"
      "    x         c2              1.0\n"
      "    y         c1              1.0\n"
      "RHS\n"
      "              c1              5.0   c2              2.0\n"
      "RANGES\n"
      "              c1              3.0\n"
      "BOUNDS\n"
      " UP           x               4.0\n"
      " MI           y\n"
      " BV           y\n"
      "ENDATA\n";
  Model m = read_mps_string(text);
  CHECK(m.name.empty());
  CHECK_EQ(m.row_lb[row(m, "c1")], 2.0);
  CHECK_EQ(m.row_ub[row(m, "c1")], 5.0);
  CHECK_EQ(m.row_lb[row(m, "c2")], 2.0);
  CHECK_EQ(m.col_ub[col(m, "x")], 4.0);
  CHECK(m.col_type[col(m, "y")] == VarType::Binary);
  CHECK_EQ(m.col_lb[col(m, "y")], 0.0);
  CHECK_EQ(m.col_ub[col(m, "y")], 1.0);
}

TEST(mps_comments_blank_lines_crlf) {
  const char* text =
      "* leading comment\r\n"
      "NAME   commented\r\n"
      "\r\n"
      "ROWS\r\n"
      "* comment in rows\r\n"
      " N obj\r\n"
      "   \r\n"
      " G c\r\n"
      "COLUMNS\r\n"
      " x obj 1 c 1\r\n"
      "RHS\r\n"
      " RHS c 2\r\n"
      "ENDATA";  // no trailing newline
  std::vector<std::string> w;
  Model m = read_mps_string(text, &w);
  CHECK(w.empty());
  CHECK_EQ(m.name, "commented");
  CHECK_EQ(m.num_rows(), 1);
  CHECK_EQ(m.row_lb[0], 2.0);
}

TEST(mps_objsense_next_line) {
  Model m = read_mps_string(
      "NAME t\nOBJSENSE\n    MAX\nROWS\n N obj\nCOLUMNS\n x obj 3\nBOUNDS\n UP BND x 1\nENDATA\n");
  CHECK(m.sense == ObjSense::Maximize);
  CHECK_EQ(m.obj[0], 3.0);  // coefficients stay in the original sense
  Model m2 = read_mps_string("NAME t\nOBJSENSE\n  MAXIMIZE\nROWS\n N obj\nCOLUMNS\n x obj 3\nENDATA\n");
  CHECK(m2.sense == ObjSense::Maximize);
  Model m3 = read_mps_string("NAME t\nOBJSENSE\n  MIN\nROWS\n N obj\nCOLUMNS\n x obj 3\nENDATA\n");
  CHECK(m3.sense == ObjSense::Minimize);
}

TEST(mps_objsense_same_line) {
  Model m = read_mps_string("NAME t\nOBJSENSE MAX\nROWS\n N obj\nCOLUMNS\n x obj 3\nENDATA\n");
  CHECK(m.sense == ObjSense::Maximize);
  Model m2 = read_mps_string("NAME t\nOBJSENSE    MAXIMIZE\nROWS\n N obj\nCOLUMNS\n x obj 3\nENDATA\n");
  CHECK(m2.sense == ObjSense::Maximize);
  Model m3 = read_mps_string("NAME t\nOBJSENSE minimize\nROWS\n N obj\nCOLUMNS\n x obj 3\nENDATA\n");
  CHECK(m3.sense == ObjSense::Minimize);
  // Free MPS writers sometimes put the value unindented on the next line.
  Model m4 = read_mps_string("NAME t\nOBJSENSE\nMAX\nROWS\n N obj\nCOLUMNS\n x obj 3\nENDATA\n");
  CHECK(m4.sense == ObjSense::Maximize);
  CHECK(error_contains("NAME t\nOBJSENSE UP\nROWS\n N obj\nENDATA\n", "invalid OBJSENSE"));
}

TEST(mps_objective_rhs_offset) {
  Model m = read_mps_string(
      "NAME t\nROWS\n N obj\n L c\nCOLUMNS\n x obj 1 c 1\nRHS\n RHS obj 12.5\n RHS c 3\nENDATA\n");
  CHECK_EQ(m.obj_offset, -12.5);
  CHECK_EQ(m.row_ub[0], 3.0);
  CHECK_NEAR(m.objective_value({2.0}), 2.0 - 12.5, 1e-12);
}

TEST(mps_extra_n_rows_dropped) {
  std::vector<std::string> w;
  Model m = read_mps_string(
      "NAME t\nROWS\n N obj\n N other\n L c\n N third\nCOLUMNS\n x obj 1 other 5\n x c 1 third 7\n"
      " y other 1\nRHS\n RHS other 9\nRANGES\n RNG other 1\nENDATA\n",
      &w);
  CHECK_EQ(w.size(), 1u);
  CHECK_EQ(m.num_rows(), 1);
  CHECK_EQ(m.num_cols(), 2);
  CHECK_EQ(m.num_nonzeros(), 1);
  CHECK_EQ(m.obj[0], 1.0);
  CHECK_EQ(m.obj[1], 0.0);
  CHECK_EQ(m.obj_offset, 0.0);
}

TEST(mps_objname_selects_objective) {
  Model m = read_mps_string(
      "NAME t\nOBJNAME second\nROWS\n N first\n N second\nCOLUMNS\n x first 1 second 2\nENDATA\n");
  CHECK_EQ(m.obj[0], 2.0);
  CHECK(error_contains("NAME t\nOBJNAME nope\nROWS\n N first\nCOLUMNS\n x first 1\nENDATA\n", "OBJNAME"));
}

TEST(mps_ranges_semantics) {
  const char* text =
      "NAME ranges\n"
      "ROWS\n N obj\n G g\n L l\n E ep\n E en\n E ez\n G gneg\n L lneg\n"
      "COLUMNS\n x obj 1 g 1\n x l 1 ep 1\n x en 1 ez 1\n x gneg 1 lneg 1\n"
      "RHS\n RHS g 1 l 10\n RHS ep 5 en 5\n RHS ez 5 gneg 1\n RHS lneg 10\n"
      "RANGES\n RNG g 4 l 4\n RNG ep 3 en -3\n RNG ez 0 gneg -4\n RNG lneg -4\n"
      "ENDATA\n";
  Model m = read_mps_string(text);
  auto lb = [&](const char* r) { return m.row_lb[row(m, r)]; };
  auto ub = [&](const char* r) { return m.row_ub[row(m, r)]; };
  CHECK_EQ(lb("g"), 1.0);
  CHECK_EQ(ub("g"), 5.0);
  CHECK_EQ(lb("l"), 6.0);
  CHECK_EQ(ub("l"), 10.0);
  CHECK_EQ(lb("ep"), 5.0);  // E, R > 0: [rhs, rhs + R]
  CHECK_EQ(ub("ep"), 8.0);
  CHECK_EQ(lb("en"), 2.0);  // E, R < 0: [rhs + R, rhs]
  CHECK_EQ(ub("en"), 5.0);
  CHECK_EQ(lb("ez"), 5.0);  // E, R = 0: equality
  CHECK_EQ(ub("ez"), 5.0);
  CHECK_EQ(lb("gneg"), 1.0);  // G/L use |R|
  CHECK_EQ(ub("gneg"), 5.0);
  CHECK_EQ(lb("lneg"), 6.0);
  CHECK_EQ(ub("lneg"), 10.0);
}

TEST(mps_ranges_on_objective_ignored) {
  std::vector<std::string> w;
  Model m = read_mps_string("NAME t\nROWS\n N obj\n G c\nCOLUMNS\n x obj 1 c 1\nRANGES\n RNG obj 5\nENDATA\n", &w);
  CHECK_EQ(w.size(), 1u);
  CHECK_EQ(m.row_lb[0], 0.0);
  CHECK_EQ(m.row_ub[0], kInf);
}

TEST(mps_marker_integer_blocks) {
  const char* text =
      "NAME ints\n"
      "ROWS\n N obj\n L c\n"
      "COLUMNS\n"
      " a obj 1 c 1\n"
      " MARKER 'MARKER' 'INTORG'\n"
      " b obj 1 c 1\n"
      " c obj 1 c 1\n"
      " MARKER 'MARKER' 'INTEND'\n"
      " d obj 1 c 1\n"
      "    MARKER                 'MARKER'                 'INTORG'\n"
      " e obj 1 c 1\n"
      "    MARKER                 'MARKER'                 'INTEND'\n"
      "RHS\n RHS c 10\n"
      "BOUNDS\n UP BND c 5\nENDATA\n";
  Model m = read_mps_string(text);
  REQUIRE(m.num_cols() == 5);
  CHECK(m.col_type[col(m, "a")] == VarType::Continuous);
  CHECK(m.col_type[col(m, "b")] == VarType::Integer);
  CHECK(m.col_type[col(m, "c")] == VarType::Integer);
  CHECK(m.col_type[col(m, "d")] == VarType::Continuous);
  CHECK(m.col_type[col(m, "e")] == VarType::Integer);
  CHECK_EQ(m.num_integers(), 3);
  // Integer columns without any BOUNDS entry are binary (HiGHS/SCIP convention).
  CHECK_EQ(m.col_lb[col(m, "b")], 0.0);
  CHECK_EQ(m.col_ub[col(m, "b")], 1.0);
  CHECK_EQ(m.col_ub[col(m, "c")], 5.0);
  CHECK(error_contains("NAME t\nROWS\n N obj\nCOLUMNS\n M 'MARKER' 'FOO'\nENDATA\n", "marker"));
}

TEST(mps_bound_types) {
  const char* text =
      "NAME b\nROWS\n N obj\nCOLUMNS\n"
      " up obj 1\n lo obj 1\n fx obj 1\n fr obj 1\n mi obj 1\n pl obj 1\n bv obj 1\n li obj 1\n ui obj 1\n"
      " both obj 1\n inf obj 1\n"
      "BOUNDS\n"
      " UP BND up 7.5\n LO BND lo -3\n FX BND fx 2.25\n FR BND fr\n MI BND mi\n UP BND pl 3\n PL BND pl\n"
      " BV BND bv\n LI BND li -2\n UI BND ui 9\n MI BND both\n UP BND both 4\n"
      " LO BND inf -1e30\n UP BND inf 1e31\n"
      "ENDATA\n";
  Model m = read_mps_string(text);
  auto lb = [&](const char* c) { return m.col_lb[col(m, c)]; };
  auto ub = [&](const char* c) { return m.col_ub[col(m, c)]; };
  auto ty = [&](const char* c) { return m.col_type[col(m, c)]; };
  CHECK_EQ(lb("up"), 0.0);
  CHECK_EQ(ub("up"), 7.5);
  CHECK_EQ(lb("lo"), -3.0);
  CHECK_EQ(ub("lo"), kInf);
  CHECK_EQ(lb("fx"), 2.25);
  CHECK_EQ(ub("fx"), 2.25);
  CHECK_EQ(lb("fr"), -kInf);
  CHECK_EQ(ub("fr"), kInf);
  CHECK_EQ(lb("mi"), -kInf);
  CHECK_EQ(ub("mi"), kInf);
  CHECK_EQ(lb("pl"), 0.0);
  CHECK_EQ(ub("pl"), kInf);
  CHECK(ty("bv") == VarType::Binary);
  CHECK_EQ(lb("bv"), 0.0);
  CHECK_EQ(ub("bv"), 1.0);
  CHECK(ty("li") == VarType::Integer);
  CHECK_EQ(lb("li"), -2.0);
  CHECK(ty("ui") == VarType::Integer);
  CHECK_EQ(ub("ui"), 9.0);
  CHECK_EQ(lb("both"), -kInf);
  CHECK_EQ(ub("both"), 4.0);
  CHECK_EQ(lb("inf"), -kInf);
  CHECK_EQ(ub("inf"), kInf);
  CHECK(ty("up") == VarType::Continuous);
  CHECK_EQ(m.num_integers(), 3);
}

TEST(mps_bv_with_value_and_no_set) {
  Model m = read_mps_string("NAME t\nROWS\n N obj\nCOLUMNS\n x obj 1\n y obj 1\nBOUNDS\n BV x 1\n BV BND y 1\nENDATA\n");
  CHECK(m.col_type[0] == VarType::Binary);
  CHECK(m.col_type[1] == VarType::Binary);
}

// Two bound lines for one column. The bounds before a BV line stay, cut to [0, 1] (MILP_MPS_BV_KEEP; 0: BV replaces them).
// `others`: what HiGHS 1.15.1 and SCIP 10.0 read where it is not popso's reading with the switch on, which is meant:
//  - BV last, HiGHS: it keeps the first line and drops BV. popso holds both lines, so the column stays 0 or 1.
//  - BV last with no value left, SCIP: it refuses the file. popso answers INFEASIBLE, as for crossed bounds elsewhere.
//  - BV first or no BV, HiGHS: it keeps the first line. The switch does not act: in popso the later line replaces the
//    bounds it names, as in SCIP.
TEST(mps_two_bound_lines) {
  struct Case {
    const char *first, *second;
    double off_lb, off_ub;
    VarType off_type;
    double on_lb, on_ub;
    VarType on_type;
    const char* others;  // for the reader, and for the message of a failure
  };
  constexpr VarType C = VarType::Continuous, B = VarType::Binary, I = VarType::Integer;
  const Case cases[] = {
      {"FX BND x 0", "BV BND x", 0, 1, B, 0, 0, B, ""},
      {"UP BND x 0", "BV BND x", 0, 1, B, 0, 0, B, ""},
      {"FX BND x 1", "BV BND x", 0, 1, B, 1, 1, B, ""},
      {"LO BND x 1", "BV BND x", 0, 1, B, 1, 1, B, "HiGHS [1, inf)"},
      {"FX BND x 3", "BV BND x", 0, 1, B, 3, 1, B, "HiGHS 3, SCIP an error"},
      {"UP BND x -1", "BV BND x", 0, 1, B, 0, -1, B, "SCIP an error"},
      {"UP BND x 5", "BV BND x", 0, 1, B, 0, 1, B, "HiGHS [0, 5]"},
      {"BV BND x", "FX BND x 0", 0, 0, B, 0, 0, B, "HiGHS [0, 1]"},
      {"BV BND x", "UP BND x 0", 0, 0, B, 0, 0, B, "HiGHS [0, 1]"},
      {"BV BND x", "UP BND x 5", 0, 5, B, 0, 5, I, "HiGHS [0, 1]"},
      {"UP BND x 3", "UP BND x 5", 0, 5, C, 0, 5, C, "HiGHS [0, 3]"},
      {"UP BND x 5", "UP BND x 3", 0, 3, C, 0, 3, C, "HiGHS [0, 5]"},
      {"FX BND x 0", "UP BND x 4", 0, 4, C, 0, 4, C, "HiGHS 0"},
  };
  for (const Case& c : cases) {
    const std::string text = "NAME t\nROWS\n N obj\n L r\nCOLUMNS\n x obj 1 r 1\n y obj 1 r 1\nRHS\n RHS r 9\nBOUNDS\n " +
                             std::string(c.first) + "\n " + c.second + "\nENDATA\n";
    const bool bv = std::string(c.second) == "BV BND x";
    for (const char* keep : {static_cast<const char*>(nullptr), "0", "1"}) {
      const milp_test::ScopedEnv env("MILP_MPS_BV_KEEP", keep);
      const bool on = !(keep && *keep == '0');  // unset: on
      std::vector<std::string> w;
      const Model m = read_mps_string(text, &w);
      const double lb = on ? c.on_lb : c.off_lb, ub = on ? c.on_ub : c.off_ub;
      const VarType type = on ? c.on_type : c.off_type;
      if (m.col_lb[0] != lb || m.col_ub[0] != ub || m.col_type[0] != type) {
        std::fprintf(stderr, "  %s, %s, keep %s: [%g, %g] type %d, expected [%g, %g] type %d (others: %s)\n", c.first,
                     c.second, keep ? keep : "unset", m.col_lb[0], m.col_ub[0], static_cast<int>(m.col_type[0]), lb, ub,
                     static_cast<int>(type), *c.others ? c.others : "the same");
      }
      CHECK_EQ(m.col_lb[0], lb);
      CHECK_EQ(m.col_ub[0], ub);
      CHECK_EQ(m.col_ub[1], kInf);  // the other column is left alone
      CHECK(m.col_type[0] == type);
      CHECK(m.col_type[1] == C);
      // The warning comes with the rule only, and says where the lines leave no value.
      size_t both = 0, none = 0;
      for (const std::string& s : w) {
        both += s.find("'x' has a bound line before BV; both hold") != std::string::npos;
        none += s.find("contradict each other") != std::string::npos;
      }
      CHECK_EQ(both, on && bv ? 1u : 0u);
      CHECK_EQ(none, on && bv && lb > ub ? 1u : 0u);
      // Contradictory bounds are an answer, not an error; the others have the optimum x = lb, y = 0.
      for (const bool presolve : {true, false}) {
        SolverParams p;
        p.verbosity = 0;
        p.threads = 1;
        p.presolve = presolve;
        const SolveResult s = solve(m, p);
        if (lb > ub) {
          CHECK(s.status == Status::Infeasible);
        } else {
          CHECK(s.status == Status::Optimal);
          CHECK_NEAR(s.objective, lb, 1e-9);
        }
      }
    }
  }
}

// The other side of the same rule: a line after BV that takes the column out of 0..1 makes it a general integer, for the
// solver may take a Binary column as 0 or 1 without a look at its bounds.
TEST(mps_bv_then_wider_bounds) {
  const char* text =
      "NAME t\nROWS\n N obj\nCOLUMNS\n up obj 1\n fx obj 1\n neg obj 1\n none obj 1\n fr obj 1\n mi obj 1\n"
      " pl obj 1\n lo obj 1\n half obj 1\n semi obj 1\n M1 'MARKER' 'INTORG'\n mark obj 1\n M2 'MARKER' 'INTEND'\nBOUNDS\n"
      " BV BND up\n UP BND up 5\n BV BND fx\n FX BND fx 3\n BV BND neg\n FX BND neg -2\n BV BND none\n"
      " UP BND none -1\n BV BND fr\n FR BND fr\n BV BND mi\n MI BND mi\n BV BND pl\n PL BND pl\n BV BND lo\n LO BND lo 1\n BV BND half\n UP BND half 0.5\n"
      " BV BND semi\n SC BND semi 5\n BV BND mark\n UP BND mark 5\nENDATA\n";
  struct Want {
    const char* name;
    double lb, ub;
    VarType on;
  };
  const Want want[] = {{"up", 0, 5, VarType::Integer},       {"fx", 3, 3, VarType::Integer},
                       {"neg", -2, -2, VarType::Integer},    {"none", 0, -1, VarType::Binary},
                       {"fr", -kInf, kInf, VarType::Integer}, {"mi", -kInf, 1, VarType::Integer},
                       {"pl", 0, kInf, VarType::Integer},    {"lo", 1, 1, VarType::Binary},
                       {"half", 0, 0.5, VarType::Binary},    {"semi", 0, 5, VarType::SemiInteger},
                       {"mark", 0, 5, VarType::Integer}};
  for (const char* keep : {static_cast<const char*>(nullptr), "0", "1"}) {
    const milp_test::ScopedEnv env("MILP_MPS_BV_KEEP", keep);
    const bool on = !(keep && *keep == '0');  // unset: on
    std::vector<std::string> w;
    const Model m = read_mps_string(text, &w);
    for (const Want& x : want) {
      const Index j = col(m, x.name);
      const VarType type = on || x.on == VarType::SemiInteger ? x.on : VarType::Binary;
      if (m.col_lb[j] != x.lb || m.col_ub[j] != x.ub || m.col_type[j] != type) {
        std::fprintf(stderr, "  %s, keep %s: [%g, %g] type %d\n", x.name, keep ? keep : "unset", m.col_lb[j], m.col_ub[j],
                     static_cast<int>(m.col_type[j]));
      }
      CHECK_EQ(m.col_lb[j], x.lb);
      CHECK_EQ(m.col_ub[j], x.ub);
      CHECK(m.col_type[j] == type);
    }
  }

  // min x^2 - 6 x - z, x + z <= 9, x in 0..5: x = 3, z = 1. With the switch off the square of a Binary x is taken as x
  // itself, and the answer is -6.
  auto square = [](const std::string& x_bounds) {
    return "NAME t\nROWS\n N obj\n L r\nCOLUMNS\n x obj -6 r 1\n z obj -1 r 1\nRHS\n RHS r 9\nBOUNDS\n" + x_bounds +
           " BV BND z\nQUADOBJ\n x x 2\nENDATA\n";
  };
  const milp_test::ScopedEnv env("MILP_MPS_BV_KEEP", "1");
  for (const char* x_bounds : {" BV BND x\n UP BND x 5\n", " LI BND x 0\n UI BND x 5\n"}) {
    const Model m = read_mps_string(square(x_bounds));
    for (const bool presolve : {true, false}) {
      SolverParams p;
      p.verbosity = 0;
      p.threads = 1;
      p.presolve = presolve;
      const SolveResult s = solve(m, p);
      CHECK(s.status == Status::Optimal);
      CHECK_NEAR(s.objective, -10.0, 1e-6);
      CHECK_EQ(s.x.size(), 2u);
      if (s.x.size() == 2) CHECK_NEAR(s.x[0], 3.0, 1e-6);
    }
  }
}

// The rule of MILP_MPS_BV_KEEP beside the reader's others: a column's only line, a BV line twice, lines of a set that
// is not used, an integer column of a MARKER block, a semi-continuous one, a fraction.
TEST(mps_bv_keep_other_lines) {
  const milp_test::ScopedEnv env("MILP_MPS_BV_KEEP", "1");
  std::vector<std::string> w;
  const Model m = read_mps_string(
      "NAME t\nROWS\n N obj\nCOLUMNS\n one obj 1\n twice obj 1\n set obj 1\n free obj 1\n"
      " M1 'MARKER' 'INTORG'\n mark obj 1\n mark0 obj 1\n M2 'MARKER' 'INTEND'\n semi obj 1\n frac obj 1\n"
      "BOUNDS\n BV BND one\n BV BND twice\n BV BND twice\n FX OTHER set 0\n BV BND set\n FR BND free\n BV BND free\n"
      " BV BND mark\n UI BND mark0 0\n BV BND mark0\n SC BND semi 5\n BV BND semi\n UP BND frac 0.5\n BV BND frac\nENDATA\n",
      &w);
  auto is = [&](const char* c, double lo, double hi) {
    const Index j = col(m, c);
    if (m.col_lb[j] != lo || m.col_ub[j] != hi) std::fprintf(stderr, "  %s: [%g, %g]\n", c, m.col_lb[j], m.col_ub[j]);
    return m.col_lb[j] == lo && m.col_ub[j] == hi;
  };
  CHECK(is("one", 0, 1));
  CHECK(is("twice", 0, 1));
  CHECK(is("set", 0, 1));  // the FX line is of another set: ignored
  CHECK(is("free", 0, 1));
  CHECK(is("mark", 0, 1));
  CHECK(is("mark0", 0, 0));
  CHECK(is("semi", 0, 1));
  CHECK(m.col_type[col(m, "semi")] == VarType::SemiInteger);
  CHECK(is("frac", 0, 0.5));
  size_t both = 0;
  for (const std::string& s : w) both += s.find("both hold") != std::string::npos;
  CHECK_EQ(both, 5u);  // twice, free, mark0, semi, frac
}

// Two lines for the same bound of a column give a warning, once for a column and bound; the later line holds.
TEST(mps_doubled_bound_lines_warn) {
  struct Case {
    const char* lines;
    double lb, ub;
    std::vector<const char*> warnings;  // what each says of the bound and the line that holds
  };
  const char *lower = "earlier line for its lower bound; the later one (", *upper = "earlier line for its upper bound; the later one (",
             *both = "earlier line for its bounds; the later one (", *before_bv = "has a bound line before BV; both hold",
             *no_value = "has a bound line before BV; both hold, and they contradict each other";
  const Case cases[] = {
      // One line for each bound, the usual pairs.
      {" UP BND x 4\n", 0, 4, {}},
      {" LO BND x 1\n UP BND x 4\n", 1, 4, {}},
      {" UP BND x 4\n LO BND x 1\n", 1, 4, {}},
      {" MI BND x\n UP BND x 4\n", -kInf, 4, {}},
      {" MI BND x\n PL BND x\n", -kInf, kInf, {}},
      {" LI BND x 1\n UI BND x 4\n", 1, 4, {}},
      {" LO BND x 1\n SC BND x 4\n", 1, 4, {}},
      {" UP BND x 4\n SC BND x\n", 0, 4, {}},  // SC without a value sets no bound
      // The same bound twice.
      {" FX BND x 0\n UP BND x 4\n", 0, 4, {upper}},
      {" FX BND x 3\n LO BND x 1\n", 1, 3, {lower}},
      {" UP BND x 4\n FX BND x 3\n", 3, 3, {upper}},
      {" FX BND x 0\n FX BND x 3\n", 3, 3, {both}},
      {" BV BND x\n UP BND x 5\n", 0, 5, {upper}},
      // BV after another line: both hold. Once a column, and once more where a later BV line finds no value left.
      {" FX BND x 0\n BV BND x\n", 0, 0, {before_bv}},
      {" FX BND x 0\n BV BND x\n BV BND x\n", 0, 0, {before_bv}},
      {" FX BND x 3\n BV BND x\n BV BND x\n BV BND x\n", 3, 1, {no_value}},
      {" FX BND x 0\n BV BND x\n FX BND x 3\n BV BND x\n BV BND x\n", 3, 1, {before_bv, both, no_value}},
      {" UP BND x 4\n UP BND x 4\n", 0, 4, {upper}},
      {" UP BND x 4\n PL BND x\n", 0, kInf, {upper}},
      {" UP BND x 4\n SC BND x 5\n", 0, 5, {upper}},
      {" FR BND x\n MI BND x\n", -kInf, kInf, {lower}},
      {" UP BND x 4\n UP BND x 5\n UP BND x 6\n", 0, 6, {upper}},              // once
      {" FX BND x 0\n UP BND x 4\n LO BND x 1\n FX BND x 2\n", 2, 2, {upper, lower}},  // once for each bound
      {" UP BND x -4\n LO BND x -9\n", -9, -4, {"negative upper bound"}},      // the implied -inf is no line
  };
  for (const Case& c : cases) {
    std::vector<std::string> w;
    const Model m =
        read_mps_string("NAME t\nROWS\n N obj\nCOLUMNS\n x obj 1\nBOUNDS\n" + std::string(c.lines) + "ENDATA\n", &w);
    if (w.size() != c.warnings.size()) std::fprintf(stderr, "%s  %zu warnings\n", c.lines, w.size());
    CHECK_EQ(m.col_lb[0], c.lb);
    CHECK_EQ(m.col_ub[0], c.ub);
    CHECK_EQ(w.size(), c.warnings.size());
    for (size_t k = 0; k < std::min(w.size(), c.warnings.size()); ++k) CHECK(w[k].find(c.warnings[k]) != std::string::npos);
  }
  std::vector<std::string> w;
  read_mps_string("NAME t\nROWS\n N obj\nCOLUMNS\n x obj 1\nBOUNDS\n FX BND x 0\n UP BND x 4\nENDATA\n", &w);
  CHECK_EQ(w.size(), 1u);
  if (w.size() == 1)
    CHECK(w[0] == "<string>:8: warning: column 'x' has an earlier line for its upper bound; the later one (UP) holds");

  // With the switch off BV replaces both bounds, as any later line does.
  const milp_test::ScopedEnv env("MILP_MPS_BV_KEEP", "0");
  w.clear();
  const Model m = read_mps_string("NAME t\nROWS\n N obj\nCOLUMNS\n x obj 1\nBOUNDS\n FX BND x 0\n BV BND x\nENDATA\n", &w);
  CHECK_EQ(m.col_ub[0], 1.0);
  CHECK_EQ(w.size(), 1u);
  if (w.size() == 1) CHECK(w[0].find(both) != std::string::npos);
}

// Many such columns: the first 10 of a kind have a warning each, and one more counts the others.
TEST(mps_doubled_bound_lines_are_counted) {
  std::string cols, bounds, bv;
  for (int j = 0; j < 25; ++j) {
    const std::string x = "x" + std::to_string(j);
    cols += " " + x + " obj 1\n";
    bounds += " FX BND " + x + " 0\n UP BND " + x + " 4\n";
    bv += " FX BND " + x + " 0\n BV BND " + x + "\n";
  }
  bounds += " LO BND x0 1\n";  // another kind has its own count
  const std::string head = "NAME t\nROWS\n N obj\nCOLUMNS\n" + cols + "BOUNDS\n";
  std::vector<std::string> w;
  read_mps_string(head + bounds + "ENDATA\n", &w);
  CHECK_EQ(w.size(), 12u);
  if (w.size() == 12) {
    CHECK(w[9].find("'x9'") != std::string::npos);
    CHECK(w[10].find("'x0' has an earlier line for its lower bound") != std::string::npos);
    CHECK(w[11].find("15 more column(s) have two lines for the upper bound") != std::string::npos);
  }
  const milp_test::ScopedEnv env("MILP_MPS_BV_KEEP", "1");
  w.clear();
  read_mps_string(head + bv + "ENDATA\n", &w);
  CHECK_EQ(w.size(), 11u);
  if (w.size() == 11) CHECK(w[10].find("15 more column(s) have a bound line before BV; both hold") != std::string::npos);
}

// Only the first named bound set counts (benchmarks/lib/mps.py reads the same: tests/cli/test_verdicts.py).
TEST(mps_second_bound_set) {
  std::vector<std::string> w;
  const Model m = read_mps_string(
      "NAME t\nROWS\n N obj\nCOLUMNS\n x obj 1\n y obj 1\n z obj 1\n M 'MARKER' 'INTORG'\n i obj 1\n"
      " M 'MARKER' 'INTEND'\nBOUNDS\n LO x 1\n UP BND x 4\n BV BND y\n SC BND z 5\n FX OTHER x 0\n FR OTHER y\n"
      " SC OTHER z 9\n BV THIRD z\n UP OTHER i 7\n MI OTHER nocolumn\nENDATA\n",
      &w);
  const double lb[] = {1, 0, 0, 0}, ub[] = {4, 1, 5, 1};
  for (int j = 0; j < 4; ++j) {
    CHECK_EQ(m.col_lb[j], lb[j]);
    CHECK_EQ(m.col_ub[j], ub[j]);
  }
  CHECK(m.col_type[2] == VarType::SemiContinuous);
  CHECK_EQ(w.size(), 1u);
  if (w.size() == 1) CHECK(w[0].find("multiple BOUNDS sets") != std::string::npos);
}

TEST(mps_negative_upper_bound) {
  std::vector<std::string> w;
  Model m = read_mps_string(
      "NAME t\nROWS\n N obj\nCOLUMNS\n x obj 1\n y obj 1\n z obj 1\n"
      "BOUNDS\n UP BND x -5\n LO BND y 0\n UP BND y -5\n LO BND z -10\n UP BND z -5\nENDATA\n",
      &w);
  // x: default lb 0 + negative UP => lb = -inf with a warning.
  CHECK_EQ(m.col_lb[0], -kInf);
  CHECK_EQ(m.col_ub[0], -5.0);
  // y: explicit LO 0 is kept (infeasible bounds, solver's business).
  CHECK_EQ(m.col_lb[1], 0.0);
  CHECK_EQ(m.col_ub[1], -5.0);
  // z: explicit lower bound untouched.
  CHECK_EQ(m.col_lb[2], -10.0);
  CHECK_EQ(w.size(), 1u);
  CHECK(w.size() == 1 && w[0].find("negative upper bound") != std::string::npos);
  // LO after a negative UP overrides the implied -inf.
  Model m2 = read_mps_string("NAME t\nROWS\n N obj\nCOLUMNS\n x obj 1\nBOUNDS\n UP BND x -5\n LO BND x -7\nENDATA\n", &w);
  CHECK_EQ(m2.col_lb[0], -7.0);
}

TEST(mps_missing_rhs_and_bounds) {
  Model m = read_mps_string("NAME t\nROWS\n N obj\n E e\n L l\nCOLUMNS\n x obj 1 e 1\n x l 2\nENDATA\n");
  CHECK_EQ(m.row_lb[0], 0.0);
  CHECK_EQ(m.row_ub[0], 0.0);
  CHECK_EQ(m.row_lb[1], -kInf);
  CHECK_EQ(m.row_ub[1], 0.0);
}

TEST(mps_no_objective_row) {
  Model m = read_mps_string("NAME t\nROWS\n L c\nCOLUMNS\n x c 1\nRHS\n RHS c 1\nENDATA\n");
  CHECK_EQ(m.num_cols(), 1);
  CHECK_EQ(m.obj[0], 0.0);
}

TEST(mps_numbers) {
  Model m = read_mps_string("NAME t\nROWS\n N obj\n L c\nCOLUMNS\n x obj +1.5 c 1e-3\n y obj -.25 c 2.E2\nENDATA\n");
  CHECK_EQ(m.obj[0], 1.5);
  CHECK_EQ(m.obj[1], -0.25);
  CHECK_EQ(coef(m, "c", "x"), 1e-3);
  CHECK_EQ(coef(m, "c", "y"), 200.0);
  // Exact round trip of 17-digit values.
  Model m2 = read_mps_string("NAME t\nROWS\n N obj\nCOLUMNS\n x obj 0.10000000000000001\n y obj 3.141592653589793\nENDATA\n");
  CHECK_EQ(m2.obj[0], 0.1);
  CHECK_EQ(m2.obj[1], 3.141592653589793);
}

TEST(mps_duplicates_summed_and_noncontiguous) {
  Model m = read_mps_string(
      "NAME t\nROWS\n N obj\n L c\n L d\nCOLUMNS\n x obj 1 c 1\n y c 1\n x c 2 d 3\nENDATA\n");
  CHECK_EQ(m.num_cols(), 2);
  CHECK_EQ(coef(m, "c", "x"), 3.0);
  CHECK_EQ(coef(m, "d", "x"), 3.0);
  CHECK_EQ(m.num_nonzeros(), 3);
}

TEST(mps_explicit_zero_coefficients) {
  Model m = read_mps_string("NAME t\nROWS\n N obj\n L c\nCOLUMNS\n x obj 0 c 0\n y c 1\nENDATA\n");
  CHECK_EQ(m.num_cols(), 2);
  CHECK_EQ(m.num_nonzeros(), 1);
}

TEST(mps_multiple_rhs_sets) {
  std::vector<std::string> w;
  Model m = read_mps_string("NAME t\nROWS\n N obj\n L c\nCOLUMNS\n x c 1\nRHS\n RHS1 c 4\n RHS2 c 8\nENDATA\n", &w);
  CHECK_EQ(m.row_ub[0], 4.0);
  CHECK_EQ(w.size(), 1u);
}

TEST(mps_missing_endata_warns) {
  std::vector<std::string> w;
  Model m = read_mps_string("NAME t\nROWS\n N obj\nCOLUMNS\n x obj 1\n", &w);
  CHECK_EQ(m.num_cols(), 1);
  CHECK_EQ(w.size(), 1u);
}

TEST(mps_errors) {
  // Line numbers are reported.
  CHECK(error_contains("NAME t\nROWS\n N obj\nCOLUMNS\n x nope 1\nENDATA\n", ":5: unknown row 'nope'"));
  CHECK(error_contains("NAME t\nROWS\n N obj\n X bad\nENDATA\n", ":4: ROWS: invalid row type"));
  CHECK(error_contains("NAME t\nROWS\n N obj\n L c\n G c\nENDATA\n", "duplicate row 'c'"));
  CHECK(error_contains("NAME t\nROWS\n N obj\nCOLUMNS\n x obj abc\nENDATA\n", "invalid number 'abc'"));
  CHECK(error_contains("NAME t\nROWS\n N obj\nCOLUMNS\n x obj 1.0D0\nENDATA\n", "invalid number"));
  CHECK(error_contains("NAME t\nROWS\n N obj\nCOLUMNS\n x obj\nENDATA\n", "COLUMNS: expected"));
  CHECK(error_contains("NAME t\nROWS\n N obj\nCOLUMNS\n x obj 1\nBOUNDS\n UP BND y 1\nENDATA\n",
                       "column 'y' in BOUNDS does not appear in COLUMNS"));
  CHECK(error_contains("NAME t\nROWS\n N obj\nCOLUMNS\n x obj 1\nSOS\n x 1\nENDATA\n", "member line before a set header"));
  CHECK(error_contains("NAME t\nROWS\n N obj\nCOLUMNS\n x obj 1\nSOS\n S1 SOS s\n y 1\nENDATA\n",
                       "column 'y' in SOS does not appear"));
  CHECK(error_contains("NAME t\nROWS\n N obj\n L c\nCOLUMNS\n x c 1\nINDICATORS\n IF c x 2\nENDATA\n",
                       "the value must be 0 or 1"));
  CHECK(error_contains("NAME t\nROWS\n N obj\n L c\nCOLUMNS\n x c 1\nINDICATORS\n IF obj x 1\nENDATA\n",
                       "objective (N) row"));
  CHECK(error_contains("NAME t\nROWS\n N obj\nCOLUMNS\n x obj 1\nBOUNDS\n XX BND x 1\nENDATA\n", "invalid bound type"));
  CHECK(error_contains("NAME t\nROWS\n N obj\nCOLUMNS\n x obj 1\nBOUNDS\n UP BND x\nENDATA\n", "BOUNDS: expected"));
  CHECK(error_contains("NAME t\nROWS\n N obj\nCOLUMNS\n x obj 1\nQCMATRIX c\n x x 1\nENDATA\n", "QCMATRIX for unknown row 'c'"));
  CHECK(error_contains("NAME t\nROWS\n N obj\nCOLUMNS\n x obj 1\nQCMATRIX obj\n x x 1\nENDATA\n", "QCMATRIX for the objective row"));
  CHECK(error_contains("NAME t\nFOO\nENDATA\n", "unknown MPS section 'FOO'"));
  CHECK(error_contains("  x obj 1\n", "data line outside of a section"));
  CHECK(error_contains("NAME t\nROWS\n N obj\n L c\nCOLUMNS\n x c 1\nRHS\n RHS c 1 d 2\nENDATA\n", "unknown row 'd'"));
  CHECK(error_contains("NAME t\nROWS\n N obj\nCOLUMNS\n x obj 1 obj 1 obj 1 obj 1 obj 1\nENDATA\n", "too many"));
  CHECK_THROWS(read_mps("/nonexistent/dir/model.mps"), MpsError);
  CHECK_THROWS(read_mps("model.mps.gz"), MpsError);
}

TEST(mps_read_file) {
  const auto path = std::filesystem::temp_directory_path() / "milp_test_read.mps";
  std::FILE* f = std::fopen(path.string().c_str(), "wb");
  REQUIRE(f != nullptr);
  std::fputs(kTestProb, f);
  std::fclose(f);
  Model m = read_mps(path.string());
  CHECK_EQ(m.num_rows(), 3);
  CHECK_EQ(m.num_cols(), 3);
  try {
    read_mps_string("NAME t\nROWS\n N obj\nCOLUMNS\n x zz 1\n");
  } catch (const MpsError& e) {
    CHECK(std::string(e.what()).rfind("<string>:5:", 0) == 0);
  }
  std::filesystem::remove(path);
}

namespace {

void check_same_model(const Model& a, const Model& b) {
  CHECK_EQ(a.name, b.name);
  CHECK(a.sense == b.sense);
  CHECK_EQ(a.obj_offset, b.obj_offset);
  CHECK(a.col_names == b.col_names);
  CHECK(a.row_names == b.row_names);
  CHECK(a.obj == b.obj);
  CHECK(a.col_lb == b.col_lb);
  CHECK(a.col_ub == b.col_ub);
  CHECK(a.col_type == b.col_type);
  CHECK(a.row_lb == b.row_lb);
  CHECK(a.row_ub == b.row_ub);
  CHECK(a.A.start == b.A.start);
  CHECK(a.A.index == b.A.index);
  CHECK(a.A.value == b.A.value);
}

// Uniform in [-1, 1) with 53 random bits, the same on every standard library.
double signed_unit(std::mt19937_64& rng) { return static_cast<double>(rng() >> 10) * 0x1.0p-53 - 1.0; }

Model one_row(double lo, double hi) {
  ModelBuilder mb;
  mb.add_col("x", 1, 0, 1);
  const Index r = mb.add_row("r", lo, hi);
  mb.add_coef(r, 0, 1.0);
  return mb.build();
}

}  // namespace

TEST(mps_write_read_roundtrip) {
  ModelBuilder bld;
  bld.model().name = "round";
  bld.model().sense = ObjSense::Maximize;
  bld.model().obj_offset = 0.1;
  Index x = bld.add_col("x", 1.0 / 3.0, 0.0, kInf);
  Index y = bld.add_col("y", -2.0, -kInf, 5.0, VarType::Integer);
  Index z = bld.add_col("z", 0.0, 0.0, 1.0, VarType::Binary);
  Index w = bld.add_col("w", 1e-17, -kInf, kInf);
  Index v = bld.add_col("v", 3.0, 0.0, -2.0);  // infeasible bounds, ub < 0
  Index u = bld.add_col("u", 0.0, 2.0, 2.0, VarType::Integer);
  Index t = bld.add_col("t", 0.0, 0.0, kInf, VarType::Integer);
  Index s = bld.add_col("s", 1.0, 0.0, kInf);  // empty column
  (void)s;
  Index e = bld.add_row("eq", 1.5, 1.5);
  Index l = bld.add_row("le", -kInf, 7.0);
  Index g = bld.add_row("ge", -3.0, kInf);
  Index r = bld.add_row("rng", -1.0, 2.0);
  bld.add_coef(e, x, 0.7);
  bld.add_coef(e, y, -1.25);
  bld.add_coef(l, z, 2.0);
  bld.add_coef(l, w, 1e-9);
  bld.add_coef(g, v, 3.0);
  bld.add_coef(r, u, 1.0);
  bld.add_coef(r, t, 1.0);
  bld.add_coef(g, x, 123456789.123);
  Model a = bld.build();
  const std::string text = write_mps_string(a);
  std::vector<std::string> warnings;
  Model b = read_mps_string(text, &warnings);
  CHECK(warnings.empty());
  check_same_model(a, b);

  // And through a file.
  const auto path = std::filesystem::temp_directory_path() / "milp_test_roundtrip.mps";
  write_mps(a, path.string());
  Model c = read_mps(path.string());
  check_same_model(a, c);
  std::filesystem::remove(path);

  // Read -> write -> read of the reference problem is stable as well.
  Model p = read_mps_string(kTestProb);
  check_same_model(p, read_mps_string(write_mps_string(p)));
}

TEST(mps_write_sanitizes_names) {
  ModelBuilder bld;
  Index a = bld.add_col("", 1.0, 0.0, 1.0);
  Index b2 = bld.add_col("has space", 1.0, 0.0, 1.0);
  Index r = bld.add_row("OBJ", -kInf, 1.0);  // collides with the default objective name
  bld.add_coef(r, a, 1.0);
  bld.add_coef(r, b2, 1.0);
  Model m = bld.build();
  Model back = read_mps_string(write_mps_string(m));
  CHECK_EQ(back.col_names[0], "C0");
  CHECK_EQ(back.col_names[1], "has_space");
  CHECK_EQ(back.row_names[0], "OBJ");
  CHECK_EQ(back.num_rows(), 1);
  CHECK(back.obj == m.obj);
}

// The writer's ranged rows: both sides exact whenever some MPS range gives them (nearly all pairs
// here), else within an ulp of the larger side, and counted.
TEST(mps_ranged_rows_exact) {
  std::mt19937_64 rng(13);
  int total = 0, exact_count = 0;
  for (int t = 0; t < 4000; ++t) {
    double lo = std::ldexp(signed_unit(rng), static_cast<int>(rng() % 40) - 20);
    double hi = std::ldexp(signed_unit(rng), static_cast<int>(rng() % 40) - 20);
    if (lo > hi) std::swap(lo, hi);
    if (!(lo < hi)) continue;
    Index inexact = -1;
    const Model b = read_mps_string(write_mps_string(one_row(lo, hi), &inexact));
    const bool exact = b.row_lb[0] == lo && b.row_ub[0] == hi;
    CHECK(exact == (inexact == 0));
    const double big = std::max(std::abs(lo), std::abs(hi));
    const double ulp = std::nextafter(big, kInf) - big;
    CHECK(std::abs(b.row_lb[0] - lo) <= ulp);
    CHECK(std::abs(b.row_ub[0] - hi) <= ulp);
    // Same sign within a factor of 2: hi - lo is exact, and so is the old G row.
    if (lo > 0.0 && hi <= 2.0 * lo) CHECK(exact);
    ++total;
    exact_count += exact;
  }
  CHECK(exact_count >= total * 95 / 100);  // 97.5% with these magnitudes and signs
  // Pairs the old writer (G row, R = hi - lo) got wrong.
  for (const auto& [lo, hi] : std::vector<std::pair<double, double>>{{-5.0, -1.8}, {-5.0, -0.3}, {-5.0, -0.1}}) {
    CHECK(lo + (hi - lo) != hi);
    Index inexact = -1;
    const Model b = read_mps_string(write_mps_string(one_row(lo, hi), &inexact));
    CHECK(inexact == 0);
    CHECK(b.row_lb[0] == lo && b.row_ub[0] == hi);
  }
}

// Quadratic constraints: QCMATRIX (the symmetric matrix of x' Q x, no 1/2) and CPLEX's QSECTION naming a row read into
// monomial coefficients (Model::qr_*); terms of a free row other than the objective are dropped; written back as
// QCMATRIX, the model reads back the same.
TEST(mps_quadratic_constraints) {
  const std::string text =
      "NAME qc\nROWS\n N obj\n L c1\n G c2\n N free\nCOLUMNS\n x obj 1 c1 1\n y obj 1 c2 1\nRHS\n RHS c1 4 c2 1\n"
      "QCMATRIX c1\n x x 1\n x y 1\n y x 1\n y y 3\nQSECTION c2\n x x 2\nQCMATRIX free\n x y 7\nENDATA\n";
  const Model m = read_mps_string(text);
  CHECK(m.has_quadratic_rows());
  CHECK(!m.has_quadratic());
  // c1: x + x^2 + 2 x y + 3 y^2 <= 4; c2: y + 2 x^2 >= 1.
  const std::vector<double> x{1.0, 0.5};
  const std::vector<double> act = m.row_activity(x);
  REQUIRE(act.size() == 2);
  CHECK_NEAR(act[0], 1.0 + 1.0 + 1.0 + 0.75, 1e-12);
  CHECK_NEAR(act[1], 0.5 + 2.0, 1e-12);
  CHECK(m.violation(x).row <= 0.0);
  CHECK_NEAR(m.violation(std::vector<double>{1.5, 0.5}).row, 1.5 + 2.25 + 1.5 + 0.75 - 4.0, 1e-12);
  const Model b = read_mps_string(write_mps_string(m));
  for (const std::vector<double>& p : {x, std::vector<double>{-0.3, 2.0}, std::vector<double>{0.7, -1.1}}) {
    const std::vector<double> a1 = m.row_activity(p), a2 = b.row_activity(p);
    for (size_t i = 0; i < a1.size(); ++i) CHECK_NEAR(a1[i], a2[i], 1e-12);
  }
  CHECK(error_contains("NAME t\nROWS\n N obj\n L c\nCOLUMNS\n x obj 1 c 1\nQCMATRIX\n x x 1\nENDATA\n", "QCMATRIX"));
}

// A field that starts with '$' after a line's complete fields starts a comment, however many words it has.
TEST(mps_dollar_comments) {
  const std::string plain =
      "NAME t\nROWS\n N obj\n E r1\n L r2\n G r3\nCOLUMNS\n x obj 1 r1 1\n x r2 2\n y r1 1\n y obj 0\n z r3 1\n w r3 1\n"
      "RHS\n RHS r1 4 r2 5\n RHS r3 1\nRANGES\n RNG r2 2\nBOUNDS\n UP BND x 4\n FR BND y\n LO BND z 1\n BV BND w\nENDATA\n";
  const std::string commented =
      "NAME t\nROWS\n N obj  $ the cost\n E  r1        $t5                  0\n L r2 $\n G r3 $ a b c d e f g h i j\n"
      "COLUMNS\n x obj 1 r1 1 $ both\n x r2 2 $note\n y r1 1 $ r2 7\n y obj 0   $ empty column\n z r3 1 $ a b c d e f g h\n"
      " w r3 1 $r9 5\nRHS\n RHS r1 4 r2 5 $ c\n RHS r3 1 $ c d\nRANGES\n RNG r2 2 $ c\n"
      "BOUNDS\n UP BND x 4 $ c\n FR BND y $ c d e\n LO BND z 1 $c\n BV BND w $c\nENDATA\n";
  std::vector<std::string> w;
  const Model a = read_mps_string(plain, &w), b = read_mps_string(commented, &w);
  CHECK(w.empty());
  check_same_model(a, b);
  CHECK_EQ(a.num_rows(), 3);
  CHECK_EQ(a.num_cols(), 4);
  // Without set names.
  const Model c = read_mps_string(
      "NAME t\nROWS\n N obj\n E r1\n L r2\n G r3\nCOLUMNS\n x obj 1 r1 1\n x r2 2\n y r1 1\n y obj 0\n z r3 1\n w r3 1\n"
      "RHS\n r1 4 $ c\n r2 5 r3 1 $c\nRANGES\n r2 2 $c\nBOUNDS\n UP x 4 $c\n FR y $c\n LO z 1 $ c\n BV w $ c d\nENDATA\n", &w);
  CHECK(w.empty());
  check_same_model(a, c);
  // The other sections.
  const Model d = read_mps_string(
      "NAME t\nROWS\n N obj 2 1 0 0 $ first\n L r\n L i\nCOLUMNS\n M 'MARKER' 'INTORG' $ a b c d e f g\n x r 1\n x i 1\n"
      " y i 1\nRHS\n RHS r 1\nBOUNDS\n UP BND x 1\n UP BND y 1\nQUADOBJ\n x x 2 $ c\nSOS\n S1 SOS s 1 $ c\n x 1 $ c\n y 2\n"
      "INDICATORS\n IF i x 1 $ c d e f g h\nENDATA\n");
  CHECK_EQ(d.obj_priority, 2);
  CHECK_EQ(d.num_rows(), 1);
  CHECK_EQ(d.indicators.size(), 1u);
  CHECK_EQ(d.q_val.size(), 1u);
  REQUIRE(d.sos.size() == 1);
  CHECK_EQ(d.sos[0].cols.size(), 2u);
  // Not a comment: the line is not complete before the field.
  CHECK(error_contains("NAME t\nROWS\n N obj\nCOLUMNS\n x $ c\nENDATA\n", ":5: unknown row '$'"));
  CHECK(error_contains("NAME t\nROWS\n N obj\nCOLUMNS\n x obj $ c\nENDATA\n", ":5: COLUMNS: expected"));
  CHECK(error_contains("NAME t\nROWS\n N obj\nCOLUMNS\n x obj 1\nBOUNDS\n UP BND x $ 4\nENDATA\n", ":7: BOUNDS: expected"));
}

// Names that start with '$' read as names, also where a comment could stand.
TEST(mps_dollar_names) {
  const Model m = read_mps_string(
      "NAME t\nROWS\n N $obj\n L $r $ c\n G s\nCOLUMNS\n $x $obj 1 $r 2\n $x s 1 $ $r 5\n $y s 1 $r 3 $ c\n z s 1 $r 4\n"
      "RHS\n $RHS s 1 $r 8\nRANGES\n $RNG s 1 $r 2 $ c\nBOUNDS\n UP $B $x 4 $ c\n FR $B $y\n MI $B z $ c\nENDATA\n");
  CHECK_EQ(m.num_rows(), 2);
  CHECK_EQ(m.num_cols(), 3);
  CHECK_EQ(m.obj[0], 1.0);
  CHECK_EQ(coef(m, "$r", "$x"), 2.0);
  CHECK_EQ(coef(m, "$r", "$y"), 3.0);
  CHECK_EQ(coef(m, "$r", "z"), 4.0);
  CHECK_EQ(m.row_ub[row(m, "$r")], 8.0);
  CHECK_EQ(m.row_lb[row(m, "$r")], 6.0);
  CHECK_EQ(m.row_ub[row(m, "s")], 2.0);
  CHECK_EQ(m.col_ub[col(m, "$x")], 4.0);
  CHECK_EQ(m.col_lb[col(m, "$y")], -kInf);
  CHECK_EQ(m.col_lb[col(m, "z")], -kInf);
}

// LAZYCONS: lines as in ROWS; the rows must hold, so they are ordinary rows.
TEST(mps_lazycons) {
  const std::string tail =
      "COLUMNS\n x obj -1 a 1\n x b 1 c 2\nRHS\n RHS a 9 b 3\n RHS c 1\nBOUNDS\n UP BND x 10\nENDATA\n";
  const Model rows = read_mps_string("NAME t\nROWS\n N obj\n L a\n L b\n G c\n" + tail);
  const Model lazy = read_mps_string("NAME t\nROWS\n N obj\n L a\nLAZYCONS\n L b $ c\n G  c\n" + tail);
  check_same_model(rows, lazy);
  CHECK_EQ(rows.num_lazy_rows, 0);
  CHECK_EQ(lazy.num_lazy_rows, 2);
  CHECK_EQ(lazy.row_ub[row(lazy, "b")], 3.0);
  CHECK(error_contains("NAME t\nROWS\n N obj\nLAZYCONS\n N f\nENDATA\n", ":5: LAZYCONS: a lazy constraint cannot be"));
  CHECK(error_contains("NAME t\nROWS\n N obj\nUSERCUTS\n L f\nENDATA\n", "unsupported MPS section 'USERCUTS'"));
}
