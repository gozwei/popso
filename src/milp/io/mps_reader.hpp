#pragma once
// MPS reader (free and fixed format) and free-format MPS writer.
//
// Format handling: every line is split on whitespace, which covers free MPS
// and fixed MPS whose names contain no spaces (the common case). Optional set
// names in RHS/RANGES/BOUNDS are detected from the field count, so fixed files
// with blank set-name fields parse correctly. Limitation: fixed-format names
// containing spaces are not supported. Gzipped files are not supported (no
// zlib); decompress first.
//
// Comments: a line starting with '*'; and the rest of a data line from a field
// that starts with '$' and follows the line's complete fields ("x c1 1 $ note",
// " E r $ note"). Names may start with '$' too: where the line can be read with
// the field as a known row or column, it is that name.
//
// Semantics (common conventions, as in CPLEX / HiGHS / SCIP):
//  - LAZYCONS (between ROWS and COLUMNS, lines as in ROWS, no N rows): lazy
//    constraints must hold, so they are read as ordinary rows
//    (Model::num_lazy_rows counts them).
//  - The first N row is the objective (or the one named by OBJNAME); other N
//    rows are dropped together with their coefficients.
//  - OBJSENSE MAX/MAXIMIZE/MIN/MINIMIZE, on the same line or the next line.
//  - RHS on the objective row sets obj_offset = -value.
//  - RANGES R: G row [rhs, rhs+|R|], L row [rhs-|R|, rhs], E row [rhs, rhs+R]
//    if R > 0 and [rhs+R, rhs] if R < 0. Ranges on N rows are ignored.
//  - Columns default to [0, +inf). Integer columns from MARKER INTORG/INTEND
//    blocks that have no entry in BOUNDS default to [0, 1] (the convention of
//    HiGHS, SCIP and MIPLIB); any BOUNDS entry switches to the [0, +inf) default.
//  - BOUNDS: UP, LO, FX, FR, MI (lb = -inf), PL (ub = +inf), BV (binary
//    [0, 1]), LI/UI (integer + bound), SC (semi-continuous, semi-integer on
//    an integer column; the value, if given, is the upper bound), SI
//    (semi-integer). A semi column is x = 0 or lb <= x <= ub. A later line
//    replaces the bounds it names. Two lines for the same bound of a column
//    (FX 0, then UP 4; not MI, then UP 4) give a warning, once for a column
//    and bound; in `warnings` the first 10 of a kind have a line each, and
//    one line counts the others. Not so BV (T-1329; the default since
//    T-1389): the bounds before it (FX 0, then BV) stay, cut to [0, 1], with
//    a warning (contradictory ones make the model infeasible), and a column
//    that a line after BV takes out of [0, 1] (BV, then UP 5) is a general
//    integer, not binary. With MILP_MPS_BV_KEEP=0 BV sets [0, 1] again.
//  - SOS: set headers " S1 SOS <name> <priority>" (CPLEX) or " S1 <name>"
//    (SCIP), then member lines "<column> <weight>" or "<column>:<weight>".
//  - INDICATORS: " IF <row> <column> <value>"; the row becomes an indicator
//    constraint (enforced when the column equals the value) instead of an
//    ordinary row. A non-integer indicator column is made binary (warning).
//    UP with a negative value on a column whose lower bound is 0 and was not
//    set explicitly sets lb = -inf (with a warning).
//  - |value| >= 1e30 in RHS/RANGES/BOUNDS is treated as infinite.
//  - A column appearing in BOUNDS but not in COLUMNS is an error.
//  - Only the first RHS/RANGES/BOUNDS set is used; entries for other set
//    names are ignored with a warning.
//  - Duplicate (row, column) entries are summed.
//  - Quadratic objective 1/2 x^T Q x: QUADOBJ lists one triangle of Q
//    (" <col> <col> <value>"; an off-diagonal entry stands for Q_ij and Q_ji),
//    QMATRIX and CPLEX's QSECTION (without a row name or with the objective's
//    name) the whole matrix (each off-diagonal pair twice). Repeated entries
//    are summed. Quadratic constraints (QCMATRIX, QSECTION of another row) are
//    rejected with a "not supported yet" error.
//
// Errors are thrown as MpsError with "<source>:<line>: <message>". Warnings
// go to `warnings` if given, otherwise to stderr (capped).

#include <stdexcept>
#include <string>
#include <vector>

#include "milp/core/model.hpp"

namespace milp {

struct MpsError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

Model read_mps(const std::string& path, std::vector<std::string>* warnings = nullptr);
Model read_mps_string(const std::string& text, std::vector<std::string>* warnings = nullptr);

// Writes free MPS with full round-trip precision: reading the file back gives
// the same numbers bit for bit (up to the sign of zero). Ranged rows are the
// exception MPS imposes: a reader computes the second side as rhs +- |R|, and
// for some pairs of sides no double R gives it exactly (mostly sides of
// opposite signs); the range is chosen to give both sides exactly whenever
// one does, else the closest (off by at most an ulp of the larger side).
// inexact_ranges (optional) receives the number of such rows.
// Names that are empty or contain whitespace are replaced (C<j> / R<i>, or
// whitespace -> '_').
// Free rows (both bounds infinite) are written as extra N rows, which a
// reader drops; they carry no constraint anyway. Semi-continuous columns get
// SC bounds, SOS sets an SOS section, a quadratic objective a QUADOBJ
// section (lower triangle), and indicator constraints are written
// as rows (after the ordinary ones) listed in an INDICATORS section.
void write_mps(const Model& model, const std::string& path, Index* inexact_ranges = nullptr);
std::string write_mps_string(const Model& model, Index* inexact_ranges = nullptr);

}  // namespace milp
