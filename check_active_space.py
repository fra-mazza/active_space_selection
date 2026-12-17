#!/usr/bin/env python3
"""
Check the consistency of a converged active space against one or more references.

Intended use: after a CASSCF calculation on a new geometry (target), verify that
its active orbitals are still the same physical orbitals as in the reference
calculation(s) of the same molecule. The active space is given by the same
orbital indices in the references and in the target.

Workflow (same machinery as active_space_selection.py):
  1. Kabsch-align every reference geometry onto the target; the reference with
     the lowest RMSD is used.
  2. Rotate its MO coefficients into the target orientation (Wigner D-matrices).
  3. Compute the MO overlap <rotated ref | target> and match each reference
     active orbital one-to-one to a target orbital (greedy, highest |S| first).

A reference active orbital FAILS the check if
  - its matched target orbital is outside the active space, or
  - |S| < 0.8 or |S| > 1.2 (same window as active_space_selection.py).
A different index *inside* the active space (e.g. 24 -> 25) is reported but is
not a failure: the active space is the same, only the order changed.

Failing targets are appended to a summary file (one line per target).
Exit status: 0 = consistent, 1 = inconsistent, 2 = error (invalid arguments,
unreadable files, ...), so that errors are never mistaken for failed checks.
"""

import argparse
import os
import sys
import tempfile
import traceback

from active_space_selection import (
    OVERLAP_MAX,
    OVERLAP_MIN,
    ParseMixedListAction,
    align_references,
    check_same_file_type,
    compute_mo_overlap,
    extract_atom_coords,
    format_integer_list,
    match_orbitals,
    print_orbital_mapping,
    rotate_reference,
)

SEPARATOR = "=" * 80
SUBSEPARATOR = "-" * 80


def find_failures(matches, active_space):
    """
    Return the match records that fail the consistency check, each with a
    'reasons' list (subset of: 'outside active space', 'low overlap').
    """
    active = set(active_space)
    failures = []
    for m in matches:
        reasons = []
        if m['target'] not in active:
            reasons.append('outside active space')
        if m['mismatch']:
            reasons.append('low overlap')
        if reasons:
            failures.append(dict(m, reasons=reasons))
    return failures


def format_summary_line(target, best_ref, failures):
    """One summary line per failing target structure."""
    details = "; ".join(
        f"REF {f['ref']} -> TARGET {f['target']} ({f['overlap']:.4f}, {', '.join(f['reasons'])})"
        for f in failures
    )
    return f"FAIL  {target}  (ref: {best_ref})  {details}\n"


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Active Space Consistency Check\n\n"
            "Checks that the active orbitals of a converged target calculation are the same\n"
            "physical orbitals as in one or more reference calculations of the same molecule.\n"
            "The active space has the same orbital indices in references and target.\n"
            "Each reference active orbital is matched one-to-one (by MO overlap, after\n"
            "geometric alignment and MO rotation) to a target orbital; the check fails if\n"
            f"a match falls outside the active space or has |S| outside [{OVERLAP_MIN}, {OVERLAP_MAX}].\n"
            "Failing targets are appended to the summary file.\n"
            "Exit status: 0 = consistent, 1 = inconsistent, 2 = error."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "Example Usage:\n"
            "  python check_active_space.py \\\n"
            "    --ref conf1.h5 conf2.h5 \\\n"
            "    --target geom_042.h5 \\\n"
            "    --active_space 19,23-27,34 \\\n"
            "    --atoms 1-6 \\\n"
            "    --summary failed_active_spaces.txt\n"
        ),
    )
    parser.add_argument(
        '--ref', required=True, nargs='+', metavar='REF_FILE',
        help=(
            "One or more reference Molden or HDF5 files (e.g. different conformers).\n"
            "The one with the lowest RMSD to the target is used."
        ),
    )
    parser.add_argument(
        '--target', required=True, metavar='TARGET_FILE',
        help="Single target Molden or HDF5 file (converged CASSCF orbitals).",
    )
    parser.add_argument(
        '--active_space', required=True, nargs='+', action=ParseMixedListAction, metavar='ACTIVE',
        help=(
            "Active orbitals (1-based), the same in references and target.\n"
            "Commas for single orbitals, hyphens for ranges. Example: 19,23-27,34."
        ),
    )
    parser.add_argument(
        '--atoms', nargs='+', required=False, action=ParseMixedListAction, default=[], metavar='ATOMS',
        help=(
            "(Optional) Atoms (1-based) used for the Kabsch alignment. Example: 1,3-5,8.\n"
            "If omitted, all atoms are used."
        ),
    )
    parser.add_argument(
        '--summary', default='check_active_space_summary.txt', metavar='SUMMARY_FILE',
        help=(
            "(Optional) File to which failing targets are appended, one line each.\n"
            "Default: check_active_space_summary.txt in the current directory.\n"
            "Nothing is written if the target passes."
        ),
    )
    args = parser.parse_args()

    if not args.active_space:
        parser.error("--active_space is empty.")
    for f in args.ref + [args.target]:
        if not os.path.isfile(f):
            parser.error(f"File not found: {f}")

    all_h5 = check_same_file_type(args.ref, args.target)

    print(SEPARATOR)
    print(f"          Active Space Consistency Check [Target: {args.target}]")
    print(SEPARATOR)
    print("Input Configuration:")
    print(f"  Mode               : {'HDF5' if all_h5 else 'Molden'}")
    print("  Reference File(s)  :")
    for ref_file in args.ref:
        print(f"    - {ref_file}")
    print(f"  Target File        : {args.target}")
    print(f"  Active Space       : {format_integer_list(args.active_space)}")
    if args.atoms:
        print(f"  Alignment Atoms    : {format_integer_list(args.atoms)}")
    else:
        print("  Alignment Atoms    : All")
    print(SUBSEPARATOR)

    # Step 1: alignment, best reference by RMSD
    tar_coords = extract_atom_coords(args.target)
    rmsd_list, rotation_list = align_references(args.ref, tar_coords, args.atoms)
    best_index = rmsd_list.index(min(rmsd_list))
    best_ref = args.ref[best_index]

    print("Alignment Profile:")
    if len(args.ref) > 1:
        for ref_file, rmsd in zip(args.ref, rmsd_list):
            print(f"    - {ref_file}: RMSD {rmsd:.4f} A.U.")
    print(f"  Best Reference     : {best_ref}")
    print(f"  RMSD to Target     : {rmsd_list[best_index]:.4f} A.U.")

    # Steps 2-3: rotate the best reference (rotated file only needed temporarily)
    #            and compute the MO overlap with the target
    with tempfile.TemporaryDirectory() as tmpdir:
        rotated_path, C_rot_raw = rotate_reference(
            best_ref, rotation_list[best_index], tar_coords, tmpdir, all_h5
        )
        mo_overlap = compute_mo_overlap(rotated_path, C_rot_raw, args.target, all_h5)

    matches = match_orbitals(mo_overlap, args.active_space, len(args.active_space))
    print_orbital_mapping(matches, mo_overlap.shape[1])

    failures = find_failures(matches, args.active_space)
    reordered = [m for m in matches
                 if m['target'] != m['ref'] and m['target'] in set(args.active_space)
                 and not m['mismatch']]

    print(SUBSEPARATOR)
    if reordered:
        print("  Reordered within the active space (not a failure): "
              + ", ".join(f"{m['ref']}->{m['target']}" for m in reordered))
    if failures:
        print(f"  RESULT: INCONSISTENT ({len(failures)} of {len(matches)} active orbitals fail)")
        for f in failures:
            print(f"    REF {f['ref']:>3d} -> TARGET {f['target']:<3d} "
                  f"({f['overlap']:.4f})  {', '.join(f['reasons'])}")
        with open(args.summary, 'a') as fh:
            fh.write(format_summary_line(args.target, best_ref, failures))
        print(f"  Appended to summary: {args.summary}")
    else:
        print(f"  RESULT: CONSISTENT (all {len(matches)} active orbitals matched)")
    print(SEPARATOR)

    return 1 if failures else 0


if __name__ == "__main__":
    try:
        status = main()
    except Exception:
        # Exit code 1 is reserved for "inconsistent active space".
        traceback.print_exc()
        status = 2
    sys.exit(status)
