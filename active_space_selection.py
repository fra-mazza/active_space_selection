#!/usr/bin/env python3
"""
Merged script for molecular orbital alignment workflow:
1. Compute optimal rotation between geometries (Kabsch algorithm)
2. Rotate reference MO coefficients
3. Calculate orbital overlaps with target

Supports both Molden files and OpenMolcas HDF5 (.h5) files as input.
When HDF5 files are used the pre-computed AO overlap matrix stored in the
file is reused directly, avoiding the heavy analytical-integral step.
"""

import os
import numpy as np
import argparse
import re
from scipy.spatial.transform import Rotation as R
from sphecerix import tesseral_wigner_D

try:
    import h5py
    _H5PY_AVAILABLE = True
except ImportError:  # pragma: no cover
    _H5PY_AVAILABLE = False

# ========================== Kabsch Algorithm Functions ========================

def compute_centroid(coords):
    """Calculate geometric center of coordinates"""
    return np.mean(coords, axis=0)

def kabsch_rotation(P, Q):
    """Compute optimal rotation matrix using Kabsch algorithm"""
    # Covariance matrix
    C = np.dot(P.T, Q)
    
    # Singular Value Decomposition
    V, _, Wt = np.linalg.svd(C)
    
    # Ensure proper rotation (handle reflection)
    if np.linalg.det(V) * np.linalg.det(Wt) < 0:
        V[:,-1] *= -1
    
    return V @ Wt


def compute_rmsd(P_rotated, Q):
    """
    Compute the Root Mean Square Deviation (RMSD) between two sets of coordinates.

    Parameters:
        P_rotated (np.ndarray): Nx3 matrix of the rotated initial geometry.
        Q (np.ndarray): Nx3 matrix of the final geometry (centered).
    
    Returns:
        float: The RMSD value.
    """
    diff = P_rotated - Q
    return np.sqrt(np.sum(diff**2) / len(P_rotated))

# ======================== Molden File Processing ==============================

def parse_molden_sections(filename):
    """
    Reads a Molden file and splits it into sections.
    
    Data Structure:
      Returns a list of tuples:
        [(section_header, section_text), ...]
      where section_header is a string (e.g. "[MO]", "[GTO]", etc.) and section_text is the full text of that section.
    
    Parameters:
      filename (str): Path to the Molden file.
      
    Returns:
      list of (str, str)
    """
    with open(filename, 'r') as f:
        content = f.read()
    # Split sections at lines beginning with "["
    sections = re.split(r'(?m)(?=^\[)', content)
    parsed = []
    for sec in sections:
        sec = sec.strip()
        if sec:
            header = sec.splitlines()[0].strip()
            parsed.append((header, sec))
    return parsed

def process_atom_block(lines):
    """
    Processes lines for one atom block in the [GTO] section.
    
    Data Structure:
      Returns a list of tuples. Each tuple has the form (orbital_label, n_funcs) where:
         - orbital_label (str): e.g., 's', 'p', 'd', etc.
         - n_funcs (int): expected number of functions (e.g., 1 for s, 3 for p, 5 for d, etc.)
    
    Parameters:
      lines (list of str): Lines belonging to an atom block.
      
    Returns:
      list of tuple (str, int)
    """
    shells = []
    for line in lines:
        parts = line.split()
        if parts and parts[0].lower() in ['s', 'p', 'd', 'f', 'g', 'h']:
            orb = parts[0].lower()
            if orb == 's':
                n_funcs = 1
            elif orb == 'p':
                n_funcs = 3
            elif orb == 'd':
                n_funcs = 5
            elif orb == 'f':
                n_funcs = 7
            elif orb == 'g':
                n_funcs = 9
            elif orb == 'h':
                n_funcs = 11
            else:
                n_funcs = 1
            shells.append((orb, n_funcs))
    return shells

def parse_gto_basis(filename):
    """
    Parses the [GTO] section of the Molden file to extract the basis set information.
    
    Data Structure:
      Returns a list of tuples, e.g.:
         [('s', 1), ('p', 3), ('d', 5), ...]
      The order corresponds to the ordering of shells in the file.
    
    Parameters:
      filename (str): Path to the Molden file.
      
    Returns:
      list of tuple (str, int)
    """
    with open(filename, 'r') as f:
        content = f.read()
    match = re.search(r'(?si)\[GTO\].*?(?=\n\[)', content)
    if not match:
        raise ValueError("GTO section not found in the file.")
    gto_text = match.group(0)
    lines = gto_text.splitlines()[1:]  # Skip the [GTO] header
    shells = []
    current_atom_lines = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        # A line with only a number indicates the start of a new atom block
        if re.match(r'^\d+$', line):
            if current_atom_lines:
                shells.extend(process_atom_block(current_atom_lines))
            current_atom_lines = []
        else:
            current_atom_lines.append(line)
    if current_atom_lines:
        shells.extend(process_atom_block(current_atom_lines))
    return shells

def parse_mo_block(mo_text):
    """
    Parses the [MO] section into individual MO blocks.
    
    Data Structure:
      Returns a list of dictionaries. Each dictionary represents one molecular orbital (MO) block with:
        'header' : list of str (typically the first four lines, e.g., "Sym=...", "Ene=...", etc.)
        'coeffs' : list of tuples (index, value) where both are strings.
        'raw'    : list of all lines for that MO block.
    
    Parameters:
      mo_text (str): Text of the [MO] section.
      
    Returns:
      list of dict
    """
    lines = mo_text.splitlines()
    blocks = []
    current_block = []
    for line in lines:
        if line.strip().upper() == "[MO]":
            continue
        if line.strip().upper().startswith("SYM="):
            if current_block:
                blocks.append(current_block)
            current_block = [line]
        else:
            current_block.append(line)
    if current_block:
        blocks.append(current_block)
    
    parsed_blocks = []
    for block in blocks:
        header = block[:4]  # The first 4 lines are taken as the header.
        coeff_lines = block[4:]
        coeffs = []
        for cl in coeff_lines:
            cl = cl.strip()
            if re.match(r'^\d+', cl):
                parts = cl.split()
                if len(parts) >= 2:
                    index = parts[0]
                    value = parts[1]
                    coeffs.append((index, value))
        parsed_blocks.append({'header': header, 'coeffs': coeffs, 'raw': block})
    return parsed_blocks

def format_mo_block(mo_block, new_coeffs):
    """
    Formats one MO block with the new (rotated) coefficients.
    
    Parameters:
      mo_block (dict): An MO block dictionary with keys 'header' and 'coeffs'.
      new_coeffs (list of float): List of new coefficients for the MO block.
      
    Returns:
      str: The formatted MO block as a string.
    """
    lines = []
    for h in mo_block['header']:
        lines.append(h)
    for i, coeff in enumerate(new_coeffs):
        lines.append(f"  {i+1:>3}   {coeff: .8e}")
    return "\n".join(lines)

def update_mo_section(mo_text, new_mo_coeff_blocks):
    """
    Rebuilds the [MO] section by replacing the original coefficients with the new ones.
    
    Parameters:
      mo_text (str): The original [MO] section text.
      new_mo_coeff_blocks (list of list of float): A list containing new coefficients for each MO block.
      
    Returns:
      str: The updated [MO] section as a string.
    """
    mo_blocks = parse_mo_block(mo_text)
    if len(mo_blocks) != len(new_mo_coeff_blocks):
        raise ValueError("Mismatch between number of MO blocks and new coefficient blocks.")
    updated_section = "[MO]\n"
    block_texts = []
    for block, new_coeffs in zip(mo_blocks, new_mo_coeff_blocks):
        block_texts.append(format_mo_block(block, new_coeffs))
    updated_section += "\n".join(block_texts)
    return updated_section

def write_new_molden_file(input_file, output_file, new_mo_coeff_blocks, new_coords=None):
    """
    Writes a new Molden file with updated [MO] section and optional coordinates.

    Parameters:
      input_file (str): Path to original Molden file.
      output_file (str): Path to save modified Molden file.
      new_mo_coeff_blocks (str): Updated [MO] section as a string.
      new_coords (list of tuples): Optional list of either:
          - (element, x, y, z)
          - or just (x, y, z), in which case element info is taken from the input file.
    """
    sections = parse_molden_sections(input_file)
    updated_content = ""

    # Store original atom info to reuse if only (x, y, z) are given
    original_atoms = []

    for header, sec_text in sections:
        if header.strip().upper().startswith("[MO]"):
            updated_sec = update_mo_section(sec_text, new_mo_coeff_blocks)
            updated_content += updated_sec + "\n"

        elif header.strip().upper().startswith("[ATOMS]"):
            updated_content += header + "\n"

            # Parse original atom lines to extract element, index, Z
            original_atoms = []
            for line in sec_text.strip().splitlines()[1:]:  # skip header
                tokens = line.strip().split()
                if len(tokens) >= 6:
                    element, idx, atomic_num = tokens[0], int(tokens[1]), int(tokens[2])
                    original_atoms.append((element, idx, atomic_num))

            if new_coords is not None:
                # If numpy array is passed, treat it as list of xyz
                if isinstance(new_coords, np.ndarray):
                    if new_coords.shape[1] != 3:
                        raise ValueError("new_coords numpy array must have shape (N, 3)")
                    new_coords = new_coords.tolist()

                for i, coord in enumerate(new_coords):
                    if len(coord) == 4:
                        # Full (element, x, y, z)
                        element, x, y, z = coord
                        idx = i + 1
                        atomic_num = next((atm[2] for atm in original_atoms if atm[0] == element), 0)
                    elif len(coord) == 3:
                        # Only (x, y, z), fetch atom info from original
                        x, y, z = coord
                        try:
                            element, idx, atomic_num = original_atoms[i]
                        except IndexError:
                            raise ValueError("More coordinates provided than atoms in the original Molden file.")
                    else:
                        raise ValueError("Each coordinate must be (x, y, z) or (element, x, y, z)")


                    updated_content += f"{element:4s} {idx:3d} {atomic_num:3d} {x:12.6f} {y:12.6f} {z:12.6f}\n"
            else:
                # Keep original atom section as-is
                updated_content += sec_text.strip().split('\n', 1)[1] + "\n"

        else:
            updated_content += sec_text + "\n"

    with open(output_file, 'w') as f:
        f.write(updated_content)


#def write_new_molden_file(input_file, output_file, new_mo_coeff_blocks):
#    """
#    Writes a new Molden file with the updated [MO] section.
#    
#    The file is divided into sections; only the [MO] section is replaced.
#    
#    Parameters:
#      input_file (str): Path to the original Molden file.
#      output_file (str): Path where the new Molden file will be written.
#      new_mo_coeff_blocks (list of list of float): The updated MO coefficients for each MO block.
#    """
#    sections = parse_molden_sections(input_file)
#    updated_content = ""
#    for header, sec_text in sections:
#        if header.strip().upper().startswith("[MO]"):
#            updated_sec = update_mo_section(sec_text, new_mo_coeff_blocks)
#            updated_content += updated_sec + "\n"
#        else:
#            updated_content += sec_text + "\n"
#    with open(output_file, 'w') as f:
#        f.write(updated_content)

# -----------------------------------------------------------------------------
# Function to Rotate MO Coefficients Shell-by-Shell
# -----------------------------------------------------------------------------

def get_permutation(l):
    if l == 0:
        molden_m = [1]
        sphecerix_m = [1]
    elif l == 1:
        molden_m = [1, -1, 0]
        sphecerix_m = [-1, 0, 1]
    elif l == 2:
        molden_m = [0, 1, -1, 2, -2]
        sphecerix_m = [-2, -1, 0, 1, 2]
    elif l == 3:
        molden_m = [0, 1, -1, 2, -2, 3, -3]
        sphecerix_m = [-3, -2, -1, 0, 1, 2, 3]
    elif l == 4:
        molden_m = [0, 1, -1, 2, -2, 3, -3, 4, -4]
        sphecerix_m = [-4, -3, -2, -1, 0, 1, 2, 3, 4]
    else:
        return [], []
    permutation = [molden_m.index(m) for m in sphecerix_m]
    inverse_perm = [0]*len(permutation)
    for i, p in enumerate(permutation):
        inverse_perm[p] = i
    return permutation, inverse_perm


def rotate_mo_coefficients_from_molden(mo_coeffs, shells, rotation_matrix):
    """
    Rotates the MO coefficients for one molecular orbital block.
    
    Parameters:
      mo_coeffs (list of float): The MO coefficients for one molecular orbital.
      shells (list of tuple): A list of shells obtained from the [GTO] section.
                              Each element is a tuple (orbital_label, n_funcs), e.g., ('s', 1), ('p', 3), etc.
    
    Process:
      For each shell:
        1. Determine the angular momentum l from the orbital label:
             's' -> l = 0, 'p' -> l = 1, 'd' -> l = 2, 'f' -> l = 3, etc.
        2. Extract the corresponding block of coefficients (n_funcs coefficients).
        3. Get the rotation matrix (here the identity matrix via D_matrix) of dimension (2*l+1).
        4. Multiply the block by the rotation matrix (which here leaves it unchanged).
    
    Returns:
      list of float: The new (rotated) coefficients for the molecular orbital.
    """
    new_coeffs = []
    idx = 0
    for orb, n_funcs in shells:
        # Determine angular momentum l based on orbital label
        if orb == 's':
            l = 0
        elif orb == 'p':
            l = 1
        elif orb == 'd':
            l = 2
        elif orb == 'f':
            l = 3
        elif orb == 'g':
            l = 4
        elif orb == 'h':
            l = 5
        else:
            l = 0
        
        # Check that n_funcs matches 2*l+1
        if n_funcs != 2 * l + 1:
            raise ValueError(f"For orbital '{orb}', expected {2*l+1} functions but got {n_funcs}.")
        
        # Extract coefficients for this shell
        block = mo_coeffs[idx: idx + n_funcs]
        if len(block) != n_funcs:
            raise ValueError(f"Expected {n_funcs} coefficients for orbital '{orb}', got {len(block)}.")
        block = np.array(block, dtype=float)

        Robj = R.from_matrix(rotation_matrix)
        D =  tesseral_wigner_D(l, Robj)

        # Permuta, ruota 
        perm, inv_perm = get_permutation(l)
       # print(l, block, perm)
        permuted = block[perm]
       # print(permuted)
        rotated_block = D @ permuted
        # riordina nell'ordine iniziale
        rotated_block = rotated_block[inv_perm]

        new_coeffs.extend(rotated_block.tolist())
        idx += n_funcs
    return new_coeffs

def create_rotated_molden(input_molden, output_molden, R_mat, tar_coords):

    # Parse the [GTO] section to extract basis shell information
    shells = parse_gto_basis(input_molden)
    total_basis = sum(n for orb, n in shells)
    
    # Parse the [MO] section from the input file
    sections = parse_molden_sections(input_molden)
    mo_text = None
    for header, sec in sections:
        if header.strip().upper().startswith("[MO]"):
            mo_text = sec
            break
    if mo_text is None:
        raise ValueError("MO section not found in the Molden file.")
    
    # Parse the MO section into MO blocks (each MO block is a dictionary)
    mo_blocks = parse_mo_block(mo_text)
    
    new_mo_coeff_blocks = []
    for block in mo_blocks:
        try:
            # Convert coefficient strings to floats.
            # Each block['coeffs'] is a list of tuples (index, value) as strings.
            coeffs = [float(val) for idx, val in block['coeffs']]
        except ValueError as e:
            raise ValueError(f"Error converting coefficient to float in block with header {block['header'][0]}: {e}")
        
        if len(coeffs) != total_basis:
            raise ValueError(f"Mismatch: MO block has {len(coeffs)} coefficients but expected {total_basis} based on [GTO] shells.")
        
        # Rotate the coefficients shell-by-shell using our simple D_matrix (identity rotation)
        rotated_coeffs = rotate_mo_coefficients_from_molden(coeffs, shells, R_mat)
        new_mo_coeff_blocks.append(rotated_coeffs)
    
    # Write the new Molden file with the updated [MO] section
    write_new_molden_file(input_molden, output_molden, new_mo_coeff_blocks, tar_coords)

def extract_atom_coords_molden(filename):
    """Extract atomic coordinates from the [Atoms] section of a Molden file."""
    sections = parse_molden_sections(filename)
    for header, content in sections:
        if header.upper().startswith("[ATOMS]"):
            coords = []
            for line in content.splitlines()[1:]:  # Skip header
                parts = line.strip().split()
                if len(parts) >= 4:
                    _, x, y, z = parts[2:6]
                    coords.append([float(x), float(y), float(z)])
            return np.array(coords)
    raise ValueError(f"No [Atoms] section found in {filename}")


def extract_atom_coords(filename):
    """Extract atomic coordinates from a Molden or OpenMolcas HDF5 file."""
    if is_h5_file(filename):
        return extract_atom_coords_h5(filename)
    return extract_atom_coords_molden(filename)


# ======================== Overlap Calculation =================================

def format_integer_list(lst):
    """Converts a list of integers like [19, 23, 24, 25, 26, 27, 34] into '19, 23-27, 34'."""
    if not lst:
        return ""
    sorted_lst = sorted(list(set(lst)))
    ranges = []
    start = sorted_lst[0]
    end = sorted_lst[0]
    for val in sorted_lst[1:]:
        if val == end + 1:
            end = val
        else:
            if start == end:
                ranges.append(str(start))
            else:
                ranges.append(f"{start}-{end}")
            start = end = val
    if start == end:
        ranges.append(str(start))
    else:
        ranges.append(f"{start}-{end}")
    return ", ".join(ranges)


import contextlib
import sys

@contextlib.contextmanager
def suppress_stdout():
    """A context manager to suppress standard output."""
    with open(os.devnull, 'w') as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout

# Overlaps outside this window are flagged as a mismatch.
OVERLAP_MIN = 0.8
OVERLAP_MAX = 1.2


def is_overlap_mismatch(overlap_value):
    """True if |S| lies outside the accepted window [OVERLAP_MIN, OVERLAP_MAX]."""
    return abs(overlap_value) < OVERLAP_MIN or abs(overlap_value) > OVERLAP_MAX


def compute_mo_overlap_molden(rotated_file, target_file):
    """
    Return the MO overlap matrix mo_overlap[i, j] = <rotated_MO_i | target_MO_j>
    computed with orbkit from two Molden files.
    """
    from orbkit import read, analytical_integrals

    with suppress_stdout():
        qc_rot = read.main_read(rotated_file, itype='molden', all_mo=True)
        qc_tar = read.main_read(target_file, itype='molden', all_mo=True)

        # Compute AO overlap matrix
        ao_overlap = analytical_integrals.get_ao_overlap(
            qc_rot.geo_spec, qc_tar.geo_spec, qc_rot.ao_spec
        )

        # Compute MO overlap matrix
        mo_overlap = analytical_integrals.get_mo_overlap_matrix(
            qc_rot.mo_spec, qc_tar.mo_spec, ao_overlap
        )
    return mo_overlap


def match_orbitals(mo_overlap, ref_orbitals, n_candidates):
    """
    Greedy one-to-one assignment of each reference orbital to a target orbital.

    For each reference orbital (in the given order) the target orbitals are ranked
    by |S| and only the ``n_candidates`` best are considered; the best one not
    already assigned to a previous reference orbital is taken.

    Parameters
    ----------
    mo_overlap : ndarray, shape (n_mo_ref, n_mo_target)
    ref_orbitals : list of int
        1-based indices of the reference orbitals to match.
    n_candidates : int
        Number of best-overlap target orbitals considered for each reference orbital.

    Returns
    -------
    list of dict, one per reference orbital, with keys
        'ref', 'target'            : 1-based orbital indices
        'overlap'                  : signed overlap <ref|target>
        'mismatch'                 : bool, see :func:`is_overlap_mismatch`
        'second_target', 'second_overlap' : next-ranked candidate (or None)
        'orig_overlap'             : overlap with the target orbital of same index
        'orig_rank'                : 1-based rank of that orbital among the
                                     candidates (None if not among them)
    """
    matches = []
    assigned = []
    for orb in ref_orbitals:
        idx = orb - 1  # Convert to 0-based index
        best_matches = np.argsort(np.abs(mo_overlap[idx]))[::-1][:n_candidates]
        best_match = second_best_match = None
        for j, match in enumerate(best_matches):
            if match + 1 in assigned:
                continue
            best_match = match
            if (j + 1) < len(best_matches):
                second_best_match = best_matches[j + 1]
            assigned.append(match + 1)
            break
        if best_match is None:
            raise ValueError(
                f"Could not assign reference orbital {orb}: all of its {n_candidates} "
                "best-overlap target orbitals are already assigned to other reference orbitals."
            )

        overlap_value = mo_overlap[idx, best_match]
        best_list = list(best_matches)
        matches.append({
            'ref': orb,
            'target': int(best_match) + 1,
            'overlap': overlap_value,
            'mismatch': is_overlap_mismatch(overlap_value),
            'second_target': None if second_best_match is None else int(second_best_match) + 1,
            'second_overlap': None if second_best_match is None else mo_overlap[idx, second_best_match],
            'orig_overlap': mo_overlap[idx, idx],
            'orig_rank': best_list.index(idx) + 1 if idx in best_list else None,
        })
    return matches


def print_orbital_mapping(matches, n_basis):
    """Print the reference -> target orbital mapping produced by :func:`match_orbitals`."""
    print(f"\nOrbital Overlap Analysis (Basis Functions: {n_basis}):")
    print("  Orbital Mapping:")
    for m in matches:
        map_line = f"    {m['ref']:>3d} -> {m['target']:<3d}  ({m['overlap']:.4f})"
        if m['mismatch']:
            details = []
            if m['second_target'] is not None:
                details.append(f"Second best: {m['second_target']} ({m['second_overlap']:.4f})")
            if m['orig_rank'] is not None:
                details.append(f"Original overlap: {m['orig_overlap']:.4f} (rank {m['orig_rank']})")
            else:
                details.append(f"Original overlap: {m['orig_overlap']:.4f} (not in list)")
            map_line += "  [!] Low Overlap. " + " | ".join(details)
        print(map_line)


def _alter_inputs(matches):
    """Split match records into the (target_orbitals, warnings) lists used for ALTER."""
    target_orbitals = [m['target'] for m in matches]
    warnings = [[m['ref'], m['target'], m['overlap']] for m in matches if m['mismatch']]
    return target_orbitals, warnings


def compute_orbital_overlaps(rotated_file, target_file, ref_orbitals, active_orbitals, alter_path):
    """Calculate and print orbital overlaps (Molden), then write the ALTER file."""
    mo_overlap = compute_mo_overlap_molden(rotated_file, target_file)
    matches = match_orbitals(mo_overlap, ref_orbitals, len(active_orbitals))
    print_orbital_mapping(matches, mo_overlap.shape[1])
    target_orbitals, warnings = _alter_inputs(matches)
    _write_alter_file(target_orbitals, active_orbitals, warnings, alter_path)

# ======================== HDF5 File Processing ================================

def is_h5_file(filepath):
    """Return True if *filepath* looks like an HDF5 file (by extension)."""
    return filepath.lower().endswith('.h5') or filepath.lower().endswith('.hdf5')


def extract_atom_coords_h5(filename):
    """Extract atomic coordinates (in Bohr) from an OpenMolcas HDF5 file."""
    if not _H5PY_AVAILABLE:
        raise ImportError("h5py is required to read HDF5 files: pip install h5py")
    with h5py.File(filename, 'r') as f:
        return np.array(f['CENTER_COORDINATES'])


def get_rotation_blocks_from_h5(filename):
    """
    Parse ``BASIS_FUNCTION_IDS`` from an OpenMolcas HDF5 file and build the
    list of rotation blocks needed to apply Wigner D-matrices to MO coefficients.

    Each rotation block corresponds to one (center, angular-momentum *l*, radial
    shell) group.  For *s* shells the block has length 1, for *p* length 3, etc.
    Within a block the m-components may be stored non-contiguously in the HDF5
    AO ordering (e.g., for *p* the two radial shells interleave: px1, px2, py1,
    py2, pz1, pz2).  This function collects the correct AO indices and the
    corresponding m values for each block.

    Parameters
    ----------
    filename : str
        Path to the OpenMolcas HDF5 file.

    Returns
    -------
    list of (ao_indices, m_values, l)
        ``ao_indices`` : list of int  – indices of these AOs in the h5 ordering
        ``m_values``   : list of int  – magnetic quantum numbers in the h5 order
        ``l``          : int          – angular momentum of the shell
    """
    if not _H5PY_AVAILABLE:
        raise ImportError("h5py is required to read HDF5 files: pip install h5py")
    with h5py.File(filename, 'r') as f:
        bf_ids = np.array(f['BASIS_FUNCTION_IDS'])  # (n_basis, 4): center, shell, l, m

    # Group AO indices by (center, l, shell_index)
    groups = {}
    for ao_idx, row in enumerate(bf_ids):
        center, shell, l, m = int(row[0]), int(row[1]), int(row[2]), int(row[3])
        key = (center, l, shell)
        groups.setdefault(key, []).append((ao_idx, m))

    # Sort blocks by the smallest ao_idx in each group (preserves AO ordering)
    blocks = []
    for key in sorted(groups, key=lambda k: groups[k][0][0]):
        items = sorted(groups[key], key=lambda x: x[0])
        ao_indices = [x[0] for x in items]
        m_values = [x[1] for x in items]
        blocks.append((ao_indices, m_values, int(key[1])))

    return blocks


def rotate_mo_coefficients_h5(C_raw, rotation_blocks, rotation_matrix):
    """
    Rotate MO coefficients (stored row-major as ``C_raw[mo, ao]``) shell by shell
    using Wigner D-matrices, following the same logic as
    :func:`rotate_mo_coefficients_from_molden`.

    Parameters
    ----------
    C_raw : ndarray, shape (n_mo, n_basis)
        MO coefficients as read from ``MO_VECTORS`` after reshaping.
    rotation_blocks : list of (ao_indices, m_values, l)
        Output of :func:`get_rotation_blocks_from_h5`.
    rotation_matrix : ndarray, shape (3, 3)
        Active rotation matrix (R_ref→target).

    Returns
    -------
    ndarray, shape (n_mo, n_basis)
        Rotated MO coefficients in the same row-major layout.
    """
    C_rot = C_raw.copy()
    Robj = R.from_matrix(rotation_matrix)

    for ao_indices, m_values, l in rotation_blocks:
        D = tesseral_wigner_D(l, Robj)

        # Build permutation: h5 m-order → sphecerix order (−l … +l)
        sphecerix_m = list(range(-l, l + 1))
        perm = [m_values.index(m) for m in sphecerix_m]
        inv_perm = [0] * len(perm)
        for i, p in enumerate(perm):
            inv_perm[p] = i

        # Extract block, shape (n_mo, 2l+1)
        block = C_raw[:, ao_indices]
        block_sph = block[:, perm]          # permute to sphecerix m-order
        rotated_sph = block_sph @ D.T       # apply Wigner D to all MOs at once
        C_rot[:, ao_indices] = rotated_sph[:, inv_perm]  # restore h5 m-order

    return C_rot


def write_rotated_h5(ref_h5, output_h5, C_rot, tar_coords):
    """
    Write a new OpenMolcas HDF5 file with rotated MO coefficients and target
    atomic coordinates, analogously to the ``rotated.molden`` file produced in
    the Molden workflow.

    All datasets from the reference file are copied to the output file, with the
    following two replacements:

    * ``MO_VECTORS`` – replaced by *C_rot* (stored as a flat 1-D array, row-major).
    * ``CENTER_COORDINATES`` – replaced by *tar_coords* (the target geometry).

    Parameters
    ----------
    ref_h5 : str
        Path to the reference OpenMolcas HDF5 file (used as a template).
    output_h5 : str
        Path for the output HDF5 file to be written.
    C_rot : ndarray, shape (n_mo, n_basis)
        Rotated MO coefficients (row = MO, col = AO).
    tar_coords : ndarray, shape (n_atoms, 3)
        Target atomic coordinates (Bohr) to embed in the output file.
    """
    if not _H5PY_AVAILABLE:
        raise ImportError("h5py is required to write HDF5 files: pip install h5py")
    with h5py.File(ref_h5, 'r') as src, h5py.File(output_h5, 'w') as dst:
        # Copy root-level file attributes (e.g. MOLCAS_MODULE, NBAS, …)
        for attr_name, attr_val in src.attrs.items():
            dst.attrs[attr_name] = attr_val
        # Copy all top-level datasets, replacing MO_VECTORS and CENTER_COORDINATES
        for key in src:
            if key == 'MO_VECTORS':
                ds = dst.create_dataset('MO_VECTORS', data=C_rot.ravel())
                for attr_name, attr_val in src[key].attrs.items():
                    ds.attrs[attr_name] = attr_val
            elif key == 'CENTER_COORDINATES':
                ds = dst.create_dataset('CENTER_COORDINATES', data=tar_coords)
                for attr_name, attr_val in src[key].attrs.items():
                    ds.attrs[attr_name] = attr_val
            else:
                src.copy(key, dst)


def _write_alter_file(target_orbitals, active_orbitals, warnings, alter_path):
    """Write the OpenMolcas ALTER keyword block to *alter_path*."""
    target_not_in_active = [t for t in target_orbitals if t not in active_orbitals]
    active_not_in_target = [a for a in active_orbitals if a not in target_orbitals]

    with open(alter_path, 'w') as alterfile:
        line = 'ALTER = ' + str(len(active_not_in_target)) + '; '
        for i in range(len(active_not_in_target)):
            line += '1 ' + str(target_not_in_active[i]) + ' ' + str(active_not_in_target[i]) + '; '
        line += ' * Generated automatically\n'
        if warnings:
            line += '* WARNING some orbitals do not match. Check manually\n'
            for w in warnings:
                line += '* REF ' + str(w[0]) + '--> TARGET ' + str(w[1]) + '  (' + str(w[2]) + ')\n'
        alterfile.write(line)
    
    print(f"\nALTER File Content (saved to {alter_path}):")
    print(line.rstrip())


def compute_mo_overlap_h5(C_rot_raw, target_h5):
    """
    Return mo_overlap[i, j] = <rotated_ref_MO_i | target_MO_j> computed with the
    pre-computed AO overlap matrix stored in the target HDF5 file
    (no analytical-integral step).

    Parameters
    ----------
    C_rot_raw : ndarray, shape (n_mo, n_basis)
        Rotated reference MO coefficients (row = MO, col = AO).
    target_h5 : str
        Path to the target OpenMolcas HDF5 file.
    """
    if not _H5PY_AVAILABLE:
        raise ImportError("h5py is required to read HDF5 files: pip install h5py")

    with h5py.File(target_h5, 'r') as f:
        n_basis = int(np.sqrt(len(f['AO_OVERLAP_MATRIX'])))
        S_AO = np.array(f['AO_OVERLAP_MATRIX']).reshape(n_basis, n_basis)
        C_tar_raw = np.array(f['MO_VECTORS']).reshape(n_basis, n_basis)

    return C_rot_raw @ S_AO @ C_tar_raw.T


def compute_orbital_overlaps_h5(C_rot_raw, target_h5, ref_orbitals, active_orbitals,
                                 alter_path):
    """
    Compute MO overlaps using the AO overlap matrix stored inside the target
    HDF5 file, print the orbital mapping, then write the ALTER file.

    Parameters
    ----------
    C_rot_raw : ndarray, shape (n_mo, n_basis)
        Rotated reference MO coefficients (row = MO, col = AO).
    target_h5 : str
        Path to the target OpenMolcas HDF5 file.
    ref_orbitals : list of int
        1-based indices of the reference active-space orbitals.
    active_orbitals : list of int
        1-based indices of the target active space.
    alter_path : str
        Full path where the ALTER file will be written.
    """
    mo_overlap = compute_mo_overlap_h5(C_rot_raw, target_h5)
    matches = match_orbitals(mo_overlap, ref_orbitals, len(active_orbitals))
    print_orbital_mapping(matches, mo_overlap.shape[1])
    target_orbitals, warnings = _alter_inputs(matches)
    _write_alter_file(target_orbitals, active_orbitals, warnings, alter_path)


# ======================== Shared workflow steps ===============================

def check_same_file_type(ref_files, target_file):
    """
    Ensure all input files are either Molden or HDF5. Returns True for HDF5.
    """
    all_h5 = all(is_h5_file(f) for f in ref_files) and is_h5_file(target_file)
    all_molden = (not any(is_h5_file(f) for f in ref_files)) and (not is_h5_file(target_file))
    if not all_h5 and not all_molden:
        raise ValueError(
            "All input files (--ref and --target) must be of the same type: "
            "either all Molden (.molden) or all HDF5 (.h5/.hdf5)."
        )
    if all_h5 and not _H5PY_AVAILABLE:
        raise ImportError("h5py is required to process HDF5 files: pip install h5py")
    return all_h5


def align_references(ref_files, tar_coords, atoms=None):
    """
    Kabsch-align every reference geometry onto the target geometry.

    Parameters
    ----------
    ref_files : list of str
    tar_coords : ndarray, shape (n_atoms, 3)
    atoms : list of int, optional
        1-based atom indices used for the alignment (all atoms if empty/None).

    Returns
    -------
    rmsd_list, rotation_list : lists with one entry per reference file
    """
    if atoms:
        atom_list = np.array(atoms) - 1
    rmsd_list = []
    rotation_list = []
    for ref in ref_files:
        ref_coords = extract_atom_coords(ref)

        if atoms:
            ref_coords_trimmed = ref_coords[atom_list, :]
            tar_coords_trimmed = tar_coords[atom_list, :]
        else:
            ref_coords_trimmed = ref_coords
            tar_coords_trimmed = tar_coords

        # Center coordinates
        P = ref_coords_trimmed - compute_centroid(ref_coords_trimmed)
        Q = tar_coords_trimmed - compute_centroid(tar_coords_trimmed)

        # Compute rotation matrix
        rotation = kabsch_rotation(P, Q)
        rotation_list.append(rotation)
        # RMSD between the rotated reference and the target (both centered)
        rmsd_list.append(compute_rmsd(np.dot(P, rotation), Q))
    return rmsd_list, rotation_list


def rotate_reference(ref_file, rotation, tar_coords, output_dir, all_h5):
    """
    Rotate the MO coefficients of *ref_file* into the target orientation and
    write them, with the target coordinates, to ``rotated.h5`` / ``rotated.molden``
    in *output_dir*.

    Returns
    -------
    rotated_path : str
        Path of the rotated file.
    C_rot_raw : ndarray or None
        Rotated coefficients (HDF5 mode only, None in Molden mode).
    """
    if all_h5:
        rotation_blocks = get_rotation_blocks_from_h5(ref_file)
        with h5py.File(ref_file, 'r') as f:
            n = int(np.sqrt(len(f['MO_VECTORS'])))
            C_raw = np.array(f['MO_VECTORS']).reshape(n, n)
        C_rot_raw = rotate_mo_coefficients_h5(C_raw, rotation_blocks, rotation.T)
        rotated_path = os.path.join(output_dir, 'rotated.h5')
        write_rotated_h5(ref_file, rotated_path, C_rot_raw, tar_coords)
        return rotated_path, C_rot_raw

    rotated_path = os.path.join(output_dir, 'rotated.molden')
    create_rotated_molden(ref_file, rotated_path, rotation.T, tar_coords)
    return rotated_path, None


def compute_mo_overlap(rotated_path, C_rot_raw, target_file, all_h5):
    """MO overlap matrix <rotated ref | target>, dispatching on the file type."""
    if all_h5:
        return compute_mo_overlap_h5(C_rot_raw, target_file)
    return compute_mo_overlap_molden(rotated_path, target_file)


#===========================PARSING================================

def parse_range_or_value(item_str):
    """
    Converte "7" in [7] o "3-5" in [3,4,5], ignorando eventuali spazi.
    """
    item_str = item_str.strip()
    if '-' in item_str:
        try:
            start, end = map(int, item_str.split('-'))
            return list(range(start, end + 1))
        except ValueError:
            raise argparse.ArgumentTypeError(f"Intervallo non valido: '{item_str}'")
    else:
        try:
            return [int(item_str)]
        except ValueError:
            raise argparse.ArgumentTypeError(f"Valore non valido: '{item_str}'")

def parse_mixed_list(input_str):
    """
    Converte "1,3-5,7" in [1,3,4,5,7], ignorando spazi e parentesi.
    """
    s = input_str.strip().strip('[]')
    if not s:
        return []
    items = re.split(r'\s*,\s*', s)
    result = []
    for it in items:
        result.extend(parse_range_or_value(it))
    return result

def parse_list_of_mo_lists(input_str):
    """
    Converte "1-3:5,7-8" in [[1,2,3], [5,7,8]],
    usando ':' per separare le sottoliste e ignorando gli spazi.
    """
    s = input_str.strip().strip('[]')
    if not s:
        return []
    groups = re.split(r'\s*:\s*', s)
    result = []
    for g in groups:
        items = re.split(r'\s*,\s*', g)
        sub = []
        for it in items:
            sub.extend(parse_range_or_value(it))
        result.append(sub)
    return result


def load_molden_occupations(filename):
    sections = parse_molden_sections(filename)
    mo_text = None
    for header, sec in sections:
        if header.strip().upper().startswith("[MO]"):
            mo_text = sec
            break
    if mo_text is None:
        raise ValueError("MO section not found in Molden file.")
    mo_blocks = parse_mo_block(mo_text)
    occupations = []
    for block in mo_blocks:
        occup = None
        for h in block["header"]:
            m = re.match(r"^\s*Occup\s*=\s*([0-9\.\+-eE]+)", h, re.IGNORECASE)
            if m:
                occup = float(m.group(1))
                break
        if occup is None:
            raise ValueError(f"Occupation number not found for an MO in {filename}.")
        occupations.append(occup)
    return occupations


def load_h5_occupations(filename):
    if not _H5PY_AVAILABLE:
        raise ImportError("h5py is required to read HDF5 files: pip install h5py")
    with h5py.File(filename, "r") as f:
        if "MO_OCCUPATIONS" not in f:
            raise ValueError(f"MO_OCCUPATIONS dataset not found in HDF5 file {filename}.")
        return list(np.array(f["MO_OCCUPATIONS"], dtype=float))


def load_occupations(filename):
    if is_h5_file(filename):
        return load_h5_occupations(filename)
    else:
        return load_molden_occupations(filename)


def compute_active_space(occupations, act_elect, act_orb):
    tol = 1e-5
    for occ in occupations:
        if abs(occ - 2.0) > tol and abs(occ - 0.0) > tol:
            print("WARNING: This feature only works for fully occupied orbitals (eg. SCF or localized), otherwise you need to manually specify the active orbitals using teh --active_space keyword.")
            raise SystemExit(1)

    occ_indices = [i + 1 for i, occ in enumerate(occupations) if abs(occ - 2.0) < tol]
    virt_indices = [i + 1 for i, occ in enumerate(occupations) if abs(occ - 0.0) < tol]

    if not occ_indices:
        raise ValueError("No occupied orbitals found in the MO file.")
    if not virt_indices:
        raise ValueError("No virtual orbitals found in the MO file.")

    homo = occ_indices[-1]
    lumo = virt_indices[0]

    n_occ_act = act_elect // 2
    n_virt_act = act_orb - n_occ_act

    if n_occ_act <= 0 or n_virt_act < 0:
        raise ValueError(f"Invalid split: {n_occ_act} occupied, {n_virt_act} virtual active orbitals.")

    occ_start = homo - n_occ_act + 1
    if occ_start < 1:
        raise ValueError("Not enough occupied orbitals for the requested active space.")
    active_occupied = list(range(occ_start, homo + 1))

    virt_end = lumo + n_virt_act - 1
    if virt_end > len(occupations):
        raise ValueError("Not enough virtual orbitals for the requested active space.")
    active_virtual = list(range(lumo, lumo + n_virt_act))

    return active_occupied + active_virtual


# --- custom actions ------------------------

class ParseMixedListAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        # values è una lista di token, es ['4,6-9']
        joined = ' '.join(values)
        parsed = parse_mixed_list(joined)
        setattr(namespace, self.dest, parsed)

class ParseMoListListAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        joined = ' '.join(values)
        parsed = parse_list_of_mo_lists(joined)
        setattr(namespace, self.dest, parsed)

# --- main() ------------------------
def main():
    parser = argparse.ArgumentParser(
        description=(
            "Molecular Orbital Alignment Tool\n\n"
            "This script takes one or more reference Molden files and a single target Molden file, "
            "computes the optimal rotational alignment (using a subset of atoms if requested), rotates "
            "the MO coefficients of the best-matching reference, and then calculates orbital overlaps "
            "between the rotated reference and the target. Output files (rotate.csv, rotated.molden, ALTER.txt) "
            "are saved in the same directory as the target file by default (use --alter to specify a custom path "
            "for the ALTER file) and a summary is printed to standard output."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "Example Usage:\n"
            "  python active_space_selection.py \\\n"
            "    --ref ref1.molden ref2.molden \\\n"
            "    --ref_orbitals 1-5: 7, 2-6 :8,10 \\\n"
            "    --target target.molden \\\n"
            "    --active_space 3,4-6,9 \\\n"
            "    --atoms 1,3-5,8\n\n"
            "Notes on Formats:\n"
            "  --ref               Provide one or more reference Molden files (separated by spaces).\n"
            "  --target            Provide exactly one target Molden file.\n"
            "  --ref_orbitals      For each reference file, specify a list of orbitals (1-based indices):\n"
            "                       Use commas to separate individual orbitals, hyphens for ranges, and\n"
            "                       colons to separate different sublists when supplying multiple groups.\n"
            "                       Example: 1-3:5,7-8 means orbitals [1,2,3] and [5,7,8].\n"
            "  --active_space      Specify active orbitals (1-based indices) for the system. Use\n"
            "                       commas for individual orbitals and hyphens for ranges. Example: 4,6-9.\n"
            "                       Mutually exclusive with --act_elect and --act_orb.\n"
            "  --act_elect         Number of active electrons to automatically compute the active space.\n"
            "                       Must be specified together with --act_orb and is mutually exclusive with --active_space.\n"
            "  --act_orb           Number of active orbitals to automatically compute the active space.\n"
            "                       Must be specified together with --act_elect and is mutually exclusive with --active_space.\n"
            "  --atoms             (Optional) Specify which atom indices (1-based) to include in the alignment\n"
            "                       algorithm. Supports commas and ranges (e.g., 1,3-5,8). If omitted,\n"
            "                       all atoms in each file are used.\n"
        )
    )

    parser.add_argument(
        '--ref',
        required=True,
        nargs='+',
        metavar='REF_FILE',
        help=(
            "List of one or more reference Molden or HDF5 files.\n"
            "Example: --ref ref1.molden ref2.molden ref3.molden\n"
            "         --ref ref1.h5 ref2.h5"
        )
    )

    parser.add_argument(
        '--target',
        required=True,
        metavar='TARGET_FILE',
        help=(
            "Single target Molden or HDF5 file (input).\n"
            "All output files (rotate.csv, rotated.molden) will be saved in the same directory\n"
            "where this target file resides. The ALTER file is saved there too unless --alter is used."
        )
    )

    parser.add_argument(
        '--ref_orbitals',
        required=True,
        nargs='+',
        action=ParseMoListListAction,
        metavar='REF_ORBS',
        help=(
            "Orbital indices for each reference file, using 1-based numbering.\n"
            "Use commas to separate orbitals, hyphens for ranges, and colons to separate sublists:\n"
            "Example: 1-3:5,7-8 means orbitals [1,2,3] and [5,7,8].\n"
            "Provide exactly as many lists here as there are files in --ref, in the same order.\n"
            "Example: --ref ref1.molden ref2.molden --ref_orbitals 1-5,7: 2-6, 9 "
        )
    )

    parser.add_argument(
        '--active_space',
        required=False,
        nargs='+',
        action=ParseMixedListAction,
        metavar='ACTIVE',
        help=(
            "List of active orbitals (1-based indices) for the system.\n"
            "Use commas to separate single orbitals and hyphens for ranges.\n"
            "Example: --active_space 4,6-9 means orbitals [4,6,7,8,9]."
        )
    )

    parser.add_argument(
        '--act_elect',
        type=int,
        default=None,
        metavar='ACT_ELECT',
        help="Number of active electrons to automatically compute the active space."
    )

    parser.add_argument(
        '--act_orb',
        type=int,
        default=None,
        metavar='ACT_ORB',
        help="Number of active orbitals to automatically compute the active space."
    )

    parser.add_argument(
        '--atoms',
        nargs='+',
        required=False,
        action=ParseMixedListAction,
        default=[],
        metavar='ATOMS',
        help=(
            "(Optional) Specify which atoms (1-based indices) to include in the Kabsch alignment.\n"
            "Use commas and hyphens for ranges. Example: --atoms 1,3-5,8.\n"
            "If omitted, all atoms in each file are used for the alignment."
        )
    )

    parser.add_argument(
        '--alter',
        required=False,
        default=None,
        metavar='ALTER_FILE',
        help=(
            "(Optional) Name or path for the ALTER file.\n"
            "If only a filename is given (e.g. ALTER1.txt), the file is written in the\n"
            "same directory as the target file.\n"
            "If a full path is given (e.g. /some/dir/ALTER1.txt), that path is used.\n"
            "If omitted, ALTER.txt is written in the same directory as the target file."
        )
    )

    args = parser.parse_args()

    # Validation of mutually exclusive and co-dependent arguments
    if args.active_space is not None:
        if args.act_elect is not None or args.act_orb is not None:
            parser.error("Arguments --active_space and --act_elect/--act_orb are mutually exclusive.")
    else:
        if args.act_elect is None and args.act_orb is None:
            parser.error("Either --active_space OR both --act_elect and --act_orb must be specified.")
        if (args.act_elect is None) != (args.act_orb is None):
            parser.error("Arguments --act_elect and --act_orb must be specified together.")

    # Compute active space automatically if requested
    if args.active_space is None:
        try:
            if not os.path.isfile(args.target):
                raise FileNotFoundError(f"Target file not found: {args.target}")
            occupations = load_occupations(args.target)
        except Exception as e:
            print("WARNING: Could not compute active orbitals. Please check the number of active electrons and active orbitals.")
            raise SystemExit(1)
        
        try:
            args.active_space = compute_active_space(occupations, args.act_elect, args.act_orb)
            if not args.active_space:
                raise ValueError("Computed active space is empty.")
        except Exception as e:
            print("WARNING: Could not compute active orbitals. Please check the number of active electrons and active orbitals.")
            raise SystemExit(1)

    target_dir = os.path.dirname(os.path.abspath(args.target))
    if not os.path.isdir(target_dir):
        # Se viene passato solo il nome del file (senza path), uso la cartella corrente
        target_dir = os.getcwd()

    if args.alter:
        # If only a filename was given (no directory component), place it next to
        # the target file, so that e.g. --alter ALTER1.txt saves in target_dir.
        if os.path.dirname(args.alter):
            alter_path = args.alter
        else:
            alter_path = os.path.join(target_dir, args.alter)
    else:
        alter_path = os.path.join(target_dir, 'ALTER.txt')



    if len(args.ref) != len(args.ref_orbitals):
        raise ValueError("The number of files in --ref must match the number of lists in --ref_orbitals")

    # Each reference orbital is matched one-to-one to a target orbital, so every
    # --ref_orbitals list must have as many orbitals as the target active space.
    n_active = len(args.active_space)
    for ref_file, orbitals in zip(args.ref, args.ref_orbitals):
        if len(orbitals) != n_active:
            parser.error(
                f"--ref_orbitals for {ref_file} has {len(orbitals)} orbitals "
                f"({format_integer_list(orbitals)}), but the target active space has "
                f"{n_active} ({format_integer_list(args.active_space)}). They must be equal."
            )

    # Validate that all input files are of the same type (all HDF5 or all Molden)
    all_h5 = check_same_file_type(args.ref, args.target)

    print("================================================================================")
    print(f"          Molecular Orbital Alignment [Target: {args.target}]")
    print("================================================================================")
    print("Input Configuration:")
    print(f"  Mode               : {'HDF5' if all_h5 else 'Molden'}")
    print("  Reference File(s)  :")
    for ref_file, orbitals in zip(args.ref, args.ref_orbitals):
        formatted_orbs = format_integer_list(orbitals)
        print(f"    - {ref_file} (MOs: {formatted_orbs})")
    print(f"  Target File        : {args.target}")
    formatted_active = format_integer_list(args.active_space)
    print(f"  Target Active Space: {formatted_active}")
    if args.atoms:
        formatted_atoms = format_integer_list(args.atoms)
        print(f"  Alignment Atoms    : {formatted_atoms}")
    else:
        print("  Alignment Atoms    : All")
    print("--------------------------------------------------------------------------------")

    tar_coords = extract_atom_coords(args.target)
    rmsd_list, rotation_list = align_references(args.ref, tar_coords, args.atoms)

    best_ref_index = rmsd_list.index(min(rmsd_list))
    best_ref = args.ref[best_ref_index]
    best_ref_orbitals = args.ref_orbitals[best_ref_index]
    best_rmsd = rmsd_list[best_ref_index]
    rotation = rotation_list[best_ref_index]

    rotate_path = os.path.join(target_dir, 'rotate.csv')
    np.savetxt(rotate_path, rotation, delimiter=',')
    
    print("Alignment Profile:")
    print(f"  Best Reference     : {best_ref}")
    print(f"  RMSD to Target     : {best_rmsd:.4f} A.U.")
    print(f"  Rotation Matrix    : Saved to {rotate_path}")

    # Step 2: rotate the best reference MOs into the target orientation
    rotated_path, C_rot_raw = rotate_reference(best_ref, rotation, tar_coords, target_dir, all_h5)
    print(f"  Rotated MO File    : Saved to {rotated_path}")

    # Step 3: MO overlaps (from the AO overlap matrix stored in the target HDF5
    #         file, or computed analytically by orbkit for Molden input),
    #         one-to-one mapping and ALTER file
    mo_overlap = compute_mo_overlap(rotated_path, C_rot_raw, args.target, all_h5)
    matches = match_orbitals(mo_overlap, best_ref_orbitals, len(args.active_space))
    print_orbital_mapping(matches, mo_overlap.shape[1])
    target_orbitals, warnings = _alter_inputs(matches)
    _write_alter_file(target_orbitals, args.active_space, warnings, alter_path)

    print("================================================================================")

if __name__ == "__main__":
    main()
