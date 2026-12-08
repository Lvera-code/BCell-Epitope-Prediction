"""Tests of the input router (src/utils/input_router.py).

Entirely pure logic (local I/O over minimal text files the test itself writes through
tmp_path), without subprocess or external binaries.
"""

import pytest

from src.utils.exceptions import InputRoutingError
from src.utils.input_router import route_input, route_inputs

FASTA_CONTENT = ">ACC1 some protein\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKV\n"

PDB_CONTENT = (
    "HEADER    HYDROLASE                              01-JAN-00   1ABC\n"
    "ATOM      1  N   MET A   1      11.104  13.207   2.100  1.00 20.00           N\n"
    "ATOM      2  CA  MET A   1      12.560  13.207   2.100  1.00 20.00           C\n"
    "END\n"
)

MMCIF_CONTENT = (
    "data_1ABC\n"
    "_entry.id 1ABC\n"
    "loop_\n"
    "_atom_site.group_PDB\n"
    "ATOM 1 N MET A 1 11.104 13.207 2.100 1.00 20.00 N\n"
)


def _write(tmp_path, name, content):
    p = tmp_path / name
    p.write_text(content)
    return p


def test_fasta_right_by_extension_and_content(tmp_path):
    p = _write(tmp_path, "seq.fasta", FASTA_CONTENT)
    result = route_input(p)
    assert result.input_type == "fasta"
    assert result.path == p


def test_pdb_right_by_extension_and_content(tmp_path):
    p = _write(tmp_path, "structure.pdb", PDB_CONTENT)
    result = route_input(p)
    assert result.input_type == "structure"


def test_mmcif_right_by_extension_and_content(tmp_path):
    p = _write(tmp_path, "structure.cif", MMCIF_CONTENT)
    result = route_input(p)
    assert result.input_type == "structure"


def test_wrong_extension_but_recognizable_fasta_content(tmp_path):
    # A .txt extension (unrecognized), but the content is valid FASTA.
    p = _write(tmp_path, "seq.txt", FASTA_CONTENT)
    result = route_input(p)
    assert result.input_type == "fasta"


def test_wrong_extension_but_recognizable_structure_content(tmp_path):
    p = _write(tmp_path, "structure.dat", PDB_CONTENT)
    result = route_input(p)
    assert result.input_type == "structure"


def test_extension_and_content_in_conflict_favour_the_content(tmp_path):
    # The extension says FASTA, the real content is PDB: the content must win.
    p = _write(tmp_path, "mislabeled.fasta", PDB_CONTENT)
    result = route_input(p)
    assert result.input_type == "structure"


def test_an_unrecognizable_file_raises_input_routing_error(tmp_path):
    p = _write(tmp_path, "mystery.dat", "this is neither FASTA nor a structure\nline 2\n")
    with pytest.raises(InputRoutingError):
        route_input(p)


def test_an_empty_file_raises_input_routing_error(tmp_path):
    p = _write(tmp_path, "empty.dat", "")
    with pytest.raises(InputRoutingError):
        route_input(p)


def test_a_nonexistent_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        route_input(tmp_path / "no_existe.fasta")


def test_route_inputs_preserves_the_order(tmp_path):
    p1 = _write(tmp_path, "a.fasta", FASTA_CONTENT)
    p2 = _write(tmp_path, "b.pdb", PDB_CONTENT)

    results = route_inputs([p1, p2])

    assert [r.input_type for r in results] == ["fasta", "structure"]
    assert [r.path for r in results] == [p1, p2]
