"""Sanity tests of Phase 5b's reference panel (src/engines/netmhcpan_engine.py).

There are no tests of the complete engine (``predict_netmhcpan`` invokes
NetMHCpan-4.2's proprietary binary, under an academic licence -- the same
"the real binary is not mocked" criterion as the rest of the pipeline for DTU
Health Tech engines not covered yet). This file covers what CAN be verified
without the binary installed: the format and content of
``NETMHCPAN_REFERENCE_PANEL`` itself, and in particular its composition with
HLA-C (see the module docstring for the full detail) -- so that a future
accidental change to the panel (a typo, a duplicated allele, a space that breaks
NetMHCpan's parser) fails a test rather than merely showing up in a real run.
"""

from src.engines.netmhcpan_engine import NETMHCPAN_REFERENCE_PANEL


def _alleles():
    return NETMHCPAN_REFERENCE_PANEL.split(",")


def test_the_panel_has_no_spaces():
    # NetMHCpan passes the panel verbatim to its '-a' parser: a space between
    # commas breaks the parsing of the next allele (see the module docstring).
    assert " " not in NETMHCPAN_REFERENCE_PANEL


def test_the_panel_has_no_duplicated_alleles():
    alleles = _alleles()
    assert len(alleles) == len(set(alleles))


def test_the_panel_includes_hla_a_b_and_c():
    alleles = _alleles()
    assert any(a.startswith("HLA-A") for a in alleles)
    assert any(a.startswith("HLA-B") for a in alleles)
    assert any(a.startswith("HLA-C") for a in alleles)


def test_the_panel_has_12_hla_a_b_and_11_hla_c():
    # 12 (Sidney et al. 2008, the A/B supertypes) plus 11 HLA-C (Rasmussen et al.
    # 2014 plus IEDB's criterion of a population frequency of at least 1%). See the
    # module docstring for the full detail.
    alleles = _alleles()
    n_a = sum(1 for a in alleles if a.startswith("HLA-A"))
    n_b = sum(1 for a in alleles if a.startswith("HLA-B"))
    n_c = sum(1 for a in alleles if a.startswith("HLA-C"))
    assert (n_a, n_b, n_c) == (5, 7, 11)
    assert len(alleles) == 23


def test_hla_c_alleles_have_the_netmhcpan_format():
    # The NetMHCpan format verified against the local binary (see
    # 'netMHCpan-4.2/data/allelenames'): 'HLA-C<2 digits>:<2 digits>', without a
    # '*' (unlike the official nomenclature HLA-C*01:02).
    for allele in _alleles():
        if allele.startswith("HLA-C"):
            assert "*" not in allele
            rest = allele[len("HLA-C"):]
            digits, _, suffix = rest.partition(":")
            assert len(digits) == 2 and digits.isdigit()
            assert len(suffix) == 2 and suffix.isdigit()
