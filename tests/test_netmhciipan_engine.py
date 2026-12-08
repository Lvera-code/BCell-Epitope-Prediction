"""Tests of Phase 5 (src/engines/netmhciipan_engine.py): .xls parsing, exclusion of
inverted alleles, the promiscuity verdict, traceback to Phase 3/4 and deduplication of
protein-mode windows.

Entirely local logic: ``_parse_xls`` is tested by writing a synthetic .xls with the
same two header rows the real binary produces (a comment plus the allele names plus
the column names), without invoking NetMHCIIpan or any subprocess.
"""

import math

import pandas as pd
import pytest

from src.config.settings import Settings
from src.engines.netmhciipan_engine import (
    _MAX_PEPTIDE_MODE_LENGTH,
    _parse_xls,
    build_traceback_report,
    print_traceback_table,
    validate_allele_extra,
)


def _write_xls(tmp_path, alleles, rows):
    """Build a synthetic .xls in the same format the real binary returns.

    Args:
        alleles: a list of allele names, in the order of the '-a' panel.
        rows: a list of (peptide, [(core, inverted, rank_el), ...]) -- one tuple per
            allele, in the same order as ``alleles``.
    """
    n = len(alleles)
    comment_line = "#/fake/NetMHCIIpan-4.3 -p -f peptides.pep -a " + ",".join(alleles)
    allele_header = "\t\t\t\t" + "\t\t\t\t".join(alleles) + "\t\t"
    col_header = "Pos\tPeptide\tID\tTarget\t" + "\t".join(["Core\tInverted\tScore_EL\tRank_EL"] * n) + "\tAve\tNB"

    lines = [comment_line, allele_header, col_header]
    for pos, (peptide, allele_values) in enumerate(rows, start=1):
        fields = [str(pos), peptide, "Sequence", "NA"]
        for core, inverted, rank_el in allele_values:
            fields += [core, str(int(inverted)), "0.5", str(rank_el)]
        fields += ["0.5", "1"]
        lines.append("\t".join(fields))

    path = tmp_path / "synthetic.xls"
    path.write_text("\n".join(lines) + "\n")
    return path


# --- _parse_xls: excluding inverted alleles from the computation ---------------------


def test_parse_xls_normal_winning_allele_is_not_altered(tmp_path):
    alleles = ["A1", "A2", "A3"]
    rows = [("PEPTIDEONE9AA", [("PTIDEONE9", 0, 0.5), ("EONE9AAXX", 0, 3.0), ("XXX9AAYYY", 0, 8.0)])]
    xls_path = _write_xls(tmp_path, alleles, rows)

    result = _parse_xls(xls_path, n_alleles=3, allele_names=alleles)

    assert len(result) == 1
    row = result.iloc[0]
    assert row["core_9aa"] == "PTIDEONE9"  # the one with the lowest Rank_EL (0.5)
    assert row["min_rank_el"] == pytest.approx(0.5)


def test_parse_xls_excludes_an_inverted_allele_even_with_a_better_rank(tmp_path):
    # The allele with the BEST (lowest) Rank_EL is inverted: it must neither win nor count.
    alleles = ["A1", "A2", "A3"]
    rows = [
        (
            "PEPTIDEONE9AA",
            [
                ("INVERTEDCORE", 1, 0.1),  # the best rank of all, but inverted -> ignored
                ("PTIDEONE9NORMAL", 0, 2.0),  # the best rank AMONG THE NORMAL ONES
                ("XXXNORMALYYY", 0, 8.0),
            ],
        )
    ]
    xls_path = _write_xls(tmp_path, alleles, rows)

    result = _parse_xls(xls_path, n_alleles=3, allele_names=alleles)

    row = result.iloc[0]
    assert row["core_9aa"] == "PTIDEONE9NORMAL"
    assert row["min_rank_el"] == pytest.approx(2.0)


def test_parse_xls_verdict_uses_normal_promiscuity_only(tmp_path):
    weak = Settings.NETMHCIIPAN_RANK_WEAK
    min_alleles = Settings.NETMHCIIPAN_MIN_PROMISCUOUS_ALLELES
    alleles = [f"A{i}" for i in range(1, 6)]  # 5 alelos
    # Two normal below the threshold plus three inverted below it: total = 5 (which
    # would pass under the old min_alleles=3 logic), but normal = 2 < 3 -> it must be rejected.
    rows = [
        (
            "PEPTIDEXXXXXXXXX",
            [
                ("CORENORMAL1", 0, weak - 1),
                ("CORENORMAL2", 0, weak - 1),
                ("COREINVERT1", 1, weak - 1),
                ("COREINVERT2", 1, weak - 1),
                ("COREINVERT3", 1, weak - 1),
            ],
        )
    ]
    xls_path = _write_xls(tmp_path, alleles, rows)

    result = _parse_xls(xls_path, n_alleles=5, allele_names=alleles)

    row = result.iloc[0]
    assert row["n_alleles_promiscuous"] == 2
    assert min_alleles == 3  # the test's assumption: it confirms the Settings default
    assert row["verdict"] == "Rejected"


def test_parse_xls_verdict_valid_with_enough_normal_alleles(tmp_path):
    weak = Settings.NETMHCIIPAN_RANK_WEAK
    alleles = [f"A{i}" for i in range(1, 4)]
    rows = [
        (
            "PEPTIDEXXXXXXXXX",
            [("CORE1", 0, weak - 1), ("CORE2", 0, weak - 1), ("CORE3", 0, weak - 1)],
        )
    ]
    xls_path = _write_xls(tmp_path, alleles, rows)

    result = _parse_xls(xls_path, n_alleles=3, allele_names=alleles)

    assert result.iloc[0]["n_alleles_promiscuous"] == 3
    assert result.iloc[0]["verdict"] == "Valid Candidate"


def test_parse_xls_with_every_allele_inverted_invents_no_normal_core(tmp_path):
    alleles = ["A1", "A2"]
    rows = [("PEPTIDEXXXXXXXXX", [("COREINV1", 1, 0.5), ("COREINV2", 1, 0.8)])]
    xls_path = _write_xls(tmp_path, alleles, rows)

    result = _parse_xls(xls_path, n_alleles=2, allele_names=alleles)

    row = result.iloc[0]
    assert row["n_alleles_promiscuous"] == 0
    assert math.isinf(row["min_rank_el"])
    assert row["verdict"] == "Rejected"


def test_parse_xls_unexpected_format_raises_error(tmp_path):
    from src.utils.exceptions import ImmunogenicityExecutionError

    bad_path = tmp_path / "bad.xls"
    bad_path.write_text("line1\nline2\nodd_column\twithout\tthe\texpected\tformat\n")

    with pytest.raises(ImmunogenicityExecutionError):
        _parse_xls(bad_path, n_alleles=27, allele_names=[f"A{i}" for i in range(27)])


# --- build_traceback_report: coordinate traceback -----------------------------------


def _parent_df(accession, start, sequence, origin="Consensus", bp=0.5, ed=0.5):
    return pd.DataFrame(
        {
            "accession": [accession],
            "start": [start],
            "end": [start + len(sequence) - 1],
            "sequence": [sequence],
            "origin": [origin],
            "bepipred_score": [bp],
            "epidope_score": [ed],
        }
    )


def _report_row(sequence, core, n_prom, min_rank, verdict="Valid Candidate", n_eval=27, promiscuous_alleles="A1,A2,A3"):
    return {
        "sequence": sequence,
        "core_9aa": core,
        "n_alleles_evaluated": n_eval,
        "n_alleles_promiscuous": n_prom,
        "promiscuous_alleles": promiscuous_alleles,
        "min_rank_el": min_rank,
        "verdict": verdict,
    }


def test_traceback_recomputes_absolute_coordinates():
    parent = _parent_df("ACC1", 100, "AAABBBCCCDDDEEEFFFGGGHHH")
    # 'CCCDDDEEE' sits at offset 6 of the parent -> the real start = 100 + 6 = 106.
    report = pd.DataFrame([_report_row("CCCDDDEEE", "CCCDDDEEE", 3, 0.5)])

    result = build_traceback_report(report, parent)

    assert len(result) == 1
    row = result.iloc[0]
    assert row["accession"] == "ACC1"
    assert row["start"] == 106
    assert row["end"] == 114


def test_traceback_candidate_without_a_match_is_skipped_with_a_warning(caplog):
    parent = _parent_df("ACC1", 1, "AAABBBCCC")
    report = pd.DataFrame([_report_row("ZZZZZZZZZ", "ZZZZZZZZZ", 3, 0.5)])

    result = build_traceback_report(report, parent)

    assert result.empty
    assert "could not be traced back" in caplog.text.lower()


def test_traceback_ignores_rejected_rows():
    parent = _parent_df("ACC1", 1, "AAABBBCCCDDD")
    report = pd.DataFrame(
        [
            _report_row("AAABBBCCC", "AAABBBCCC", 3, 0.5, verdict="Valid Candidate"),
            _report_row("BBBCCCDDD", "BBBCCCDDD", 1, 5.0, verdict="Rejected"),
        ]
    )

    result = build_traceback_report(report, parent)

    assert len(result) == 1
    assert result.iloc[0]["sequence_f5"] == "AAABBBCCC"


def test_traceback_route2_without_sequence_engine_columns():
    # Route 2 (a PDB in 'structure_only' mode): Phase 3's consensus table carries
    # the structural engines' columns alone, without 'bepipred_score' or
    # 'epidope_score' -- build_traceback_report must not assume they exist
    # (before _TRACEBACK_COLUMNS was generalized this broke with AttributeError).
    parent = pd.DataFrame(
        {
            "accession": ["PDB1"],
            "start": [1],
            "end": [12],
            "sequence": ["AAABBBCCCDDD"],
            "origin": ["Dt+Sn"],
            "discotope_score": [0.92],
            "scannet_score": [0.6],
        }
    )
    report = pd.DataFrame([_report_row("AAABBBCCC", "AAABBBCCC", 3, 0.5)])

    result = build_traceback_report(report, parent)

    assert len(result) == 1
    assert "bepipred_score" not in result.columns
    assert "epidope_score" not in result.columns
    assert result.iloc[0]["discotope_score"] == 0.92
    assert result.iloc[0]["scannet_score"] == 0.6
    assert result.iloc[0]["origin"] == "Dt+Sn"


# --- Deduplication of protein-mode windows -------------------------------------------


def test_dedup_merges_only_if_core_and_promiscuity_match_exactly():
    # It replicates a real case (AGR38513.1, 66-83): rows 1 and 2 share a core but
    # differ in promiscuity -> they are NOT merged.
    # Rows 3 and 4 share both core AND promiscuity -> they are merged, and the one with the lower %Rank wins.
    parent = _parent_df("AGR38513.1", 66, "NEAAITDSAVAVAAASST")
    report = pd.DataFrame(
        [
            _report_row("NEAAITDSAVAVAAA", "ITDSAVAVA", 5, 0.326225),
            _report_row("EAAITDSAVAVAAAS", "ITDSAVAVA", 6, 0.157271),
            _report_row("AAITDSAVAVAAASS", "DSAVAVAAA", 3, 0.286541),
            _report_row("AITDSAVAVAAASST", "DSAVAVAAA", 3, 0.344177),
        ]
    )

    result = build_traceback_report(report, parent)

    assert len(result) == 3
    fused = result[result["core_9aa"] == "DSAVAVAAA"]
    assert len(fused) == 1
    assert fused.iloc[0]["sequence_f5"] == "AAITDSAVAVAAASS"  # the one with the lowest min_rank_el
    assert fused.iloc[0]["min_rank_el"] == pytest.approx(0.286541)

    distinct_prom = result[result["core_9aa"] == "ITDSAVAVA"]
    assert len(distinct_prom) == 2  # they are NOT merged: different promiscuity


def test_dedup_core_differing_by_1aa_is_not_merged():
    parent = _parent_df("ACC1", 1, "AAABBBCCCDDDEEE")
    report = pd.DataFrame(
        [
            _report_row("AAABBBCCCDDDEEE", "AABBBCCCD", 3, 0.5),
            _report_row("AAABBBCCCDDDEEE", "ABBBCCCDD", 3, 0.4),  # a core differing by 1 aa, same promiscuity
        ]
    )

    result = build_traceback_report(report, parent)

    assert len(result) == 2


# --- validate_allele_extra ---------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        "DRB1_1602",
        "DRB1_1602,DRB1_1301",
        "HLA-DQA10501-DQB10201",
        "HLA-DPA10201-DPB10101",
        "DRB3_0101,HLA-DQA10501-DQB10201,HLA-DPA10201-DPB10101",
    ],
)
def test_validate_extra_allele_valid_formats(value):
    assert validate_allele_extra(value) == value


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "DRB1_1602, DRB1_1301",  # a space
        "DRB1_16O2",  # the letter 'O' instead of a digit
        "DQA10501-DQB10201",  # the 'HLA-' prefix is missing
        "DRB1_160",  # only 3 digits
        "DRB1_1602,",  # an empty token at the end
    ],
)
def test_validate_extra_allele_invalid_formats(value):
    with pytest.raises(ValueError):
        validate_allele_extra(value)


def test_max_peptide_mode_length_stays_under_the_known_crash_margin():
    # See netmhciipan_engine.py: the binary crashes at 56 aa with
    # IEDB_REFERENCE_PANEL's panel of 27 alleles. This test documents the
    # assumption as a regression: if someone lowers the margin by mistake, they find out here.
    assert _MAX_PEPTIDE_MODE_LENGTH < 56


def _traceback_row(**over):
    """A minimal row with everything ``print_traceback_table`` consumes."""
    row = {
        "accession": "P1",
        "sequence_f5": "AAAKKKAAAKKKAAA",
        "core_9aa": "AKKKAAAKK",
        "start": 10,
        "end": 24,
        "origin": "Consensus",
        "min_rank_el": 0.42,
        "n_alleles_promiscuous": 5,
        "n_alleles_evaluated": 27,
    }
    row.update(over)
    return row


def test_traceback_table_shows_the_population_coverage_column_when_annotated(capsys):
    df = pd.DataFrame([_traceback_row(population_coverage_pct=73.456)])

    print_traceback_table(df)

    out = capsys.readouterr().out
    assert "Pop. coverage" in out
    assert "73.5%" in out


def test_traceback_table_shows_a_dash_for_coverage_that_is_not_available(capsys):
    df = pd.DataFrame([_traceback_row(population_coverage_pct=float("nan"))])

    print_traceback_table(df)

    out = capsys.readouterr().out
    assert "Pop. coverage" in out
    assert "%" not in out.split("Pop. coverage")[1]


def test_traceback_table_omits_the_coverage_column_when_it_was_not_annotated(capsys):
    df = pd.DataFrame([_traceback_row()])

    print_traceback_table(df)

    assert "Pop. coverage" not in capsys.readouterr().out
