"""Tests of the shared table formatting helper (src/utils/table_format.py)."""

from src.utils.table_format import Column, print_fixed_width_table


def test_print_fixed_width_table_aligns_the_columns(capsys):
    columns = [
        Column("Name", lambda r: r["name"], 10, "<"),
        Column("Age", lambda r: str(r["age"]), 5, ">"),
    ]
    rows = [{"name": "Ann", "age": 30}, {"name": "Bartholomew", "age": 5}]

    print_fixed_width_table(rows, columns)

    out = capsys.readouterr().out.splitlines()
    assert out[0] == f"{'Name':<10}{'Age':>5}"
    assert out[1] == "-" * len(out[0])
    assert out[2] == f"{'Ann':<10}{'30':>5}"
    assert out[3] == f"{'Bartholomew':<10}{'5':>5}"


def test_print_fixed_width_table_width_cero_no_agrega_padding(capsys):
    columns = [Column("Text", lambda r: r, 0, "<")]
    print_fixed_width_table(["hello"], columns)
    out = capsys.readouterr().out.splitlines()
    assert out[2] == "hello"


def test_print_fixed_width_table_prefix_is_printed_before_the_column(capsys):
    columns = [
        Column("A", lambda r: "x", 3, "<"),
        Column("B", lambda r: "y", 3, "<", prefix="  "),
    ]
    print_fixed_width_table(["fila"], columns)
    out = capsys.readouterr().out.splitlines()
    assert out[2] == "x    y  "
