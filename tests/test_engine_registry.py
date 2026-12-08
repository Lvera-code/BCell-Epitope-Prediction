"""Tests of src/engines/engine_registry.py: resolving the active subset of engines."""

import pytest

from src.engines.engine_registry import ENGINE_REGISTRY, active_engines_for
from src.utils.exceptions import InputRoutingError


def test_route1_fasta_activates_sequence_engines_only():
    assert active_engines_for("fasta", None) == ["bepipred", "epidope"]


def test_route2_structure_only_activates_structural_engines_only():
    assert active_engines_for("structure", "structure_only") == ["discotope", "scannet"]


def test_route3_structure_and_sequence_activates_all_4():
    assert active_engines_for("structure", "structure_and_sequence") == [
        "bepipred", "epidope", "discotope", "scannet",
    ]


def test_structure_with_an_unrecognized_pdb_mode_raises_error():
    with pytest.raises(InputRoutingError):
        active_engines_for("structure", "made_up_mode")
    with pytest.raises(InputRoutingError):
        active_engines_for("structure", None)


def test_an_unrecognized_input_type_raises_error():
    with pytest.raises(InputRoutingError):
        active_engines_for("no_existe", None)


def test_engine_registry_declares_the_right_input_type_per_engine():
    assert ENGINE_REGISTRY["bepipred"][1] == "fasta"
    assert ENGINE_REGISTRY["epidope"][1] == "fasta"
    assert ENGINE_REGISTRY["discotope"][1] == "pdb"
    assert ENGINE_REGISTRY["scannet"][1] == "pdb"
