"""ToxinPred2 bootstrap shim that fixes the upstream hybrid mode (-m 2).

It is executed with the interpreter of ToxinPred2's dedicated venv, NEVER with
the project's:

    .venv-toxinpred2/bin/python src/engines/toxinpred2_hybrid_shim.py <args>

The arguments are forwarded unchanged to ``toxinpred2.main()``, so the CLI
is identical to that of the venv's ``toxinpred2`` executable.

THE UPSTREAM BUG IT FIXES (verified empirically, toxinpred2 1.1):
``BLAST_processor(blast_result, blast_processed, name1)`` receives the list of
identifiers in ``name1``, but in its ``else`` branch (the one taken
when the BLAST results file is EMPTY, that is, when no
sequence has homology with the toxin database) it iterates over ``seqid``, which
does not exist in that scope: it is only a LOCAL variable of ``main()``. The result:

    File ".../toxinpred2.py", line 208, in BLAST_processor
        for j in seqid:
    NameError: name 'seqid' is not defined

It is a variable-name error, not a data failure. It only triggers
in the hybrid mode (``-m 2``), because mode 1 (pure ML) never calls
``BLAST_processor``, and only when there is NO BLAST hit at all, which is
precisely the normal case of a short non-toxic peptide. In practice that
leaves the hybrid mode unusable for epitopes, which is this project's
use case.

WHY A SHIM AND NOT A PATCH TO THE INSTALLED PACKAGE: the same criterion as
``algpred_engine.py``, which documents that the installed script is not patched
so as not to break the pip package's traceability. Here the function is wrapped
at run time and the broken branch is given the global it expects,
taken from the argument that the function itself already receives. The package in
``site-packages`` remains intact and a reinstall does not lose the fix.
"""

import sys

from toxinpred2.python_scripts import toxinpred2 as _upstream

_original_blast_processor = _upstream.BLAST_processor


def _blast_processor(blast_result, blast_processed, name1):
    """Publish ``name1`` as the global ``seqid`` and delegate to the original function.

    Upstream's broken branch resolves ``seqid`` by a global lookup in the
    module, so it is enough to leave it defined just before the call. None of
    the BLAST logic is reimplemented: it is delegated whole.
    """
    _upstream.seqid = name1
    return _original_blast_processor(blast_result, blast_processed, name1)


_upstream.BLAST_processor = _blast_processor


if __name__ == "__main__":
    sys.exit(_upstream.main())
