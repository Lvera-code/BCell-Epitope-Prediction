"""Root pytest configuration: it only ensures the repo's root is on sys.path so
the tests can import 'pipeline' and 'src.*' without installing the package. It
requires no external binary (BepiPred/EpiDope/BLAST+/NetMHCIIpan): the tests in
tests/ cover the pure logic of each phase alone (parsing, fusion, threshold
computation) and never invoke a real subprocess.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
