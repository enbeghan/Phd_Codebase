"""
phase2_monthly.py  --  DEPRECATED shim (merged into roster.py).

Re-exports the monthly builder and helpers from roster.py.  Import `roster`
directly in new code.
"""
from roster import *                       # noqa: F401,F403
from roster import _extract_monthly        # underscore name not caught by *
