"""
phase2_roster.py  --  DEPRECATED shim.

The roster is now ONE module: roster.py (monthly master + daily engine + bridge).
This file re-exports everything from roster.py so older imports keep working.
Import `roster` directly in new code.
"""
from roster import *                       # noqa: F401,F403
from roster import _extract_day, _q10      # underscore names not caught by *
