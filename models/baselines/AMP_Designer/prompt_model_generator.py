"""Entry point for the documented AMP-Designer ACP adaptation."""

# Resolve imports and project paths independently of this entry point location.
import sys as _pgd_sys
from pathlib import Path as _PgdPath
_pgd_base = next(p for p in _PgdPath(__file__).resolve().parents if (p / "util" / "_project_layout.py").is_file())
_pgd_sys.path.insert(0, str(_pgd_base))
from util._project_layout import ROOT as _PGD_ROOT, script_path as _pgd_script_path
import sys
from run_AMP_Designer import main
if __name__ == "__main__":
    sys.argv[1:1] = ["--stage", 'generate-prompt']
    main()
