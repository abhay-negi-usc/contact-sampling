"""cable-assembly's tests/fake_pyfri.py (a simulated KUKA controller behind pyFRI's names), loadable by cable-assembly's
FRI driver as its SDK (robot.fri.sdk = this file) without importing cable_assembly's package __init__s, which pull in
the UR and gripper stacks. kuka_hook_fri.FriIO --fake points the driver here."""

import importlib.util
import sys
import types
from pathlib import Path

CABLE_ASSEMBLY = Path("/home/rp/abhay_ws/cable-assembly")
if str(CABLE_ASSEMBLY) not in sys.path:
    sys.path.insert(0, str(CABLE_ASSEMBLY))
import cable_assembly  # noqa: E402,F401 -- its __init__ is a docstring

for _name in ("cable_assembly.robot",):
    if _name not in sys.modules:
        _m = types.ModuleType(_name)
        _m.__path__ = [str(CABLE_ASSEMBLY / _name.replace(".", "/"))]
        sys.modules[_name] = _m

_spec = importlib.util.spec_from_file_location("fake_pyfri", CABLE_ASSEMBLY / "tests" / "fake_pyfri.py")
_fake = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fake)
globals().update({k: v for k, v in vars(_fake).items() if not k.startswith("__")})
