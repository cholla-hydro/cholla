import os
import pathlib

from utils import (
    AnswerTestConf,
    SimTester,
    ClassicAbsErrReqs,
    perform_answer_test,
    SnapSpec,
)

import pytest

# TODO: come up with a better solution (for this stuff)
_TMP = pathlib.Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_ROOT = _TMP / "src" / "system_tests" / "input_files"


@pytest.mark.bpreset_gravity
def test_system_collapse(simtester: SimTester, answertestconf: AnswerTestConf):
    legacy_name = "tGRAVITYSYSTEMSphericalCollapse_CorrectInputExpectCorrectOutput"
    rslt = simtester.exec_single_sim(nproc=1, param_file=_ROOT / f"{legacy_name}.txt")
    perform_answer_test(
        SnapSpec.Field(rslt.path, 1),
        err_spec=ClassicAbsErrReqs(),
        answertestconf=answertestconf,
        legacy_cpp_name=legacy_name,
    )
