import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.config import ROOT
from src.features import SOH_FEATURES, add_history
from src.split import split_cells


def test_no_cell_in_both_sets():
    train, test = split_cells()
    assert not train & test
    assert len(train | test) == 124


def test_split_is_reproducible():
    assert split_cells() == split_cells()


def test_soh_model_never_sees_capacity():
    banned = {"q_discharge", "q_charge", "soh", "soh_smooth", "soh_change",
              "soh_slope", "dq_log_var", "dq_min", "rul"}
    assert not banned & set(SOH_FEATURES)


def test_features_do_not_use_future_cycles():
    rng = np.random.default_rng(0)
    columns = ["ir", "t_max", "t_avg", "t_min", "charge_time",
               "dq_log_var", "dq_min", "soh"]
    cell = pd.DataFrame(rng.random((200, len(columns))), columns=columns)
    cell["cycle"] = np.arange(1, 201)

    full = add_history(cell)
    early = add_history(cell.iloc[:120])
    # Adding later cycles must not change earlier features
    pd.testing.assert_frame_equal(full.iloc[:len(early)], early)


def test_dashboard_loads_without_errors():
    app = AppTest.from_file(str(ROOT / "app" / "dashboard.py"), default_timeout=60)
    app.run()
    assert not app.exception