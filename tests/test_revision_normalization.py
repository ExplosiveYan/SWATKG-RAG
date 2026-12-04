import json
from pathlib import Path

import pytest

from swat_qa.retrieval import KGEntityViews
from swat_qa.text import loose_param_key, normalize_file_name, normalize_param_code

KG_V2 = Path("dataset/revision/swat_kg_v2.json")


def test_placeholder_indices_are_dropped_and_numeric_kept():
    assert normalize_param_code("SOL_Z(layer #)") == "SOL_Z"
    assert normalize_param_code("SOL_Z（土层序号）") == "SOL_Z"
    assert normalize_param_code("PR_W (1, mon)") == "PR_W(1)"
    assert normalize_param_code("ELEVB(1~10)") == "ELEVB"
    assert normalize_param_code("ch_n(2)") == "CH_N(2)"
    assert loose_param_key("CH_N(2)") == loose_param_key("CH_N2") == "CH_N2"


def test_input_files_are_not_folded_into_output_files():
    assert normalize_file_name(".hru") == ".HRU"
    assert normalize_file_name(".sub") == ".SUB"
    assert normalize_file_name(".rch") == "OUTPUT.RCH"


@pytest.mark.skipif(not KG_V2.exists(), reason="KG v2 not built")
def test_views_on_kg_v2():
    views = KGEntityViews.from_kg(json.loads(KG_V2.read_text(encoding="utf-8")))
    assert ".HRU" in views.files and "OUTPUT.HRU" in views.files
    assert views.canonicalize_file("basins.bsn") == ".BSN"
    assert views.canonicalize_file("*.mgt") == ".MGT"
    assert views.canonicalize_file("output.bsn") == "OUTPUT.BSN"  # stays non-existent
    assert views.tuple_exists(views.canonicalize_tuple(".rte", "CH_N2"))
    assert views.tuple_exists(views.canonicalize_tuple(".hru", "ESCO"))
    assert not views.tuple_exists(views.canonicalize_tuple("output.hru", "ESCO"))
    assert not views.tuple_exists(views.canonicalize_tuple(".bsn", "GW_REVAP"))
    # every parameter has exactly one parent file that exists
    assert {f for f, _ in views.parameters} <= set(views.files)
