from scam_call_analysis.indicators import INDICATOR_DESCRIPTIONS, Indicator


def test_indicator_list_is_fixed_and_complete() -> None:
    assert len(Indicator) == 8
    assert len({indicator.value for indicator in Indicator}) == 8
    assert set(INDICATOR_DESCRIPTIONS) == set(Indicator)
