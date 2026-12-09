from src.protocol.messages import Severity

from scripts.compare_ktas_requested_models import map_news2_severity


def test_news2_severity_maps_to_three_class_target() -> None:
    assert map_news2_severity(Severity.CRITICAL) == 0
    assert map_news2_severity(Severity.MODERATE) == 1
    assert map_news2_severity(Severity.STABLE) == 2
