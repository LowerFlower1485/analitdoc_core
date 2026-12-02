import unittest

from app.config import ROOT
from app.integrations.external_system import ExternalSystemError
from app.integrations.mock_external_system import MockExternalSystem
from tests.support import ALLOWED_VIN, DELAYED_VIN, FakeClock, tmp_dir


class MockExternalSystemTest(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.system = MockExternalSystem(ROOT / "data" / "mock", tmp_dir() / "state",
                               time_scale=10.0, delay_threshold_minutes=10.0, clock=self.clock)

    def test_position_moves_with_time_scale(self):
        self.system.dispatch(ALLOWED_VIN, "R-001")
        self.assertEqual(self.system.get_tracking(ALLOWED_VIN).status, "on_time")
        self.clock.advance(6)  # 6 реальных секунд = 60 минут рейса
        tracking = self.system.get_tracking(ALLOWED_VIN)
        self.assertEqual(tracking.elapsed_minutes, 60.0)
        self.assertTrue(55.251 < tracking.latitude < 55.427)  # между точками 55 и 75 минутами

    def test_after_arrival_vehicle_is_free_again_at_destination(self):
        self.system.dispatch(ALLOWED_VIN, "R-001")
        self.clock.advance(13)  # 130 минут > 95 минут плана
        tracking = self.system.get_tracking(ALLOWED_VIN)
        self.assertEqual(tracking.status, "not_on_route")
        self.assertIsNone(tracking.route_id)
        self.assertAlmostEqual(tracking.latitude, 55.1028)  # последнее известное место — пункт назначения
        self.system.dispatch(ALLOWED_VIN, "R-002")          # и его снова можно отправить

    def test_delay_shifts_position_and_marks_status(self):
        self.system.dispatch(DELAYED_VIN, "R-002")
        self.clock.advance(6)  # 60 минут минус 25 минут отставания
        tracking = self.system.get_tracking(DELAYED_VIN)
        self.assertEqual(tracking.status, "delayed")
        self.assertEqual(tracking.elapsed_minutes, 35.0)

    def test_vehicle_in_transit_cannot_be_dispatched_again(self):
        self.system.dispatch(ALLOWED_VIN, "R-001")
        with self.assertRaises(ExternalSystemError):
            self.system.dispatch(ALLOWED_VIN, "R-002")

    def test_unknown_vehicle_and_route(self):
        self.assertIsNone(self.system.get_tracking("UNKNOWN0000000000"))
        with self.assertRaises(ExternalSystemError):
            self.system.dispatch("UNKNOWN0000000000", "R-001")
        with self.assertRaises(ExternalSystemError):
            self.system.dispatch(ALLOWED_VIN, "R-404")

    def test_broken_seed_file_is_explicit(self):
        bad_dir = tmp_dir() / "bad"
        bad_dir.mkdir()
        (bad_dir / "vehicles.json").write_text("{not json", encoding="utf-8")
        (bad_dir / "routes.json").write_text("[]", encoding="utf-8")
        system = MockExternalSystem(bad_dir, tmp_dir())
        with self.assertRaises(ExternalSystemError) as ctx:
            system.get_vehicle(ALLOWED_VIN)
        self.assertIn("невалидный JSON", str(ctx.exception))
        self.assertEqual(system.health()["status"], "error")


if __name__ == "__main__":
    unittest.main()
