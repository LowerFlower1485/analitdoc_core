import unittest

from app.config import ROOT
from app.integrations.external_system import ExternalSystemError
from app.integrations.mock_external_system import MockExternalSystem
from tests.support import ALLOWED_VIN, DELAYED_VIN, ON_TIME_VIN, FakeClock, tmp_dir


class MockExternalSystemTest(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.system = MockExternalSystem(ROOT / "data" / "mock", tmp_dir() / "state",
                                         clock=self.clock)

    def test_dispatch_does_not_change_tracking(self):
        before = self.system.get_tracking(ALLOWED_VIN)
        self.assertEqual(before.status, "not_on_route")
        self.system.dispatch(ALLOWED_VIN, "R-001")
        self.assertEqual(self.system.get_tracking(ALLOWED_VIN), before)

    def test_tracking_is_static_and_independent_of_dispatch_file(self):
        for vin, status, route_id, latitude, longitude, minutes in (
            (ON_TIME_VIN, "on_time", "R-001", 55.5240, 38.0200, 35),
            (DELAYED_VIN, "delayed", "R-002", 55.5000, 37.5500, 40),
        ):
            with self.subTest(vin=vin):
                tracking = self.system.get_tracking(vin)
                self.assertEqual(tracking.status, status)
                self.assertEqual(tracking.route_id, route_id)
                self.assertEqual((tracking.latitude, tracking.longitude), (latitude, longitude))
                self.assertEqual(tracking.elapsed_minutes, minutes)
                self.clock.advance(3600)
                self.system.state_file.write_text("invalid JSON", encoding="utf-8")
                self.assertEqual(self.system.get_tracking(vin), tracking)

    def test_vehicle_in_transit_cannot_be_dispatched_again(self):
        with self.assertRaises(ExternalSystemError):
            self.system.dispatch(ON_TIME_VIN, "R-002")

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
