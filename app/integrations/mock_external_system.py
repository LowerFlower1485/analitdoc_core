"""Мок внешней системы. Исходные данные — в data/mock/*.json, состояние отправок — в storage/mock_state.

Состояние ТС, включая положение на маршруте, задаётся в vehicles.json.
Принятые запросы на отправку записываются отдельно.
"""
import json
import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .external_system import DispatchReceipt, ExternalSystemError, Place, Route, RoutePoint, Tracking, VehicleState

logger = logging.getLogger("MockExternalSystem")


class MockExternalSystem:
    def __init__(
        self,
        data_dir: Path,
        state_dir: Path,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ):
        self.data_dir = data_dir
        self.state_file = state_dir / "dispatches.json"
        self.clock = clock
        self._lock = threading.RLock()
        state_dir.mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------- file access
    def _read_json(self, name: str, default: Any) -> Any:
        path = self.data_dir / name
        try:
            with path.open(encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError as e:
            raise ExternalSystemError(f"Файл мока не найден: {path}") from e
        except json.JSONDecodeError as e:
            raise ExternalSystemError(f"Файл мока повреждён (невалидный JSON): {path}") from e

    def _read_dispatches(self) -> List[Dict[str, Any]]:
        if not self.state_file.exists():
            return []
        return json.loads(self.state_file.read_text(encoding="utf-8"))

    def _write_dispatches(self, records: List[Dict[str, Any]]) -> None:
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_file)  # атомарная замена, чтобы не испортить файл при сбое

    # ----------------------------------------------------------------- reads
    def health(self) -> Dict[str, Any]:
        try:
            vehicles = self._read_json("vehicles.json", {})
            routes = self._read_json("routes.json", [])
        except ExternalSystemError as e:
            return {"status": "error", "detail": str(e)}
        return {"status": "ok", "vehicles": len(vehicles), "routes": len(routes)}

    def get_vehicle(self, vin: str) -> Optional[VehicleState]:
        raw = self._raw_vehicle(vin)
        if raw is None:
            return None
        check = raw["pretrip_check"]
        maintenance = raw["maintenance"]
        return VehicleState(
            vin=vin,
            name=raw.get("name"),
            vehicle_type=raw.get("vehicle_type"),
            pretrip_passed=bool(check["passed"]),
            pretrip_reason=check.get("reason"),
            maintenance_status=maintenance["status"],
            last_service_date=maintenance.get("last_service_date"),
            next_due_date=maintenance.get("next_due_date"),
        )

    def _route_from_raw(self, raw: Dict[str, Any]) -> Route:
        return Route(
            id=raw["id"],
            name=raw["name"],
            start=Place(**raw["start"]),
            destination=Place(**raw["destination"]),
            planned_minutes=float(raw["planned_minutes"]),
            points=tuple(RoutePoint(**p) for p in raw["points"]),
        )

    def list_routes(self) -> List[Route]:
        return [self._route_from_raw(r) for r in self._read_json("routes.json", [])]

    def get_route(self, route_id: str) -> Optional[Route]:
        return next((r for r in self.list_routes() if r.id == route_id), None)

    def _raw_vehicle(self, vin: str) -> Optional[Dict[str, Any]]:
        return self._read_json("vehicles.json", {}).get(vin)

    # ------------------------------------------------------------- tracking
    def get_tracking(self, vin: str) -> Optional[Tracking]:
        raw = self._raw_vehicle(vin)
        if raw is None:
            return None
        return self._tracking_from_raw(vin, raw)

    def list_tracking(self) -> List[Tracking]:
        vehicles = self._read_json("vehicles.json", {})
        return [self._tracking_from_raw(vin, raw) for vin, raw in vehicles.items()]

    @staticmethod
    def _tracking_from_raw(vin: str, raw: Dict[str, Any]) -> Tracking:
        tracking = raw.get("tracking") or {}
        location = tracking.get("location") or {}
        return Tracking(
            vin=vin,
            status=tracking.get("status") or "not_on_route",
            route_id=tracking.get("route_id"),
            latitude=location.get("latitude"),
            longitude=location.get("longitude"),
            elapsed_minutes=tracking.get("elapsed_minutes"),
        )

    # ------------------------------------------------------------- dispatch
    def dispatch(self, vin: str, route_id: str) -> DispatchReceipt:
        with self._lock:
            tracking = self.get_tracking(vin)
            if tracking is None:
                raise ExternalSystemError(f"ТС {vin} не зарегистрировано во внешней системе.")
            if self.get_route(route_id) is None:
                raise ExternalSystemError(f"Маршрут {route_id} не найден во внешней системе.")
            if tracking.status in ("on_time", "delayed"):
                raise ExternalSystemError(f"ТС {vin} уже находится в рейсе по маршруту {tracking.route_id}.")

            now = self.clock()
            receipt_id = f"EXT-{uuid.uuid4().hex[:8].upper()}"
            records = self._read_dispatches()
            records.append({
                "external_id": receipt_id,
                "vin": vin,
                "route_id": route_id,
                "dispatched_at": now.isoformat(),
            })
            self._write_dispatches(records)
            logger.info(f"Внешняя система: ТС {vin} отправлено на маршрут {route_id} ({receipt_id}).")
            return DispatchReceipt(receipt_id, vin, route_id, now)

    def dump_state(self) -> Dict[str, Any]:
        return {
            "vehicles": self._read_json("vehicles.json", {}),
            "routes": self._read_json("routes.json", []),
            "dispatches": self._read_dispatches(),
        }
