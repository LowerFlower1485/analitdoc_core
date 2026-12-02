"""Мок внешней системы. Исходные данные — в data/mock/*.json, состояние отправок — в storage/mock_state.

Имитирует систему, которая хранит состояние ТС (предрейсовая проверка, ТО), список маршрутов и факт отправки.
Положение ТС на маршруте вычисляется по времени, прошедшему с момента отправки, с масштабом времени.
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
        time_scale: float = 10.0,
        delay_threshold_minutes: float = 10.0,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ):
        self.data_dir = data_dir
        self.state_file = state_dir / "dispatches.json"
        self.time_scale = time_scale
        self.delay_threshold = delay_threshold_minutes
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
        raw = self._read_json("vehicles.json", {}).get(vin)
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
    def _latest_dispatch(self, vin: str) -> Optional[Dict[str, Any]]:
        mine = [d for d in self._read_dispatches() if d["vin"] == vin]
        return mine[-1] if mine else None

    def get_tracking(self, vin: str) -> Optional[Tracking]:
        if self._raw_vehicle(vin) is None:
            return None
        dispatch = self._latest_dispatch(vin)
        if dispatch is None:
            return Tracking(vin, "not_on_route", None, None, None, None)

        route = self.get_route(dispatch["route_id"])
        if route is None:
            raise ExternalSystemError(f"Маршрут {dispatch['route_id']} отсутствует в справочнике внешней системы.")

        now = self.clock()
        started = datetime.fromisoformat(dispatch["dispatched_at"])
        simulated = (now - started).total_seconds() * self.time_scale  # минут рейса за реальную секунду
        delay = float(dispatch.get("delay_minutes", 0))
        progress = max(0.0, simulated - delay)  # отставание сдвигает ТС назад по маршруту

        if progress >= route.planned_minutes:
            # Рейс завершён: ТС свободно (можно отправлять снова), последнее известное место — пункт назначения.
            return Tracking(vin, "not_on_route", None, route.destination.latitude,
                            route.destination.longitude, None)
        lat, lon = self._position(route.points, progress)
        status = "delayed" if delay >= self.delay_threshold else "on_time"
        return Tracking(vin, status, route.id, lat, lon, round(progress, 1))

    @staticmethod
    def _position(points: tuple, t: float) -> tuple:
        for a, b in zip(points, points[1:]):
            if a.elapsed_minutes <= t <= b.elapsed_minutes:
                span = (b.elapsed_minutes - a.elapsed_minutes) or 1.0
                k = (t - a.elapsed_minutes) / span
                return (a.latitude + (b.latitude - a.latitude) * k,
                        a.longitude + (b.longitude - a.longitude) * k)
        return (points[-1].latitude, points[-1].longitude)

    # ------------------------------------------------------------- dispatch
    def dispatch(self, vin: str, route_id: str) -> DispatchReceipt:
        with self._lock:
            raw = self._raw_vehicle(vin)
            if raw is None:
                raise ExternalSystemError(f"ТС {vin} не зарегистрировано во внешней системе.")
            if self.get_route(route_id) is None:
                raise ExternalSystemError(f"Маршрут {route_id} не найден во внешней системе.")
            tracking = self.get_tracking(vin)
            if tracking is not None and tracking.status in ("on_time", "delayed"):
                raise ExternalSystemError(f"ТС {vin} уже находится в рейсе по маршруту {tracking.route_id}.")

            now = self.clock()
            receipt_id = f"EXT-{uuid.uuid4().hex[:8].upper()}"
            records = self._read_dispatches()
            records.append({
                "external_id": receipt_id,
                "vin": vin,
                "route_id": route_id,
                "dispatched_at": now.isoformat(),
                "delay_minutes": raw.get("delay_minutes", 0),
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
