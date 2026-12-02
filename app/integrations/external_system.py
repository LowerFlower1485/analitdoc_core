"""Протокол внешней системы учёта ТС: состояние ТС и ТО, маршруты, отправка, отслеживание.

Приложение не хранит эти данные само, а запрашивает их через ExternalSystem."""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Protocol, Tuple


class ExternalSystemError(Exception):
    """Внешняя система недоступна или отказала в операции."""


@dataclass(frozen=True)
class VehicleState:
    vin: str
    name: Optional[str]
    vehicle_type: Optional[str]
    pretrip_passed: bool
    pretrip_reason: Optional[str]
    maintenance_status: str  # ok | due_soon | overdue
    last_service_date: Optional[str]
    next_due_date: Optional[str]


@dataclass(frozen=True)
class Place:
    name: str
    latitude: float
    longitude: float


@dataclass(frozen=True)
class RoutePoint:
    latitude: float
    longitude: float
    elapsed_minutes: float


@dataclass(frozen=True)
class Route:
    id: str
    name: str
    start: Place
    destination: Place
    planned_minutes: float
    points: Tuple[RoutePoint, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class DispatchReceipt:
    external_id: str
    vin: str
    route_id: str
    dispatched_at: datetime


@dataclass(frozen=True)
class Tracking:
    vin: str
    status: str  # not_on_route | on_time | delayed
    route_id: Optional[str]
    latitude: Optional[float]
    longitude: Optional[float]
    elapsed_minutes: Optional[float]


class ExternalSystem(Protocol):
    def health(self) -> Dict[str, Any]: ...
    def get_vehicle(self, vin: str) -> Optional[VehicleState]: ...
    def list_routes(self) -> List[Route]: ...
    def get_route(self, route_id: str) -> Optional[Route]: ...
    def dispatch(self, vin: str, route_id: str) -> DispatchReceipt: ...
    def get_tracking(self, vin: str) -> Optional[Tracking]: ...
    def list_tracking(self) -> List[Tracking]: ...
    def dump_state(self) -> Dict[str, Any]: ...
