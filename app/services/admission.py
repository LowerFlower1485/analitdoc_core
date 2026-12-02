"""Правила допуска ТС к отправке на маршрут. Чистые функции: состояние приходит из внешней системы."""
from dataclasses import dataclass, field
from typing import List, Optional

from app.integrations.external_system import Tracking, VehicleState


@dataclass(frozen=True)
class Eligibility:
    allowed: bool
    reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"allowed": self.allowed, "reasons": self.reasons, "warnings": self.warnings}


def evaluate(vehicle: Optional[VehicleState], tracking: Optional[Tracking]) -> Eligibility:
    if vehicle is None:
        return Eligibility(False, ["ТС не найдено во внешней системе."])

    reasons: List[str] = []
    warnings: List[str] = []
    if not vehicle.pretrip_passed:
        reasons.append(vehicle.pretrip_reason or "Предрейсовая проверка не пройдена.")
    if vehicle.maintenance_status == "overdue":
        reasons.append(f"Истёк срок ТО (плановая дата: {vehicle.next_due_date}).")
    elif vehicle.maintenance_status == "due_soon":
        warnings.append(f"Срок ТО заканчивается {vehicle.next_due_date}.")
    if tracking is not None and tracking.status in ("on_time", "delayed"):
        reasons.append(f"ТС уже находится в рейсе по маршруту {tracking.route_id}.")
    return Eligibility(allowed=not reasons, reasons=reasons, warnings=warnings)
