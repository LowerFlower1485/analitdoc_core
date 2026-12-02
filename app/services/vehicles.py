"""Работа с ТС: документы, статус на маршруте, маршруты с допуском и отправка на маршрут.

Состояние ТС, ТО, маршруты и факт отправки живут во внешней системе (сейчас — мок).
Здесь хранится только журнал отправок, чтобы не отправить ТС на один маршрут дважды.
"""
import logging
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, TypeVar

from app.errors import BadGateway, Conflict, NotEligible, NotFound
from app.integrations.external_system import ExternalSystemError, ExternalSystem, Route, Tracking, VehicleState
from app.services.admission import evaluate
from app.services.search import SearchService
from app.services.vehicle_info import TYPE_ORDER, public_document, summarize
from app.storage.dispatches import DispatchConflictError, DispatchRepository
from app.storage.documents import DocumentRepository, StoredDocument

logger = logging.getLogger("VehicleService")
T = TypeVar("T")

STATUS_LABELS = {
    "not_on_route": "Не в пути",
    "on_time": "В пути, успевает",
    "delayed": "В пути, задерживается",
}


class VehicleService:
    def __init__(self, docs: DocumentRepository, dispatches: DispatchRepository, external: ExternalSystem,
                 search: SearchService, clock: Callable[[], datetime]):
        self.docs = docs
        self.dispatches = dispatches
        self.external = external
        self.search_service = search
        self.clock = clock

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _external_call(fn: Callable[..., T], *args) -> T:
        try:
            return fn(*args)
        except ExternalSystemError as e:
            raise BadGateway(f"Внешняя система отказала: {e}") from e

    def _docs_for_vin(self, vin: str):
        docs = [d for d in self.docs.list_all() if d.vin == vin]
        return sorted(docs, key=lambda d: TYPE_ORDER.get(d.document_type, 9))

    @staticmethod
    def _vehicle_public(vehicle: VehicleState) -> Dict[str, Any]:
        return {
            "vin": vehicle.vin,
            "name": vehicle.name,
            "vehicle_type": vehicle.vehicle_type,
            "pretrip_passed": vehicle.pretrip_passed,
            "maintenance_status": vehicle.maintenance_status,
            "next_due_date": vehicle.next_due_date,
        }

    @staticmethod
    def _route_public(route: Route, already_sent: bool) -> Dict[str, Any]:
        return {
            "id": route.id,
            "name": route.name,
            "start": {"name": route.start.name, "latitude": route.start.latitude, "longitude": route.start.longitude},
            "destination": {"name": route.destination.name, "latitude": route.destination.latitude,
                            "longitude": route.destination.longitude},
            "planned_minutes": route.planned_minutes,
            "points": [{"latitude": p.latitude, "longitude": p.longitude, "elapsed_minutes": p.elapsed_minutes}
                       for p in route.points],
            "already_sent": already_sent,
        }

    # --------------------------------------------------------------- search
    def search(self, **kwargs) -> Dict[str, Any]:
        return self.search_service.search(**kwargs)

    def summary(self, vin: str) -> Dict[str, Any]:
        docs = self._docs_for_vin(vin)
        if not docs:
            raise NotFound(f"Документы для ТС с VIN {vin} не найдены.")
        return summarize(vin, docs)

    def documents(self, vin: str) -> List[Dict[str, Any]]:
        docs = self._docs_for_vin(vin)
        if not docs:
            raise NotFound(f"Документы для ТС с VIN {vin} не найдены.")
        return [public_document(d) for d in docs]

    # --------------------------------------------------------------- status
    def status(self, vin: str) -> Dict[str, Any]:
        tracking: Optional[Tracking] = self._external_call(self.external.get_tracking, vin)
        if tracking is None:
            raise NotFound(f"ТС с VIN {vin} не найдено во внешней системе.")
        docs = self._docs_for_vin(vin)
        return self._status_public(tracking, docs, self.clock().isoformat())

    def on_route(self) -> List[Dict[str, Any]]:
        active = [
            tracking for tracking in self._external_call(self.external.list_tracking)
            if tracking.route_id and tracking.status != "not_on_route"
        ]
        if not active:
            return []
        docs_by_vin: Dict[str, List[StoredDocument]] = {tracking.vin: [] for tracking in active}
        for doc in self.docs.list_all():
            if doc.vin in docs_by_vin:
                docs_by_vin[doc.vin].append(doc)
        checked_at = self.clock().isoformat()
        return [self._status_public(tracking, docs_by_vin[tracking.vin], checked_at) for tracking in active]

    @staticmethod
    def _status_public(tracking: Tracking, docs: List[StoredDocument], checked_at: str) -> Dict[str, Any]:
        return {
            "vin": tracking.vin,
            "vehicle": summarize(tracking.vin, docs) if docs else None,
            "status": tracking.status,
            "status_label": STATUS_LABELS[tracking.status],
            "route_id": tracking.route_id,
            "location": (
                {"latitude": tracking.latitude, "longitude": tracking.longitude}
                if tracking.latitude is not None else None
            ),
            "elapsed_minutes": tracking.elapsed_minutes,
            "checked_at": checked_at,
        }

    # --------------------------------------------------------------- routes
    def routes(self, vin: str) -> Dict[str, Any]:
        vehicle = self._external_call(self.external.get_vehicle, vin)
        tracking = self._external_call(self.external.get_tracking, vin)
        routes = self._external_call(self.external.list_routes)
        eligibility = evaluate(vehicle, tracking)
        sent = self.dispatches.active_route_ids(vin)
        return {
            "vin": vin,
            "vehicle": self._vehicle_public(vehicle) if vehicle else None,
            "eligibility": eligibility.to_dict(),
            "routes": [self._route_public(r, already_sent=r.id in sent) for r in routes],
        }

    def dispatch(self, vin: str, route_id: str) -> Dict[str, Any]:
        vehicle = self._external_call(self.external.get_vehicle, vin)
        tracking = self._external_call(self.external.get_tracking, vin)
        route = self._external_call(self.external.get_route, route_id)
        if route is None:
            raise NotFound(f"Маршрут {route_id} не найден.")

        if route_id in self.dispatches.active_route_ids(vin):
            raise Conflict(f"ТС {vin} уже отправлено на маршрут {route_id}.")
        eligibility = evaluate(vehicle, tracking)
        if not eligibility.allowed:
            raise NotEligible("ТС нельзя отправить на маршрут.", details={"reasons": eligibility.reasons})

        now = self.clock()
        try:
            local_id = self.dispatches.reserve(vin, route_id, now)
        except DispatchConflictError as e:  # гонка двух запросов: уникальный индекс победит
            raise Conflict(str(e)) from e

        try:
            receipt = self.external.dispatch(vin, route_id)
        except ExternalSystemError as e:
            self.dispatches.mark_failed(local_id, str(e), now)
            raise BadGateway(f"Внешняя система отказала в отправке: {e}") from e

        self.dispatches.mark_sent(local_id, receipt.external_id, now)
        logger.info(f"ТС {vin} отправлено на маршрут {route_id} (внешняя система: {receipt.external_id}).")
        return {
            "dispatch_id": local_id,
            "vin": vin,
            "route_id": route_id,
            "status": "sent",
            "external_dispatch_id": receipt.external_id,
            "dispatched_at": receipt.dispatched_at.isoformat(),
            "warnings": eligibility.warnings,
        }

    def dispatch_log(self, vin: str) -> List[Dict[str, Any]]:
        return [
            {"dispatch_id": r.id, "route_id": r.route_id, "status": r.status,
             "external_dispatch_id": r.external_dispatch_id, "error": r.error,
             "created_at": r.created_at, "updated_at": r.updated_at}
            for r in self.dispatches.list_for_vin(vin)
        ]
