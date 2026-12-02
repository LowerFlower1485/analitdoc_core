from typing import Optional

from fastapi import APIRouter, Depends, Query, status

from app.api.deps import get_services
from app.api.schemas import DispatchRequest, DocumentType
from app.services.container import Services

router = APIRouter(prefix="/api/vehicles", tags=["vehicles"])


@router.get("/search")
def search(
    q: Optional[str] = Query(None, description="Свободный текст: VIN, госномер, часть владельца или модели"),
    vin: Optional[str] = None,
    plate_number: Optional[str] = None,
    owner_name: Optional[str] = None,
    document_type: Optional[DocumentType] = None,
    limit: int = Query(20, ge=1, le=100),
    services: Services = Depends(get_services),
):
    """Поиск ТС по документам. Результат сгруппирован по VIN."""
    return services.vehicles.search(q=q, vin=vin, plate_number=plate_number, owner_name=owner_name,
                                    document_type=document_type, limit=limit)


@router.get("/on-route")
def get_vehicles_on_route(services: Services = Depends(get_services)):
    """Статусы всех ТС, которые находятся на маршруте."""
    return services.vehicles.on_route()


@router.get("/{vin}")
def get_vehicle(vin: str, services: Services = Depends(get_services)):
    """Базовая информация о ТС по его документам."""
    return services.vehicles.summary(vin)


@router.get("/{vin}/documents")
def get_vehicle_documents(vin: str, services: Services = Depends(get_services)):
    """Все сохранённые документы ТС (ПТС, СТС, ЭПТС) с полями для просмотра."""
    return services.vehicles.documents(vin)


@router.get("/{vin}/status")
def get_vehicle_status(vin: str, services: Services = Depends(get_services)):
    """Статус на маршруте (не в пути / успевает / задерживается) и местоположение из внешней системы."""
    return services.vehicles.status(vin)


@router.get("/{vin}/routes")
def get_vehicle_routes(vin: str, services: Services = Depends(get_services)):
    """Допуск ТС и маршруты из внешней системы."""
    return services.vehicles.routes(vin)


@router.get("/{vin}/dispatches")
def get_vehicle_dispatches(vin: str, services: Services = Depends(get_services)):
    """Журнал отправок ТС в этом приложении."""
    return services.vehicles.dispatch_log(vin)


@router.post("/{vin}/dispatches", status_code=status.HTTP_201_CREATED)
def dispatch_vehicle(vin: str, body: DispatchRequest, services: Services = Depends(get_services)):
    """Отправляет ТС на маршрут. Повторная отправка на тот же маршрут запрещена (409)."""
    return services.vehicles.dispatch(vin, body.route_id)
