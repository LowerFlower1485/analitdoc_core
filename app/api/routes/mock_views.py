"""Тестовые эндпоинты: просмотр данных мока внешней системы (состояние ТС, маршруты, отправки). Только для разработки."""
from fastapi import APIRouter, Depends

from app.api.deps import get_services
from app.services.container import Services

router = APIRouter(prefix="/api/mock", tags=["mock"])


@router.get("/state")
def mock_state(services: Services = Depends(get_services)):
    return services.external.dump_state()


@router.get("/vehicles")
def mock_vehicles(services: Services = Depends(get_services)):
    return services.external.dump_state()["vehicles"]


@router.get("/routes")
def mock_routes(services: Services = Depends(get_services)):
    return services.external.dump_state()["routes"]


@router.get("/dispatches")
def mock_dispatches(services: Services = Depends(get_services)):
    return services.external.dump_state()["dispatches"]
