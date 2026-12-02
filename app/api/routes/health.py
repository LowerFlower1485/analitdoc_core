from fastapi import APIRouter, Depends

from app.api.deps import get_services
from app.services.container import Services

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
def health(services: Services = Depends(get_services)):
    """Состояние компонентов. Статус ok, если всё готово; иначе degraded, с подробностями по каждому компоненту."""
    return services.health.report()
