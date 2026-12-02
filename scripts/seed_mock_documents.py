"""Импортирует по одному СТС на ТС из мока в существующую базу AnalitDoc."""
import argparse
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.errors import AppError, Conflict  # noqa: E402
from app.services.container import Services, build_services  # noqa: E402
from core import normalize_vin  # noqa: E402


SEED_FIELDS_PATH = ROOT / "data" / "seed" / "sts_fields.json"


def seed_mock_documents(services: Services) -> tuple[int, int]:
    path = services.settings.mock_data_dir / "vehicles.json"
    vehicles = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(vehicles, dict):
        raise ValueError(f"В {path} ожидается объект с VIN в качестве ключей.")
    seed_fields = json.loads(SEED_FIELDS_PATH.read_text(encoding="utf-8"))
    if not isinstance(seed_fields, dict):
        raise ValueError(f"В {SEED_FIELDS_PATH} ожидается объект с VIN в качестве ключей.")

    created = skipped = 0
    for vin, vehicle in vehicles.items():
        if not isinstance(vehicle, dict):
            raise ValueError(f"Некорректные данные ТС {vin} в {path}.")
        vin = normalize_vin(vin)
        extra_fields = seed_fields.get(vin, {})
        if not isinstance(extra_fields, dict):
            raise ValueError(f"Некорректные поля СТС для VIN {vin} в {SEED_FIELDS_PATH}.")
        # Стабильный ключ на VIN для уникального индекса сканов.
        seed_key = f"analitdoc:mock:vehicle:sts:{vin}"
        scan_hash = hashlib.sha256(seed_key.encode()).hexdigest()
        if services.documents.repo.find_id_by_scan(scan_hash):
            skipped += 1
            continue

        fields = {
            **extra_fields,
            "vin": vin,
            "vehicle_model": vehicle.get("name"),
            "vehicle_type": vehicle.get("vehicle_type"),
        }
        try:
            services.documents.confirm("СТС", fields, scan_hash, None, require_embedding=True)
        except Conflict:  # Другой импорт мог сохранить запись после проверки хеша.
            skipped += 1
        except AppError as exc:
            raise ValueError(f"ТС {vin}: {exc}") from exc
        else:
            created += 1
    return created, skipped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        settings = Settings.from_env()
        if not settings.db_path.is_file():
            raise FileNotFoundError(f"База AnalitDoc не найдена: {settings.db_path}")
        services = build_services(settings, migrate_db=False)
        try:
            created, skipped = seed_mock_documents(services)
        finally:
            services.close()
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f"Импорт прерван. {exc}", file=sys.stderr)
        return 1

    print(f"Добавлено СТС с эмбеддингами — {created}, уже загружено ранее — {skipped}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
