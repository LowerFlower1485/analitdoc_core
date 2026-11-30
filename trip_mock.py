ADMISSIONS = {
    "XTA217030G0123456": {"allowed": True, "trip_id": "demo-001"},
    "Z8T4C1FS0N1234567": {"allowed": False, "reason": "Предрейсовая проверка не пройдена."},
}

WAYBILLS = {
    "demo-001": {
        "trip_id": "demo-001",
        "number": "ПЛ-001",
        "start": {"name": "Москва", "latitude": 55.7558, "longitude": 37.6176},
        "destination": {"name": "Коломна", "latitude": 55.1028, "longitude": 38.7533},
    },
}

POSITIONS = {
    "demo-001": [
        {"latitude": 55.7558, "longitude": 37.6176, "elapsed_minutes": 0},
        {"latitude": 55.6900, "longitude": 37.8040, "elapsed_minutes": 15},
        {"latitude": 55.5240, "longitude": 38.0200, "elapsed_minutes": 35},
        {"latitude": 55.4270, "longitude": 38.2630, "elapsed_minutes": 55},
        {"latitude": 55.2510, "longitude": 38.5200, "elapsed_minutes": 75},
        {"latitude": 55.1028, "longitude": 38.7533, "elapsed_minutes": 95},
    ],
}


def check_admission(vin):
    if not vin:
        return {"allowed": False, "reason": "Для проверки допуска нужен VIN."}
    return ADMISSIONS.get(vin, {"allowed": False, "reason": "VIN отсутствует в тестовом справочнике."})


def get_waybill(trip_id):
    return WAYBILLS[trip_id]


def get_position(trip_id, offset):
    points = POSITIONS[trip_id]
    # Смещение задаёт клиент, поэтому повтор запроса возвращает ту же точку.
    return {
        "position": points[offset] if offset < len(points) else None,
        "next_offset": min(offset + 1, len(points)),
        "complete": offset + 1 >= len(points),
    }
