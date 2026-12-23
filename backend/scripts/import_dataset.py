"""Idempotently import the provided restaurant and dish JSON catalog."""

import argparse
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.database import create_database_engine, create_session_factory, initialize_database
from backend.app.models import Dish, Restaurant

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_DIR = REPOSITORY_ROOT / "twiggy_genie_v1"


def _read_json(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as source:
        payload = json.load(source)
    if not isinstance(payload, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return payload


def _decimal(value: int | float | str) -> Decimal:
    """Convert JSON numbers through their textual form to avoid float artifacts."""
    return Decimal(str(value))


def import_catalog(session: Session, dataset_dir: Path = DEFAULT_DATASET_DIR) -> dict[str, int]:
    """Merge source catalog rows by their preserved IDs and return verification counts."""
    restaurants_data = _read_json(dataset_dir / "restaurants.json")
    dishes_data = _read_json(dataset_dir / "dishes.json")
    initialize_database(session.get_bind())

    for row in restaurants_data:
        session.merge(
            Restaurant(
                id=row["id"], name=row["name"], city=row["city"], cuisine=row["cuisine"],
                description=row["description"], lat=_decimal(row["lat"]), lng=_decimal(row["lng"]),
                rating=_decimal(row["rating"]), open_hours=row["open_hours"],
                is_open=row["is_open"], price_band=row["price_band"],
            )
        )
    session.flush()

    for row in dishes_data:
        session.merge(
            Dish(
                id=row["id"], restaurant_id=row["restaurant_id"], name=row["name"],
                veg_type=row["veg_type"], jain_friendly=row["jain_friendly"],
                spice_level=row["spice_level"], allergens=row["allergens"],
                price=_decimal(row["price"]), prep_minutes=row["prep_minutes"],
                rating=_decimal(row["rating"]),
            )
        )
    session.flush()

    restaurant_count = session.scalar(select(func.count()).select_from(Restaurant)) or 0
    dish_count = session.scalar(select(func.count()).select_from(Dish)) or 0
    unresolved_count = session.scalar(
        select(func.count()).select_from(Dish).outerjoin(Restaurant).where(Restaurant.id.is_(None))
    ) or 0
    return {
        "source_restaurants": len(restaurants_data),
        "source_dishes": len(dishes_data),
        "restaurants": restaurant_count,
        "dishes": dish_count,
        "unresolved_dish_restaurants": unresolved_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-url", help="Override DATABASE_URL for this import only")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    args = parser.parse_args()

    engine = create_database_engine(args.database_url)
    factory = create_session_factory(engine)
    with factory.begin() as session:
        report = import_catalog(session, args.dataset_dir)
    print(json.dumps(report, indent=2, sort_keys=True))
    engine.dispose()


if __name__ == "__main__":
    main()
