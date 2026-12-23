"""Explicitly initialize missing application database tables."""

import argparse
import json

from backend.app.database import create_database_engine, initialize_database


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-url", help="Override DATABASE_URL for this initialization")
    args = parser.parse_args()

    engine = create_database_engine(args.database_url)
    try:
        registered_tables = initialize_database(engine)
        print(json.dumps({"initialized_tables": registered_tables}, indent=2))
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
