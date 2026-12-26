"""Store an optional validated delivery point on the authenticated profile.

Revision ID: 20261226_09
Revises: 20261225_08
"""

from alembic import op
import sqlalchemy as sa


revision = "20261226_09"
down_revision = "20261225_08"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("dietary_profiles", sa.Column("delivery_latitude", sa.Numeric(9, 6), nullable=True))
    op.add_column("dietary_profiles", sa.Column("delivery_longitude", sa.Numeric(9, 6), nullable=True))
    with op.batch_alter_table("dietary_profiles") as batch:
        batch.create_check_constraint(
            "delivery_location_pair",
            "(delivery_latitude IS NULL AND delivery_longitude IS NULL) OR "
            "(delivery_latitude IS NOT NULL AND delivery_longitude IS NOT NULL)",
        )
        batch.create_check_constraint(
            "delivery_latitude_range",
            "delivery_latitude IS NULL OR delivery_latitude BETWEEN -90 AND 90",
        )
        batch.create_check_constraint(
            "delivery_longitude_range",
            "delivery_longitude IS NULL OR delivery_longitude BETWEEN -180 AND 180",
        )


def downgrade() -> None:
    with op.batch_alter_table("dietary_profiles") as batch:
        batch.drop_constraint(op.f("ck_dietary_profiles_delivery_longitude_range"), type_="check")
        batch.drop_constraint(op.f("ck_dietary_profiles_delivery_latitude_range"), type_="check")
        batch.drop_constraint(op.f("ck_dietary_profiles_delivery_location_pair"), type_="check")
        batch.drop_column("delivery_longitude")
        batch.drop_column("delivery_latitude")
