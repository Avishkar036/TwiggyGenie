"""Expand order states for tracking and cancellation.

Revision ID: 20261224_01
Revises: 20261224_00
Create Date: 2026-12-24
"""

from alembic import op

revision = "20261224_01"
down_revision = "20261224_00"
branch_labels = None
depends_on = None

NEW_CONSTRAINT = (
    "status IN ('PLACED', 'ACCEPTED', 'PREPARING', 'OUT_FOR_DELIVERY', 'DELIVERED', 'CANCELLED')"
)
OLD_CONSTRAINT = "status IN ('draft', 'pending', 'confirmed', 'cancelled')"


def upgrade() -> None:
    with op.batch_alter_table("orders") as batch_op:
        batch_op.drop_constraint(op.f("ck_orders_status_allowed"), type_="check")
    op.execute(
        "UPDATE orders SET status = CASE "
        "WHEN status IN ('draft', 'pending') THEN 'PLACED' "
        "WHEN status = 'confirmed' THEN 'ACCEPTED' "
        "WHEN status = 'cancelled' THEN 'CANCELLED' ELSE status END"
    )
    with op.batch_alter_table("orders") as batch_op:
        batch_op.create_check_constraint("status_allowed", NEW_CONSTRAINT)


def downgrade() -> None:
    with op.batch_alter_table("orders") as batch_op:
        batch_op.drop_constraint(op.f("ck_orders_status_allowed"), type_="check")
    op.execute(
        "UPDATE orders SET status = CASE "
        "WHEN status = 'PLACED' THEN 'pending' "
        "WHEN status IN ('ACCEPTED', 'PREPARING', 'OUT_FOR_DELIVERY', 'DELIVERED') THEN 'confirmed' "
        "WHEN status = 'CANCELLED' THEN 'cancelled' ELSE status END"
    )
    with op.batch_alter_table("orders") as batch_op:
        batch_op.create_check_constraint("status_allowed", OLD_CONSTRAINT)
