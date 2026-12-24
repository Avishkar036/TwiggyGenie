"""Set the order status server default to PLACED.

Revision ID: 20261224_02
Revises: 20261224_01
Create Date: 2026-12-24
"""

import sqlalchemy as sa
from alembic import op

revision = "20261224_02"
down_revision = "20261224_01"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("orders") as batch_op:
        batch_op.alter_column(
            "status",
            existing_type=sa.String(length=20),
            existing_nullable=False,
            existing_server_default="draft",
            server_default="PLACED",
        )


def downgrade() -> None:
    with op.batch_alter_table("orders") as batch_op:
        batch_op.alter_column(
            "status",
            existing_type=sa.String(length=20),
            existing_nullable=False,
            existing_server_default="PLACED",
            server_default="draft",
        )
