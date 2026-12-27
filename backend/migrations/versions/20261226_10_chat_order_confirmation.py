"""Bind chat order approval to private Commerce confirmations.

Revision ID: 20261226_10
Revises: 20261226_09
Create Date: 2026-12-27
"""

import sqlalchemy as sa
from alembic import op


revision = "20261226_10"
down_revision = "20261226_09"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("conversation_sessions") as batch:
        batch.add_column(sa.Column("pending_order_confirmation_id", sa.Uuid(), nullable=True))
        batch.add_column(
            sa.Column("pending_order_high_value_ack", sa.Boolean(), nullable=False, server_default=sa.false())
        )
        batch.create_foreign_key(
            "fk_conversation_sessions_pending_order_confirmation",
            "order_confirmations",
            ["pending_order_confirmation_id"],
            ["id"],
            ondelete="SET NULL",
        )
        batch.create_unique_constraint(
            "uq_conversation_sessions_pending_order_confirmation_id",
            ["pending_order_confirmation_id"],
        )

    with op.batch_alter_table("orders") as batch:
        batch.add_column(sa.Column("confirmation_id", sa.Uuid(), nullable=True))
        batch.create_foreign_key(
            "fk_orders_confirmation_id_order_confirmations",
            "order_confirmations",
            ["confirmation_id"],
            ["id"],
            ondelete="RESTRICT",
        )
        batch.create_unique_constraint("uq_orders_confirmation_id", ["confirmation_id"])


def downgrade() -> None:
    bind = op.get_bind()
    used_confirmation_links = bind.execute(sa.text(
        "SELECT EXISTS (SELECT 1 FROM orders WHERE confirmation_id IS NOT NULL) "
        "OR EXISTS (SELECT 1 FROM conversation_sessions "
        "WHERE pending_order_confirmation_id IS NOT NULL)"
    )).scalar_one()
    if used_confirmation_links:
        raise RuntimeError(
            "Cannot downgrade chat order confirmations while placement recovery links are in use."
        )

    with op.batch_alter_table("orders") as batch:
        batch.drop_constraint("uq_orders_confirmation_id", type_="unique")
        batch.drop_constraint("fk_orders_confirmation_id_order_confirmations", type_="foreignkey")
        batch.drop_column("confirmation_id")

    with op.batch_alter_table("conversation_sessions") as batch:
        batch.drop_constraint("uq_conversation_sessions_pending_order_confirmation_id", type_="unique")
        batch.drop_constraint("fk_conversation_sessions_pending_order_confirmation", type_="foreignkey")
        batch.drop_column("pending_order_high_value_ack")
        batch.drop_column("pending_order_confirmation_id")
