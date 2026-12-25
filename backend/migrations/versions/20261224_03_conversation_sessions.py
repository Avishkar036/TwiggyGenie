"""Add server-owned conversation sessions.

Revision ID: 20261224_03
Revises: 20261224_02
Create Date: 2026-12-24
"""

import sqlalchemy as sa
from alembic import op


revision = "20261224_03"
down_revision = "20261224_02"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "conversation_sessions",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("user_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("conversation_state", sa.JSON(), nullable=False),
        sa.Column("version", sa.Integer(), server_default=sa.text("1"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("version >= 1", name=op.f("ck_conversation_sessions_version_positive")),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE",
                                name=op.f("fk_conversation_sessions_user_id_users")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_conversation_sessions")),
    )
    op.create_index(
        op.f("ix_conversation_sessions_user_updated_at"),
        "conversation_sessions",
        ["user_id", "updated_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_conversation_sessions_user_updated_at"), table_name="conversation_sessions")
    op.drop_table("conversation_sessions")
