"""Add the minimal chat-turn idempotency ledger.

Revision ID: 20261225_04
Revises: 20261224_03
Create Date: 2026-12-25
"""

import sqlalchemy as sa
from alembic import op


revision = "20261225_04"
down_revision = "20261224_03"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # SQLite and PostgreSQL both require the composite referenced columns to
    # have a unique key. Session IDs are already primary keys; including owner
    # here lets the turn FK enforce that its owner matches the session owner.
    op.create_index(
        "uq_conversation_sessions_id_user_id",
        "conversation_sessions",
        ["id", "user_id"],
        unique=True,
    )
    op.create_table(
        "conversation_turns",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("user_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("idempotency_key", sa.String(length=36), nullable=False),
        sa.Column("session_id", sa.Uuid(as_uuid=True), nullable=True),
        sa.Column("request_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=20), server_default="IN_PROGRESS", nullable=False),
        sa.Column("completed_response", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint(
            "status IN ('IN_PROGRESS', 'COMPLETED', 'UNCERTAIN')",
            name=op.f("ck_conversation_turns_status_allowed"),
        ),
        sa.CheckConstraint(
            "length(request_fingerprint) = 64",
            name=op.f("ck_conversation_turns_request_fingerprint_sha256_length"),
        ),
        sa.CheckConstraint(
            "(status = 'COMPLETED' AND completed_response IS NOT NULL AND session_id IS NOT NULL) OR "
            "(status IN ('IN_PROGRESS', 'UNCERTAIN') AND completed_response IS NULL)",
            name=op.f("ck_conversation_turns_status_response_consistency"),
        ),
        sa.ForeignKeyConstraint(
            ["session_id", "user_id"],
            ["conversation_sessions.id", "conversation_sessions.user_id"],
            ondelete="CASCADE",
            name=op.f("fk_conversation_turns_session_owner"),
        ),
        sa.ForeignKeyConstraint(
            ["user_id"], ["users.id"], ondelete="CASCADE",
            name=op.f("fk_conversation_turns_user_id_users"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_conversation_turns")),
        sa.UniqueConstraint("user_id", "idempotency_key", name="idempotency_key_per_user"),
    )
    op.create_index(
        op.f("ix_conversation_turns_user_created_at"),
        "conversation_turns",
        ["user_id", "created_at"],
        unique=False,
    )
    op.create_index(
        op.f("ix_conversation_turns_session_created_at"),
        "conversation_turns",
        ["session_id", "created_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_conversation_turns_session_created_at"), table_name="conversation_turns")
    op.drop_index(op.f("ix_conversation_turns_user_created_at"), table_name="conversation_turns")
    op.drop_table("conversation_turns")
    op.drop_index("uq_conversation_sessions_id_user_id", table_name="conversation_sessions")
