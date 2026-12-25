"""Add database-backed per-session active-turn claims.

Revision ID: 20261225_05
Revises: 20261225_04
Create Date: 2026-12-25
"""

import sqlalchemy as sa
from alembic import op


revision = "20261225_05"
down_revision = "20261225_04"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # This composite unique key lets the claim table enforce that a referenced
    # turn belongs to the same session and user as the claim.
    op.create_index(
        "uq_conversation_turns_id_session_user",
        "conversation_turns",
        ["id", "session_id", "user_id"],
        unique=True,
    )
    op.create_table(
        "conversation_session_turn_claims",
        sa.Column("session_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("user_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("active_turn_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(
            ["session_id", "user_id"],
            ["conversation_sessions.id", "conversation_sessions.user_id"],
            ondelete="CASCADE",
            name=op.f("fk_conversation_session_turn_claims_session_owner"),
        ),
        sa.ForeignKeyConstraint(
            ["active_turn_id", "session_id", "user_id"],
            ["conversation_turns.id", "conversation_turns.session_id", "conversation_turns.user_id"],
            ondelete="CASCADE",
            name=op.f("fk_conversation_session_turn_claims_turn_owner_session"),
        ),
        sa.PrimaryKeyConstraint(
            "session_id", name=op.f("pk_conversation_session_turn_claims")
        ),
        sa.UniqueConstraint(
            "active_turn_id",
            name="uq_conversation_session_turn_claims_active_turn_id",
        ),
    )


def downgrade() -> None:
    op.drop_table("conversation_session_turn_claims")
    op.drop_index(
        "uq_conversation_turns_id_session_user", table_name="conversation_turns"
    )
