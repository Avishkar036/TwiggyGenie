"""Track when chat-turn execution was authorized to begin.

Revision ID: 20261225_06
Revises: 20261225_05
Create Date: 2026-12-25
"""

from alembic import op
import sqlalchemy as sa


revision = "20261225_06"
down_revision = "20261225_05"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "conversation_turns",
        sa.Column("execution_started_at", sa.DateTime(timezone=True), nullable=True),
    )
    # A legacy IN_PROGRESS row cannot be distinguished from a process that
    # crashed after an external operation. Conservatively mark its reservation
    # time as the execution boundary so it is never mistaken for safe-to-retry.
    op.execute(
        "UPDATE conversation_turns "
        "SET execution_started_at = created_at "
        "WHERE status = 'IN_PROGRESS' AND execution_started_at IS NULL"
    )


def downgrade() -> None:
    op.drop_column("conversation_turns", "execution_started_at")
