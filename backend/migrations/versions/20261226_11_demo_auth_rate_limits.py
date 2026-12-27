"""Add durable shared failed-attempt counters for restricted demo auth.

Revision ID: 20261226_11
Revises: 20261226_10
"""

import sqlalchemy as sa
from alembic import op


revision = "20261226_11"
down_revision = "20261226_10"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "demo_auth_rate_limits",
        sa.Column("bucket_key", sa.String(length=64), nullable=False),
        sa.Column("window_started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("failed_attempts", sa.Integer(), server_default="0", nullable=False),
        # Match the model's short explicit name; Base.metadata's naming
        # convention supplies the ck_<table>_ prefix exactly once.
        sa.CheckConstraint("failed_attempts >= 0", name="failed_attempts_nonnegative"),
        sa.PrimaryKeyConstraint("bucket_key", name="pk_demo_auth_rate_limits"),
    )


def downgrade() -> None:
    op.drop_table("demo_auth_rate_limits")
