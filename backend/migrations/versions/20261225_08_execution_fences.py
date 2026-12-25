"""Add durable, isolated chat execution-fence records.

Revision ID: 20261225_08
Revises: 20261225_07
Create Date: 2026-12-25

No fence rows are backfilled. A legacy execution_started_at marker is evidence
that a turn may have executed, not a source of usable execution authority.
"""

import sqlalchemy as sa
from alembic import op


revision = "20261225_08"
down_revision = "20261225_07"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("conversation_sessions") as batch:
        batch.add_column(
            sa.Column(
                "execution_generation",
                sa.Integer(),
                nullable=False,
                server_default="0",
            )
        )
        batch.create_check_constraint(
            op.f("ck_conversation_sessions_execution_generation_nonnegative"),
            "execution_generation >= 0",
        )

    op.create_index(
        "uq_conversation_turns_id_user_id",
        "conversation_turns",
        ["id", "user_id"],
        unique=True,
    )
    op.create_table(
        "conversation_execution_fences",
        sa.Column("execution_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("turn_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("user_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("session_id", sa.Uuid(as_uuid=True), nullable=True),
        sa.Column("generation_scope_kind", sa.String(length=10), nullable=False),
        sa.Column("generation_scope_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("generation", sa.Integer(), nullable=False),
        sa.Column("state", sa.String(length=10), server_default="ACTIVE", nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("generation > 0", name=op.f("ck_conversation_execution_fences_generation_positive")),
        sa.CheckConstraint(
            "generation_scope_kind IN ('SESSION', 'TURN')",
            name=op.f("ck_conversation_execution_fences_generation_scope_kind_allowed"),
        ),
        sa.CheckConstraint(
            "state IN ('ACTIVE', 'REVOKED', 'FINISHED')",
            name=op.f("ck_conversation_execution_fences_state_allowed"),
        ),
        sa.CheckConstraint(
            "(generation_scope_kind = 'SESSION' AND session_id IS NOT NULL "
            "AND generation_scope_id = session_id) OR "
            "(generation_scope_kind = 'TURN' AND session_id IS NULL "
            "AND generation_scope_id = turn_id)",
            name=op.f("ck_conversation_execution_fences_generation_scope_matches_association"),
        ),
        sa.ForeignKeyConstraint(
            ["turn_id", "user_id"],
            ["conversation_turns.id", "conversation_turns.user_id"],
            ondelete="RESTRICT",
            name=op.f("fk_conversation_execution_fences_turn_owner"),
        ),
        sa.ForeignKeyConstraint(
            ["session_id", "user_id"],
            ["conversation_sessions.id", "conversation_sessions.user_id"],
            ondelete="RESTRICT",
            name=op.f("fk_conversation_execution_fences_session_owner"),
        ),
        sa.ForeignKeyConstraint(
            ["turn_id", "session_id", "user_id"],
            ["conversation_turns.id", "conversation_turns.session_id", "conversation_turns.user_id"],
            ondelete="RESTRICT",
            name=op.f("fk_conversation_execution_fences_turn_session_owner"),
        ),
        sa.PrimaryKeyConstraint("execution_id", name=op.f("pk_conversation_execution_fences")),
        sa.UniqueConstraint("turn_id", name="uq_conversation_execution_fences_turn_id"),
        sa.UniqueConstraint(
            "generation_scope_kind",
            "generation_scope_id",
            "generation",
            name="uq_conversation_execution_fences_scope_generation",
        ),
    )
    op.create_index(
        "ix_conversation_execution_fences_owner_state",
        "conversation_execution_fences",
        ["user_id", "state"],
        unique=False,
    )
    op.create_index(
        "ix_conversation_execution_fences_session_generation",
        "conversation_execution_fences",
        ["session_id", "generation"],
        unique=False,
    )


def downgrade() -> None:
    bind = op.get_bind()
    if (
        bind.scalar(sa.text("SELECT count(*) FROM conversation_execution_fences"))
        or bind.scalar(sa.text(
            "SELECT count(*) FROM conversation_sessions WHERE execution_generation > 0"
        ))
    ):
        raise RuntimeError(
            "Cannot downgrade while execution-fence records exist or generations were allocated."
        )
    op.drop_index(
        "ix_conversation_execution_fences_session_generation",
        table_name="conversation_execution_fences",
    )
    op.drop_index(
        "ix_conversation_execution_fences_owner_state",
        table_name="conversation_execution_fences",
    )
    op.drop_table("conversation_execution_fences")
    op.drop_index("uq_conversation_turns_id_user_id", table_name="conversation_turns")
    with op.batch_alter_table("conversation_sessions") as batch:
        batch.drop_constraint(
            op.f("ck_conversation_sessions_execution_generation_nonnegative"),
            type_="check",
        )
        batch.drop_column("execution_generation")
