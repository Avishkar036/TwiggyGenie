"""Add explicit, non-replayable reconciliation for unresolved chat turns.

Revision ID: 20261225_07
Revises: 20261225_06
Create Date: 2026-12-25
"""

import sqlalchemy as sa
from alembic import op


revision = "20261225_07"
down_revision = "20261225_06"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("conversation_turns") as batch:
        batch.drop_constraint(op.f("ck_conversation_turns_status_allowed"), type_="check")
        batch.drop_constraint(
            op.f("ck_conversation_turns_status_response_consistency"), type_="check"
        )
        batch.create_check_constraint(
            op.f("ck_conversation_turns_status_allowed"),
            "status IN ('IN_PROGRESS', 'COMPLETED', 'UNCERTAIN', 'RECONCILED')",
        )
        batch.create_check_constraint(
            op.f("ck_conversation_turns_status_response_consistency"),
            "(status = 'COMPLETED' AND completed_response IS NOT NULL AND session_id IS NOT NULL) OR "
            "(status IN ('IN_PROGRESS', 'UNCERTAIN', 'RECONCILED') AND completed_response IS NULL)",
        )

    op.create_table(
        "conversation_turn_reconciliation_audits",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("turn_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("operator_id", sa.String(length=128), nullable=False),
        sa.Column("reconciled_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("reason_code", sa.String(length=64), nullable=False),
        sa.Column("evidence_reference", sa.String(length=128), nullable=False),
        sa.Column("prior_status", sa.String(length=20), nullable=False),
        sa.CheckConstraint(
            "prior_status IN ('IN_PROGRESS', 'UNCERTAIN')",
            name=op.f("ck_conversation_turn_reconciliation_audits_prior_status_allowed"),
        ),
        sa.CheckConstraint(
            "length(operator_id) BETWEEN 1 AND 128",
            name=op.f("ck_conversation_turn_reconciliation_audits_operator_id_length"),
        ),
        sa.CheckConstraint(
            "length(reason_code) BETWEEN 1 AND 64",
            name=op.f("ck_conversation_turn_reconciliation_audits_reason_code_length"),
        ),
        sa.CheckConstraint(
            "length(evidence_reference) BETWEEN 1 AND 128",
            name=op.f("ck_conversation_turn_reconciliation_audits_evidence_reference_length"),
        ),
        sa.ForeignKeyConstraint(
            ["turn_id"], ["conversation_turns.id"], ondelete="RESTRICT",
            name=op.f("fk_conversation_turn_reconciliation_audits_turn"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_conversation_turn_reconciliation_audits")),
        sa.UniqueConstraint(
            "turn_id", name="uq_conversation_turn_reconciliation_audits_turn_id"
        ),
    )
    op.create_index(
        "ix_conversation_turn_reconciliation_audits_operator_time",
        "conversation_turn_reconciliation_audits",
        ["operator_id", "reconciled_at"],
        unique=False,
    )

    # Audit entries are append-only on both supported relational backends.
    dialect = op.get_bind().dialect.name
    if dialect == "sqlite":
        op.execute(
            "CREATE TRIGGER trg_turn_reconciliation_audit_no_update "
            "BEFORE UPDATE ON conversation_turn_reconciliation_audits "
            "BEGIN SELECT RAISE(ABORT, 'reconciliation audit is append-only'); END"
        )
        op.execute(
            "CREATE TRIGGER trg_turn_reconciliation_audit_no_delete "
            "BEFORE DELETE ON conversation_turn_reconciliation_audits "
            "BEGIN SELECT RAISE(ABORT, 'reconciliation audit is append-only'); END"
        )
    elif dialect == "postgresql":
        op.execute(
            "CREATE FUNCTION reject_turn_reconciliation_audit_mutation() RETURNS trigger "
            "LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'reconciliation audit is append-only'; END; $$"
        )
        op.execute(
            "CREATE TRIGGER trg_turn_reconciliation_audit_immutable "
            "BEFORE UPDATE OR DELETE ON conversation_turn_reconciliation_audits "
            "FOR EACH ROW EXECUTE FUNCTION reject_turn_reconciliation_audit_mutation()"
        )


def downgrade() -> None:
    bind = op.get_bind()
    existing_reconciled = bind.scalar(
        sa.text("SELECT count(*) FROM conversation_turns WHERE status='RECONCILED'")
    )
    existing_audits = bind.scalar(
        sa.text("SELECT count(*) FROM conversation_turn_reconciliation_audits")
    )
    if existing_reconciled or existing_audits:
        raise RuntimeError(
            "Cannot downgrade while reconciliation records exist; preserve the audit history."
        )

    dialect = bind.dialect.name
    if dialect == "sqlite":
        op.execute("DROP TRIGGER trg_turn_reconciliation_audit_no_update")
        op.execute("DROP TRIGGER trg_turn_reconciliation_audit_no_delete")
    elif dialect == "postgresql":
        op.execute(
            "DROP TRIGGER trg_turn_reconciliation_audit_immutable "
            "ON conversation_turn_reconciliation_audits"
        )
        op.execute("DROP FUNCTION reject_turn_reconciliation_audit_mutation()")

    op.drop_index(
        "ix_conversation_turn_reconciliation_audits_operator_time",
        table_name="conversation_turn_reconciliation_audits",
    )
    op.drop_table("conversation_turn_reconciliation_audits")
    with op.batch_alter_table("conversation_turns") as batch:
        batch.drop_constraint(op.f("ck_conversation_turns_status_allowed"), type_="check")
        batch.drop_constraint(
            op.f("ck_conversation_turns_status_response_consistency"), type_="check"
        )
        batch.create_check_constraint(
            op.f("ck_conversation_turns_status_allowed"),
            "status IN ('IN_PROGRESS', 'COMPLETED', 'UNCERTAIN')",
        )
        batch.create_check_constraint(
            op.f("ck_conversation_turns_status_response_consistency"),
            "(status = 'COMPLETED' AND completed_response IS NOT NULL AND session_id IS NOT NULL) OR "
            "(status IN ('IN_PROGRESS', 'UNCERTAIN') AND completed_response IS NULL)",
        )
