"""streamed decisions and transaction event ids

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-28 07:56:31
"""
import sqlalchemy as sa
from alembic import op

revision = '0003'
down_revision = '0002'
branch_labels = None
depends_on = None


def upgrade():
    op.create_table('stream_decisions',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('event_id', sa.String(length=80), nullable=False),
    sa.Column('transaction_id', sa.Integer(), nullable=True),
    sa.Column('assessment_id', sa.String(length=40), nullable=True),
    sa.Column('case_id', sa.Integer(), nullable=True),
    sa.Column('decision', sa.String(length=8), nullable=False),
    sa.Column('outcome', sa.String(length=10), nullable=False),
    sa.Column('model_tier', sa.String(length=8), nullable=False),
    sa.Column('model_version', sa.String(length=16), nullable=False),
    sa.Column('policy_version', sa.Integer(), nullable=True),
    sa.Column('type', sa.String(length=16), nullable=True),
    sa.Column('amount', sa.Float(), nullable=False),
    sa.Column('fraud_probability', sa.Float(), nullable=False),
    sa.Column('rule_hits', sa.JSON(), nullable=False),
    sa.Column('summary', sa.Text(), nullable=True),
    sa.Column('sent_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('scored_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('stored_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('scoring_ms', sa.Float(), nullable=True),
    sa.ForeignKeyConstraint(['assessment_id'], ['assessments.id'], ),
    sa.ForeignKeyConstraint(['transaction_id'], ['transactions.id'], ),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('event_id')
    )
    with op.batch_alter_table('stream_decisions', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_stream_decisions_assessment_id'), ['assessment_id'], unique=False)
        batch_op.create_index(batch_op.f('ix_stream_decisions_decision'), ['decision'], unique=False)
        batch_op.create_index(batch_op.f('ix_stream_decisions_stored_at'), ['stored_at'], unique=False)
        batch_op.create_index(batch_op.f('ix_stream_decisions_transaction_id'), ['transaction_id'], unique=False)

    with op.batch_alter_table('transactions', schema=None) as batch_op:
        batch_op.add_column(sa.Column('event_id', sa.String(length=80), nullable=True))
        batch_op.create_index('ix_transactions_event_id', ['event_id'], unique=True)


def downgrade():
    with op.batch_alter_table('transactions', schema=None) as batch_op:
        batch_op.drop_index('ix_transactions_event_id')
        batch_op.drop_column('event_id')

    with op.batch_alter_table('stream_decisions', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_stream_decisions_transaction_id'))
        batch_op.drop_index(batch_op.f('ix_stream_decisions_stored_at'))
        batch_op.drop_index(batch_op.f('ix_stream_decisions_decision'))
        batch_op.drop_index(batch_op.f('ix_stream_decisions_assessment_id'))

    op.drop_table('stream_decisions')
