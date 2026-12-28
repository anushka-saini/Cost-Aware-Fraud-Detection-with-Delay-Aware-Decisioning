"""decisions API, policy versions and batch jobs

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-27 22:35:31.673758
"""
import sqlalchemy as sa
from alembic import op

revision = '0002'
down_revision = '0001'
branch_labels = None
depends_on = None


def upgrade():
    op.create_table('api_clients',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('name', sa.String(length=64), nullable=False),
    sa.Column('key_prefix', sa.String(length=16), nullable=False),
    sa.Column('key_hash', sa.String(length=64), nullable=False),
    sa.Column('rate_limit_per_minute', sa.Integer(), nullable=False),
    sa.Column('is_active', sa.Boolean(), nullable=False),
    sa.Column('created_by', sa.String(length=64), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('revoked_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('last_used_at', sa.DateTime(timezone=True), nullable=True),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('name')
    )
    with op.batch_alter_table('api_clients', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_api_clients_key_prefix'), ['key_prefix'], unique=True)

    op.create_table('batch_jobs',
    sa.Column('id', sa.String(length=40), nullable=False),
    sa.Column('submitted_by', sa.String(length=64), nullable=False),
    sa.Column('filename', sa.String(length=128), nullable=False),
    sa.Column('row_count', sa.Integer(), nullable=False),
    sa.Column('policy_version', sa.Integer(), nullable=False),
    sa.Column('model_version', sa.String(length=16), nullable=False),
    sa.Column('summary', sa.JSON(), nullable=False),
    sa.Column('result_csv', sa.Text(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.PrimaryKeyConstraint('id')
    )
    with op.batch_alter_table('batch_jobs', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_batch_jobs_created_at'), ['created_at'], unique=False)

    op.create_table('policy_versions',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('status', sa.String(length=16), nullable=False),
    sa.Column('policy', sa.JSON(), nullable=False),
    sa.Column('summary', sa.Text(), nullable=False),
    sa.Column('based_on', sa.Integer(), nullable=True),
    sa.Column('preview', sa.JSON(), nullable=True),
    sa.Column('proposed_by', sa.String(length=64), nullable=False),
    sa.Column('proposed_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('reviewed_by', sa.String(length=64), nullable=True),
    sa.Column('reviewed_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('review_note', sa.Text(), nullable=False),
    sa.Column('activated_at', sa.DateTime(timezone=True), nullable=True),
    sa.PrimaryKeyConstraint('id')
    )
    with op.batch_alter_table('policy_versions', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_policy_versions_status'), ['status'], unique=False)

    op.create_table('payment_decisions',
    sa.Column('id', sa.String(length=40), nullable=False),
    sa.Column('client_id', sa.Integer(), nullable=False),
    sa.Column('idempotency_key', sa.String(length=128), nullable=False),
    sa.Column('request_hash', sa.String(length=64), nullable=False),
    sa.Column('client_reference', sa.String(length=64), nullable=True),
    sa.Column('assessment_id', sa.String(length=40), nullable=True),
    sa.Column('status', sa.String(length=24), nullable=False),
    sa.Column('decision', sa.String(length=8), nullable=True),
    sa.Column('final_decision', sa.String(length=8), nullable=True),
    sa.Column('model_tier', sa.String(length=8), nullable=True),
    sa.Column('model_version', sa.String(length=16), nullable=True),
    sa.Column('policy_version', sa.Integer(), nullable=True),
    sa.Column('amount', sa.Float(), nullable=True),
    sa.Column('fraud_probability', sa.Float(), nullable=True),
    sa.Column('rule_hits', sa.JSON(), nullable=False),
    sa.Column('latency_ms', sa.Float(), nullable=True),
    sa.Column('response', sa.JSON(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False),
    sa.ForeignKeyConstraint(['assessment_id'], ['assessments.id'], ),
    sa.ForeignKeyConstraint(['client_id'], ['api_clients.id'], ),
    sa.PrimaryKeyConstraint('id')
    )
    with op.batch_alter_table('payment_decisions', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_payment_decisions_assessment_id'), ['assessment_id'], unique=False)
        batch_op.create_index(batch_op.f('ix_payment_decisions_client_id'), ['client_id'], unique=False)
        batch_op.create_index('ix_payment_decisions_client_key', ['client_id', 'idempotency_key'], unique=True)
        batch_op.create_index(batch_op.f('ix_payment_decisions_created_at'), ['created_at'], unique=False)
        batch_op.create_index(batch_op.f('ix_payment_decisions_decision'), ['decision'], unique=False)
        batch_op.create_index(batch_op.f('ix_payment_decisions_status'), ['status'], unique=False)

    op.create_table('step_up_challenges',
    sa.Column('id', sa.String(length=40), nullable=False),
    sa.Column('decision_id', sa.String(length=40), nullable=False),
    sa.Column('channel', sa.String(length=16), nullable=False),
    sa.Column('code_hash', sa.String(length=64), nullable=False),
    sa.Column('status', sa.String(length=16), nullable=False),
    sa.Column('attempts', sa.Integer(), nullable=False),
    sa.Column('max_attempts', sa.Integer(), nullable=False),
    sa.Column('expires_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('resolved_at', sa.DateTime(timezone=True), nullable=True),
    sa.ForeignKeyConstraint(['decision_id'], ['payment_decisions.id'], ),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('decision_id')
    )
    with op.batch_alter_table('step_up_challenges', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_step_up_challenges_status'), ['status'], unique=False)



def downgrade():
    with op.batch_alter_table('step_up_challenges', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_step_up_challenges_status'))

    op.drop_table('step_up_challenges')
    with op.batch_alter_table('payment_decisions', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_payment_decisions_status'))
        batch_op.drop_index(batch_op.f('ix_payment_decisions_decision'))
        batch_op.drop_index(batch_op.f('ix_payment_decisions_created_at'))
        batch_op.drop_index('ix_payment_decisions_client_key')
        batch_op.drop_index(batch_op.f('ix_payment_decisions_client_id'))
        batch_op.drop_index(batch_op.f('ix_payment_decisions_assessment_id'))

    op.drop_table('payment_decisions')
    with op.batch_alter_table('policy_versions', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_policy_versions_status'))

    op.drop_table('policy_versions')
    with op.batch_alter_table('batch_jobs', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_batch_jobs_created_at'))

    op.drop_table('batch_jobs')
    with op.batch_alter_table('api_clients', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_api_clients_key_prefix'))

    op.drop_table('api_clients')
