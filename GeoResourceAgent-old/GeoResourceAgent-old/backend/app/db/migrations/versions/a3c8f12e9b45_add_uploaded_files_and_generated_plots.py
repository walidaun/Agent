"""add uploaded_files and generated_plots tables

Revision ID: a3c8f12e9b45
Revises: 71ad5f90ea30
Create Date: 2026-06-18

"""
from alembic import op
import sqlalchemy as sa

revision = 'a3c8f12e9b45'
down_revision = '71ad5f90ea30'
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        'uploaded_files',
        sa.Column('file_id', sa.String(), nullable=False),
        sa.Column('user_id', sa.Integer(), sa.ForeignKey('users.user_id'), nullable=True),
        sa.Column('original_filename', sa.String(), nullable=True),
        sa.Column('path', sa.String(), nullable=False),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint('file_id'),
    )
    op.create_table(
        'generated_plots',
        sa.Column('plot_id', sa.String(), nullable=False),
        sa.Column('conversation_id', sa.Integer(), sa.ForeignKey('conversations.conversation_id'), nullable=True),
        sa.Column('user_id', sa.Integer(), sa.ForeignKey('users.user_id'), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint('plot_id'),
    )


def downgrade():
    op.drop_table('generated_plots')
    op.drop_table('uploaded_files')
