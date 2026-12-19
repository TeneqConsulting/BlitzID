"""Snapshot the metered usage each organization's plan budget starts from."""

import sqlalchemy as sa
from alembic import op

revision = "b5a8c3d2e4f7"
down_revision = "b4f7a2c9e1d8"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "organizations",
        sa.Column("usage_base", sa.Integer(), nullable=False, server_default="0"),
    )


def downgrade() -> None:
    op.drop_column("organizations", "usage_base")
