"""Add recorded Terms of Service acceptance to users."""

import sqlalchemy as sa
from alembic import op

revision = "d1a6f0c9b2e4"
down_revision = "b7e9f3a2c5d6"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "users",
        sa.Column("terms_accepted_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "users", sa.Column("terms_version", sa.String(length=20), nullable=True)
    )


def downgrade() -> None:
    op.drop_column("users", "terms_version")
    op.drop_column("users", "terms_accepted_at")
