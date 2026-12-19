"""Stamp when each organization's current plan took effect."""

import sqlalchemy as sa
from alembic import op

revision = "b4f7a2c9e1d8"
down_revision = "e3b7c9d1f2a4"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "organizations",
        sa.Column(
            "plan_changed_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.execute("UPDATE organizations SET plan_changed_at = created_at")


def downgrade() -> None:
    op.drop_column("organizations", "plan_changed_at")
