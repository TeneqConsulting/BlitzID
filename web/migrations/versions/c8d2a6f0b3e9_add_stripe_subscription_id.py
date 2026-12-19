"""Track which Stripe subscription drives each organization's plan."""

import sqlalchemy as sa
from alembic import op

revision = "c8d2a6f0b3e9"
down_revision = "b5a8c3d2e4f7"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "organizations",
        sa.Column("stripe_subscription_id", sa.String(length=255), nullable=True),
    )
    op.create_index(
        op.f("ix_organizations_stripe_subscription_id"),
        "organizations",
        ["stripe_subscription_id"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index(
        op.f("ix_organizations_stripe_subscription_id"), table_name="organizations"
    )
    op.drop_column("organizations", "stripe_subscription_id")
