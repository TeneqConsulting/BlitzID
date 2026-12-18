"""Move organizations without a paid plan onto the free tier."""

from alembic import op

revision = "e3b7c9d1f2a4"
down_revision = "d1a6f0c9b2e4"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "UPDATE organizations SET plan = 'free', subscription_status = 'free', "
        "current_period_end = NULL, cancel_at = NULL, grace_until = NULL "
        "WHERE plan = 'none'"
    )


def downgrade() -> None:
    op.execute(
        "UPDATE organizations SET plan = 'none', subscription_status = 'canceled' "
        "WHERE plan = 'free'"
    )
