import os
from typing import Set


class AccessPolicyService:
    """Knows who the owner and the admins are. Extra IDs come from ADMIN_TELEGRAM_IDS (comma-separated)."""

    ADMIN_USER_IDS: Set[str] = {"100000001", "owner_admin", "admin"}

    def __init__(self):
        extra = {part.strip() for part in os.environ.get("ADMIN_TELEGRAM_IDS", "").split(",")}
        self.admin_user_ids = self.ADMIN_USER_IDS | (extra - {""})

    def is_admin(self, user_id: str) -> bool:
        return str(user_id).strip() in self.admin_user_ids
