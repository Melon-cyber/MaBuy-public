from src.domain.services.access_policy import AccessPolicyService


def test_admins_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("ADMIN_TELEGRAM_IDS", "101, 202")
    policy = AccessPolicyService()
    assert policy.is_admin("101") and policy.is_admin(202)
    assert not policy.is_admin("303")
    assert not policy.is_admin("")
