import base64
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest
from kubernetes.client import ApiException

from centml.sdk import kube

CA_CERT = base64.b64encode(b"-----BEGIN CERTIFICATE-----\n...\n-----END CERTIFICATE-----\n").decode()


def _secret(token=None, ca_cert=None):
    data = {}
    if token is not None:
        data["token"] = base64.b64encode(token.encode()).decode()
    if ca_cert is not None:
        data["ca.crt"] = ca_cert
    return MagicMock(data=data or None)


@contextmanager
def _patch_kube(secrets, host="https://kubeconfig.example.com"):
    """Patch the kubernetes client; read_namespaced_secret returns each of secrets in turn."""
    api_client = MagicMock()
    api_client.__enter__.return_value = api_client
    api_client.__exit__.return_value = False
    api_client.configuration.host = host
    core, rbac = MagicMock(), MagicMock()
    core.read_namespaced_secret.side_effect = secrets
    with (
        patch("kubernetes.config.new_client_from_config", return_value=api_client) as new_client,
        patch("kubernetes.client.CoreV1Api", return_value=core),
        patch("kubernetes.client.RbacAuthorizationV1Api", return_value=rbac),
        patch.object(kube, "TOKEN_POLL_INTERVAL_SECONDS", 0),
    ):
        yield new_client, core, rbac


def test_creates_service_account_binding_and_token_secret():
    with _patch_kube([_secret(token="the-token", ca_cert=CA_CERT)]) as (new_client, core, rbac):
        credential = kube.create_cluster_credential(context="my-ctx")

    new_client.assert_called_once_with(context="my-ctx")
    assert credential.server == "https://kubeconfig.example.com"
    assert credential.bearer_token == "the-token"
    assert credential.ca_cert == CA_CERT

    namespace, service_account = core.create_namespaced_service_account.call_args.args
    assert namespace == "kube-system"
    assert service_account["metadata"]["name"] == "ccluster-manager"

    (binding,) = rbac.create_cluster_role_binding.call_args.args
    assert binding["metadata"]["name"] == "ccluster-manager"
    assert binding["roleRef"] == {
        "apiGroup": "rbac.authorization.k8s.io",
        "kind": "ClusterRole",
        "name": "cluster-admin",
    }
    assert binding["subjects"] == [{"kind": "ServiceAccount", "name": "ccluster-manager", "namespace": "kube-system"}]

    namespace, secret = core.create_namespaced_secret.call_args.args
    assert namespace == "kube-system"
    assert secret["metadata"]["name"] == "ccluster-manager-token"
    assert secret["metadata"]["annotations"] == {"kubernetes.io/service-account.name": "ccluster-manager"}
    assert secret["type"] == "kubernetes.io/service-account-token"


def test_server_overrides_kubeconfig_host():
    with _patch_kube([_secret(token="t", ca_cert=CA_CERT)]):
        credential = kube.create_cluster_credential(context="my-ctx", server="https://public.example.com")

    assert credential.server == "https://public.example.com"


def test_existing_objects_are_reused():
    with _patch_kube([_secret(token="existing", ca_cert=CA_CERT)]) as (_, core, rbac):
        conflict = ApiException(status=409, reason="Conflict")
        core.create_namespaced_service_account.side_effect = conflict
        core.create_namespaced_secret.side_effect = conflict
        rbac.create_cluster_role_binding.side_effect = conflict

        credential = kube.create_cluster_credential(context="my-ctx")

    assert credential.bearer_token == "existing"


def test_waits_for_token_controller_to_fill_in_secret():
    secrets = [_secret(), _secret(token="t"), _secret(token="t", ca_cert=CA_CERT)]
    with _patch_kube(secrets) as (_, core, _rbac):
        credential = kube.create_cluster_credential(context="my-ctx")

    assert credential.bearer_token == "t"
    assert core.read_namespaced_secret.call_count == 3


def test_times_out_when_secret_never_gets_a_token():
    with _patch_kube(lambda *args, **kwargs: _secret()), patch.object(kube, "TOKEN_TIMEOUT_SECONDS", 0):
        with pytest.raises(TimeoutError, match="kube-system/ccluster-manager-token"):
            kube.create_cluster_credential(context="my-ctx")


def test_other_api_errors_propagate():
    with _patch_kube([]) as (_, core, _rbac):
        core.create_namespaced_service_account.side_effect = ApiException(status=403, reason="Forbidden")

        with pytest.raises(ApiException) as excinfo:
            kube.create_cluster_credential(context="my-ctx")

    assert excinfo.value.status == 403
    core.create_namespaced_secret.assert_not_called()


def test_every_request_has_a_timeout():
    with _patch_kube([_secret(token="t", ca_cert=CA_CERT)]) as (_, core, rbac):
        kube.create_cluster_credential(context="my-ctx")

    for call in (
        core.create_namespaced_service_account.call_args,
        rbac.create_cluster_role_binding.call_args,
        core.create_namespaced_secret.call_args,
    ):
        assert call.kwargs["_request_timeout"] == kube.REQUEST_TIMEOUT_SECONDS
    assert 0 < core.read_namespaced_secret.call_args.kwargs["_request_timeout"] <= kube.REQUEST_TIMEOUT_SECONDS


def test_secret_reads_are_bounded_by_the_time_left():
    with _patch_kube([_secret(token="t", ca_cert=CA_CERT)]) as (_, core, _rbac):
        with patch.object(kube, "TOKEN_TIMEOUT_SECONDS", 3.0):
            kube.create_cluster_credential(context="my-ctx")

    assert core.read_namespaced_secret.call_args.kwargs["_request_timeout"] <= 3.0
