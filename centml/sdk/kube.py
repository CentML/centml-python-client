"""Credentials for registering a Kubernetes cluster, created on the cluster itself.

This mirrors `ccluster register` (github.com/NVIDIA/ccluster, internal/cli/register.go). It uses the
same object names, so both tools share one ServiceAccount and one token.
"""

import base64
import time
from typing import Any, Dict, Optional

from platform_api_python_client import ClusterCredential

# The objects created on the cluster. Argo CD deploys charts that install CRDs, namespaces and other
# cluster-scoped objects, so the credentials are cluster-admin.
SERVICE_ACCOUNT_NAMESPACE = "kube-system"
SERVICE_ACCOUNT_NAME = "ccluster-manager"
TOKEN_SECRET_NAME = "ccluster-manager-token"
CLUSTER_ROLE_BINDING_NAME = "ccluster-manager"
CLUSTER_ROLE_NAME = "cluster-admin"

# How long to wait for the token controller to fill in the token Secret.
TOKEN_TIMEOUT_SECONDS = 30.0
TOKEN_POLL_INTERVAL_SECONDS = 1.0
# The most any one request to the API server may take, so that a stalled request cannot hang the call.
REQUEST_TIMEOUT_SECONDS = 10.0


def create_cluster_credential(context: Optional[str] = None, server: Optional[str] = None) -> ClusterCredential:
    """Create a cluster-admin ServiceAccount on a cluster and return credentials for registering it.

    ``context`` is the kubeconfig context of the cluster, read from ``$KUBECONFIG`` or ``~/.kube/config``.
    If it is None, the current context is used. ``server`` overrides the API server URL from the
    kubeconfig. Use it when the control plane cannot reach the kubeconfig's address, such as 127.0.0.1
    for a kind cluster.

    Creates the ServiceAccount kube-system/ccluster-manager, binds it to cluster-admin, and creates its
    long-lived token Secret. Objects that already exist are kept, so a second call returns the same token.

    Raises ``kubernetes.config.ConfigException`` if the kubeconfig cannot be loaded,
    ``kubernetes.client.ApiException`` if a request fails, ``urllib3.exceptions.HTTPError`` if the API
    server cannot be reached or does not answer in time, and ``TimeoutError`` if the Secret is not given
    a token in time.
    """
    # Imported here so that only this function pays the kubernetes client's import cost.
    from kubernetes import client, config  # pylint: disable=import-outside-toplevel

    with config.new_client_from_config(context=context) as api_client:
        core = client.CoreV1Api(api_client)
        rbac = client.RbacAuthorizationV1Api(api_client)

        _create_if_missing(
            core.create_namespaced_service_account,
            SERVICE_ACCOUNT_NAMESPACE,
            {"metadata": {"name": SERVICE_ACCOUNT_NAME}},
        )
        _create_if_missing(
            rbac.create_cluster_role_binding,
            {
                "metadata": {"name": CLUSTER_ROLE_BINDING_NAME},
                "roleRef": {"apiGroup": "rbac.authorization.k8s.io", "kind": "ClusterRole", "name": CLUSTER_ROLE_NAME},
                "subjects": [
                    {"kind": "ServiceAccount", "name": SERVICE_ACCOUNT_NAME, "namespace": SERVICE_ACCOUNT_NAMESPACE}
                ],
            },
        )
        # ServiceAccounts no longer get a token Secret of their own, but the token controller still
        # fills in one created with this type and annotation.
        _create_if_missing(
            core.create_namespaced_secret,
            SERVICE_ACCOUNT_NAMESPACE,
            {
                "metadata": {
                    "name": TOKEN_SECRET_NAME,
                    "annotations": {"kubernetes.io/service-account.name": SERVICE_ACCOUNT_NAME},
                },
                "type": "kubernetes.io/service-account-token",
            },
        )

        deadline = time.monotonic() + TOKEN_TIMEOUT_SECONDS
        while True:
            # Bound each read by the time left, so the wait never runs much past the deadline. The floor
            # of a second keeps the last read from being given no time at all.
            timeout = min(REQUEST_TIMEOUT_SECONDS, max(deadline - time.monotonic(), 1.0))
            secret = core.read_namespaced_secret(TOKEN_SECRET_NAME, SERVICE_ACCOUNT_NAMESPACE, _request_timeout=timeout)
            data: Dict[str, Any] = secret.data or {}
            token, ca_cert = data.get("token"), data.get("ca.crt")
            if token and ca_cert:
                # Secret data is base64-encoded. The API takes the CA as base64 PEM, so it is passed on
                # as it is; the token is sent decoded.
                return ClusterCredential(
                    server=server or api_client.configuration.host,
                    bearer_token=base64.b64decode(token).decode(),
                    ca_cert=ca_cert,
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"secret {SERVICE_ACCOUNT_NAMESPACE}/{TOKEN_SECRET_NAME} was not given a token "
                    f"within {TOKEN_TIMEOUT_SECONDS:g}s"
                )
            time.sleep(TOKEN_POLL_INTERVAL_SECONDS)


def _create_if_missing(create, *args):
    from kubernetes.client import ApiException  # pylint: disable=import-outside-toplevel

    try:
        create(*args, _request_timeout=REQUEST_TIMEOUT_SECONDS)
    except ApiException as e:
        if e.status != 409:  # AlreadyExists
            raise
