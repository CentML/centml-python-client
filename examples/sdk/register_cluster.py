#!/usr/bin/env python3
"""Register your own Kubernetes cluster.

Run `centml login` or configure service-account credentials first. Registering a
cluster requires admin privileges (PERM_ADMIN_MANAGE_HARDWARE).

The credentials are created on the cluster of a kubeconfig context: the ServiceAccount
kube-system/ccluster-manager, bound to cluster-admin, and its long-lived token.

    export KUBE_CONTEXT="<kubeconfig-context>"
    export CLUSTER_STORAGE_CLASS="<storage-class>"
    python examples/sdk/register_cluster.py

Then install the cluster's components with examples/sdk/update_cluster.py.
"""

import os

from centml.sdk import ClusterRegistrationRequest
from centml.sdk.api import get_centml_client
from centml.sdk.kube import create_cluster_credential


def required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise SystemExit(f"Set {name} before running this example.")
    return value


def main() -> None:
    request = ClusterRegistrationRequest(
        display_name=os.getenv("CLUSTER_NAME", "my-cluster"),
        storage_class=required_env("CLUSTER_STORAGE_CLASS"),
        region=os.getenv("CLUSTER_REGION"),
        credential=create_cluster_credential(context=required_env("KUBE_CONTEXT")),
    )
    with get_centml_client() as client:
        cluster_id = client.register_cluster(request).id
    print(f"Registered cluster {cluster_id}")


if __name__ == "__main__":
    main()
