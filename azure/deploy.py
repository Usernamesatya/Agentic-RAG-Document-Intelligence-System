"""
azure/deploy.py
---------------
Azure Deployment Script.

Kya deploy hota hai:
  1. Azure Container Registry (ACR) — Docker image push
  2. Azure Container Instances (ACI) — Container run
  3. Azure Blob Storage — Document storage
  4. Azure Application Insights — Monitoring

Prerequisites:
  pip install azure-identity azure-mgmt-containerinstance
  pip install azure-mgmt-storage azure-storage-blob
  az login  (Azure CLI)
"""

import os
import subprocess
from dataclasses import dataclass

from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient

from src.utils.config import get_settings
from src.utils.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)


@dataclass
class AzureConfig:
    resource_group:  str = "rg-agentic-rag"
    location:        str = "eastus"
    acr_name:        str = "agenticragacr"
    aci_name:        str = "agentic-rag-app"
    storage_account: str = "agenticragstorage"
    image_name:      str = "agentic-rag"
    image_tag:       str = "latest"

    @property
    def acr_login_server(self) -> str:
        return f"{self.acr_name}.azurecr.io"

    @property
    def full_image_name(self) -> str:
        return f"{self.acr_login_server}/{self.image_name}:{self.image_tag}"


def build_and_push_image(cfg: AzureConfig):
    """Docker image build karke ACR mein push karo."""
    logger.info("building_image", image=cfg.full_image_name)

    subprocess.run([
        "docker", "build",
        "-t", cfg.full_image_name,
        "-f", "docker/Dockerfile", "."
    ], check=True)

    # ACR login
    subprocess.run([
        "az", "acr", "login", "--name", cfg.acr_name
    ], check=True)

    # Push
    subprocess.run(["docker", "push", cfg.full_image_name], check=True)
    logger.info("image_pushed", image=cfg.full_image_name)


def deploy_to_aci(cfg: AzureConfig):
    """Azure Container Instances pe deploy karo."""
    logger.info("deploying_aci", name=cfg.aci_name)

    subprocess.run([
        "az", "container", "create",
        "--resource-group", cfg.resource_group,
        "--name", cfg.aci_name,
        "--image", cfg.full_image_name,
        "--cpu", "2",
        "--memory", "4",
        "--ports", "8000",
        "--environment-variables",
            f"HUGGINGFACE_TOKEN={settings.huggingface_token}",
            f"VECTOR_DB_TYPE={settings.vector_db_type}",
            f"LOG_LEVEL={settings.log_level}",
        "--registry-login-server", cfg.acr_login_server,
        "--location", cfg.location,
        "--dns-name-label", cfg.aci_name,
    ], check=True)

    logger.info("aci_deployed", name=cfg.aci_name)


def setup_blob_storage(cfg: AzureConfig):
    """Azure Blob Storage setup — document uploads ke liye."""
    credential = DefaultAzureCredential()
    account_url = f"https://{cfg.storage_account}.blob.core.windows.net"
    client = BlobServiceClient(account_url=account_url, credential=credential)

    try:
        client.create_container(settings.azure_container_name)
        logger.info("blob_container_created", name=settings.azure_container_name)
    except Exception:
        logger.info("blob_container_exists")


def upload_document_to_blob(file_path: str, cfg: AzureConfig):
    """Document ko Azure Blob Storage pe upload karo."""
    credential = DefaultAzureCredential()
    account_url = f"https://{cfg.storage_account}.blob.core.windows.net"
    client = BlobServiceClient(account_url=account_url, credential=credential)

    blob_client = client.get_blob_client(
        container=settings.azure_container_name,
        blob=os.path.basename(file_path)
    )

    with open(file_path, "rb") as data:
        blob_client.upload_blob(data, overwrite=True)

    logger.info("blob_uploaded", file=file_path)


def full_deploy():
    """One-command full Azure deployment."""
    cfg = AzureConfig()
    build_and_push_image(cfg)
    setup_blob_storage(cfg)
    deploy_to_aci(cfg)
    print(f"\n✅ Deployed! URL: http://{cfg.aci_name}.{cfg.location}.azurecontainer.io:8000")
    print(f"📊 Swagger UI: http://{cfg.aci_name}.{cfg.location}.azurecontainer.io:8000/docs")


if __name__ == "__main__":
    full_deploy()
