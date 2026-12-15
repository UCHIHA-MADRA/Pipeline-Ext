from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from urllib.parse import urlparse

import boto3
from botocore.exceptions import ClientError

from stem_pipeline.config import Settings


class ObjectStore(ABC):
    """Immutable binary asset storage abstraction (S3/MinIO or local filesystem)."""

    @abstractmethod
    def put_bytes(self, key: str, data: bytes, content_type: str = "image/png") -> str:
        """Persist bytes under `key` and return canonical URI (e.g. s3://bucket/key)."""

    @abstractmethod
    def get_bytes(self, uri_or_key: str) -> bytes:
        """Fetch raw bytes from canonical URI or object key."""

    @abstractmethod
    def exists(self, uri_or_key: str) -> bool:
        """Return True if object exists."""

    @abstractmethod
    def extract_key(self, uri_or_key: str) -> str:
        """Normalize a canonical URI or key to an object key."""

    def delete_prefix(self, key_prefix: str) -> int:
        """Optionally delete all objects under key_prefix (post-commit cleanup)."""
        return 0


class LocalObjectStore(ObjectStore):
    """Local filesystem object store emulating s3://<bucket>/<key> URIs for dev/tests."""

    def __init__(self, root_dir: Path, bucket: str = "qbank") -> None:
        self.root_dir = Path(root_dir).resolve()
        self.bucket = bucket
        (self.root_dir / self.bucket).mkdir(parents=True, exist_ok=True)

    def extract_key(self, uri_or_key: str) -> str:
        if uri_or_key.startswith("s3://") or uri_or_key.startswith("local://"):
            parsed = urlparse(uri_or_key)
            return parsed.path.lstrip("/")
        return uri_or_key.lstrip("/")

    def _resolve_path(self, key: str) -> Path:
        clean_key = self.extract_key(key)
        target = (self.root_dir / self.bucket / clean_key).resolve()
        bucket_root = (self.root_dir / self.bucket).resolve()
        if bucket_root not in target.parents and target != bucket_root:
            raise ValueError(f"Invalid storage key escapes bucket root: {key}")
        return target

    def put_bytes(self, key: str, data: bytes, content_type: str = "image/png") -> str:
        clean_key = self.extract_key(key)
        path = self._resolve_path(clean_key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return f"local://{self.bucket}/{clean_key}"

    def get_bytes(self, uri_or_key: str) -> bytes:
        path = self._resolve_path(uri_or_key)
        if not path.exists():
            raise FileNotFoundError(f"Object not found: {uri_or_key}")
        return path.read_bytes()

    def exists(self, uri_or_key: str) -> bool:
        return self._resolve_path(uri_or_key).exists()

    def delete_prefix(self, key_prefix: str) -> int:
        import shutil

        clean = self.extract_key(key_prefix).rstrip("/")
        target = self._resolve_path(clean)
        if not target.exists():
            return 0
        count = sum(1 for p in target.rglob("*") if p.is_file())
        shutil.rmtree(target, ignore_errors=True)
        return count


class S3ObjectStore(ObjectStore):
    """MinIO / S3 compatible object storage."""

    def __init__(
        self,
        bucket: str,
        endpoint_url: str | None,
        access_key: str,
        secret_key: str,
        region: str = "us-east-1",
    ) -> None:
        self.bucket = bucket
        self.client = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region,
        )
        self._ensure_bucket()

    def _ensure_bucket(self) -> None:
        try:
            self.client.head_bucket(Bucket=self.bucket)
        except ClientError:
            try:
                self.client.create_bucket(Bucket=self.bucket)
            except ClientError:
                pass

    def extract_key(self, uri_or_key: str) -> str:
        if uri_or_key.startswith("s3://") or uri_or_key.startswith("local://"):
            parsed = urlparse(uri_or_key)
            return parsed.path.lstrip("/")
        return uri_or_key.lstrip("/")

    def put_bytes(self, key: str, data: bytes, content_type: str = "image/png") -> str:
        clean_key = self.extract_key(key)
        self.client.put_object(
            Bucket=self.bucket,
            Key=clean_key,
            Body=data,
            ContentType=content_type,
        )
        return f"s3://{self.bucket}/{clean_key}"

    def get_bytes(self, uri_or_key: str) -> bytes:
        clean_key = self.extract_key(uri_or_key)
        resp = self.client.get_object(Bucket=self.bucket, Key=clean_key)
        return resp["Body"].read()

    def exists(self, uri_or_key: str) -> bool:
        clean_key = self.extract_key(uri_or_key)
        try:
            self.client.head_object(Bucket=self.bucket, Key=clean_key)
            return True
        except ClientError:
            return False


def create_object_store(settings: Settings) -> ObjectStore:
    if settings.storage_backend == "local":
        return LocalObjectStore(root_dir=settings.local_storage_dir, bucket=settings.s3_bucket)
    return S3ObjectStore(
        bucket=settings.s3_bucket,
        endpoint_url=settings.s3_endpoint_url,
        access_key=settings.s3_access_key,
        secret_key=settings.s3_secret_key,
        region=settings.s3_region,
    )
