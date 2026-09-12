"""S3 / MinIO artifact storage with local filesystem fallback."""

from __future__ import annotations

import mimetypes
import os
import shutil
from pathlib import Path
from urllib.parse import urlparse


class ArtifactStore:
    def __init__(
        self,
        *,
        endpoint: str | None = None,
        access_key: str | None = None,
        secret_key: str | None = None,
        bucket: str | None = None,
        region: str | None = None,
        public_base: str | None = None,
        local_root: str | Path | None = None,
    ) -> None:
        self.endpoint = endpoint or os.getenv("UVG_S3_ENDPOINT", "http://localhost:9000")
        self.access_key = access_key or os.getenv("UVG_S3_ACCESS_KEY", "minioadmin")
        self.secret_key = secret_key or os.getenv("UVG_S3_SECRET_KEY", "minioadmin")
        self.bucket = bucket or os.getenv("UVG_S3_BUCKET", "uvg-artifacts")
        self.region = region or os.getenv("UVG_S3_REGION", "us-east-1")
        self.public_base = (public_base or os.getenv("UVG_S3_PUBLIC_BASE", f"{self.endpoint}/{self.bucket}")).rstrip(
            "/"
        )
        self.local_root = Path(local_root or os.getenv("UVG_LOCAL_ARTIFACT_ROOT", ".uvg_artifacts"))
        self._use_local = os.getenv("UVG_FORCE_LOCAL_STORAGE", "true").lower() in ("1", "true", "yes")
        self._client = None
        if not self._use_local:
            try:
                import boto3
                from botocore.client import Config

                self._client = boto3.client(
                    "s3",
                    endpoint_url=self.endpoint,
                    aws_access_key_id=self.access_key,
                    aws_secret_access_key=self.secret_key,
                    region_name=self.region,
                    config=Config(signature_version="s3v4"),
                )
            except Exception:
                self._use_local = True
        else:
            self.local_root.mkdir(parents=True, exist_ok=True)

    def ensure_bucket(self) -> None:
        if self._use_local or self._client is None:
            self.local_root.mkdir(parents=True, exist_ok=True)
            return
        try:
            self._client.head_bucket(Bucket=self.bucket)
        except Exception:
            try:
                self._client.create_bucket(Bucket=self.bucket)
            except Exception:
                self._use_local = True
                self.local_root.mkdir(parents=True, exist_ok=True)

    def key_for(self, job_id: str, *parts: str) -> str:
        prefix = os.getenv("UVG_STORAGE_PREFIX", "jobs")
        return "/".join([prefix, job_id, *[p.strip("/") for p in parts]])

    def upload_file(self, local_path: str | Path, key: str, content_type: str | None = None) -> str:
        local_path = Path(local_path)
        if self._use_local or self._client is None:
            return self._local_upload(local_path, key)
        ctype = content_type or mimetypes.guess_type(str(local_path))[0] or "application/octet-stream"
        try:
            self._client.upload_file(str(local_path), self.bucket, key, ExtraArgs={"ContentType": ctype})
            return self.public_url(key)
        except Exception:
            self._use_local = True
            return self._local_upload(local_path, key)

    def upload_bytes(self, data: bytes, key: str, content_type: str = "application/octet-stream") -> str:
        if self._use_local or self._client is None:
            dest = self.local_root / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return str(dest.resolve())
        try:
            self._client.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)
            return self.public_url(key)
        except Exception:
            self._use_local = True
            return self.upload_bytes(data, key, content_type)

    def download_file(self, key_or_uri: str, local_path: str | Path) -> Path:
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        src = Path(key_or_uri)
        if src.exists():
            shutil.copyfile(src, local_path)
            return local_path
        # local store path
        candidate = self.local_root / self._to_key(key_or_uri)
        if candidate.exists():
            shutil.copyfile(candidate, local_path)
            return local_path
        if self._client is not None and not self._use_local:
            key = self._to_key(key_or_uri)
            self._client.download_file(self.bucket, key, str(local_path))
            return local_path
        raise FileNotFoundError(f"Artifact not found: {key_or_uri}")

    def public_url(self, key: str) -> str:
        if self._use_local:
            return str((self.local_root / key).resolve())
        return f"{self.public_base}/{key}"

    def presign(self, key_or_uri: str, expires: int = 3600) -> str:
        if self._use_local or key_or_uri.startswith("/") or Path(key_or_uri).exists():
            p = Path(key_or_uri)
            if p.exists():
                return p.resolve().as_uri()
            cand = self.local_root / self._to_key(key_or_uri)
            if cand.exists():
                return cand.resolve().as_uri()
            return key_or_uri
        key = self._to_key(key_or_uri)
        assert self._client is not None
        return self._client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": key},
            ExpiresIn=expires,
        )

    def _local_upload(self, local_path: Path, key: str) -> str:
        dest = self.local_root / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_path, dest)
        return str(dest.resolve())

    def _to_key(self, key_or_uri: str) -> str:
        if key_or_uri.startswith("http://") or key_or_uri.startswith("https://"):
            parsed = urlparse(key_or_uri)
            path = parsed.path.lstrip("/")
            if path.startswith(f"{self.bucket}/"):
                return path[len(self.bucket) + 1 :]
            return path
        if key_or_uri.startswith("file:"):
            return Path(urlparse(key_or_uri).path).name
        # absolute local path under local_root
        try:
            return str(Path(key_or_uri).resolve().relative_to(self.local_root.resolve()))
        except Exception:
            return key_or_uri
