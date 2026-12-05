"""Commands of the duplicate input export."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from openknowledge_contracts.manifests import BucketName, ObjectPath
from openknowledge_core.duplicates.models import PREFIX, ExportId


class ExportDuplicateInputs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    bucket: BucketName
    export_id: ExportId

    def path(self, *parts: str) -> ObjectPath:
        return ObjectPath.under(self.bucket, PREFIX, self.export_id, *parts)


class ExportResult(BaseModel):
    manifest: ObjectPath
    rows: dict[str, int]
