"""Explicit licensing metadata contracts for Vision-Studio models."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class LicenseStatus(str, Enum):
    APPROVED = "APPROVED"
    RESTRICTED = "RESTRICTED"
    NON_COMMERCIAL = "NON_COMMERCIAL"
    UNKNOWN = "UNKNOWN"
    PENDING_REVIEW = "PENDING_REVIEW"


@dataclass(frozen=True, slots=True)
class ModelLicenseMetadata:
    """Tracks provenance and licensing permissions without implying legal clearance."""

    status: LicenseStatus = LicenseStatus.UNKNOWN
    license_name: str | None = None
    evidence_reference: str | None = None
    commercial_use_allowed: bool = False
    redistribution_allowed: bool = False
    modification_allowed: bool = False
    attribution_required: bool = True
    reviewed_at: str | None = None
    notes: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.status, LicenseStatus):
            raise ValueError(f"Unsupported license status: {self.status!r}")
        if self.status is LicenseStatus.NON_COMMERCIAL and self.commercial_use_allowed:
            raise ValueError("NON_COMMERCIAL license cannot set commercial_use_allowed=True")
        if self.status is LicenseStatus.UNKNOWN and (
            self.commercial_use_allowed or self.redistribution_allowed
        ):
            raise ValueError(
                "UNKNOWN license cannot grant commercial_use_allowed or redistribution_allowed"
            )
        if self.status is LicenseStatus.PENDING_REVIEW and (
            self.commercial_use_allowed or self.redistribution_allowed
        ):
            raise ValueError(
                "PENDING_REVIEW license cannot grant commercial_use_allowed or redistribution_allowed"
            )
        if self.status is LicenseStatus.APPROVED and not self.evidence_reference:
            raise ValueError("APPROVED license requires an evidence_reference")

    @classmethod
    def unknown(cls, notes: str | None = None) -> "ModelLicenseMetadata":
        return cls(status=LicenseStatus.UNKNOWN, notes=notes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "license_name": self.license_name,
            "evidence_reference": self.evidence_reference,
            "commercial_use_allowed": self.commercial_use_allowed,
            "redistribution_allowed": self.redistribution_allowed,
            "modification_allowed": self.modification_allowed,
            "attribution_required": self.attribution_required,
            "reviewed_at": self.reviewed_at,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ModelLicenseMetadata":
        if not data:
            return cls.unknown()
        if not isinstance(data, dict):
            raise ValueError("license metadata must be a mapping")
        raw_status = data.get("status", LicenseStatus.UNKNOWN.value)
        try:
            status = LicenseStatus(raw_status)
        except ValueError as error:
            raise ValueError(f"Invalid license status: {raw_status!r}") from error
        return cls(
            status=status,
            license_name=_optional_str(data.get("license_name"), "license_name"),
            evidence_reference=_optional_str(
                data.get("evidence_reference"), "evidence_reference"
            ),
            commercial_use_allowed=_strict_bool(
                data.get("commercial_use_allowed", False), "commercial_use_allowed"
            ),
            redistribution_allowed=_strict_bool(
                data.get("redistribution_allowed", False), "redistribution_allowed"
            ),
            modification_allowed=_strict_bool(
                data.get("modification_allowed", False), "modification_allowed"
            ),
            attribution_required=_strict_bool(
                data.get("attribution_required", True), "attribution_required"
            ),
            reviewed_at=_optional_str(data.get("reviewed_at"), "reviewed_at"),
            notes=_optional_str(data.get("notes"), "notes"),
        )


def _optional_str(value: Any, field_name: str) -> str | None:
    if value is None:
        return None 
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string or null")
    return value


def _strict_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean")
    return value
