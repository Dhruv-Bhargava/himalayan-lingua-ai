"""Typed input plans and integrity/rights checks for parallel sources."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from lingua_data.acquisition.store import check
from lingua_data.acquisition.transfer import AcquisitionError
from lingua_data.corpus.pipeline import provenance

Language = Literal["lep", "sip", "eng", "hin"]
Nonempty = Annotated[str, Field(min_length=1, pattern=r"\S")]
PAIRS = ("lep-eng", "sip-eng", "lep-hin", "sip-hin")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MatchEvidence(Strict):
    kind: Literal[
        "publisher_cross_reference",
        "shared_source_identifier",
        "human_confirmed_translation",
    ]
    reference: Nonempty


class PairedInput(Strict):
    id: Nonempty
    source_language: Language
    target_language: Language
    language_evidence: Nonempty

    @property
    def pair(self):
        return f"{self.source_language}-{self.target_language}"

    @model_validator(mode="after")
    def supported_pair(self):
        if self.pair not in PAIRS:
            raise ValueError("Use lep/sip as source and eng/hin as target")
        return self


class Documents(PairedInput):
    kind: Literal["documents"]
    source_asset: Nonempty
    target_asset: Nonempty
    match_evidence: MatchEvidence
    source_locator_prefix: Nonempty | None = None
    target_locator_prefix: Nonempty | None = None

    @model_validator(mode="after")
    def distinct_documents(self):
        if self.source_asset != self.target_asset:
            return self
        left, right = self.source_locator_prefix, self.target_locator_prefix
        if (
            not left
            or not right
            or left == right
            or left.startswith(right + "/")
            or right.startswith(left + "/")
        ):
            raise ValueError(
                "A shared asset requires two disjoint attested locator prefixes"
            )
        return self


class Rows(PairedInput):
    kind: Literal["bitext", "glossary"]
    asset: Nonempty
    source_field: Nonempty
    target_field: Nonempty
    source_language_field: Nonempty | None = None
    target_language_field: Nonempty | None = None
    key_field: Nonempty | None = None
    evidence: Nonempty
    term_kind: Literal["term", "named_entity"] = "term"
    domain: Nonempty | None = None
    context_field: Nonempty | None = None

    @model_validator(mode="after")
    def separate_text_fields(self):
        if self.source_field == self.target_field:
            raise ValueError("Source and target fields must be different")
        if self.kind == "bitext" and (
            self.domain or self.context_field or self.term_kind != "term"
        ):
            raise ValueError(
                "Domain, term kind and context columns apply to glossaries"
            )
        return self


class Excluded(Strict):
    asset: Nonempty
    reason: Nonempty


class Plan(Strict):
    schema_version: Literal[1]
    inputs: tuple[Documents | Rows, ...]
    excluded: tuple[Excluded, ...] = ()

    @model_validator(mode="after")
    def unique_inputs(self):
        if len({item.id for item in self.inputs}) != len(self.inputs):
            raise ValueError("Duplicate parallel input ID")
        return self


class Review(Strict):
    reviewer: Nonempty
    evidence: Nonempty
    decision: Literal["human_reviewed", "expert_validated", "rejected"]


def verified_asset(root, asset_id, assets, registry, languages=(), *, training=True):
    asset = assets.get(asset_id)
    source = registry.get(asset.source_id) if asset else None
    if (
        not asset
        or not asset.approved
        or not source
        or source["access"] in {"unavailable", "unverified"}
    ):
        raise AcquisitionError("Asset or source is not approved")
    if not set(languages) <= set(asset.languages) & set(source["languages"]):
        raise AcquisitionError(
            "Requested language is absent from approved asset and source identity"
        )
    receipt, path = check(root, asset)
    if (
        receipt["licence"] != asset.licence
        or receipt["rights_evidence"] != asset.rights_evidence
        or (
            source["access"] != "immediately downloadable"
            and not receipt.get("access_evidence")
        )
    ):
        raise AcquisitionError("Rights or access evidence is missing or changed")
    if training and (
        asset.training != "allowed"
        or receipt["training"] != "allowed"
        or asset.origin != "authentic"
    ):
        raise AcquisitionError("Training rights and authentic origin are required")
    return asset, provenance(receipt), path
