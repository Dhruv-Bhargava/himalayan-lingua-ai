"""Community contribution and independent review contracts."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from lingua_data.corpus.quality import letters_by_script

Language = Literal["lep", "sip"]
Kind = Literal["audio", "text", "translation", "document", "pronunciation"]
Decision = Literal["approve", "reject", "correct"]
SCRIPTS = {"lep": "Lepc", "sip": "Tibt"}
CONSENT_VERSION = "community-v1"
CONSENT_NOTICE = (
    "I am at least 18 and choose to contribute. I created this material or have "
    "permission to submit it, including from every person identifiable in a recording "
    "or document. Authorized reviewers may inspect and correct it for Himalayan Lingua AI. "
    "If I separately opt in, approved material may be used privately to train language "
    "models. Contributions are retained while the project needs them, until withdrawn. "
    "I can withdraw from my contribution list. Withdrawal removes project-held content "
    "and triggers removal from derived exports. Models already trained on an export "
    "may require separate review. Voice synthesis and public redistribution are outside this consent."
)
Text = Annotated[str, Field(max_length=4000)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Credentials(Strict):
    username: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]{2,39}$")
    password: str = Field(min_length=12, max_length=128)


class Content(Strict):
    language: Language
    kind: Kind
    text: Text = ""
    translation: Text = ""
    target_language: Literal["eng", "hin"] | None = None
    provenance: str = Field(max_length=1000, pattern=r"\S")

    @model_validator(mode="after")
    def validate_fields(self):
        if (
            self.kind in {"text", "translation", "pronunciation"}
            and not self.text.strip()
        ):
            raise ValueError("This contribution requires native-script text")
        if self.text.strip():
            native_text(self.text, self.language)
        if self.kind == "translation":
            if not self.target_language or not self.translation.strip():
                raise ValueError("Translation text and its language are required")
        elif self.target_language or self.translation:
            raise ValueError(
                "Translation fields apply only to translation contributions"
            )
        return self


def native_text(text, language):
    if SCRIPTS[language] not in letters_by_script(text):
        raise ValueError(
            "Text must contain letters in the selected language's native script"
        )


class Consent(Strict):
    version: Literal["community-v1"]
    accepted: Literal[True]
    training: bool = False


class Submission(Strict):
    id: UUID
    content: Content
    consent: Consent


class Revision(Strict):
    version: int = Field(ge=1)
    content: Content
    consent: Consent


class Review(Strict):
    version: int = Field(ge=1)
    decision: Decision
    note: str = Field(max_length=1000, pattern=r"\S")
    text: Text = ""
    translation: Text = ""
    pages: list[Text] = Field(default_factory=list, max_length=50)
    language_confirmed: bool = False


class Version(Strict):
    version: int = Field(ge=1)
