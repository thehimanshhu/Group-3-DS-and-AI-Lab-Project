"""Request and response models of the REST routes in app/server.py, for validation and the OpenAPI page (/api/docs).

The examples are real responses of the Cloud Run service for the clips in app/examples/ and two test clips.
"""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictResponse(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"verdict": "likely AI-generated", "p_fake": 0.999967, "threshold": 0.00106,
         "uncertain_band": [0.00094, 0.00346], "duration_s": 5.72, "model": "F-01", "processing_seconds": 5.64},
        {"verdict": "likely real", "p_fake": 5.3e-05, "threshold": 0.00106, "uncertain_band": [0.00094, 0.00346],
         "duration_s": 6.88, "model": "F-01", "processing_seconds": 8.04},
    ]})

    verdict: Literal["likely real", "uncertain", "likely AI-generated"] = Field(
        description="likely real if p_fake is below uncertain_band[0], likely AI-generated if it is at or above "
                    "uncertain_band[1], uncertain in between. A score is not proof that a recording is fake.")
    p_fake: float = Field(ge=0, le=1, description="Probability that the clip is AI-generated (mean over 4 s windows "
                                                  "every 2 s, 6 decimals); compare with threshold")
    threshold: float = Field(description="Decision threshold: p_fake at or above it counts as fake (5% false alarms "
                                         "on development data)")
    uncertain_band: tuple[float, float] = Field(description="[low, high]: thresholds at 10% and 1% false alarms; "
                                                            "p_fake between them gives the verdict uncertain")
    duration_s: float = Field(description="Seconds of audio scored, after edge silence is trimmed")
    model: str = Field(description="Model release")
    processing_seconds: float = Field(description="Time spent scoring on the server")


class ClipLengthError(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"error": "clip_too_short",
         "message": "This clip is 2.3 s long. Please upload a clip between 4 and 30 seconds.",
         "duration_s": 2.3, "min_seconds": 4.0, "max_seconds": 30.0},
    ]})

    error: Literal["clip_too_short", "clip_too_long"]
    message: str
    duration_s: float = Field(description="Length of the decoded clip")
    min_seconds: float
    max_seconds: float


class AudioErrorResponse(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"error": "unreadable", "message": "Could not read the audio file (CalledProcessError)."},
    ]})

    error: Literal["unreadable", "no_speech"] = Field(
        description="unreadable: neither soundfile nor ffmpeg can decode the file; no_speech: less than 1 s of speech "
                    "is left after edge silence is trimmed")
    message: str


class RequestError(BaseModel):
    """400, 413 and 415."""
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"error": "unsupported_type", "message": "Unsupported file type '.md'. Send wav, mp3, m4a or ogg."},
    ]})

    error: Literal["empty_file", "file_too_large", "unsupported_type"]
    message: str


class DailyLimitError(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"error": "daily_limit_reached", "message": "Daily limit reached, please try again tomorrow.", "limit": 300},
    ]})

    error: Literal["daily_limit_reached"]
    message: str
    limit: int = Field(description="Scored clips allowed per container per UTC day")


class HealthResponse(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"status": "ok", "model": "F-01", "requests_today": 3, "daily_limit": 300},
    ]})

    status: Literal["ok"]
    model: str = Field(description="Model release")
    requests_today: int = Field(description="Clips scored by this container today (UTC), over all routes")
    daily_limit: int = Field(description="DAILY_REQUEST_LIMIT; 0 means no limit")
