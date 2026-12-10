"""Request and response models of the REST routes in app/server.py, for validation and the OpenAPI page (/api/docs).

The examples are real responses of the service for clips in app/examples/ and a 2.3 s test clip.
"""
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# /api/explain for app/examples/fake_mms_hi.wav (F-01, CPU)
EXPLAIN_EXAMPLE = json.loads(
    '{"verdict": "likely AI-generated", "p_fake": 0.999967, "threshold": 0.00106, "duration_s": 5.72, "model": '
    '"F-01", "processing_seconds": 10.35, "saliency": {"frame_seconds": 0.05, "values": [0.0065, 0.0222, 0.0196, '
    '0.0024, 0.0084, 0.0517, 0.0552, 0.0022, 0.007, 0.0309, 0.0158, 0.0044, 0.0012, 0.0041, 0.0556, 0.0376, 0.1146,'
    ' 0.1895, 0.1705, 0.1892, 0.1402, 0.092, 0.1648, 0.1787, 0.2313, 0.0535, 0.024, 0.0027, 0.001, 0.007, 0.0592, '
    '0.0077, 0.0039, 0.0343, 0.1197, 0.0142, 0.025, 0.124, 0.3012, 1.0, 0.6665, 0.775, 0.4389, 0.0824, 0.0099, '
    '0.0333, 0.0482, 0.011, 0.0124, 0.0086, 0.0325, 0.0377, 0.0071, 0.0435, 0.0067, 0.0102, 0.0311, 0.0128, 0.0057,'
    ' 0.0885, 0.2575, 0.1222, 0.0276, 0.015, 0.0045, 0.003, 0.0078, 0.0101, 0.022, 0.0103, 0.0764, 0.3148, 0.0773, '
    '0.0034, 0.0533, 0.3511, 0.076, 0.0171, 0.0428, 0.365, 0.0311, 0.0037, 0.0578, 0.022, 0.0107, 0.0061, 0.0047, '
    '0.0068, 0.0049, 0.0089, 0.0582, 0.06, 0.0042, 0.0088, 0.0627, 0.0299, 0.0025, 0.0074, 0.0595, 0.0382, 0.0044, '
    '0.0349, 0.0552, 0.0074, 0.0057, 0.011, 0.0091, 0.0033, 0.0053, 0.0101, 0.0353, 0.0092, 0.01, 0.0106, 0.0075], '
    '"top_peaks_s": [1.975, 2.075, 3.975], "share_per_second": [0.1164, 0.3042, 0.2781, 0.2186, 0.0575, 0.0253]}}')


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


class Saliency(BaseModel):
    frame_seconds: float = Field(description="Length of one frame of values (0.05 s)")
    values: list[float] = Field(description="Saliency (gradient of p_fake with respect to the input, smoothed over "
                                            "20 ms) averaged over each frame and scaled so that the largest is 1")
    top_peaks_s: list[float] = Field(description="Times (s, frame centres) of the 3 highest peaks, highest first")
    share_per_second: list[float] = Field(description="Share of the total saliency in each second of the clip "
                                                      "(sums to 1)")


class ExplainResponse(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [EXPLAIN_EXAMPLE]})

    verdict: Literal["likely real", "uncertain", "likely AI-generated"] = Field(
        description="As for /api/predict. A score is not proof that a recording is fake.")
    p_fake: float = Field(ge=0, le=1, description="Probability that the clip is AI-generated; compare with threshold")
    threshold: float = Field(description="Decision threshold: p_fake at or above it counts as fake")
    duration_s: float = Field(description="Seconds of audio scored, after edge silence is trimmed")
    model: str = Field(description="Model release")
    processing_seconds: float = Field(description="Time spent on the verdict and the saliency on the server")
    saliency: Saliency = Field(description="Where the score is most sensitive (not proof of where a fake is)")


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
