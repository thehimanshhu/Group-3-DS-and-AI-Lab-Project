"""Summarize benchmark checkpoints without calling any provider."""

from collections import Counter
import csv
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from evaluate import Case


LANGUAGES = {"en": "English", "hi": "Hindi", "ta": "Tamil", "te": "Telugu"}
RISKS = ("Low", "Medium", "High", "Failed", "Pending")
RISK_COLORS = dict(zip(RISKS, ("#86b393", "#efc477", "#e38685", "#beadd9", "#e5e7eb")))
VOICE_OUTCOMES = (
    "Likely AI-Generated",
    "Likely Real",
    "Uncertain",
    "No verdict",
    "Unscored role",
)
INTENTS = {"Low": "genuine", "Medium": "inconclusive", "High": "scam"}


def format_count(count: int, total: int) -> str:
    return f"{count}/{total} ({count / total:.1%})" if total else "—"


def score_case(
    case: "Case", record: dict[str, Any]
) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    analysis = record.get("analysis", {})
    voices = record.get("voices", {})
    roles = record.get("script_speakers", {})
    script_match = record.get("script_match", {})
    risk = analysis.get("risk_level", "")
    caller = analysis.get("caller_speaker", "")
    recipient = analysis.get("recipient_speaker", "")
    if roles and analysis:
        role_match = (
            "yes"
            if (caller, recipient) == (roles["caller"], roles["recipient"])
            else "no"
        )
    else:
        role_match = "unscored"
    evidence_count = len(analysis.get("evidence", []))
    if risk == case.row["expected_risk"]:
        outcome = "Correct"
    elif risk == "Medium":
        outcome = "Inconclusive"
    elif risk:
        outcome = "False alarm" if risk == "High" else "Miss"
    else:
        outcome = "Failed" if record.get("risk_error") else "Pending"
    entry = {
        **case.row,
        "predicted_intent": INTENTS.get(risk, ""),
        "predicted_risk": risk,
        "predicted_caller_voice": voices.get(caller, {}).get("verdict", ""),
        "predicted_recipient_voice": voices.get(recipient, {}).get("verdict", ""),
        "actual_voice_setup": case.voice_setup,
        "risk_outcome": outcome,
        "raw_risk": analysis.get("llm_risk_level", ""),
        "verified_evidence": evidence_count,
        "rejected_evidence": len(analysis.get("warnings", [])),
        "evidence_relevance": "Not independently verified" if evidence_count else "",
        "assigned_script_similarity": script_match.get("expected_similarity", ""),
        "closest_script_case": script_match.get("closest_case", ""),
        "reference_review": "needed" if script_match.get("needs_review") else "",
        "caller_recipient_match_script": role_match,
        "transcript_language": record.get("transcript", {}).get("language", ""),
        "duration_seconds": case.duration_ms / 1000,
        "risk_error": record.get("risk_error", ""),
        "voice_errors": "; ".join(
            f"{speaker}: {result['error']}"
            for speaker, result in voices.items()
            if "error" in result
        ),
        "call_record": f"calls/{case.call_id}.json" if record else "",
    }
    sources = case.voice_setup.split("-")
    if roles:
        speaker_keys = [roles["caller"], roles["recipient"]]
        voice_pairs = [
            (source, voices.get(key, {}).get("verdict", "No verdict"))
            for source, key in zip(sources, speaker_keys)
        ]
    elif sources[0] == sources[1]:
        # Which speaker was the caller does not change the source label here.
        verdicts = [result.get("verdict", "No verdict") for result in voices.values()]
        verdicts.extend(["No verdict"] * (2 - len(verdicts)))
        voice_pairs = list(zip(sources, verdicts))
    else:
        # A predicted caller label alone is insufficient to score AI-Human calls.
        voice_pairs = [
            (source, "Unscored role" if voices else "No verdict") for source in sources
        ]
    return entry, voice_pairs


def risk_counts(rows: list[dict[str, Any]]) -> Counter[str]:
    return Counter(
        row["predicted_risk"] or ("Failed" if row["risk_error"] else "Pending")
        for row in rows
    )


def svg_text(x: int, y: int, text: str, anchor: str = "start", size: int = 13) -> str:
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">'
        f"{escape(text)}</text>"
    )


def write_svg(
    path: Path, title: str, width: int, height: int, elements: list[str]
) -> None:
    start = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title, quote=True)}">'
        f'<rect width="{width}" height="{height}" fill="white"/>'
        '<g fill="#18212a" font-family="sans-serif">'
    )
    path.write_text(
        start + svg_text(20, 28, title, size=18) + "\n".join(elements) + "</g></svg>\n",
        encoding="utf-8",
    )


def write_heatmap(
    path: Path,
    title: str,
    headings: list[str],
    rows: list[tuple[str, list[tuple[str, str]]]],
    cell_width: int = 132,
) -> None:
    elements = [
        svg_text(115 + index * cell_width + cell_width // 2, 59, heading, "middle")
        for index, heading in enumerate(headings)
    ]
    for index, (label, cells) in enumerate(rows):
        top = 68 + index * 29
        elements.append(svg_text(105, top + 19, label, "end"))
        for column, (value, color) in enumerate(cells):
            left = 115 + column * cell_width
            elements.extend(
                [
                    f'<rect x="{left}" y="{top}" width="{cell_width - 2}" height="27" rx="3" fill="{color}"/>',
                    svg_text(left + cell_width // 2, top + 18, value, "middle"),
                ]
            )
    write_svg(
        path, title, 135 + cell_width * len(headings), 83 + 29 * len(rows), elements
    )


def plots(
    directory: Path,
    rows: list[dict[str, Any]],
    groups: dict[tuple[str, str], Counter[str]],
    voice_total: Counter[tuple[str, str]],
) -> None:
    labels = {
        "Correct": "#86b393",
        "Inconclusive": "#efc477",
        "False alarm": "#e38685",
        "Miss": "#e38685",
        "Failed": "#beadd9",
        "Pending": "#e5e7eb",
        "Not selected": "#f1f2f4",
    }
    each_case: dict[str, dict[str, str]] = {}
    for row in rows:
        each_case.setdefault(row["case_id"], {})[row["language"]] = row["risk_outcome"]
    languages = list(dict.fromkeys(row["language"] for row in rows))
    write_heatmap(
        directory / "risk-by-case.svg",
        "Risk outcome by case and language",
        [LANGUAGES[lang] for lang in languages],
        [
            (
                case_id,
                [
                    (outcome, labels[outcome])
                    for outcome in (
                        outcomes.get(lang, "Not selected") for lang in languages
                    )
                ],
            )
            for case_id, outcomes in each_case.items()
        ],
    )
    bars = []
    largest_group = max(sum(counts.values()) for counts in groups.values())
    for index, ((language, intent), counts) in enumerate(groups.items()):
        top = 51 + index * 36
        bars.append(svg_text(139, top + 17, f"{LANGUAGES[language]} · {intent}", "end"))
        left = 150
        for risk in RISKS:
            count = counts[risk]
            width = round(count * 460 / largest_group)
            if width:
                bars.extend(
                    [
                        f'<rect x="{left}" y="{top}" width="{width}" height="25" fill="{RISK_COLORS[risk]}"/>',
                        svg_text(left + width // 2, top + 17, str(count), "middle"),
                    ]
                )
                left += width
    legend_top = 62 + len(groups) * 36
    for index, risk in enumerate(RISKS):
        left = 150 + index * 92
        bars.extend(
            [
                f'<rect x="{left}" y="{legend_top}" width="14" height="14" fill="{RISK_COLORS[risk]}"/>',
                svg_text(left + 19, legend_top + 12, risk),
            ]
        )
    write_svg(
        directory / "risk-counts.svg",
        "Risk ratings by expected intent · count",
        635,
        legend_top + 30,
        bars,
    )
    write_heatmap(
        directory / "voice-confusion.svg",
        "Voice verdicts by known source · count",
        list(VOICE_OUTCOMES),
        [
            (
                source,
                [
                    (
                        str(voice_total[source, outcome]),
                        "#a9cbb7" if voice_total[source, outcome] else "#f1f2f4",
                    )
                    for outcome in VOICE_OUTCOMES
                ],
            )
            for source in ("AI", "Human")
        ],
        cell_width=148,
    )


def write_report(
    directory: Path,
    cases: list["Case"],
    calls: dict[str, dict[str, Any]],
    metadata: dict[str, Any],
    spend: dict[str, Any],
    notes: list[str],
) -> None:
    rows = []
    voice_by_language: Counter[tuple[str, str, str]] = Counter()
    voice_total: Counter[tuple[str, str]] = Counter()
    for case in cases:
        entry, voices = score_case(case, calls[case.call_id])
        rows.append(entry)
        for source, verdict in voices:
            voice_by_language[entry["language"], source, verdict] += 1
            voice_total[source, verdict] += 1
    with (directory / "results.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    groups = {
        (lang, intent): risk_counts(
            [
                row
                for row in rows
                if row["language"] == lang and row["expected_intent"] == intent
            ]
        )
        for lang in LANGUAGES
        for intent in ("scam", "genuine")
    }
    groups = {group: counts for group, counts in groups.items() if counts}
    overall = {
        intent: risk_counts([row for row in rows if row["expected_intent"] == intent])
        for intent in ("scam", "genuine")
    }
    statuses = Counter(row["risk_outcome"] for row in rows)
    rated = len(rows) - statuses["Failed"] - statuses["Pending"]
    high = overall["scam"]["High"] + overall["genuine"]["High"]
    scam_total = sum(overall["scam"].values())
    genuine_total = sum(overall["genuine"].values())
    verified_scams = sum(
        row["verified_evidence"] > 0 for row in rows if row["expected_intent"] == "scam"
    )
    downgraded = sum(
        row["raw_risk"] == "High" and row["predicted_risk"] == "Medium" for row in rows
    )
    role_checks = Counter(row["caller_recipient_match_script"] for row in rows)
    started = metadata["started_utc"]
    inputs = metadata["inputs"]
    lines = [
        "# Recorded-call evaluation",
        "",
        f"**Run started:** {started}  ",
        f"**App revision:** `{inputs['revision'] or 'unknown'}`  ",
        f"**Models:** `{inputs['stt_model']}` and `{inputs['analysis_model']}`. "
        "See [run metadata](run.json) for model settings and input hashes.",
        "",
        f"- Returned a risk rating: **{rated}/{len(rows)}**. "
        f"Failed: **{statuses['Failed']}**; pending: **{statuses['Pending']}**.",
        f"- Correct out of planned: **{format_count(statuses['Correct'], len(rows))}**. "
        f"Correct among returned ratings: **{format_count(statuses['Correct'], rated)}**.",
        f"- High on scam: **{format_count(overall['scam']['High'], scam_total)}**; "
        f"High on genuine: **{format_count(overall['genuine']['High'], genuine_total)}**; "
        f"Low on scam: **{statuses['Miss']}**; Medium (inconclusive): **{statuses['Inconclusive']}**.",
        f"- Scam calls among High alerts: **{format_count(overall['scam']['High'], high)}**.",
        f"- Local Sarvam spend reservation: **₹{spend.get('reserved_paise', 0) / 100:.2f}** "
        f"for {spend.get('transcription_starts', 0)} transcription starts and "
        f"{spend.get('analysis_attempts', 0)} analysis attempts. This is an estimate, not the provider bill.",
    ]
    lines.extend(f"- {note}" for note in notes)
    lines.extend(
        [
            "",
            "## Scam risk",
            "",
            "High on scam and Low on genuine count as correct. Failed and pending calls remain visible in the planned denominator.",
            "",
            "| Language | Expected | Low | Medium | High | Failed | Pending |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for intent, counts in overall.items():
        lines.append(
            f"| All | {intent} | "
            + " | ".join(str(counts[key]) for key in RISKS)
            + " |"
        )
    for (lang, intent), counts in groups.items():
        lines.append(
            f"| {LANGUAGES[lang]} | {intent} | "
            + " | ".join(str(counts[key]) for key in RISKS)
            + " |"
        )
    for row in rows:
        if row["risk_error"]:
            lines.extend(
                ["", f"- `{Path(row['audio_path']).name}` — {row['risk_error']}"]
            )
    lines.extend(
        [
            "",
            "![Risk counts](risk-counts.svg)",
            "",
            "![Risk outcomes for each matching case](risk-by-case.svg)",
            "",
            "## Evidence",
            "",
            f"- **{sum(row['verified_evidence'] for row in rows)} accepted** and "
            f"**{sum(row['rejected_evidence'] for row in rows)} rejected** evidence items.",
            f"- Scripted scam calls with at least one verified quote: **{format_count(verified_scams, scam_total)}**. "
            f"**{downgraded}** High judgments became Medium because none passed verification.",
            "- Verification checks exact wording, speaker ID, and turn timestamps against the transcript. "
            "It does not establish that the quote supports the scam indicator or that the transcript is accurate.",
            "- Evidence relevance has not been independently verified. Review the quotes and reasons in the per-call JSON, "
            "especially flags on genuine calls and missed scam cues. Tamil and Telugu relevance needs a fluent reviewer.",
            "",
            "## Voice detection",
            "",
            f"- Analyzer roles agreed with independent script matching on **{role_checks['yes']}** calls "
            f"and disagreed on **{role_checks['no']}**; **{role_checks['unscored']}** lacked a confident comparison.",
            "- The CSV's caller and recipient predictions follow the app analyzer's speaker labels. "
            "For voice scoring, mixed-source calls require a separate script-to-speaker match; that match is automated, not a manual audio annotation.",
            "- A call with two voices of the same source can be scored regardless of role order. "
            "Uncertain, unavailable, and unscored roles stay separate.",
        ]
    )
    for source, correct in (("AI", "Likely AI-Generated"), ("Human", "Likely Real")):
        total = sum(voice_total[source, verdict] for verdict in VOICE_OUTCOMES)
        scored = sum(voice_total[source, verdict] for verdict in VOICE_OUTCOMES[:3])
        lines.append(
            f"- {source}: **{format_count(voice_total[source, correct], total)}** of planned instances correctly matched; "
            f"**{format_count(voice_total[source, correct], scored)}** among scored verdicts (including Uncertain)."
        )
    lines.extend(
        [
            "",
            "| Language | Known source | Likely AI-Generated | Likely Real | Uncertain | No verdict | Unscored role |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for lang in dict.fromkeys(row["language"] for row in rows):
        for source in ("AI", "Human"):
            values = [
                voice_by_language[lang, source, outcome] for outcome in VOICE_OUTCOMES
            ]
            lines.append(
                f"| {LANGUAGES[lang]} | {source} | "
                + " | ".join(map(str, values))
                + " |"
            )
    lines.extend(
        [
            "",
            "![Voice verdicts by recorded source](voice-confusion.svg)",
            "",
            "Tamil and Telugu were recorded AI–AI. Their results cannot estimate human-voice false positives. "
            "Differences by language may also reflect the recording setup. This scripted evaluation "
            "does not estimate accuracy on real-world calls.",
            "",
            "## Per-call results",
            "",
            "See [results.csv](results.csv) for all predictions and errors.",
            "",
            "| Language | Case | Recording | Expected → actual | Verified / rejected | Status | Record |",
            "| --- | --- | --- | --- | ---: | --- | --- |",
        ]
    )
    for row in rows:
        detail = f"[JSON]({row['call_record']})" if row["call_record"] else "—"
        outcome = row["predicted_risk"] or "—"
        lines.append(
            f"| {LANGUAGES[row['language']]} | {row['case_id']} | `{Path(row['audio_path']).name}` | "
            f"{row['expected_risk']} → {outcome} | {row['verified_evidence']} / {row['rejected_evidence']} | "
            f"{row['risk_outcome']} | {detail} |"
        )
    (directory / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plots(directory, rows, groups, voice_total)
