"""JSON and Markdown report exporter for on-demand executive briefings."""
import json
from datetime import datetime


class ReportExporter:
    """Exports NewsBot 2.0 analysis payloads to JSON or Markdown."""

    @staticmethod
    def to_json(payload: dict, filepath: str) -> str:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)
        return filepath

    @staticmethod
    def to_markdown(report: dict) -> str:
        ts = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
        cls = report.get("classification", {})
        sent = report.get("sentiment", {})
        return (
            f"# NewsBot 2.0 Intelligence Brief ({ts})\n\n"
            f"- **Primary Category:** {cls.get('primary_category')} ({cls.get('confidence', 0):.1%})\n"
            f"- **Sentiment:** {sent.get('label')} ({sent.get('compound', 0):+.3f})\n"
            f"- **Summary:** {report.get('summary_balanced', '')}\n"
        )
