import logging
from typing import Dict, Any
from datetime import datetime
from jinja2 import Template

logger = logging.getLogger(__name__)

class ReportGenerator:
    """Generates formatted reports for risk assessments"""

    def generate_html_report(self, aggregated: Dict[str, Any], recommendations: Any) -> str:
        try:
            template_str = """
            <html>
            <head><title>Supply Chain Risk Report</title></head>
            <body>
                <h1>Supply Chain Risk Report — {{ date }}</h1>
                <h2>Overall Probability: {{ score }}</h2>
                <pre>{{ aggregated | pprint }}</pre>
                <h3>Recommendations:</h3>
                <ul>
                {% for rec in recommendations %}
                    <li><b>{{ rec.priority.upper() }}</b>: {{ rec.action }} ({{ rec.timeline }})</li>
                {% endfor %}
                </ul>
            </body>
            </html>
            """
            template = Template(template_str)
            html = template.render(
                date=datetime.now().strftime("%Y-%m-%d %H:%M"),
                score=aggregated.get("overall_probability", 0.0),
                aggregated=aggregated,
                recommendations=recommendations,
                pprint=lambda x: x
            )
            return html
        except Exception as e:
            logger.error(f"Report generation error: {e}")
            return "<html><body>Error generating report</body></html>"

    def generate_text_summary(self, aggregated: Dict[str, Any], recommendations: Any) -> str:
        try:
            lines = [
                f"Supply Chain Risk Report — {datetime.now().isoformat()}",
                f"Overall Risk Probability: {aggregated.get('overall_probability', 0.0)}",
                "Recommendations:"
            ]
            for rec in recommendations:
                lines.append(f"- [{rec['priority']}] {rec['action']} ({rec.get('timeline', '')})")
            return "\n".join(lines)
        except Exception as e:
            logger.error(f"Text summary generation error: {e}")
            return "Error generating summary"
