"""Dependency-free inline SVG chart helpers for self-contained reports."""

from __future__ import annotations

import html
from collections.abc import Sequence

_WIDTH = 640
_HEIGHT = 250
_MARGIN_LEFT = 58
_MARGIN_RIGHT = 18
_MARGIN_TOP = 34
_MARGIN_BOTTOM = 42


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _chart_frame(title: str, y_label: str, width: int = _WIDTH, height: int = _HEIGHT) -> str:
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="auto" '
        f'role="img" aria-label="{_esc(title)}" xmlns="http://www.w3.org/2000/svg">'
        f"<title>{_esc(title)}</title>"
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>'
        f'<text x="{_MARGIN_LEFT}" y="22" font-family="system-ui,sans-serif" '
        f'font-size="14" font-weight="600" fill="#1f2937">{_esc(title)}</text>'
        f'<text x="14" y="{_MARGIN_TOP}" font-family="system-ui,sans-serif" font-size="10" '
        f'fill="#6b7280" transform="rotate(-90 14 {_MARGIN_TOP})">{_esc(y_label)}</text>'
    )


def _axis(
    *,
    width: int,
    height: int,
    y_max: float,
    y_min: float = 0.0,
    y_ticks: int = 4,
) -> str:
    plot_h = height - _MARGIN_TOP - _MARGIN_BOTTOM
    plot_w = width - _MARGIN_LEFT - _MARGIN_RIGHT
    parts = [
        f'<line x1="{_MARGIN_LEFT}" y1="{height - _MARGIN_BOTTOM}" '
        f'x2="{width - _MARGIN_RIGHT}" y2="{height - _MARGIN_BOTTOM}" '
        f'stroke="#9ca3af" stroke-width="1"/>',
        f'<line x1="{_MARGIN_LEFT}" y1="{_MARGIN_TOP}" x2="{_MARGIN_LEFT}" '
        f'y2="{height - _MARGIN_BOTTOM}" stroke="#9ca3af" stroke-width="1"/>',
    ]
    span = max(y_max - y_min, 1e-9)
    for tick in range(y_ticks + 1):
        fraction = tick / y_ticks
        value = y_min + span * fraction
        y = _MARGIN_TOP + plot_h * (1 - fraction)
        parts.append(
            f'<line x1="{_MARGIN_LEFT}" y1="{y:.1f}" x2="{width - _MARGIN_RIGHT}" '
            f'y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{_MARGIN_LEFT - 8}" y="{y + 3:.1f}" text-anchor="end" '
            f'font-family="system-ui,sans-serif" font-size="9" fill="#6b7280">'
            f"{_esc(_compact(value))}</text>"
        )
    parts.append(
        f'<rect x="{_MARGIN_LEFT}" y="{_MARGIN_TOP}" width="{plot_w}" height="{plot_h}" '
        f'fill="none" stroke="none"/>'
    )
    return "".join(parts)


def _compact(value: float) -> str:
    magnitude = abs(value)
    if magnitude >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if magnitude >= 10_000:
        return f"{value / 1_000:.1f}k"
    if magnitude >= 100:
        return f"{value:.0f}"
    if magnitude >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}"


def histogram_svg(
    values: Sequence[float],
    *,
    title: str,
    unit: str,
    bins: int = 20,
) -> str:
    data = [float(value) for value in values if value is not None]
    if not data:
        return ""
    low = min(data)
    high = max(data)
    if high == low:
        high = low + max(1.0, abs(low) * 0.1)
    bin_count = max(1, min(bins, max(4, len(data) // 2)))
    width = (high - low) / bin_count
    counts = [0] * bin_count
    for value in data:
        index = int((value - low) / width)
        counts[min(index, bin_count - 1)] += 1
    peak = max(counts) or 1
    parts = [
        _chart_frame(title, f"count ({unit})"),
        _axis(width=_WIDTH, height=_HEIGHT, y_max=float(peak)),
    ]
    plot_w = _WIDTH - _MARGIN_LEFT - _MARGIN_RIGHT
    plot_h = _HEIGHT - _MARGIN_TOP - _MARGIN_BOTTOM
    bar_w = plot_w / bin_count
    for index, count in enumerate(counts):
        bar_h = plot_h * count / peak
        x = _MARGIN_LEFT + index * bar_w + 1
        y = _HEIGHT - _MARGIN_BOTTOM - bar_h
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(1.0, bar_w - 2):.1f}" '
            f'height="{bar_h:.1f}" fill="#2563eb" opacity="0.82"/>'
        )
    parts.append(
        f'<text x="{_MARGIN_LEFT}" y="{_HEIGHT - 12}" font-family="system-ui,sans-serif" '
        f'font-size="9" fill="#6b7280">{_esc(_compact(low))} {_esc(unit)}</text>'
    )
    parts.append(
        f'<text x="{_WIDTH - _MARGIN_RIGHT}" y="{_HEIGHT - 12}" text-anchor="end" '
        f'font-family="system-ui,sans-serif" font-size="9" fill="#6b7280">'
        f"{_esc(_compact(high))} {_esc(unit)}</text>"
    )
    parts.append("</svg>")
    return "".join(parts)


def bar_series_svg(
    labels: Sequence[str],
    values: Sequence[float],
    *,
    title: str,
    unit: str,
) -> str:
    data = [max(0.0, float(value)) for value in values]
    if not data:
        return ""
    peak = max(data) or 1.0
    parts = [
        _chart_frame(title, unit),
        _axis(width=_WIDTH, height=_HEIGHT, y_max=peak),
    ]
    plot_w = _WIDTH - _MARGIN_LEFT - _MARGIN_RIGHT
    plot_h = _HEIGHT - _MARGIN_TOP - _MARGIN_BOTTOM
    bar_w = plot_w / len(data)
    for index, value in enumerate(data):
        bar_h = plot_h * value / peak
        x = _MARGIN_LEFT + index * bar_w + 1
        y = _HEIGHT - _MARGIN_BOTTOM - bar_h
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(1.0, bar_w - 2):.1f}" '
            f'height="{bar_h:.1f}" fill="#0f766e" opacity="0.82"/>'
        )
    if labels:
        parts.append(
            f'<text x="{_MARGIN_LEFT}" y="{_HEIGHT - 12}" font-family="system-ui,sans-serif" '
            f'font-size="9" fill="#6b7280">{_esc(labels[0])}</text>'
        )
        parts.append(
            f'<text x="{_WIDTH - _MARGIN_RIGHT}" y="{_HEIGHT - 12}" text-anchor="end" '
            f'font-family="system-ui,sans-serif" font-size="9" fill="#6b7280">'
            f"{_esc(labels[-1])}</text>"
        )
    parts.append("</svg>")
    return "".join(parts)


def line_series_svg(
    values: Sequence[float],
    *,
    title: str,
    unit: str,
) -> str:
    data = [float(value) for value in values]
    if not data:
        return ""
    low = min(data)
    high = max(data)
    if high == low:
        high = low + max(1.0, abs(low) * 0.1)
    span = high - low
    y_min = max(0.0, low - span * 0.1)
    y_max = high + span * 0.1
    if y_max == y_min:
        y_max = y_min + 1.0
    parts = [
        _chart_frame(title, unit),
        _axis(width=_WIDTH, height=_HEIGHT, y_max=y_max, y_min=y_min),
    ]
    plot_w = _WIDTH - _MARGIN_LEFT - _MARGIN_RIGHT
    plot_h = _HEIGHT - _MARGIN_TOP - _MARGIN_BOTTOM
    denominator = max(1, len(data) - 1)
    points: list[str] = []
    for index, value in enumerate(data):
        x = _MARGIN_LEFT + plot_w * index / denominator
        y = _MARGIN_TOP + plot_h * (1 - (value - y_min) / (y_max - y_min))
        points.append(f"{x:.1f},{y:.1f}")
    if len(points) == 1:
        point_x, point_y = points[0].split(",")
        parts.append(f'<circle cx="{point_x}" cy="{point_y}" r="3" fill="#b45309"/>')
    else:
        parts.append(
            f'<polyline points="{" ".join(points)}" fill="none" stroke="#b45309" stroke-width="2"/>'
        )
    parts.append(
        f'<text x="{_MARGIN_LEFT}" y="{_HEIGHT - 12}" font-family="system-ui,sans-serif" '
        f'font-size="9" fill="#6b7280">sample 1</text>'
    )
    parts.append(
        f'<text x="{_WIDTH - _MARGIN_RIGHT}" y="{_HEIGHT - 12}" text-anchor="end" '
        f'font-family="system-ui,sans-serif" font-size="9" fill="#6b7280">'
        f"sample {len(data)}</text>"
    )
    parts.append("</svg>")
    return "".join(parts)
