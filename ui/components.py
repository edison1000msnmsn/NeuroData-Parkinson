from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st


def _icon_svg(name: str) -> str:
    icons = {
        "database": """
            <svg viewBox="0 0 24 24" aria-hidden="true"><ellipse cx="12" cy="5" rx="7" ry="3"></ellipse><path d="M5 5v6c0 1.7 3.1 3 7 3s7-1.3 7-3V5"></path><path d="M5 11v6c0 1.7 3.1 3 7 3s7-1.3 7-3v-6"></path></svg>
        """,
        "activity": """
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 12h4l2.2-6 4.6 12 2.2-6h5"></path></svg>
        """,
        "brain": """
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 4.5A3.5 3.5 0 0 0 5.5 8v.4A3.8 3.8 0 0 0 3 12a3.8 3.8 0 0 0 2.5 3.6v.4A3.5 3.5 0 0 0 9 19.5"></path><path d="M15 4.5A3.5 3.5 0 0 1 18.5 8v.4A3.8 3.8 0 0 1 21 12a3.8 3.8 0 0 1-2.5 3.6v.4a3.5 3.5 0 0 1-3.5 3.5"></path><path d="M9 4.5v15"></path><path d="M15 4.5v15"></path><path d="M9 9h2"></path><path d="M13 15h2"></path></svg>
        """,
    }
    return icons.get(name, icons["activity"])


def page_header(title: str, description: str, eyebrow: str | None = None) -> None:
    if eyebrow:
        st.markdown(f"<div class='clinical-kicker'>{escape(eyebrow)}</div>", unsafe_allow_html=True)
    st.markdown(f"<h1 class='clinical-title'>{escape(title)}</h1>", unsafe_allow_html=True)
    st.markdown(f"<p class='clinical-copy'>{escape(description)}</p>", unsafe_allow_html=True)


def clinical_notice(text: str) -> None:
    st.markdown(f"<div class='notice'>{escape(text)}</div>", unsafe_allow_html=True)


def metric_strip(items: list[tuple[str, object]]) -> None:
    for label, value in items[:4]:
        st.metric(str(label), str(value))


def process_stepper(active: str | None = None) -> None:
    steps = [
        ("01", "Cargar"),
        ("02", "Validar"),
        ("03", "Explorar"),
        ("04", "Preparar"),
        ("05", "Modelar"),
        ("06", "Evaluar"),
        ("07", "Predecir"),
    ]
    for number, title in steps:
        marker = "Activo" if active and active.lower() == title.lower() else "Pendiente"
        st.write(f"**{number}. {title}** - {marker}")


def capability_cards() -> None:
    cards = [
        ("database", "Control del dataset", "Carga, valida variable objetivo y conserva el mismo archivo activo durante todo el flujo."),
        ("activity", "Calidad y preparacion", "Revisa faltantes, duplicados, outliers, escalado y separacion train/test antes de modelar."),
        ("brain", "Modelado clinico", "Compara modelos y estima a que clase se parece un nuevo registro con una salida visual clara."),
    ]
    markup = ["<div class='capability-grid'>"]
    for icon, title, body in cards:
        markup.append(
            '<div class="capability-card">'
            f'<div class="capability-icon">{_icon_svg(icon)}</div>'
            f'<div class="capability-title">{escape(title)}</div>'
            f'<div class="capability-body">{escape(body)}</div>'
            "</div>"
        )
    markup.append("</div>")
    st.markdown("".join(markup), unsafe_allow_html=True)


def status_tag(label: str, status: str = "ok") -> str:
    klass = {"ok": "status-ok", "warn": "status-warn", "danger": "status-danger"}.get(status, "")
    return f"<span class='status-tag {klass}'>{escape(label)}</span>"


def findings_table(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["Estado", "Hallazgo", "Por que importa", "Accion"])


def info_panel(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="finding-card">
            <h3>{escape(title)}</h3>
            <p class="small-muted">{escape(body)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
