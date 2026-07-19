import streamlit as st


DEFAULT_PREPROCESS_CONTROLS = {
    "missing_policy": "Imputar valores faltantes",
    "imputation": "median",
    "drop_duplicates": True,
    "scaling": "Estandarizacion Z-score",
    "test_size": 0.2,
    "balance_training": False,
}

FLOW_ORDER = [
    "Inicio",
    "Calidad de datos",
    "Analisis exploratorio",
    "Preparacion",
    "Entrenamiento",
    "Evaluacion",
    "Prediccion",
]


def init_state() -> None:
    st.session_state.setdefault("selected_dataset", None)
    st.session_state.setdefault("target_column", None)
    st.session_state.setdefault("preprocess_controls", DEFAULT_PREPROCESS_CONTROLS.copy())
    st.session_state.setdefault("processed_key", None)
    st.session_state.setdefault("processed_data", None)
    st.session_state.setdefault("model_pack", None)
    st.session_state.setdefault("prediction_result", None)
    st.session_state.setdefault("profile_html", None)
    st.session_state.setdefault("native_profile_ready", False)
    st.session_state.setdefault("primary_metric", "F1-score")
    st.session_state.setdefault("quality_analyzed", False)
    st.session_state.setdefault("flow_unlocked_index", 0)
    st.session_state.setdefault("flow_completed", False)
    st.session_state.setdefault("flow_confirmed_pages", [])


def invalidate_pipeline() -> None:
    st.session_state.processed_key = None
    st.session_state.processed_data = None
    st.session_state.model_pack = None
    st.session_state.prediction_result = None


def set_dataset(file_name: str, target_column: str | None = None) -> None:
    if st.session_state.get("selected_dataset") != file_name:
        st.session_state.selected_dataset = file_name
        st.session_state.target_column = target_column
        invalidate_pipeline()


def complete_page(page: str) -> None:
    confirmed = set(st.session_state.get("flow_confirmed_pages", []))
    confirmed.add(page)
    st.session_state.flow_confirmed_pages = sorted(confirmed, key=lambda p: FLOW_ORDER.index(p) if p in FLOW_ORDER else 999)
    if page in FLOW_ORDER:
        idx = FLOW_ORDER.index(page)
        st.session_state.flow_unlocked_index = max(st.session_state.flow_unlocked_index, min(idx + 1, len(FLOW_ORDER) - 1))
        if page == "Prediccion":
            st.session_state.flow_completed = True
            st.session_state.flow_unlocked_index = len(FLOW_ORDER) - 1


def accessible_pages() -> list[str]:
    if st.session_state.get("flow_completed"):
        return FLOW_ORDER
    return FLOW_ORDER[: st.session_state.get("flow_unlocked_index", 0) + 1]


def reset_flow_from(page: str) -> None:
    if page not in FLOW_ORDER:
        return
    idx = FLOW_ORDER.index(page)
    st.session_state.flow_completed = False
    st.session_state.flow_unlocked_index = min(st.session_state.get("flow_unlocked_index", 0), idx)
    st.session_state.flow_confirmed_pages = [
        p for p in st.session_state.get("flow_confirmed_pages", []) if FLOW_ORDER.index(p) < idx
    ]
