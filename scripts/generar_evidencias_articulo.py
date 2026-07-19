from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime
from importlib import metadata, util
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import (  # noqa: E402
    RANDOM_STATE,
    build_extended_models,
    class_balance_text,
    dataset_profile,
    detect_identifier_columns,
    feature_importance,
    infer_target_column,
    load_dataset,
    preprocess_dataset,
    processed_comparison,
    safe_roc_auc,
    scoring_for_metric,
    train_models,
)
from utils.state import DEFAULT_PREPROCESS_CONTROLS  # noqa: E402


ARTICLE_TITLE = (
    "De AutoML a Ingenieria de Datos: fortalecimiento de un sistema web "
    "para EDA y clasificacion de pacientes con Parkinson"
)
DATASET_NAME = "01_Example_Parkinson_Dataset.xlsx"
PRIMARY_METRIC = "F1-score"
USE_CLASS_WEIGHT = True
OUT = ROOT / "evidencias_articulo"
SCREENSHOTS = OUT / "screenshots"


def ensure_dirs() -> None:
    OUT.mkdir(exist_ok=True)
    SCREENSHOTS.mkdir(exist_ok=True)


def write_text(path: Path, text: str) -> None:
    path.write_text(text.strip() + "\n", encoding="utf-8")


def fmt(value: object, digits: int = 4) -> str:
    if value is None:
        return "No disponible"
    try:
        if pd.isna(value):
            return "No disponible"
    except TypeError:
        pass
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def save_bar(
    labels: list[str],
    values: list[float],
    path: Path,
    title: str,
    xlabel: str,
    ylabel: str,
    color: str = "#1f9d8a",
    horizontal: bool = False,
) -> None:
    fig_w = max(8, min(15, len(labels) * 0.8))
    fig_h = max(4.5, min(9, len(labels) * 0.45 if horizontal else 5))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=160)
    if horizontal:
        y_pos = np.arange(len(labels))
        bars = ax.barh(y_pos, values, color=color)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        for bar in bars:
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height() / 2, f" {width:.4f}", va="center", fontsize=8)
    else:
        bars = ax.bar(labels, values, color=color)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=35)
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, height, f"{height:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(axis="y" if not horizontal else "x", alpha=0.22)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_missing_plot(missing: pd.Series, path: Path, title: str) -> None:
    plot_data = missing.sort_values(ascending=False)
    if plot_data.sum() == 0:
        plot_data = plot_data.head(10)
    else:
        plot_data = plot_data[plot_data > 0].head(15)
    if plot_data.empty:
        plot_data = pd.Series({"Sin faltantes": 0})
    save_bar(
        plot_data.index.astype(str).tolist(),
        plot_data.astype(float).tolist(),
        path,
        title,
        "Valores faltantes",
        "Variable",
        color="#155e75",
        horizontal=True,
    )


def save_confusion_matrix(cm: np.ndarray, class_names: list[str], model_name: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 5.6), dpi=160)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(f"Matriz de confusion - {model_name}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    threshold = cm.max() / 2 if cm.size and cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > threshold else "#102033"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_roc_curve(model, X_test: pd.DataFrame, y_test: pd.Series, best_name: str, class_names: list[str]) -> bool:
    if len(class_names) != 2:
        write_text(
            OUT / "roc_auc_no_disponible.txt",
            "ROC-AUC binario no aplica porque la variable objetivo no tiene exactamente dos clases.",
        )
        return False
    try:
        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            y_score = model.decision_function(X_test)
        else:
            raise RuntimeError("El modelo no expone predict_proba ni decision_function.")
        fpr, tpr, thresholds = roc_curve(y_test, y_score)
        auc = safe_roc_auc(model, X_test, y_test, len(class_names))
        pd.DataFrame({"FPR": fpr, "TPR": tpr, "Threshold": thresholds}).to_csv(
            OUT / "roc_auc_mejor_modelo.csv", index=False
        )
        fig, ax = plt.subplots(figsize=(6.8, 5.4), dpi=160)
        ax.plot(fpr, tpr, color="#155e75", linewidth=2.4, label=f"ROC-AUC = {fmt(auc)}")
        ax.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", linewidth=1)
        ax.set_title(f"Curva ROC - {best_name}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Tasa de falsos positivos")
        ax.set_ylabel("Tasa de verdaderos positivos")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUT / "roc_auc_mejor_modelo.png", bbox_inches="tight")
        plt.close(fig)
        return True
    except Exception as exc:
        write_text(OUT / "roc_auc_no_disponible.txt", f"ROC-AUC no disponible: {exc}")
        return False


def installed_version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "No instalado"


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "No disponible."
    table = df.copy()
    table = table.where(pd.notna(table), "No disponible")
    headers = [str(col) for col in table.columns]
    rows = []
    for _, row in table.iterrows():
        rows.append([str(value).replace("\n", " ") for value in row.tolist()])
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def package_available(module_name: str) -> bool:
    return util.find_spec(module_name) is not None


def main() -> None:
    ensure_dirs()

    dataset_path = ROOT / "datasets" / DATASET_NAME
    df = load_dataset(DATASET_NAME)
    target = infer_target_column(df)
    controls = DEFAULT_PREPROCESS_CONTROLS.copy()

    processed = preprocess_dataset(
        df=df,
        target=target,
        missing_policy=controls["missing_policy"],
        imputation=controls["imputation"],
        drop_duplicates=controls["drop_duplicates"],
        scaling=controls["scaling"],
        test_size=controls["test_size"],
        balance_training=controls["balance_training"],
    )

    all_models = list(build_extended_models(USE_CLASS_WEIGHT).keys())
    model_pack = train_models(processed, all_models, USE_CLASS_WEIGHT, PRIMARY_METRIC)
    results = model_pack["results"].copy()
    best_name = model_pack["best_model_name"]
    if best_name is None:
        raise RuntimeError("No se entreno ningun modelo correctamente.")
    best_model = model_pack["models"][best_name]
    best_row = results[results["Modelo"].eq(best_name)].iloc[0]

    metrics_out = results.copy()
    for col in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "Tiempo entrenamiento (s)"]:
        metrics_out[col] = metrics_out[col].map(lambda value: "No disponible" if pd.isna(value) else round(float(value), 6))
    metrics_out.to_csv(OUT / "metricas_modelos.csv", index=False)

    profile_before = dataset_profile(df, target)
    after_df = pd.concat([processed["X_processed"], processed["y_encoded"]], axis=1)
    profile_after = dataset_profile(after_df, target)

    class_counts = df[target].astype(str).value_counts().sort_index()
    class_pct = df[target].astype(str).value_counts(normalize=True).sort_index().mul(100)
    class_distribution = pd.DataFrame(
        {
            "Clase": class_counts.index,
            "Registros": class_counts.values,
            "Porcentaje": class_pct.round(2).values,
        }
    )
    class_distribution.to_csv(OUT / "distribucion_clases.csv", index=False)
    save_bar(
        class_distribution["Clase"].astype(str).tolist(),
        class_distribution["Registros"].astype(float).tolist(),
        OUT / "distribucion_clases.png",
        "Distribucion de clases de la variable objetivo",
        "Clase",
        "Numero de registros",
        color="#1f9d8a",
    )

    summary = pd.DataFrame(
        [
            {
                "Dataset": DATASET_NAME,
                "Ruta": str(dataset_path),
                "Numero de registros": profile_before["rows"],
                "Numero de variables": profile_before["columns"],
                "Variables numericas": profile_before["numeric"],
                "Variables categoricas": profile_before["categorical"],
                "Variable objetivo": target,
                "Numero de clases": int(df[target].nunique(dropna=True)),
                "Distribucion de clases": json.dumps(class_counts.astype(int).to_dict(), ensure_ascii=False),
            }
        ]
    )
    summary.to_csv(OUT / "resumen_dataset.csv", index=False)

    missing_before = df.isna().sum().sort_values(ascending=False).rename("Valores faltantes").reset_index()
    missing_before.columns = ["Variable", "Valores faltantes"]
    missing_after = after_df.isna().sum().sort_values(ascending=False).rename("Valores faltantes").reset_index()
    missing_after.columns = ["Variable", "Valores faltantes"]
    missing_before.to_csv(OUT / "faltantes_antes.csv", index=False)
    missing_after.to_csv(OUT / "faltantes_despues.csv", index=False)
    save_missing_plot(df.isna().sum(), OUT / "faltantes_antes.png", "Valores faltantes antes del preprocesamiento")
    save_missing_plot(after_df.isna().sum(), OUT / "faltantes_despues.png", "Valores faltantes despues del preprocesamiento")

    comparison = processed_comparison(processed)
    comparison = pd.concat(
        [
            pd.DataFrame(
                [
                    {
                        "Indicador": "Numero de registros",
                        "Antes": profile_before["rows"],
                        "Despues": profile_after["rows"],
                        "Interpretacion": "Permite observar si el preprocesamiento elimina o conserva observaciones.",
                    }
                ]
            ),
            comparison,
        ],
        ignore_index=True,
    )
    comparison.to_csv(OUT / "comparacion_preprocesamiento.csv", index=False)

    cm = model_pack["confusion"][best_name]
    cm_df = pd.DataFrame(cm, index=processed["class_names"], columns=processed["class_names"])
    cm_df.index.name = "Clase real"
    cm_df.columns.name = "Clase predicha"
    cm_df.to_csv(OUT / "matriz_confusion_mejor_modelo.csv")
    save_confusion_matrix(cm, processed["class_names"], best_name, OUT / "matriz_confusion_mejor_modelo.png")

    roc_generated = save_roc_curve(best_model, processed["X_test"], processed["y_test"], best_name, processed["class_names"])

    importance = feature_importance(best_model, processed["feature_names"])
    importance_kind = "nativa"
    if importance is None or importance.empty:
        importance_kind = "permutation importance"
        try:
            perm = permutation_importance(
                best_model,
                processed["X_test"],
                processed["y_test"],
                n_repeats=12,
                random_state=RANDOM_STATE,
                scoring=scoring_for_metric(PRIMARY_METRIC),
                n_jobs=-1,
            )
            importance = (
                pd.DataFrame(
                    {
                        "Variable": processed["feature_names"],
                        "Importancia": perm.importances_mean,
                        "Desviacion": perm.importances_std,
                        "Tipo de importancia": importance_kind,
                    }
                )
                .sort_values("Importancia", ascending=False)
                .reset_index(drop=True)
            )
        except Exception as exc:
            importance = pd.DataFrame(columns=["Variable", "Importancia", "Tipo de importancia"])
            write_text(OUT / "importancia_variables_no_disponible.txt", f"No se pudo calcular importancia de variables: {exc}")
    else:
        importance = importance.rename(columns={"Metodo": "Tipo de importancia"}).reset_index(drop=True)
        importance["Tipo de importancia"] = importance_kind + " - " + importance["Tipo de importancia"].astype(str)
    importance.to_csv(OUT / "importancia_variables.csv", index=False)
    if not importance.empty:
        top_importance = importance.head(10).sort_values("Importancia", ascending=True)
        save_bar(
            top_importance["Variable"].astype(str).tolist(),
            top_importance["Importancia"].astype(float).tolist(),
            OUT / "importancia_variables.png",
            f"Top 10 variables mas importantes - {best_name}",
            "Importancia",
            "Variable",
            color="#155e75",
            horizontal=True,
        )

    metric_file_map = {
        "Accuracy": "comparacion_accuracy.png",
        "Precision": "comparacion_precision.png",
        "Recall": "comparacion_recall.png",
        "F1-score": "comparacion_f1_score.png",
        "ROC-AUC": "comparacion_roc_auc.png",
        "Tiempo entrenamiento (s)": "comparacion_tiempo_entrenamiento.png",
    }
    for metric, file_name in metric_file_map.items():
        plot_df = results[["Modelo", metric]].dropna()
        if plot_df.empty:
            write_text(OUT / file_name.replace(".png", "_no_disponible.txt"), f"No hay valores disponibles para {metric}.")
            continue
        plot_df = plot_df.sort_values(metric, ascending=metric == "Tiempo entrenamiento (s)")
        save_bar(
            plot_df["Modelo"].astype(str).tolist(),
            plot_df[metric].astype(float).tolist(),
            OUT / file_name,
            f"Comparacion de modelos por {metric}",
            metric,
            "Modelo",
            color="#1f9d8a" if metric != "Tiempo entrenamiento (s)" else "#f6a623",
            horizontal=True,
        )

    fastest = results[results["Estado"].eq("Entrenado")].sort_values("Tiempo entrenamiento (s)").iloc[0]
    executive_df = results.sort_values([PRIMARY_METRIC, "ROC-AUC"], ascending=False, na_position="last").copy()
    executive_md = (
        "# Tabla ejecutiva de modelos\n\n"
        + markdown_table(executive_df)
        + "\n\n"
        + f"El modelo que lidera por {PRIMARY_METRIC} es **{best_name}** con {fmt(best_row[PRIMARY_METRIC])}. "
        + f"El modelo mas equilibrado tambien es **{best_name}**, porque F1-score combina precision y recall en una sola lectura. "
        + f"El modelo mas rapido fue **{fastest['Modelo']}** con {fmt(fastest['Tiempo entrenamiento (s)'], 6)} segundos. "
        + "Para el articulo conviene priorizar F1-score porque resume precision y sensibilidad, y no depende solo de la exactitud global. "
        + "La principal limitacion de esta comparacion es que se basa en una particion train/test local y no en validacion clinica externa.\n"
    )
    write_text(OUT / "tabla_ejecutiva_modelos.md", executive_md)

    pycaret_status = "Instalado" if package_available("pycaret") else "No instalado"
    ydata_status = "Instalado" if package_available("ydata_profiling") else "No instalado"
    env_lines = [
        f"Sistema operativo: {platform.platform()}",
        f"Python: {platform.python_version()}",
        f"Streamlit: {installed_version('streamlit')}",
        f"pandas: {installed_version('pandas')}",
        f"numpy: {installed_version('numpy')}",
        f"scikit-learn: {installed_version('scikit-learn')}",
        f"matplotlib: {installed_version('matplotlib')}",
        f"plotly: {installed_version('plotly')}",
        f"seaborn: {installed_version('seaborn')}",
        f"PyCaret: {pycaret_status}",
        f"ydata-profiling: {ydata_status}",
        "Comando usado para ejecutar el proyecto: streamlit run main.py --server.port 8501 --server.address localhost",
        f"Fecha y hora de ejecucion: {datetime.now().isoformat(timespec='seconds')}",
        f"Archivo principal de ejecucion: {ROOT / 'main.py'}",
        f"Dataset activo: {dataset_path}",
        f"Libreria activa de entrenamiento: scikit-learn",
    ]
    write_text(OUT / "entorno_ejecucion.txt", "\n".join(env_lines))

    freeze = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    write_text(OUT / "requirements_ejecucion.txt", freeze.stdout if freeze.returncode == 0 else freeze.stderr)

    best_text = f"""
Nombre del mejor modelo: {best_name}
Metrica principal usada para seleccionarlo: {PRIMARY_METRIC}
Accuracy: {fmt(best_row['Accuracy'])}
Precision: {fmt(best_row['Precision'])}
Recall: {fmt(best_row['Recall'])}
F1-score: {fmt(best_row['F1-score'])}
ROC-AUC: {fmt(best_row['ROC-AUC'])}
Tiempo de entrenamiento (s): {fmt(best_row['Tiempo entrenamiento (s)'], 6)}

Interpretacion academica breve:
El modelo fue seleccionado porque obtuvo el mayor {PRIMARY_METRIC} en la particion de validacion local. Esta metrica es apropiada para un contexto biomedico porque equilibra precision y sensibilidad; usar solo accuracy puede ocultar errores relevantes si existe desbalance de clases o si una clase clinicamente importante se clasifica peor.
"""
    write_text(OUT / "mejor_modelo.txt", best_text)

    limitations = [
        "# Limitaciones reales observadas",
        "",
        "- El flujo activo del dashboard mejorado entrena con scikit-learn; PyCaret no esta instalado en este entorno.",
        "- ydata-profiling no esta instalado; el reporte EDA HTML queda como componente opcional.",
        "- La comparacion se ejecuto con una particion train/test local; no sustituye validacion cruzada repetida ni validacion externa.",
        "- No se observo guardado automatico del modelo desde el flujo visual mejorado.",
        "- El dataset es pequeno para conclusiones clinicas definitivas.",
        "- Puede existir dependencia entre registros si varios registros provienen de una misma persona; el flujo actual no aplica separacion por paciente.",
        "- ROC-AUC no esta disponible para modelos que no exponen probabilidades ni puntajes compatibles.",
        "- Las metricas deben interpretarse como evidencia computacional del prototipo, no como validacion diagnostica.",
    ]
    write_text(OUT / "limitaciones_reales.md", "\n".join(limitations))

    figures_sources = [
        ("Tabla 1", "Caracteristicas del dataset", "resumen_dataset.csv", "Metodologia / Dataset"),
        ("Tabla 2", "Comparacion entre proyecto original y proyecto mejorado", "informe_academico_mejoras.md", "Aporte del sistema"),
        ("Tabla 3", "Comparacion antes/despues del preprocesamiento", "comparacion_preprocesamiento.csv", "Preprocesamiento"),
        ("Tabla 4", "Metricas de modelos", "metricas_modelos.csv", "Resultados"),
        ("Tabla 5", "Variables mas importantes", "importancia_variables.csv", "Interpretabilidad"),
        ("Tabla 6", "Limitaciones del sistema", "limitaciones_reales.md", "Discusion"),
        ("Figura 1", "Flujo del dashboard de Ingenieria de Datos", "screenshots/01_inicio_dashboard.png", "Sistema propuesto"),
        ("Figura 2", "Pantalla inicial del sistema", "screenshots/01_inicio_dashboard.png", "Sistema propuesto"),
        ("Figura 3", "Calidad del dato", "screenshots/03_calidad_dato.png", "Calidad de datos"),
        ("Figura 4", "Distribucion de clases", "distribucion_clases.png", "Dataset"),
        ("Figura 5", "Heatmap de correlacion", "screenshots/04_analisis_exploratorio.png", "Analisis exploratorio"),
        ("Figura 6", "Comparacion de modelos", "comparacion_f1_score.png", "Resultados"),
        ("Figura 7", "Matriz de confusion", "matriz_confusion_mejor_modelo.png", "Resultados"),
        ("Figura 8", "Curva ROC", "roc_auc_mejor_modelo.png" if roc_generated else "roc_auc_no_disponible.txt", "Resultados"),
        ("Figura 9", "Importancia de variables", "importancia_variables.png", "Interpretabilidad"),
        ("Figura 10", "Prediccion de nuevo registro", "screenshots/10_prediccion_nuevo_registro.png", "Aplicacion del modelo"),
    ]
    fig_md = "# Propuesta de figuras y tablas para el articulo\n\n"
    for kind, desc, source, section in figures_sources:
        fig_md += f"- **{kind}: {desc}.** Archivo fuente: `{source}`. Seccion sugerida: {section}.\n"
    write_text(OUT / "figuras_tablas_articulo.md", fig_md)

    conclusion = f"""
# Conclusion tecnica breve

La ejecucion real del proyecto mejorado demuestra que el dashboard puede cargar el dataset Parkinson, validar su calidad, transformar variables, entrenar multiples clasificadores de scikit-learn y seleccionar un modelo ganador con metricas reproducibles.

La mejora de mayor valor es la conversion del prototipo AutoML original en un flujo guiado de Ingenieria de Datos, donde cada paso conserva estado, bloquea avances prematuros y produce evidencia interpretable.

El mejor modelo en esta ejecucion fue **{best_name}**, seleccionado por **{PRIMARY_METRIC}** con un valor de **{fmt(best_row[PRIMARY_METRIC])}**. La evidencia visual principal se apoya en la distribucion de clases, la comparacion de metricas, la matriz de confusion, la curva ROC y la importancia de variables.

Para fortalecer el articulo faltaria incorporar validacion cruzada formal, validacion externa o por paciente, persistencia del modelo final y discusion clinica con especialistas.
"""
    write_text(OUT / "conclusion_resultados.md", conclusion)

    screenshots_md = """
# Instrucciones de capturas manuales

Si alguna captura automatica no queda disponible, abre `http://localhost:8501` y captura estas pantallas:

| Archivo | Pantalla | Debe verse | Uso en el articulo |
|---|---|---|---|
| 01_inicio_dashboard.png | Inicio | Hero, dataset activo y pulso del dataset | Presentacion del sistema |
| 02_carga_dataset.png | Inicio | Selector de dataset, variable objetivo y vista previa | Ingesta de datos |
| 03_calidad_dato.png | Calidad de datos | KPIs, hallazgos accionables y distribucion de clases | Calidad del dato |
| 04_analisis_exploratorio.png | Analisis exploratorio | Distribuciones, boxplot o heatmap | Analisis exploratorio |
| 05_dato_procesado.png | Preparacion | Transformaciones y tabla antes/despues | Preprocesamiento |
| 06_entrenamiento_modelos.png | Entrenamiento | Selector de modelos y tabla de modelos disponibles | Entrenamiento |
| 07_evaluacion_comparativa.png | Evaluacion | Modelo seleccionado y tabla de metricas | Comparacion de modelos |
| 08_matriz_confusion.png | Evaluacion | Matriz de confusion del mejor modelo | Resultados |
| 09_importancia_variables.png | Evaluacion | Grafico o tabla de importancia de variables | Interpretabilidad |
| 10_prediccion_nuevo_registro.png | Prediccion | Caja resaltada con clase estimada | Aplicacion del modelo |
| 11_advertencia_etica.png | Prediccion o pie de pagina | Advertencia de uso no diagnostico | Limitaciones eticas |
"""
    write_text(SCREENSHOTS / "INSTRUCCIONES_CAPTURAS.md", screenshots_md)

    report = f"""
# RESULTADOS DEL ARTICULO

## A. Titulo del articulo
{ARTICLE_TITLE}

## B. Descripcion breve del experimento
Se ejecuto el proyecto local mejorado sobre el dataset Parkinson incluido en el repositorio. El flujo evaluado carga el archivo, identifica la variable objetivo, valida calidad del dato, aplica preprocesamiento y compara modelos de clasificacion entrenados con scikit-learn.

## C. Dataset utilizado
`{DATASET_NAME}`

## D. Variable objetivo
`{target}`

## E. Numero de registros
{profile_before["rows"]}

## F. Numero de variables
{profile_before["columns"]}

## G. Distribucion de clases
{markdown_table(class_distribution)}

Interpretacion: {class_balance_text(df[target])}

## H. Calidad del dato antes del preprocesamiento
- Valores faltantes totales: {profile_before["missing"]}
- Registros duplicados: {profile_before["duplicates"]}
- Variables numericas: {profile_before["numeric"]}
- Variables categoricas: {profile_before["categorical"]}
- Identificadores detectados: {", ".join(processed["identifier_cols"]) if processed["identifier_cols"] else "No detectados"}

## I. Calidad del dato despues del preprocesamiento
- Valores faltantes totales: {profile_after["missing"]}
- Registros duplicados: {profile_after["duplicates"]}
- Variables procesadas: {profile_after["columns"] - 1}
- Registros conservados: {profile_after["rows"]}

## J. Transformaciones aplicadas
{chr(10).join("- " + item for item in processed["transformations"])}

## K. Modelos entrenados
{", ".join(all_models)}

Nota de consistencia: este script de evidencias entreno todos los modelos disponibles en la version mejorada para producir una comparacion amplia. En la interfaz Streamlit, la seleccion inicial por defecto muestra los modelos base; los modelos adicionales se pueden agregar desde el selector antes de entrenar.

## L. Tabla final de metricas por modelo
{markdown_table(results)}

## M. Mejor modelo obtenido
**{best_name}**, seleccionado por **{PRIMARY_METRIC}**.

## N. Matriz de confusion del mejor modelo
Archivo CSV: `matriz_confusion_mejor_modelo.csv`  
Archivo PNG: `matriz_confusion_mejor_modelo.png`

{markdown_table(cm_df.reset_index())}

## O. ROC-AUC del mejor modelo
ROC-AUC: {fmt(best_row["ROC-AUC"])}

Archivo: `{ "roc_auc_mejor_modelo.png" if roc_generated else "roc_auc_no_disponible.txt" }`

## P. Importancia de variables
Archivo CSV: `importancia_variables.csv`  
Archivo PNG: `importancia_variables.png`

{markdown_table(importance.head(10)) if not importance.empty else "No disponible."}

## Q. Entorno exacto de ejecucion
Ver `entorno_ejecucion.txt`.

Resumen:
- Python: {platform.python_version()}
- Streamlit: {installed_version("streamlit")}
- pandas: {installed_version("pandas")}
- numpy: {installed_version("numpy")}
- scikit-learn: {installed_version("scikit-learn")}
- matplotlib: {installed_version("matplotlib")}
- plotly: {installed_version("plotly")}
- PyCaret: {pycaret_status}
- ydata-profiling: {ydata_status}

## R. Limitaciones observadas
Ver `limitaciones_reales.md`.

## S. Figuras generadas para el articulo
- `distribucion_clases.png`
- `faltantes_antes.png`
- `faltantes_despues.png`
- `matriz_confusion_mejor_modelo.png`
- `roc_auc_mejor_modelo.png` o `roc_auc_no_disponible.txt`
- `importancia_variables.png`
- `comparacion_accuracy.png`
- `comparacion_precision.png`
- `comparacion_recall.png`
- `comparacion_f1_score.png`
- `comparacion_roc_auc.png`
- `comparacion_tiempo_entrenamiento.png`

## T. Recomendaciones antes de redactar el articulo final
- Usar F1-score como criterio principal y reportar ROC-AUC como complemento.
- Explicar que scikit-learn es el motor activo del dashboard mejorado; PyCaret queda como antecedente del proyecto original.
- No presentar los resultados como diagnostico medico.
- Agregar validacion cruzada y validacion externa si se busca una conclusion mas fuerte.
- Incluir capturas del flujo completo del dashboard para respaldar el aporte visual y de Ingenieria de Datos.
"""
    write_text(OUT / "RESULTADOS_ARTICULO.md", report)

    summary_console = {
        "dataset": DATASET_NAME,
        "target": target,
        "rows": profile_before["rows"],
        "columns": profile_before["columns"],
        "models_trained": int((results["Estado"] == "Entrenado").sum()),
        "best_model": best_name,
        "primary_metric": PRIMARY_METRIC,
        "best_metric_value": fmt(best_row[PRIMARY_METRIC]),
        "output_dir": str(OUT),
    }
    print(json.dumps(summary_console, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
