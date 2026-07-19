# NeuroData Parkinson

Repositorio de replicacion academica para el articulo:

**De AutoML a Ingenieria de Datos: fortalecimiento de un sistema web para EDA y clasificacion de pacientes con Parkinson**

Este proyecto parte del repositorio base [`hilarioDaniel/AutoMLProject`](https://github.com/hilarioDaniel/AutoMLProject) y lo reorganiza como un dashboard Streamlit con enfoque de Ingenieria de Datos: carga del dataset, control de calidad, analisis exploratorio, preprocesamiento, entrenamiento, evaluacion, interpretabilidad y prediccion de un nuevo registro.

## Contenido del repositorio

```text
.
├── main.py
├── requirements.txt
├── datasets/
│   └── 01_Example_Parkinson_Dataset.xlsx
├── img/
│   └── niats.png
├── ui/
│   ├── components.py
│   ├── glossary.py
│   └── theme.py
├── utils/
│   └── state.py
└── scripts/
    └── generar_evidencias_articulo.py
```

No se incluyen artefactos generados como `venv`, `mlruns`, `catboost_info`, modelos serializados, logs ni carpetas de evidencias. Esos archivos deben reproducirse localmente.

## Requisitos

- Python 3.10 o superior.
- Windows, Linux o macOS.
- Navegador web moderno.

El dashboard mejorado usa **scikit-learn** como motor activo de entrenamiento. PyCaret queda como antecedente metodologico del proyecto original, pero no es obligatorio para ejecutar esta version.

## Instalacion

```bash
python -m venv venv
```

En Windows:

```bash
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

En Linux/macOS:

```bash
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Ejecucion del dashboard

```bash
streamlit run main.py
```

Luego abre la URL local indicada por Streamlit, normalmente:

```text
http://localhost:8501
```

## Dataset incluido

El repositorio incluye:

- `datasets/01_Example_Parkinson_Dataset.xlsx`

Variable objetivo esperada:

- `status`

La columna `name` se detecta como posible identificador y se excluye del entrenamiento para reducir riesgo de fuga de informacion.

## Flujo del sistema

1. **Inicio**: seleccion del dataset y variable objetivo.
2. **Calidad de datos**: faltantes, duplicados, columnas problematicas, identificadores y balance de clases.
3. **Analisis exploratorio**: distribuciones, boxplots, correlaciones y reporte estadistico opcional.
4. **Preparacion**: imputacion, codificacion, escalamiento, particion train/test y comparacion antes/despues.
5. **Entrenamiento**: comparacion de modelos scikit-learn.
6. **Evaluacion**: metricas, matriz de confusion, ROC-AUC, tiempo de entrenamiento e importancia de variables.
7. **Prediccion**: estimacion de clase para un registro nuevo o existente.

## Modelos disponibles

La version mejorada permite comparar:

- Logistic Regression
- K-Nearest Neighbors
- Decision Tree
- Random Forest
- Support Vector Machine
- Naive Bayes
- Extra Trees
- Gradient Boosting
- AdaBoost
- Ridge Classifier
- Linear Discriminant Analysis
- Quadratic Discriminant Analysis

## Generacion de evidencias para el articulo

Para reproducir tablas, metricas y figuras del experimento:

```bash
python scripts/generar_evidencias_articulo.py
```

El script crea localmente la carpeta:

```text
evidencias_articulo/
```

Alli se guardan:

- `RESULTADOS_ARTICULO.md`
- `metricas_modelos.csv`
- `resumen_dataset.csv`
- `mejor_modelo.txt`
- matriz de confusion en CSV/PNG
- curva ROC en CSV/PNG
- importancia de variables en CSV/PNG
- comparaciones graficas por metrica
- entorno exacto de ejecucion
- `requirements_ejecucion.txt`

## Interpretacion de metricas

En un contexto biomedico no es recomendable depender solo de accuracy. Por eso el flujo prioriza F1-score y permite revisar precision, recall, ROC-AUC y matriz de confusion. Esto ayuda a observar errores por clase y posibles riesgos en escenarios de apoyo a decision.

## Limitaciones

- El sistema es academico y no diagnostico.
- El dataset es pequeno para conclusiones clinicas definitivas.
- No reemplaza validacion clinica externa.
- La separacion train/test actual no garantiza separacion por paciente si un mismo sujeto aparece en mas de un registro.
- PyCaret no es parte del flujo activo de esta version por compatibilidad y reproducibilidad local.

## Licencia y creditos

Este trabajo deriva del proyecto original `hilarioDaniel/AutoMLProject`. Se conserva la licencia original incluida en `LICENSE`.
