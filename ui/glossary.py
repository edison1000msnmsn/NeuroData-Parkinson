VARIABLE_GLOSSARY = {
    "MDVP:Fo(Hz)": ("Fo", "Frecuencia fundamental promedio de la voz.", "Hz"),
    "MDVP:Fhi(Hz)": ("Fhi", "Frecuencia fundamental maxima observada.", "Hz"),
    "MDVP:Flo(Hz)": ("Flo", "Frecuencia fundamental minima observada.", "Hz"),
    "MDVP:Jitter(%)": ("Jitter", "Variacion ciclo a ciclo de la frecuencia.", "%"),
    "MDVP:Jitter(Abs)": ("Jitter absoluto", "Variacion absoluta ciclo a ciclo de la frecuencia.", ""),
    "MDVP:RAP": ("RAP", "Medida de perturbacion de frecuencia a corto plazo.", ""),
    "MDVP:PPQ": ("PPQ", "Perturbacion promedio de periodo.", ""),
    "Jitter:DDP": ("DDP", "Medida derivada de perturbacion de frecuencia.", ""),
    "MDVP:Shimmer": ("Shimmer", "Variacion ciclo a ciclo de la amplitud.", ""),
    "MDVP:Shimmer(dB)": ("Shimmer dB", "Variacion de amplitud medida en decibelios.", "dB"),
    "Shimmer:APQ3": ("APQ3", "Perturbacion de amplitud en ventanas cortas.", ""),
    "Shimmer:APQ5": ("APQ5", "Perturbacion de amplitud en ventanas de cinco ciclos.", ""),
    "MDVP:APQ": ("APQ", "Perturbacion promedio de amplitud.", ""),
    "Shimmer:DDA": ("DDA", "Medida derivada de perturbacion de amplitud.", ""),
    "NHR": ("NHR", "Relacion ruido-armonicos.", ""),
    "HNR": ("HNR", "Relacion armonicos-ruido.", ""),
    "RPDE": ("RPDE", "Medida no lineal asociada a irregularidad de la senal.", ""),
    "DFA": ("DFA", "Medida no lineal relacionada con complejidad temporal.", ""),
    "spread1": ("spread1", "Medida no lineal de dispersion de la senal.", ""),
    "spread2": ("spread2", "Medida no lineal de dispersion de la senal.", ""),
    "D2": ("D2", "Medida no lineal de complejidad de la senal.", ""),
    "PPE": ("PPE", "Medida de entropia asociada a la frecuencia fundamental.", ""),
}


VARIABLE_GROUPS = {
    "Frecuencia fundamental": ["MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)"],
    "Variacion de frecuencia": ["MDVP:Jitter(%)", "MDVP:Jitter(Abs)", "MDVP:RAP", "MDVP:PPQ", "Jitter:DDP"],
    "Variacion de amplitud": ["MDVP:Shimmer", "MDVP:Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", "MDVP:APQ", "Shimmer:DDA"],
    "Ruido y armonia": ["NHR", "HNR"],
    "Medidas no lineales": ["RPDE", "DFA", "spread1", "spread2", "D2", "PPE"],
}


def describe_variable(column: str) -> str:
    short, description, unit = VARIABLE_GLOSSARY.get(column, (column, "Variable del dataset.", ""))
    suffix = f" Unidad: {unit}." if unit else ""
    return f"{short}: {description}{suffix}"


def unit_for(column: str) -> str:
    return VARIABLE_GLOSSARY.get(column, ("", "", ""))[2]


def grouped_existing_columns(columns: list[str]) -> dict[str, list[str]]:
    grouped = {}
    used = set()
    for group, names in VARIABLE_GROUPS.items():
        present = [name for name in names if name in columns]
        if present:
            grouped[group] = present
            used.update(present)
    other = [column for column in columns if column not in used]
    if other:
        grouped["Otras variables"] = other
    return grouped
