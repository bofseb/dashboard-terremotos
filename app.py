
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from scipy import stats

st.set_page_config(
    page_title="Dashboard de Terremotos",
    page_icon="🌎",
    layout="wide"
)

@st.cache_data
def cargar_datos():
    df = pd.read_csv("database.csv")

    df["Magnitude"] = pd.to_numeric(
        df["Magnitude"], errors="coerce"
    )
    df["Depth"] = pd.to_numeric(
        df["Depth"], errors="coerce"
    )

    df["Date"] = pd.to_datetime(
        df["Date"],
        format="%m/%d/%Y",
        errors="coerce"
    )

    df["Year"] = df["Date"].dt.year

    df["Depth_category"] = pd.cut(
        df["Depth"],
        bins=[-np.inf, 0, 70, 300, np.inf],
        labels=[
            "Negativa (revisar)",
            "Superficial (0-70 km)",
            "Intermedia (70-300 km)",
            "Profunda (más de 300 km)"
        ]
    )

    return df

df = cargar_datos()

# ENCABEZADO
st.title("🌎 Dashboard interactivo de terremotos")
st.subheader("Análisis de eventos sísmicos entre 1965 y 2016")

st.markdown("""
Este dashboard permite explorar los registros sísmicos,
analizar la magnitud y profundidad de los terremotos
e identificar patrones temporales y estadísticos.
""")

st.divider()

# FILTROS
st.sidebar.header("Filtros de análisis")

anios = sorted(df["Year"].dropna().unique())

anio_seleccionado = st.sidebar.slider(
    "Seleccionar periodo",
    int(min(anios)),
    int(max(anios)),
    (int(min(anios)), int(max(anios)))
)

categorias = df["Depth_category"].dropna().unique().tolist()

categorias_seleccionadas = st.sidebar.multiselect(
    "Categoría de profundidad",
    categorias,
    default=categorias
)

# APLICAR FILTROS
filtrado = df[
    df["Year"].between(
        anio_seleccionado[0],
        anio_seleccionado[1]
    )
    & df["Depth_category"].isin(categorias_seleccionadas)
].copy()

# INDICADORES
st.header("Indicadores principales")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Terremotos registrados", f"{len(filtrado):,}")

c2.metric(
    "Magnitud promedio",
    f"{filtrado['Magnitude'].mean():.2f}"
)

c3.metric(
    "Profundidad promedio",
    f"{filtrado['Depth'].mean():.2f} km"
)

c4.metric(
    "Magnitud máxima",
    f"{filtrado['Magnitude'].max():.1f}"
)

st.divider()

# GRAFICOS
st.header("Visualización de los eventos sísmicos")

col1, col2 = st.columns(2)

with col1:
    anual = (
        filtrado.groupby("Year", as_index=False)
        .size()
        .rename(columns={"size": "Eventos"})
    )

    fig1 = px.line(
        anual,
        x="Year",
        y="Eventos",
        markers=True,
        title="Evolución temporal de los terremotos"
    )

    st.plotly_chart(fig1, use_container_width=True)

with col2:
    fig2 = px.histogram(
        filtrado.dropna(subset=["Magnitude"]),
        x="Magnitude",
        nbins=30,
        title="Distribución de magnitudes",
        marginal="box"
    )

    st.plotly_chart(fig2, use_container_width=True)

col3, col4 = st.columns(2)

with col3:
    profundidad = (
        filtrado["Depth_category"]
        .value_counts()
        .rename_axis("Categoría")
        .reset_index(name="Eventos")
    )

    fig3 = px.bar(
        profundidad,
        x="Categoría",
        y="Eventos",
        title="Eventos según profundidad",
        color="Categoría"
    )

    st.plotly_chart(fig3, use_container_width=True)

with col4:
    muestra = filtrado.dropna(
        subset=["Magnitude", "Depth"]
    )

    if len(muestra) > 3000:
        muestra = muestra.sample(
            3000, random_state=42
        )

    fig4 = px.scatter(
        muestra,
        x="Depth",
        y="Magnitude",
        title="Relación entre magnitud y profundidad",
        opacity=0.5
    )

    st.plotly_chart(fig4, use_container_width=True)

st.divider()

# PRUEBA ESTADISTICA
st.header("Análisis estadístico: prueba t de Welch")

datos_prueba = filtrado[
    filtrado["Depth"].notna()
    & filtrado["Magnitude"].notna()
    & (filtrado["Depth"] >= 0)
]

superficiales = datos_prueba.loc[
    datos_prueba["Depth"] <= 70,
    "Magnitude"
]

profundos = datos_prueba.loc[
    datos_prueba["Depth"] > 70,
    "Magnitude"
]

if len(superficiales) > 1 and len(profundos) > 1:

    t_stat, p_value = stats.ttest_ind(
        superficiales,
        profundos,
        equal_var=False
    )

    a, b, c = st.columns(3)

    a.metric(
        "Media superficial",
        f"{superficiales.mean():.4f}"
    )

    b.metric(
        "Media profunda",
        f"{profundos.mean():.4f}"
    )

    c.metric(
        "Valor p",
        f"{p_value:.6f}"
    )

    if p_value < 0.05:
        st.warning(
            "Se rechaza H0: existe evidencia de diferencias "
            "entre las magnitudes promedio."
        )
    else:
        st.success(
            "No se rechaza H0: no existe evidencia suficiente "
            "de diferencias entre las magnitudes promedio."
        )

else:
    st.info(
        "No hay suficientes observaciones para realizar "
        "la prueba estadística con estos filtros."
    )

# CORRELACION
correlacion = filtrado[
    ["Magnitude", "Depth"]
].corr().iloc[0, 1]

st.write(
    f"Correlación de Pearson entre magnitud y profundidad: "
    f"**{correlacion:.6f}**"
)

st.divider()

# TABLA
st.header("Registros sísmicos")

st.dataframe(
    filtrado[
        ["Date", "Latitude", "Longitude",
         "Magnitude", "Depth", "Depth_category"]
    ].head(100),
    use_container_width=True
)

st.caption(
    "Fuente: Significant Earthquakes 1965–2016. "
    "Elaboración propia para la actividad académica."
)
