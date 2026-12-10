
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


# ==========================================
# CARGA Y PREPARACIÓN DE DATOS
# ==========================================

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

    # Clasificación de profundidad
    df["Depth_category"] = np.select(
        [
            df["Depth"] < 0,
            df["Depth"].between(0, 70, inclusive="both"),
            (df["Depth"] > 70) & (df["Depth"] <= 300),
            df["Depth"] > 300
        ],
        [
            "Negativa (revisar)",
            "Superficial (0-70 km)",
            "Intermedia (70-300 km)",
            "Profunda (más de 300 km)"
        ],
        default="Sin clasificar"
    )

    return df


df = cargar_datos()

if df.empty:
    st.error("No se encontraron registros en el archivo database.csv.")
    st.stop()


# ==========================================
# ENCABEZADO
# ==========================================

st.title("🌎 Dashboard interactivo de terremotos")

st.subheader(
    "Análisis de eventos sísmicos entre 1965 y 2016"
)

st.markdown("""
Este dashboard permite explorar los registros sísmicos,
analizar la magnitud y profundidad de los terremotos
e identificar patrones temporales y estadísticos.

Mediante filtros interactivos es posible consultar
diferentes periodos y categorías de profundidad.
""")

st.divider()


# ==========================================
# FILTROS
# ==========================================

st.sidebar.header("Filtros de análisis")

anios = sorted(df["Year"].dropna().unique())

if len(anios) == 0:
    st.error("No hay fechas válidas para construir el filtro temporal.")
    st.stop()

anio_seleccionado = st.sidebar.slider(
    "Seleccionar periodo",
    int(min(anios)),
    int(max(anios)),
    (int(min(anios)), int(max(anios)))
)

categorias = sorted(
    df["Depth_category"].dropna().unique().tolist()
)

categorias_seleccionadas = st.sidebar.multiselect(
    "Categoría de profundidad",
    categorias,
    default=categorias
)


# ==========================================
# APLICAR FILTROS
# ==========================================

filtrado = df[
    df["Year"].between(
        anio_seleccionado[0],
        anio_seleccionado[1]
    )
    & df["Depth_category"].isin(categorias_seleccionadas)
].copy()

if filtrado.empty:
    st.warning(
        "No existen registros para los filtros seleccionados. "
        "Modifica el periodo o las categorías."
    )
    st.stop()


# ==========================================
# INDICADORES PRINCIPALES
# ==========================================

st.header("Indicadores principales")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Terremotos registrados",
    f"{len(filtrado):,}"
)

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


# ==========================================
# EXPLORACIÓN DE DATOS
# ==========================================

st.header("Exploración de datos")

st.markdown("""
Resumen estadístico de los registros seleccionados
según los filtros aplicados.
""")

magnitudes_validas = filtrado["Magnitude"].dropna()

media = magnitudes_validas.mean()

desviacion = magnitudes_validas.std()

conteo = len(magnitudes_validas)

e1, e2, e3 = st.columns(3)

e1.metric(
    "Media de magnitud",
    f"{media:.4f}"
)

e2.metric(
    "Desviación estándar",
    f"{desviacion:.4f}" if pd.notna(desviacion) else "No disponible"
)

e3.metric(
    "Registros con magnitud válida",
    f"{conteo:,}"
)

st.caption(
    "La desviación estándar muestra cuánto varían las "
    "magnitudes respecto a su promedio."
)

st.divider()


# ==========================================
# VISUALIZACIONES
# ==========================================

st.header("Visualización de los eventos sísmicos")

col1, col2 = st.columns(2)

with col1:

    anual = (
        filtrado.dropna(subset=["Year"])
        .groupby("Year")
        .size()
        .reset_index(name="Eventos")
    )

    fig1 = px.line(
        anual,
        x="Year",
        y="Eventos",
        markers=True,
        title="Evolución temporal de los terremotos",
        labels={
            "Year": "Año",
            "Eventos": "Cantidad de terremotos"
        }
    )

    st.plotly_chart(fig1, use_container_width=True)


with col2:

    fig2 = px.histogram(
        filtrado.dropna(subset=["Magnitude"]),
        x="Magnitude",
        nbins=30,
        title="Distribución de magnitudes",
        marginal="box",
        labels={
            "Magnitude": "Magnitud"
        }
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
        color="Categoría",
        labels={
            "Categoría": "Categoría de profundidad",
            "Eventos": "Cantidad de terremotos"
        }
    )

    st.plotly_chart(fig3, use_container_width=True)


with col4:

    muestra = filtrado.dropna(
        subset=["Magnitude", "Depth"]
    )

    if len(muestra) > 3000:
        muestra = muestra.sample(
            3000,
            random_state=42
        )

    fig4 = px.scatter(
        muestra,
        x="Depth",
        y="Magnitude",
        title="Relación entre magnitud y profundidad",
        opacity=0.5,
        labels={
            "Depth": "Profundidad (km)",
            "Magnitude": "Magnitud"
        }
    )

    st.plotly_chart(fig4, use_container_width=True)


st.divider()


# ==========================================
# PRUEBA ESTADÍSTICA: T DE WELCH
# ==========================================

st.header("Análisis estadístico: prueba t de Welch")

datos_prueba = filtrado.dropna(
    subset=["Depth", "Magnitude"]
)

datos_prueba = datos_prueba[
    datos_prueba["Depth"] >= 0
]

superficiales = datos_prueba.loc[
    datos_prueba["Depth"] <= 70,
    "Magnitude"
]

profundos = datos_prueba.loc[
    datos_prueba["Depth"] > 70,
    "Magnitude"
]

p_value = np.nan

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
        "Media intermedia/profunda",
        f"{profundos.mean():.4f}"
    )

    c.metric(
        "Valor p",
        f"{p_value:.6f}"
    )

    if p_value < 0.05:

        st.warning(
            "Se rechaza H0: existe evidencia estadística "
            "de diferencias entre las magnitudes promedio "
            "de los dos grupos."
        )

    else:

        st.success(
            "No se rechaza H0: no existe evidencia suficiente "
            "de diferencias entre las magnitudes promedio "
            "de los dos grupos."
        )

else:

    st.info(
        "No hay suficientes observaciones para realizar "
        "la prueba estadística con estos filtros."
    )


# ==========================================
# CORRELACIÓN DE PEARSON
# ==========================================

correlacion_datos = filtrado[
    ["Magnitude", "Depth"]
].dropna()

correlacion = np.nan

if (
    len(correlacion_datos) > 1
    and correlacion_datos["Magnitude"].nunique() > 1
    and correlacion_datos["Depth"].nunique() > 1
):

    correlacion = correlacion_datos.corr(
        method="pearson"
    ).iloc[0, 1]

st.write(
    "Correlación de Pearson entre magnitud y profundidad: "
    f"**{correlacion:.6f}**"
    if pd.notna(correlacion)
    else "Correlación de Pearson: no disponible."
)

st.caption(
    "Una correlación cercana a cero indica una relación "
    "lineal débil entre las variables. No implica causalidad."
)

st.divider()


# ==========================================
# HALLAZGOS Y NARRATIVA ANALÍTICA
# ==========================================

st.header("Hallazgos y recomendaciones")

st.markdown("""
### ¿Qué analicé?

Se analizaron registros de terremotos ocurridos entre 1965 y 2016,
utilizando el conjunto de datos Significant Earthquakes.
El estudio considera la fecha de ocurrencia, la magnitud y la
profundidad de los eventos sísmicos. El propósito es reconocer
cómo se distribuyen estos fenómenos a través del tiempo y observar
si existe alguna relación entre la profundidad y la magnitud.
Los filtros permiten consultar distintos periodos y categorías
de profundidad para explorar los registros de manera interactiva.

### ¿Qué encontré?

La distribución temporal permite identificar variaciones en la
cantidad de terremotos registrados a lo largo de los años.
El histograma permite observar cómo se concentran las magnitudes
y reconocer la presencia de eventos de mayor intensidad.
Además, la prueba t de Welch compara las magnitudes de los
terremotos superficiales y los que superan los 70 kilómetros
de profundidad. La correlación de Pearson permite examinar
la relación lineal entre profundidad y magnitud.

### ¿Qué significa?

Los resultados estadísticos deben interpretarse con precaución.
Cuando el valor p es superior a 0.05, no se dispone de evidencia
suficiente para afirmar que las magnitudes promedio de los dos
grupos sean diferentes. De igual manera, una correlación cercana
a cero indica que la profundidad, por sí sola, no presenta una
relación lineal importante con la magnitud en los registros
seleccionados. Esto no demuestra que una variable cause la otra.

### ¿Qué se recomendaría?

Se recomienda utilizar los filtros para comparar diferentes
periodos y categorías de profundidad, prestar especial atención
a los eventos de magnitud elevada y consultar las estadísticas
antes de formular conclusiones. También es conveniente considerar
otras variables geográficas y temporales para ampliar el análisis.
Estos resultados constituyen una herramienta exploratoria y no
deben utilizarse de manera aislada para predecir terremotos
o establecer niveles de riesgo sísmico.
""")

st.markdown("#### Visualizaciones que respaldan los hallazgos")

n1, n2 = st.columns(2)

with n1:
    st.plotly_chart(
        fig1,
        use_container_width=True,
        key="narrativa_anual"
    )

with n2:
    st.plotly_chart(
        fig2,
        use_container_width=True,
        key="narrativa_magnitudes"
    )

st.divider()


# ==========================================
# TABLA DE REGISTROS
# ==========================================

st.header("Registros sísmicos")

st.markdown(
    "Consulta los primeros 100 registros correspondientes "
    "a los filtros seleccionados."
)

st.dataframe(
    filtrado[
        [
            "Date",
            "Latitude",
            "Longitude",
            "Magnitude",
            "Depth",
            "Depth_category"
        ]
    ].head(100),
    use_container_width=True
)


# ==========================================
# FUENTE
# ==========================================

st.caption(
    "Fuente: Significant Earthquakes 1965–2016. "
    "Elaboración propia para la actividad académica."
)

st.caption(
    "Dashboard desarrollado con Python, Streamlit, "
    "Pandas, NumPy, Plotly y SciPy."
)
