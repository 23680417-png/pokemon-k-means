import numpy as np, pandas as pd, streamlit as st, matplotlib.pyplot as plt
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="Segmentación de Pokémon", page_icon="⚔️", layout="wide")
raw = pd.read_csv("pokemon_data.csv")

def limpiar(d):
    d = d.copy()
    d["defensa"] = d["defensa"].fillna(d["defensa"].median())          # imputación por mediana
    lo, hi = d["ataque"].quantile([.03, .97])
    d["ataque"] = d["ataque"].clip(lo, hi)                              # capping (winsorización 3%-97%)
    return d

def tukey(s):
    q1, q3 = s.quantile([.25, .75]); i = q3 - q1
    return q1 - 1.5 * i, q3 + 1.5 * i

def nombrar(a, d):
    if a > 100: return "Atacantes Ofensivos"
    if d > 95: return "Muros Defensivos"
    return "Reserva en Entrenamiento"

clean = limpiar(raw)
st.title("⚔️ Segmentación inteligente de Pokémon con K-Means")
st.caption("INC-2505 Análisis y Exploración de Datos · Daniel · Unidad 6")
usar_limpio = st.sidebar.toggle("Usar datos limpios", value=True)
tipos = st.sidebar.multiselect("Filtrar por tipo", sorted(raw.tipo.unique()), default=sorted(raw.tipo.unique()))
base = (clean if usar_limpio else raw)
df = base[base.tipo.isin(tipos)].copy()
st.sidebar.write(f"Pokémon en análisis: **{len(df)}**")

t1, t2, t3, t4, t5, t6 = st.tabs(["1 Situación y ética", "2 Descriptiva", "3 Limpieza", "4 Inferencial", "5 K-Means", "6 Conclusión"])

with t1:
    st.subheader("Situación y pregunta de decisión")
    st.write("Un entrenador de una liga comunitaria tiene **150 Pokémon** registrados y solo puede llevar **6** al combate. "
             "**Pregunta:** ¿cuántos perfiles reales existen entre sus Pokémon y cuáles conviene llevar?")
    st.subheader("Descripción del dataset")
    st.dataframe(pd.DataFrame({
        "Variable": ["pokemon_id", "entrenador_anon", "tipo", "ataque", "defensa"],
        "Tipo de dato": ["Identificador (cualitativo nominal)", "Seudónimo (cualitativo nominal)", "Cualitativo nominal",
                         "Cuantitativo continuo", "Cuantitativo continuo"]}), hide_index=True)
    st.write("**Fuente:** datos sintéticos generados por mí con `numpy` (semilla 42), diseñados para simular los registros "
             "de una app de la liga, con faltantes y atípicos intencionales. No se copiaron de internet ni de ejemplos vistos en clase.")
    st.subheader("Consideración ética y de privacidad")
    st.write("**Riesgo identificado:** si fueran registros reales, la combinación entrenador + equipo + estadísticas "
             "permitiría **reidentificar a un jugador** y conocer su estrategia o hábitos de juego.")
    st.markdown("""**Protocolo de manejo ético:**
1. **Consentimiento:** solo se usarían registros de jugadores que aceptaran su uso con fines académicos.
2. **Minimización:** no se guardan nombres reales, edad, ubicación ni contacto; solo ataque, defensa y tipo.
3. **Seudonimización:** el entrenador se reemplaza por un código hash con sal (`E-xxxxxx`); la sal no se publica.
4. **Agregación:** los resultados se reportan por segmento, nunca por jugador.
5. **Limitación de uso:** el análisis sirve para armar equipos, no para evaluar o discriminar jugadores.
6. **Transparencia:** el dataset es sintético y esto se declara; el dashboard no expone datos personales.""")
    st.info("**Por qué el dataset sirve para la pregunta:** ataque y defensa son justo las variables que determinan el rol "
            "de un Pokémon en combate, y no se necesita ningún dato personal para responderla.")

with t2:
    st.subheader("Estadística descriptiva y exploratoria")
    st.dataframe(pd.DataFrame({c: {"Media": df[c].mean(), "Mediana": df[c].median(), "Desv. estándar": df[c].std(),
                                   "Rango": df[c].max() - df[c].min()} for c in ["ataque", "defensa"]}).round(2))
    var = st.radio("Variable", ["ataque", "defensa"], horizontal=True)
    c1, c2 = st.columns(2)
    f, ax = plt.subplots(figsize=(5, 3.5)); ax.hist(df[var].dropna(), bins=20, color="#2b5c8f"); ax.set_title(f"Histograma de {var}"); c1.pyplot(f)
    f, ax = plt.subplots(figsize=(5, 3.5)); ax.boxplot(df[var].dropna(), vert=False); ax.set_title(f"Diagrama de caja de {var}"); c2.pyplot(f)
    lo, hi = tukey(df[var].dropna()); out = df[(df[var] < lo) | (df[var] > hi)]
    st.write(f"**Regla de Tukey (IQR):** límites [{lo:.1f}, {hi:.1f}] → **{len(out)} atípicos** en {var}.")
    if len(out): st.dataframe(out[["pokemon_id", "tipo", "ataque", "defensa"]], hide_index=True)
    st.write("**Interpretación:** el ataque tiene mucha dispersión porque mezcla perfiles muy distintos (muros, reserva y atacantes); "
             "los atípicos extremos parecen errores de captura (ataque de 235-240 o de 4-6) y se tratan en la limpieza.")

with t3:
    st.subheader("Preparación y limpieza")
    st.write(f"**Faltantes en defensa:** {int(raw.defensa.isna().sum())} → imputados con la **mediana** (robusta a atípicos).")
    st.write("**Atípicos en ataque:** winsorización (capping) a los percentiles 3 y 97.")
    st.write("**Estandarización z-score:** K-Means usa distancias euclidianas; sin escalar, la variable de mayor rango dominaría.")
    a, b = st.columns(2)
    a.write("Antes"); a.dataframe(raw[["ataque", "defensa"]].describe().round(2))
    b.write("Después"); b.dataframe(clean[["ataque", "defensa"]].describe().round(2))
    sil_a = lambda d: max(silhouette_score(StandardScaler().fit_transform(d), KMeans(k, n_init=10, random_state=42).fit_predict(StandardScaler().fit_transform(d))) for k in [3])
    st.write(f"**Efecto en el resultado:** silueta con k=3 → antes (imputando solo para poder correr): "
             f"**{sil_a(raw[['ataque','defensa']].fillna(raw[['ataque','defensa']].median())):.3f}**, después: **{sil_a(clean[['ataque','defensa']]):.3f}**.")

with t4:
    st.subheader("Análisis inferencial")
    st.markdown("**Prueba t (Welch):** H0: el ataque medio de Fuego = el de Agua · H1: son distintos.")
    fu, ag = df[df.tipo == "Fuego"].ataque, df[df.tipo == "Agua"].ataque
    if len(fu) > 2 and len(ag) > 2:
        r = stats.ttest_ind(fu, ag, equal_var=False); ci = r.confidence_interval(0.95)
        st.write(f"Media Fuego = {fu.mean():.1f}, Agua = {ag.mean():.1f} · t = {r.statistic:.2f} · **p = {r.pvalue:.4f}** · "
                 f"IC 95% de la diferencia = [{ci.low:.1f}, {ci.high:.1f}]")
        st.write("**Interpretación:** " + ("p < 0.05: se rechaza H0; hay evidencia de diferencia, y el IC no contiene el 0."
                 if r.pvalue < .05 else "p ≥ 0.05: no hay evidencia suficiente de diferencia; el IC contiene el 0."))
    else:
        st.warning("Selecciona los tipos Fuego y Agua en la barra lateral.")
    st.markdown("**Regresión lineal simple:** ataque → defensa")
    lr = stats.linregress(df.ataque, df.defensa)
    st.write(f"Pendiente = {lr.slope:.3f} · intercepto = {lr.intercept:.1f} · **r de Pearson = {lr.rvalue:.3f}** · R² = {lr.rvalue**2:.3f} · p = {lr.pvalue:.2g}")
    f, ax = plt.subplots(figsize=(6, 3.5)); ax.scatter(df.ataque, df.defensa, alpha=.7, color="#2b5c8f")
    xs = np.array([df.ataque.min(), df.ataque.max()]); ax.plot(xs, lr.intercept + lr.slope * xs, "r"); ax.set_xlabel("Ataque"); ax.set_ylabel("Defensa"); st.pyplot(f)
    st.warning("**Limitaciones:** la correlación no implica causalidad. Un Pokémon no pierde defensa por tener más ataque; la relación "
               "aparece porque hay perfiles distintos mezclados, y una recta única no los describe bien. Por eso conviene segmentar. "
               "Además, los datos son sintéticos y las pruebas suponen observaciones independientes.")

with t5:
    st.subheader("K-Means con coeficiente de silueta")
    X = StandardScaler().fit_transform(df[["ataque", "defensa"]])
    ks = list(range(2, 7)); sc = [silhouette_score(X, KMeans(k, n_init=10, random_state=42).fit_predict(X)) for k in ks]
    k_opt = ks[int(np.argmax(sc))]
    k = st.slider("Número de grupos (k)", 2, 6, k_opt)
    st.write(f"**k óptimo por silueta = {k_opt}** (silueta {max(sc):.3f}). Se elige el k con la silueta promedio más alta: mide cohesión interna frente a separación de otros grupos.")
    km = KMeans(k, n_init=10, random_state=42).fit(X); df["cluster"] = km.labels_
    cen = pd.DataFrame(StandardScaler().fit(df[["ataque", "defensa"]]).inverse_transform(km.cluster_centers_), columns=["ataque", "defensa"])
    cen["segmento"] = [nombrar(a, d) if k == 3 else f"Grupo {i}" for i, (a, d) in enumerate(zip(cen.ataque, cen.defensa))]
    df["segmento"] = df.cluster.map(cen.segmento)
    c1, c2 = st.columns(2)
    f, ax = plt.subplots(figsize=(5, 3.5)); ax.plot(ks, sc, "o--", color="#d95f02"); ax.axvline(k_opt, color="green", ls=":"); ax.set_xlabel("k"); ax.set_ylabel("Silueta"); c1.pyplot(f)
    f, ax = plt.subplots(figsize=(5.5, 3.5))
    for s, g in df.groupby("segmento"): ax.scatter(g.ataque, g.defensa, label=s, alpha=.8)
    ax.scatter(cen.ataque, cen.defensa, c="red", marker="X", s=200, edgecolor="black"); ax.legend(fontsize=7); ax.set_xlabel("Ataque"); ax.set_ylabel("Defensa"); c2.pyplot(f)
    perf = df.groupby("segmento").agg(cantidad=("pokemon_id", "count"), ataque=("ataque", "mean"), defensa=("defensa", "mean")).round(1)
    st.dataframe(perf)
    if k == 3:
        st.markdown("**Acción distinta para cada segmento**\n- **Muros Defensivos:** al frente para absorber golpes.\n"
                    "- **Atacantes Ofensivos:** rematan el combate; protegerlos con los muros.\n- **Reserva en Entrenamiento:** no entran al combate; subirlos de nivel o evolucionarlos.")

with t6:
    st.subheader("Conclusión y recomendación")
    d3 = df.copy()
    if len(d3) >= 6:
        X3 = StandardScaler().fit_transform(d3[["ataque", "defensa"]]); k3 = KMeans(3, n_init=10, random_state=42).fit(X3); d3["cluster"] = k3.labels_
        m = d3.groupby("cluster")[["ataque", "defensa"]].mean(); d3["rol"] = d3.cluster.map({i: nombrar(r.ataque, r.defensa) for i, r in m.iterrows()})
        equipo = pd.concat([d3[d3.rol == "Muros Defensivos"].nlargest(3, "defensa"), d3[d3.rol == "Atacantes Ofensivos"].nlargest(3, "ataque")])
        st.success("**Recomendación:** llevar **3 Muros Defensivos** (los de mayor defensa) al frente y **3 Atacantes Ofensivos** "
                   "(los de mayor ataque) detrás. La Reserva se queda fuera y se entrena.")
        st.dataframe(equipo[["pokemon_id", "tipo", "ataque", "defensa", "rol"]], hide_index=True)
    st.markdown("""**Storytelling:** el entrenador creía tener 150 Pokémon "parecidos", pero los datos mostraron **tres perfiles claros**
(silueta alta con k=3). Una sola regresión ataque-defensa engañaba, porque mezclaba perfiles. Al segmentar, cada Pokémon tiene un rol y la
decisión de los 6 mejores se vuelve objetiva. Todo sin usar datos personales de ningún jugador.""")
