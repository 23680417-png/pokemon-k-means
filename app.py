import numpy as np, pandas as pd, streamlit as st, matplotlib.pyplot as plt
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import silhouette_score, silhouette_samples

st.set_page_config(page_title="Segmentación de Pokémon", page_icon="⚔️", layout="wide")
raw = pd.read_csv("pokemon_data.csv")
V = ["ataque", "defensa"]

def limpiar(d):
    d = d.copy()
    d["defensa"] = d["defensa"].fillna(d["defensa"].median())           # imputación por mediana
    lo, hi = d["ataque"].quantile([.03, .97]); d["ataque"] = d["ataque"].clip(lo, hi)  # capping 3%-97%
    return d

def tukey(s):
    q1, q3 = s.quantile([.25, .75]); i = q3 - q1
    return q1 - 1.5 * i, q3 + 1.5 * i

def nombrar(a, d):
    return "Atacantes Ofensivos" if a > 100 else "Muros Defensivos" if d > 95 else "Reserva en Entrenamiento"

def resumen(d):
    out = {}
    for c in V:
        s = d[c].dropna(); q1, q3 = s.quantile([.25, .75])
        out[c] = {"n": len(s), "Media": s.mean(), "Mediana": s.median(), "Desv. estándar": s.std(), "Mínimo": s.min(),
                  "Máximo": s.max(), "Rango (máx-mín)": s.max() - s.min(), "Q1": q1, "Q3": q3, "IQR": q3 - q1,
                  "Coef. de variación (%)": s.std() / s.mean() * 100, "Asimetría": s.skew()}
    return pd.DataFrame(out).round(2)

def fuerza(r):
    a = abs(r); return "muy débil" if a < .2 else "débil" if a < .4 else "moderada" if a < .6 else "fuerte" if a < .8 else "muy fuerte"

def silueta_k(X, ks=range(2, 7)):
    return [silhouette_score(X, KMeans(k, n_init=10, random_state=42).fit_predict(X)) for k in ks]

clean = limpiar(raw)
Xc = StandardScaler().fit_transform(clean[V]); sil_c = silueta_k(Xc); k_opt_global = list(range(2, 7))[int(np.argmax(sil_c))]

st.title("⚔️ Segmentación inteligente de Pokémon con K-Means")
st.caption("INC-2505 Análisis y Exploración de Datos · Daniel · Unidad 6 · Proyecto final")
usar_limpio = st.sidebar.toggle("Usar datos limpios", value=True)
tipos = st.sidebar.multiselect("Filtrar por tipo", sorted(raw.tipo.unique()), default=sorted(raw.tipo.unique()))
base = clean if usar_limpio else raw.copy()
df = base[base.tipo.isin(tipos)].copy()
st.sidebar.write(f"Pokémon en análisis: **{len(df)}**")
st.sidebar.caption("El filtro y el interruptor afectan a las pestañas 2, 4, 5 y 6. La pestaña 3 siempre compara los datos originales contra los limpios.")
if len(df) < 12:
    st.error("Selecciona más tipos en la barra lateral (se necesitan al menos 12 Pokémon)."); st.stop()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Pokémon registrados", len(raw)); k2.metric("Valores faltantes", int(raw.isna().sum().sum()))
k3.metric("Atípicos de ataque (Tukey)", int(((raw.ataque < tukey(raw.ataque)[0]) | (raw.ataque > tukey(raw.ataque)[1])).sum()))
k4.metric("k óptimo (silueta)", k_opt_global)

t1, t2, t3, t4, t5, t6 = st.tabs(["1 Situación y ética", "2 Descriptiva", "3 Limpieza", "4 Inferencial", "5 K-Means", "6 Conclusión"])

with t1:
    st.header("U1 · Situación y datos")
    st.subheader("Contexto y pregunta de decisión")
    st.write("Un entrenador de una liga comunitaria de Pokémon tiene **150 Pokémon capturados** y solo puede llevar **6** al combate. "
             "No sabe cuáles sirven para atacar, cuáles para aguantar golpes y cuáles conviene dejar en reserva, y los datos no traen etiquetas.")
    st.info("**Pregunta de decisión:** ¿cuántos perfiles reales de Pokémon existen en mi colección y cuáles 6 debo llevar al combate?")
    st.markdown("""**Objetivos del análisis**
- Describir el ataque y la defensa de la colección y detectar registros anómalos.
- Limpiar y preparar los datos de forma justificada.
- Contrastar hipótesis (¿difieren los tipos?) y medir la relación ataque-defensa.
- Descubrir los perfiles con K-Means y convertirlos en una decisión concreta.""")
    st.subheader("Descripción del dataset")
    st.dataframe(pd.DataFrame({
        "Variable": ["pokemon_id", "entrenador_anon", "tipo", "ataque", "defensa"],
        "Tipo de dato": ["Cualitativo nominal", "Cualitativo nominal", "Cualitativo nominal", "Cuantitativo continuo", "Cuantitativo continuo"],
        "Descripción": ["Identificador del Pokémon (1-150)", "Seudónimo hash del entrenador (E-xxxxxx)", "Fuego, Agua, Planta o Eléctrico",
                        "Poder ofensivo", "Resistencia al daño recibido"],
        "Papel en el análisis": ["Identificar registros", "Solo control de privacidad (no se analiza)", "Comparar grupos (prueba t)",
                                 "Variable de segmentación y regresión", "Variable de segmentación y regresión"]}), hide_index=True, use_container_width=True)
    st.write(f"**Fuente:** dataset sintético creado por mí con `numpy` (semilla 42), que simula los registros de una app de la liga. "
             f"Tiene {len(raw)} filas y {raw.shape[1]} columnas, con faltantes y atípicos introducidos a propósito para practicar la limpieza. "
             "No fue copiado de internet ni de ejemplos vistos en clase.")
    st.subheader("Consideración ética y de privacidad")
    st.write("**Riesgo identificado:** con datos reales, la combinación entrenador + equipo + estadísticas permitiría **reidentificar a un jugador** "
             "y conocer su estrategia o hábitos de juego.")
    st.dataframe(pd.DataFrame({
        "Principio": ["Consentimiento", "Minimización", "Seudonimización", "Agregación", "Limitación de uso", "Transparencia"],
        "Medida aplicada": ["Solo se usarían registros de jugadores que aceptaran su uso académico", "Sin nombres reales, edad, ubicación ni contacto",
                            "El entrenador se reemplaza por un hash con sal (la sal no se publica)", "Los resultados se reportan por segmento, nunca por jugador",
                            "El análisis sirve para armar equipos, no para evaluar o discriminar jugadores", "Se declara que los datos son sintéticos y el dashboard no expone datos personales"]}),
        hide_index=True, use_container_width=True)
    st.success("**Por qué el dataset sirve para la pregunta:** ataque y defensa determinan el rol de un Pokémon en combate, y responder la pregunta no requiere ningún dato personal.")
    st.warning("**Limitaciones:** los datos son sintéticos, solo hay dos variables numéricas y no se midió velocidad, puntos de vida ni tipos de movimientos.")

with t2:
    st.header("U2 · Estadística descriptiva y exploratoria")
    st.write("Primero se resumen las variables con medidas de tendencia central (**media** y **mediana**) y de dispersión (**desviación estándar** y **rango**).")
    st.dataframe(resumen(df), use_container_width=True)
    with st.expander("¿Qué significa cada medida?"):
        st.markdown("""- **Media:** promedio aritmético; sensible a valores extremos.
- **Mediana:** valor central; robusta a atípicos. Si difiere mucho de la media, hay asimetría o atípicos.
- **Desviación estándar:** distancia típica de los datos a la media.
- **Rango:** máximo menos mínimo; muy sensible a atípicos.
- **IQR:** Q3 − Q1, base de la regla de Tukey. **Coef. de variación:** dispersión relativa a la media.""")
    var = st.radio("Variable a graficar", V, horizontal=True)
    s = df[var].dropna(); c1, c2 = st.columns(2)
    f, ax = plt.subplots(figsize=(5.5, 3.6)); ax.hist(s, bins=20, color="#2b5c8f", alpha=.85)
    ax.axvline(s.mean(), color="red", ls="--", label=f"Media {s.mean():.1f}"); ax.axvline(s.median(), color="green", ls=":", label=f"Mediana {s.median():.1f}")
    ax.set_title(f"Histograma de {var}"); ax.legend(); c1.pyplot(f)
    f, ax = plt.subplots(figsize=(5.5, 3.6)); ax.boxplot(s); ax.set_title(f"Diagrama de caja de {var}"); c2.pyplot(f)
    st.subheader("Detección de anomalías con la regla de Tukey (IQR)")
    filas = []
    for c in V:
        lo, hi = tukey(df[c].dropna()); n = int(((df[c] < lo) | (df[c] > hi)).sum())
        filas.append({"Variable": c, "Límite inferior": round(lo, 1), "Límite superior": round(hi, 1), "Atípicos": n, "% del total": round(n / len(df) * 100, 1)})
    st.dataframe(pd.DataFrame(filas), hide_index=True)
    lo, hi = tukey(df[var].dropna()); out = df[(df[var] < lo) | (df[var] > hi)]
    if len(out): st.write(f"Registros atípicos en **{var}** (fuera de [{lo:.1f}, {hi:.1f}]):"); st.dataframe(out[["pokemon_id", "tipo", "ataque", "defensa"]], hide_index=True)
    else: st.write(f"No hay atípicos en **{var}** con la regla de Tukey en la selección actual.")
    st.subheader("Comparación entre subgrupos (por tipo)")
    por_tipo = df.groupby("tipo")[V].agg(["mean", "median", "std"]).round(1); st.dataframe(por_tipo)
    f, ax = plt.subplots(figsize=(6, 3)); df.groupby("tipo")[var].median().plot.bar(ax=ax, color="#d95f02"); ax.set_ylabel(f"Mediana de {var}"); st.pyplot(f)
    mejor = df.groupby("tipo")[var].median().idxmax()
    st.write(f"**Hallazgo:** el tipo con mayor mediana de {var} es **{mejor}**. Pero las diferencias entre tipos son pequeñas frente a la dispersión total, "
             "lo que sugiere que el tipo no es lo que define el rol de un Pokémon: hay que buscar perfiles dentro de los datos (ver pestaña 5).")
    st.write("**Interpretación:** la desviación estándar del ataque es grande porque la colección mezcla perfiles muy distintos. "
             "Los valores como 235-240 o 4-6 no son plausibles y se tratan como errores de captura.")

with t3:
    st.header("U3 · Preparación y limpieza")
    st.subheader("Diagnóstico de calidad (datos originales)")
    a, b = st.columns(2)
    a.write("**Valores faltantes por columna**"); a.dataframe(raw.isna().sum().rename("faltantes"))
    lo0, hi0 = tukey(raw.ataque); b.write("**Atípicos de ataque (Tukey)**")
    b.dataframe(raw[(raw.ataque < lo0) | (raw.ataque > hi0)][["pokemon_id", "ataque", "defensa"]], hide_index=True)
    st.subheader("Técnica 1 · Imputación por mediana")
    st.write(f"Se rellenan los **{int(raw.defensa.isna().sum())}** faltantes de `defensa` con la mediana (**{raw.defensa.median():.1f}**). "
             f"La media sería {raw.defensa.mean():.1f}; se prefiere la mediana porque no la distorsionan los extremos y no inventa un perfil nuevo.")
    st.subheader("Técnica 2 · Capping (winsorización)")
    p3, p97 = raw.ataque.quantile([.03, .97])
    st.write(f"Los valores de `ataque` por debajo del percentil 3 (**{p3:.1f}**) o por encima del percentil 97 (**{p97:.1f}**) se recortan a esos límites. "
             f"Afecta a **{int(((raw.ataque < p3) | (raw.ataque > p97)).sum())}** registros. Se prefiere esto a eliminar filas para no perder información de otras columnas.")
    st.subheader("Técnica 3 · Estandarización")
    metodo = st.radio("Método de escalado", ["Z-score", "Min-max"], horizontal=True)
    Z = StandardScaler().fit_transform(clean[V]) if metodo == "Z-score" else MinMaxScaler().fit_transform(clean[V])
    Zd = pd.DataFrame(Z, columns=V); st.dataframe(Zd.describe().loc[["mean", "std", "min", "max"]].round(3))
    st.write("**Z-score:** (x − media) / desviación; deja media 0 y desviación 1. **Min-max:** lleva los valores al rango [0, 1]. "
             "Se usa z-score en el modelo porque K-Means usa distancias euclidianas y sin escalar dominaría la variable de mayor rango.")
    st.subheader("Antes vs. después")
    a, b = st.columns(2)
    a.write("Antes"); a.dataframe(resumen(raw)); b.write("Después"); b.dataframe(resumen(clean))
    f, axs = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    axs[0].hist(raw.ataque.dropna(), bins=25, color="#999"); axs[0].set_title("Ataque original"); axs[1].hist(clean.ataque, bins=25, color="#2b5c8f"); axs[1].set_title("Ataque limpio"); st.pyplot(f)
    cr = raw.copy(); cr["defensa"] = cr.defensa.fillna(cr.defensa.median()); Xr = StandardScaler().fit_transform(cr[V])
    s_r = silhouette_score(Xr, KMeans(3, n_init=10, random_state=42).fit_predict(Xr)); s_c = silhouette_score(Xc, KMeans(3, n_init=10, random_state=42).fit_predict(Xc))
    st.metric("Silueta con k=3: con atípicos → limpio", f"{s_r:.3f} → {s_c:.3f}", delta=f"{s_c - s_r:+.3f}")
    st.write("**Conclusión:** la limpieza mejora la separación de los grupos y vuelve interpretables las medidas descriptivas.")

with t4:
    st.header("U4 · Análisis inferencial")
    st.subheader("Prueba t de Student con intervalo de confianza al 95%")
    ta, tb = st.columns(2)
    g1 = ta.selectbox("Grupo 1", sorted(raw.tipo.unique()), index=sorted(raw.tipo.unique()).index("Fuego"))
    g2 = tb.selectbox("Grupo 2", sorted(raw.tipo.unique()), index=sorted(raw.tipo.unique()).index("Agua"))
    x1, x2 = base[base.tipo == g1].ataque, base[base.tipo == g2].ataque
    if g1 == g2 or len(x1) < 3 or len(x2) < 3: st.warning("Elige dos tipos distintos.")
    else:
        st.markdown(f"**H0:** el ataque medio de {g1} es igual al de {g2}.  **H1:** son diferentes.  Nivel de significancia α = 0.05.")
        sw1, sw2 = stats.shapiro(x1).pvalue, stats.shapiro(x2).pvalue; lev = stats.levene(x1, x2).pvalue
        st.write(f"**Supuestos:** normalidad (Shapiro-Wilk) p = {sw1:.3f} y {sw2:.3f}; varianzas iguales (Levene) p = {lev:.3f}. "
                 "Se usa la versión de Welch, que no exige varianzas iguales.")
        if min(sw1, sw2) < .05: st.caption("⚠️ Alguno de los grupos no pasa la prueba de normalidad (el ataque mezcla varios perfiles). Con grupos de 30 o más datos la prueba t es razonablemente robusta, pero el resultado debe interpretarse con cautela.")
        r = stats.ttest_ind(x1, x2, equal_var=False); ci = r.confidence_interval(0.95)
        sp = np.sqrt(((len(x1) - 1) * x1.var() + (len(x2) - 1) * x2.var()) / (len(x1) + len(x2) - 2)); d = (x1.mean() - x2.mean()) / sp
        m = st.columns(4); m[0].metric(f"Media {g1}", f"{x1.mean():.1f}"); m[1].metric(f"Media {g2}", f"{x2.mean():.1f}")
        m[2].metric("Valor p", f"{r.pvalue:.4f}"); m[3].metric("d de Cohen", f"{d:.2f}")
        st.write(f"Estadístico t = {r.statistic:.2f} · diferencia de medias = {x1.mean() - x2.mean():.1f} · **IC 95% de la diferencia = [{ci.low:.1f}, {ci.high:.1f}]**")
        if r.pvalue < .05: st.success("**Decisión:** p < 0.05, se rechaza H0. Hay evidencia de que el ataque medio difiere entre los dos tipos. El IC no contiene el 0.")
        else: st.info("**Decisión:** p ≥ 0.05, no se rechaza H0. No hay evidencia suficiente de diferencia entre tipos. El IC contiene el 0, por lo que una diferencia nula es plausible.")
        st.caption("Interpretación del IC: si repitiéramos el muestreo muchas veces, el 95% de los intervalos construidos así contendría la diferencia real. "
                   "El valor p no es la probabilidad de que H0 sea cierta.")
        f, ax = plt.subplots(figsize=(5, 3)); ax.boxplot([x1, x2]); ax.set_xticklabels([g1, g2]); ax.set_ylabel("Ataque"); st.pyplot(f)
    st.subheader("Regresión lineal simple y correlación de Pearson")
    xv = st.radio("Variable explicativa (X)", V, horizontal=True); yv = [c for c in V if c != xv][0]
    lr = stats.linregress(df[xv], df[yv])
    st.markdown(f"**H0:** no hay relación lineal entre {xv} y {yv} (ρ = 0).  **H1:** sí hay relación lineal.")
    m = st.columns(4); m[0].metric("r de Pearson", f"{lr.rvalue:.3f}"); m[1].metric("R²", f"{lr.rvalue ** 2:.3f}")
    m[2].metric("Pendiente", f"{lr.slope:.3f}"); m[3].metric("Valor p", f"{lr.pvalue:.3g}")
    st.write(f"**Modelo:** {yv} = {lr.intercept:.1f} + ({lr.slope:.3f}) × {xv}. La correlación es **{fuerza(lr.rvalue)}** y "
             f"{'negativa' if lr.rvalue < 0 else 'positiva'}; {xv} explica solo el {lr.rvalue ** 2 * 100:.1f}% de la variación de {yv}.")
    c1, c2 = st.columns(2)
    f, ax = plt.subplots(figsize=(5, 3.4)); ax.scatter(df[xv], df[yv], alpha=.7, color="#2b5c8f"); xs = np.array([df[xv].min(), df[xv].max()])
    ax.plot(xs, lr.intercept + lr.slope * xs, "r"); ax.set_xlabel(xv); ax.set_ylabel(yv); ax.set_title("Dispersión y recta ajustada"); c1.pyplot(f)
    f, ax = plt.subplots(figsize=(5, 3.4)); ax.scatter(df[xv], df[yv] - (lr.intercept + lr.slope * df[xv]), alpha=.7, color="#d95f02"); ax.axhline(0, color="k")
    ax.set_xlabel(xv); ax.set_ylabel("Residuo"); ax.set_title("Residuos"); c2.pyplot(f)
    Xs = StandardScaler().fit_transform(df[V]); seg = KMeans(3, n_init=10, random_state=42).fit_predict(Xs)
    filas = []
    for g in range(3):
        sub = df[seg == g]; rr = stats.pearsonr(sub[xv], sub[yv])[0] if len(sub) > 3 else np.nan
        filas.append({"Grupo": g, "n": len(sub), "r dentro del grupo": round(rr, 3)})
    st.write("**Verificación de supuestos:** al calcular r dentro de cada grupo descubierto por K-Means, la relación cambia:")
    st.dataframe(pd.DataFrame(filas), hide_index=True)
    st.warning("**Limitaciones:** la correlación no implica causalidad; un Pokémon no pierde defensa por tener más ataque. La relación global aparece porque "
               "se mezclan perfiles distintos, y una sola recta describe mal a cada grupo (la linealidad no se cumple). Los datos son sintéticos y la prueba t "
               "supone observaciones independientes. Por eso conviene segmentar.")

with t5:
    st.header("U5 · K-Means con selección de k por coeficiente de silueta")
    st.write("K-Means agrupa los Pokémon minimizando la distancia a su centroide. Como no sabemos cuántos grupos hay, probamos k = 2 a 6 y medimos "
             "el **coeficiente de silueta**: cercano a +1 es un punto bien clasificado y lejos de otros grupos; cerca de 0 está en la frontera; negativo, probablemente en el grupo equivocado.")
    X = StandardScaler().fit_transform(df[V]); ks = list(range(2, 7)); sc = silueta_k(X, ks); k_opt = ks[int(np.argmax(sc))]
    st.dataframe(pd.DataFrame({"k": ks, "Silueta promedio": np.round(sc, 4)}), hide_index=True)
    st.success(f"**k óptimo = {k_opt}** (silueta {max(sc):.3f}). Se elige el k con el puntaje promedio más alto porque equilibra cohesión interna y separación entre grupos.")
    k = st.slider("Probar otro número de grupos (k)", 2, 6, k_opt)
    km = KMeans(k, n_init=10, random_state=42).fit(X); df["cluster"] = km.labels_
    cen = pd.DataFrame(StandardScaler().fit(df[V]).inverse_transform(km.cluster_centers_), columns=V)
    cen["segmento"] = [nombrar(a, d) if k == 3 else f"Grupo {i}" for i, (a, d) in enumerate(zip(cen.ataque, cen.defensa))]
    df["segmento"] = df.cluster.map(cen.segmento); df["silueta"] = silhouette_samples(X, km.labels_)
    c1, c2 = st.columns(2)
    f, ax = plt.subplots(figsize=(5, 3.5)); ax.plot(ks, sc, "o--", color="#d95f02"); ax.axvline(k_opt, color="green", ls=":", label=f"k óptimo = {k_opt}")
    ax.set_xlabel("k"); ax.set_ylabel("Silueta promedio"); ax.legend(); c1.pyplot(f)
    f, ax = plt.subplots(figsize=(5.5, 3.5))
    for s_, g in df.groupby("segmento"): ax.scatter(g.ataque, g.defensa, label=s_, alpha=.8)
    ax.scatter(cen.ataque, cen.defensa, c="red", marker="X", s=200, edgecolor="black", label="Centroides"); ax.legend(fontsize=7); ax.set_xlabel("Ataque"); ax.set_ylabel("Defensa"); c2.pyplot(f)
    st.subheader("Perfil de cada segmento")
    perf = df.groupby("segmento").agg(cantidad=("pokemon_id", "count"), ataque_prom=("ataque", "mean"), defensa_prom=("defensa", "mean"), silueta_prom=("silueta", "mean")).round(2)
    st.dataframe(perf, use_container_width=True)
    if k == 3:
        st.markdown("**Nombre y acción para cada segmento**")
        st.dataframe(pd.DataFrame({"Segmento": ["Muros Defensivos", "Atacantes Ofensivos", "Reserva en Entrenamiento"],
            "Cómo se reconoce": ["Defensa muy alta, ataque medio", "Ataque muy alto, defensa baja", "Ataque y defensa bajos"],
            "Acción": ["Van al frente para absorber golpes", "Rematan el combate; protegerlos con los muros", "No entran al combate; subirlos de nivel o evolucionarlos"]}),
            hide_index=True, use_container_width=True)
    else: st.info("Los nombres de negocio y acciones se definen para k = 3. Con otro k se muestran grupos genéricos.")

with t6:
    st.header("U6 · Conclusión, recomendación y storytelling")
    d3 = df[V + ["pokemon_id", "tipo"]].copy(); X3 = StandardScaler().fit_transform(d3[V]); d3["cluster"] = KMeans(3, n_init=10, random_state=42).fit_predict(X3)
    mm = d3.groupby("cluster")[V].mean(); d3["rol"] = d3.cluster.map({i: nombrar(r.ataque, r.defensa) for i, r in mm.iterrows()})
    equipo = pd.concat([d3[d3.rol == "Muros Defensivos"].nlargest(3, "defensa"), d3[d3.rol == "Atacantes Ofensivos"].nlargest(3, "ataque")])
    st.success("**Recomendación:** llevar **3 Muros Defensivos** (los de mayor defensa) al frente y **3 Atacantes Ofensivos** (los de mayor ataque) detrás. La Reserva se queda fuera y se entrena.")
    st.dataframe(equipo[["pokemon_id", "tipo", "ataque", "defensa", "rol"]], hide_index=True, use_container_width=True)
    st.subheader("La historia de los datos")
    st.markdown(f"""1. **Punto de partida:** el entrenador veía 150 Pokémon "parecidos" y no sabía a cuáles llevar.
2. **Exploración:** el ataque tiene gran dispersión y había registros imposibles (235-240 y 4-6) que se corrigieron sin perder filas.
3. **Inferencia:** el tipo casi no explica el ataque y la relación ataque-defensa es débil; una sola recta engañaba porque mezclaba perfiles.
4. **Segmentación:** la silueta indicó **k = {k_opt_global}** perfiles bien separados: muros, atacantes y reserva.
5. **Decisión:** cada Pokémon tiene un rol y los 6 elegidos salen de los mejores de cada perfil.""")
    st.subheader("Cierre")
    st.markdown("- **Limitaciones:** datos sintéticos y solo dos variables; en la vida real habría que sumar velocidad, tipos de movimientos y puntos de vida.\n"
                "- **Trabajo futuro:** probar otros algoritmos (jerárquico, DBSCAN) y validar con datos reales de la liga.\n"
                "- **Ética:** todo el análisis se hizo con datos seudonimizados y reportando por segmento, nunca por jugador.")
