import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import qdatoolkit as qda
import scipy.stats as stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf


# Esta parte del codigo es para cargar el archivo CSV y preparar los datos para el análisis
carpeta_datos = r"C:\Users\orian\OneDrive\Escritorio\Codigo Fifa 2026"
nombre_archivo = "datos_fifa.csv"
ruta_archivo = os.path.join(carpeta_datos, nombre_archivo)

df = pd.read_csv(ruta_archivo, sep=",", encoding="latin-1", decimal=".")

# Esto es un diccionario de los datos que se van a analizar, donde la clave es el nombre de la variable y el valor es un array de los datos correspondientes desde excel
variables_a_analizar = {
    "Partidos jugados": df["partidos_jugados"].values,
    "Partidos ganados": df["partidos_ganados"].values,
    "Partidos perdidos": df["partidos_perdidos"].values,
    "Goles a favor": df["goles_a_favor"].values,
    "Goles en contra": df["goles_en_contra"].values,
    "Diferencia de goles": df["diferencia_goles"].values,
    "Puntos": df["puntos"].values,
    "Promedio posesión": df["promedio_posesion"].values,
    "Promedio xg": df["promedio_xg"].values,
    "Total faltas": df["total_faltas"].values,
    "Tarjetas amarillas": df["tarjetas_amarillas"].values,
}

# Esta parte es para el analisis estadistico general para cada variable del excel 
def analisis_datos(nombre, datos):
  datos = datos[~np.isnan(datos)]

  media = np.mean(datos)
  desviacion_estandar = np.std(datos, ddof=1)
  varianza = desviacion_estandar**2
  moda = stats.mode(datos, keepdims=False)[0]
  mediana = np.median(datos)
  sesgo = stats.skew(datos)
  curtosis = stats.kurtosis(datos)
  maximo = np.max(datos)
  minimo = np.min(datos)
  rango = maximo - minimo
  q1 = np.percentile(datos, 25)
  q3 = np.percentile(datos, 75)
  p70 = np.percentile(datos, 70)
  recuento = len(datos)
  media_recortada = stats.trim_mean(datos, proportiontocut=0.2)
  media_windsor = stats.mstats.winsorize(datos, limits=[0.2, 0.2]).mean()

  resultados = {
      "media": media,
      "desviación estandar": desviacion_estandar,
      "varianza": varianza,
      "moda": moda,
      "mediana": mediana,
      "sesgo": sesgo,
      "curtosis": curtosis,
      "maximo": maximo,
      "minimo": minimo,
      "rango": rango,
      "Cuartil 1 (Q1)": q1,
      "Cuartil 3 (Q3)": q3,
      "Percentil 70 (P70)": p70,
      "recuento": recuento,
      "media recortada": media_recortada,
      "media de Windsor": media_windsor,
  }

  print(f"\n{'='*45}")
  print(f"Resultados del analisis: {nombre.upper()}")
  print(f"{'='*45}")

  for clave, valor in resultados.items():
    if isinstance(valor, float) or isinstance(valor, np.float64):
      print(f"{clave.capitalize()}: {valor:.4f}")
    else:
      print(f"{clave.capitalize()}: {valor}")

# Esta parte es para graficar el histograma y el grafico IMR de cada variable del excel
  plt.figure(figsize=(8, 5))
  plt.hist(datos, bins="auto", color="#FFC0CB", edgecolor="black", alpha=0.7)
  plt.title(f"Histograma de {nombre}", fontsize=14)
  plt.xlabel(nombre, fontsize=12)
  plt.ylabel("Frecuencia", fontsize=12)
  plt.grid(axis="y", linestyle="--", alpha=0.7)
  plt.show()

  df_qda = pd.DataFrame({nombre: datos})
  qda.controlcharts.ControlCharts.IMR(df_qda, col_name=nombre)
  fig = plt.gcf()
  fig.suptitle(f"Gráfico IMR de {nombre}", fontsize=14)
  plt.show()

# Esta parte es para hacer las agrupaciones personalizadas, para elegir 1 pais y conocer todos los datos
for nombre_variable, datos_variable in variables_a_analizar.items():
  analisis_datos(nombre_variable, datos_variable)

def consultar_equipo(df, equipo_buscado, lista_columnas=None):
  resultado = df[df["nombre_equipo"].str.contains(equipo_buscado, case=False, na=False)]

  if resultado.empty:
    return f"No se encontró el equipo '{equipo_buscado}' en los datos."

  if lista_columnas:
    columnas_a_mostrar = ["nombre_equipo"] + [
        col for col in lista_columnas if col in df.columns
    ]
    resultado = resultado[columnas_a_mostrar]

  return resultado

# solicitar el país al usuario desde la terminal
equipo_a_consultar = input("Ingrese el país o equipo que desea verificar: ").strip()

metricas_deseadas = [
    "partidos_jugados",
    "partidos_ganados",
    "partidos_perdidos",
    "partidos_empatados",
    "goles_en_contra",
    "promedio_posesion",
    "promedio_xg",
    "total_faltas",
    "tarjetas_amarillas",
    "goles_a_favor",
]

info_equipo = consultar_equipo(df, equipo_a_consultar, metricas_deseadas)

print(f"\n{'='*45}")
print(f"CONSULTA DINÁMICA PARA: {equipo_a_consultar.upper()}")
print(f"{'='*45}")
print(info_equipo.T.to_string(header=False))

# Esta parte es para ver las probabilidades empiricas de que un equipo cumpla con ciertas condiciones, los umbrales definidos son meramente ejemplos que el usuario puede modificar a su gusto
def probabilidad_empirica(df, columna, operador, umbral):
    datos_validos = df[columna].dropna()
    total_observaciones = len(datos_validos)
    
    if total_observaciones == 0:
        return 0.0, 0, 0

    if operador == '>':
        casos_favorables = len(datos_validos[datos_validos > umbral])
    elif operador == '<':
        casos_favorables = len(datos_validos[datos_validos < umbral])
    elif operador == '>=':
        casos_favorables = len(datos_validos[datos_validos >= umbral])
    elif operador == '<=':
        casos_favorables = len(datos_validos[datos_validos <= umbral])
    elif operador == '==':
        casos_favorables = len(datos_validos[datos_validos == umbral])
    else:
        raise ValueError("Operador no válido. Usa '>', '<', '>=', '<=', '=='")

    probabilidad = casos_favorables / total_observaciones
    
    return probabilidad, casos_favorables, total_observaciones

print(f"\n{'='*45}")
print("CONSULTAS DE PROBABILIDAD EMPÍRICA")
print(f"{'='*45}")

# Probabilidad de que un equipo haya marcado más de 10 goles a favor
col_1 = "goles_a_favor"
umbral_1 = 10
prob_1, fav_1, tot_1 = probabilidad_empirica(df, col_1, '>', umbral_1)

print(f"1. Probabilidad de que un equipo anote más de {umbral_1} goles a favor:")
print(f"   Resultado: {prob_1:.2%} ({fav_1} de {tot_1} equipos)\n")

# Probabilidad de que un equipo tenga un promedio de posesión de 50% o más
col_2 = "promedio_posesion"
umbral_2 = 50.0
prob_2, fav_2, tot_2 = probabilidad_empirica(df, col_2, '>=', umbral_2)

print(f"2. Probabilidad de que un equipo tenga posesión >= {umbral_2}%:")
print(f"   Resultado: {prob_2:.2%} ({fav_2} de {tot_2} equipos)\n")

# Probabilidad de que un equipo reciba menos de 5 tarjetas amarillas
col_3 = "tarjetas_amarillas"
umbral_3 = 8
prob_3, fav_3, tot_3 = probabilidad_empirica(df, col_3, '<', umbral_3)

print(f"3. Probabilidad de que un equipo reciba menos de {umbral_3} tarjetas amarillas:")
print(f"   Resultado: {prob_3:.2%} ({fav_3} de {tot_3} equipos)\n")

# Probabilidad de que un equipo gana más de 3 partidos Y tiene posesión > 50
casos_complejos = len(df[(df['partidos_ganados'] > 3) & (df['promedio_posesion'] > 50)])
total_equipos = len(df)
prob_4 = casos_complejos / total_equipos

print(f"4. Probabilidad de ganar > 3 partidos Y tener posesión > 50%:")
print(f"   Resultado: {prob_4:.2%} ({casos_complejos} de {total_equipos} equipos)\n")


