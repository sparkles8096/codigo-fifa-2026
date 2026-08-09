import os
import matplotlib.pyplot as plt
import pandas as pd
import scipy.stats as stats
import seaborn as sns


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

# Nivel de significancia para las pruebas de hipótesis
alpha = 0.05

# CORRELACIÓN 1: Partidos Ganados vs Tarjetas Amarillas
print(f"\n{'='*45}")
print("CORRELACIÓN: PARTIDOS GANADOS VS TARJETAS AMARILLAS")
print(f"{'='*45}")

df_subset1 = df[['partidos_ganados', 'tarjetas_amarillas']]
matriz_corr1 = df_subset1.corr(method='pearson')
print("Matriz de Correlación de Pearson:")
print(matriz_corr1)

corr1, p_valor1 = stats.pearsonr(df['partidos_ganados'], df['tarjetas_amarillas'])
print(f"\nCoeficiente de Pearson (r): {corr1:.4f}")
print(f"Valor p: {p_valor1:.4f}")

# --- AGREGADO: PRUEBA DE HIPÓTESIS 1 ---
print("\n--- PRUEBA DE HIPÓTESIS ---")
print("H0: No existe correlación lineal entre los Partidos Ganados y las Tarjetas Amarillas (r = 0)")
print("H1: Existe correlación lineal entre los Partidos Ganados y las Tarjetas Amarillas (r != 0)")

if p_valor1 < alpha:
    print(f"Conclusión: Como el valor p ({p_valor1:.4f}) es menor que alpha ({alpha}), RECHAZAMOS H0.")
    print("Por lo tanto, la correlación es estadísticamente significativa.")
else:
    print(f"Conclusión: Como el valor p ({p_valor1:.4f}) es mayor o igual que alpha ({alpha}), NO RECHAZAMOS H0.")
    print("Por lo tanto, la correlación no es estadísticamente significativa.")
# ---------------------------------------

plt.figure(figsize=(8, 5))
sns.regplot(data=df, x='partidos_ganados', y='tarjetas_amarillas', 
            scatter_kws={'alpha':0.6, 'color': 'purple'}, 
            line_kws={'color':'red', 'label': f'Regresión (r={corr1:.2f})'})
plt.title('Correlación: Partidos Ganados vs Tarjetas Amarillas', fontsize=14)
plt.xlabel('Partidos Ganados', fontsize=12)
plt.ylabel('Tarjetas Amarillas', fontsize=12)
plt.legend()
plt.grid(axis='both', linestyle='--', alpha=0.7)
plt.show()

# CORRELACIÓN 2: Partidos Perdidos vs Promedio de Posesión
print(f"\n{'='*45}")
print("CORRELACIÓN: PARTIDOS PERDIDOS VS PROMEDIO DE POSESIÓN")
print(f"{'='*45}")

df_subset2 = df[['partidos_perdidos', 'promedio_posesion']]
matriz_corr2 = df_subset2.corr(method='pearson')
print("Matriz de Correlación de Pearson:")
print(matriz_corr2)

df_limpio2 = df[['partidos_perdidos', 'promedio_posesion']].dropna()
corr2, p_valor2 = stats.pearsonr(df_limpio2['partidos_perdidos'], df_limpio2['promedio_posesion'])
print(f"\nCoeficiente de Pearson (r): {corr2:.4f}")
print(f"Valor p: {p_valor2:.4f}")

# --- AGREGADO: PRUEBA DE HIPÓTESIS 2 ---
print("\n--- PRUEBA DE HIPÓTESIS ---")
print("H0: No existe correlación lineal entre los Partidos Perdidos y el Promedio de Posesión (r = 0)")
print("H1: Existe correlación lineal entre los Partidos Perdidos y el Promedio de Posesión (r != 0)")

if p_valor2 < alpha:
    print(f"Conclusión: Como el valor p ({p_valor2:.4f}) es menor que alpha ({alpha}), RECHAZAMOS H0.")
    print("Por lo tanto, la correlación es estadísticamente significativa.")
else:
    print(f"Conclusión: Como el valor p ({p_valor2:.4f}) es mayor o igual que alpha ({alpha}), NO RECHAZAMOS H0.")
    print("Por lo tanto, la correlación no es estadísticamente significativa.")
# ---------------------------------------

plt.figure(figsize=(8, 5))
sns.regplot(data=df_limpio2, x='partidos_perdidos', y='promedio_posesion', 
            scatter_kws={'alpha':0.6, 'color':'orange'}, 
            line_kws={'color':'blue', 'label': f'Regresión (r={corr2:.2f})'})
plt.title('Correlación: Partidos Perdidos vs Promedio de Posesión', fontsize=14)
plt.xlabel('Partidos Perdidos', fontsize=12)
plt.ylabel('Promedio Posesión (%)', fontsize=12)
plt.legend()
plt.grid(axis='both', linestyle='--', alpha=0.7)
plt.show()


print ("""
ANÁLISIS DE CORRELACIÓN DE PEARSON

1. Evaluación de la primera relación (Partidos Ganados y Tarjetas Amarillas):
El primer modelo evaluó la relación entre los partidos ganados y el total de 
tarjetas amarillas recibidas. El coeficiente obtenido de r = 0.41 denota una 
correlación positiva moderada. Visualmente, la línea de tendencia de regresión 
asciende de izquierda a derecha, respaldada por un área de confianza que 
delimita la dispersión de las observaciones. Este comportamiento se justifica 
de manera lógica en el contexto deportivo, dado que los equipos ganadores 
suelen disputar una mayor cantidad de partidos a lo largo de la competición, 
incrementando de forma natural la probabilidad de acumular sanciones 
disciplinarias.

2. Evaluación de la segunda relación (Partidos Perdidos y Promedio de Posesión):
El segundo modelo analizó la relación entre los partidos perdidos y el porcentaje 
promedio de posesión del balón. El resultado arrojó un coeficiente de correlación 
de r = -0.39, lo que confirma una tendencia inversa moderada. La pendiente 
descendente de la recta de regresión ilustra que los equipos con un mayor 
número de derrotas registran, por lo general, porcentajes de posesión más 
bajos. Esto sugiere que el control y manejo de la pelota son factores tácticos 
determinantes, donde una menor posesión se alinea con un desempeño menos 
exitoso en términos de resultados de partidos.
""")