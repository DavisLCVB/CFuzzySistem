# archivo: fcm_pipeline_export.py
import numpy as np
import pandas as pd
import skfuzzy as fuzz
from sklearn.preprocessing import StandardScaler
import json
def entrenar_fcm_y_exportar(archivo_csv='dataset_1m.csv', n_clusters=3, salida_json='modelo_export.json'):
    df = pd.read_csv(archivo_csv)
    X = df[['vibracion','temperatura','distancia']].values

    # Normalizar (fit on dataset simulado)
    scaler = StandardScaler()
    X_norm = scaler.fit_transform(X)

    # Entrenamiento FCM
    cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
        X_norm.T, c=n_clusters, m=2.0, error=0.005, maxiter=1000)

    # Centroides en espacio normalizado -> guardar así (ESP32 usará medias/std para normalizar)
    centroides = cntr.tolist()

    # Guardar medias y std para usar en el ESP32
    means = scaler.mean_.tolist()
    stds = scaler.scale_.tolist()

    info = {
        'n_clusters': n_clusters,
        'fpc': float(fpc),
        'centroides_normalizados': centroides,
        'scaler': {
            'mean': means,
            'std': stds
        },
        'features': ['vibracion','temperatura','distancia']
    }

    with open(salida_json, 'w') as f:
        json.dump(info, f, indent=2)

    print(f"Modelo exportado en {salida_json}")
    print("Centroides (normalizados):")
    for i,c in enumerate(centroides):
        print(f" Cluster {i}: {c}")
    return info

if __name__ == "__main__":
    info = entrenar_fcm_y_exportar('dataset_1m.csv', n_clusters=3, salida_json='modelo_export.json')
