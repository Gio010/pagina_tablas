#------------------------------------
# app.py: logica y calculos
# ----------------------------------------

from flask import Flask, render_template, request, redirect, url_for, session
import pandas as pd
import numpy as np
import io


app = Flask(__name__)
app.secret_key = "clave_super_secreta"  # Necesaria para usar session
# Función para formatear los datos en bloques de 5 para la visualización en HTML
def formatear_datos_visualizacion(datos, items_por_fila=5):
    output = []
    for i in range(0, len(datos), items_por_fila):
        fila = datos[i:i + items_por_fila]
        fila_str = ', '.join(map(str, fila))
        output.append(fila_str)
    return '<br>'.join(output)

#logica para datos - obj convierte numpy.int64 o numpy.float64 en int o float de Python
def convertir_a_nativo(obj):
    if isinstance(obj, dict):
        return {k: convertir_a_nativo(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convertir_a_nativo(v) for v in obj]
    elif isinstance(obj, (np.int64, np.float64)):
        return obj.item()
    else:
        return obj

# LÓGICA DE AGRUPAMIENTO Y CÁLCULO

def debe_agrupar(df_frecuencia_no_agrupada, max_filas=5):
    #valida si el número de filas por valores unicos supera el limite.
    #se usa len(f_df) para la cantidad de filas únicas.
    return len(df_frecuencia_no_agrupada) > max_filas

def calcular_agrupados(datos_ordenados):
    #Calcula todo usando intervalos de clase (datos agrupados).
    N = len(datos_ordenados)
    X_min = min(datos_ordenados) # Renombrado a X_min para claridad
    X_max = max(datos_ordenados) # Renombrado a X_max para claridad
    Rango = X_max - X_min

    # 1. Regla de Sturges: K = 1 + 3.322 * log10(N)
    K_calc = 1 + 3.322 * np.log10(N) # Valor sin redondear
    K = int(np.ceil(K_calc)) # Valor redondeado de clases
    
    # Amplitud (Clase)
    A_calc = Rango / K # Valor sin redondear
    A = np.ceil(A_calc) # Valor redondeado de amplitud

    # Crear intervalos de clase (bins). Se asegura de cubrir hasta el máximo.
    bins = np.arange(X_min, X_max + A + 1, A) 
    
    # 2. Generar frecuencias y marca de Clase
    df_agrupado = pd.cut(datos_ordenados, bins=bins, right=False, include_lowest=True).value_counts().reset_index()
    df_agrupado.columns = ['Intervalo', 'f']
    df_agrupado = df_agrupado.sort_values(by='Intervalo').reset_index(drop=True)
    
    # Marca de Clase (x) = (Límite Inferior + Límite Superior) / 2
    df_agrupado['x'] = df_agrupado['Intervalo'].apply(lambda i: (i.left + i.right) / 2)

    #Convertir 'x' y 'f' a tipo float para evitar errores
    df_agrupado['x'] = df_agrupado['x'].astype(float)
    df_agrupado['f'] = df_agrupado['f'].astype(float)

    # 3. media, frecuencias y columna f*x usando la marca de clase x
    df_agrupado['f*x'] = df_agrupado['f'] * df_agrupado['x']
    sum_fx = df_agrupado['f*x'].sum()
    media = sum_fx / N

    # 4.calculo de las otras columnas de la tabla
    df_agrupado['Fr'] = df_agrupado['f'] / N
    df_agrupado['Fr %'] = df_agrupado['Fr'] * 100
    df_agrupado['F. Acum'] = df_agrupado['f'].cumsum()

    # Se usan nombres limpios para el calculo interno (x_menos_media)
    df_agrupado['x_menos_media'] = df_agrupado['x'] - media

    # 5. Varianza, Desviacion estandar y asimetria
    df_agrupado['dev_cuadrada'] = df_agrupado['x_menos_media'] ** 2
    df_agrupado['f_dev_cuadrada'] = df_agrupado['f'] * df_agrupado['dev_cuadrada']
    
    df_agrupado['dev_cubica'] = df_agrupado['x_menos_media'] ** 3
    df_agrupado['f_dev_cubica'] = df_agrupado['f'] * df_agrupado['dev_cubica']

    sum_f_x_media_2 = df_agrupado['f_dev_cuadrada'].sum()
    sum_f_x_media_3 = df_agrupado['f_dev_cubica'].sum()
    
    varianza = sum_f_x_media_2 / N
    desviacion_estandar = np.sqrt(varianza)
    
    if desviacion_estandar > 0:
        asimetria = sum_f_x_media_3 / (N * (desviacion_estandar ** 3))
    else:
        asimetria = 0.0

    # Preparar resultados para la plantilla
    # Columna display para HTML: (Intervalo de Clase)
    df_agrupado['x_display'] = df_agrupado['Intervalo'].astype(str).str.replace(r'[\[\(]', '[', regex=True).str.replace(r'[\]\)]', ')', regex=True)
    
    # Renombrar columnas para usar los encabezados MathJax en el dict final que va a Jinja
    df_agrupado = df_agrupado.rename(columns={
        'x_menos_media': 'x - $\mu$',
        'dev_cuadrada': '$(x-\mu)^2$',
        'f_dev_cuadrada': '$f(x-\mu)^2$',
        'dev_cubica': '$(x-\mu)^3$',
        'f_dev_cubica': '$f(x-\mu)^3$'
    })

    return {
        'N': N, 'media': media, 'varianza': varianza, 'desviacion_estandar': desviacion_estandar,
        'asimetria': asimetria, 'tabla_datos': df_agrupado.to_dict('records'), 
        'sum_fx': sum_fx, 'sum_f_x_media_2': sum_f_x_media_2, 'sum_f_x_media_3': sum_f_x_media_3,
        'agrupado': True, 
        'Rango': Rango, 
        'K': K, 
        'A': A,
        'X_max': X_max,  #Pasa el valor máximo
        'X_min': X_min,  #Pasa el valor mínimo
        'K_calc': K_calc, #Pasa el valor K sin redondear
        'A_calc': A_calc  #Pasa el valor A sin redondear
    }

# Aca empieza logica si es agrupado o no agrupado
# solo agrupados usa los parámetros de Sturges

def calcular_no_agrupados(datos_ordenados, f_df):
    #Calcula para datos no agrupados.
    N = f_df['f'].sum()
    
    # 3. Media ($\mu$)
    f_df['f*x'] = f_df['x'] * f_df['f'] 
    sum_fx = f_df['f*x'].sum() 
    media = sum_fx / N 

    # 4. Calculo de las otras columnas de la tabla
    f_df['Fr'] = f_df['f'] / N 
    f_df['Fr %'] = f_df['Fr'] * 100
    f_df['F. Acum'] = f_df['f'].cumsum() 
    
    #Se usan los nombres con simbolos para coincidir con el app.py
    f_df['x - $\mu$'] = f_df['x'] - media
    
    # 5. Varianza, Desviacion estandar y asimetria
    f_df['$(x-\mu)^2$'] = f_df['x - $\mu$'] ** 2
    f_df['$f(x-\mu)^2$'] = f_df['f'] * f_df['$(x-\mu)^2$']
    
    f_df['$(x-\mu)^3$'] = f_df['x - $\mu$'] ** 3
    f_df['$f(x-\mu)^3$'] = f_df['f'] * f_df['$(x-\mu)^3$']
    
    sum_f_x_media_2 = f_df['$f(x-\mu)^2$'].sum()
    sum_f_x_media_3 = f_df['$f(x-\mu)^3$'].sum()

    varianza = sum_f_x_media_2 / N 
    desviacion_estandar = np.sqrt(varianza) 
    
    if desviacion_estandar > 0:
        asimetria = sum_f_x_media_3 / (N * (desviacion_estandar ** 3))
    else:
        asimetria = 0.0

    # 6. Preparar resultados para la plantilla
    tabla_datos = f_df.to_dict('records')
    
    return {
        'N': N, 'media': media, 'varianza': varianza, 'desviacion_estandar': desviacion_estandar,
        'asimetria': asimetria, 'tabla_datos': tabla_datos, 
        'sum_fx': sum_fx, 'sum_f_x_media_2': sum_f_x_media_2, 'sum_f_x_media_3': sum_f_x_media_3,
        'agrupado': False # Indicador de no agrupado
    }

#FUNCIÓN PRINCIPAL DE DECISIÓN

def calcular_estadisticas(datos):
    datos_ordenados = sorted(datos)
    
    # 1. Genera la tabla de frecuencia base solo para contar las filas
    df_frecuencia_no_agrupada = pd.DataFrame({'x': datos_ordenados}).groupby('x').size().reset_index(name='f')
    
    # 2. Logica de Agrupamiento Condicional
    if debe_agrupar(df_frecuencia_no_agrupada, max_filas=5):
        #Opcion 1: Datos Agrupados
        return calcular_agrupados(datos_ordenados)
    else:
        #Opcion 2: datos no agrupados
        return calcular_no_agrupados(datos_ordenados, df_frecuencia_no_agrupada)


#Define la ruta principal ('/') de la pagina.
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
            
        if file:
            try:
                # Procesa el archivo
                stream = io.StringIO(file.stream.read().decode("UTF8"))
                content = stream.read()
                
                # Limpia los datos
                # Se utiliza content.replace(',', ' ').split() para manejar comas o espacios como separadores
                datos_str = content.replace(',', ' ').split()
                # Convierte cada string a entero (usando float intermedio para aceptar decimales en el archivo)
                datos = [int(float(d)) for d in datos_str if d.strip()]
            except ValueError:
                return render_template('formulario.html', error="Error al procesar el archivo: Asegúrese de que contiene solo números enteros o flotantes separados por espacio o coma.")
            except Exception as e:
                return render_template('formulario.html', error=f"Ocurrió un error inesperado al leer el archivo: {e}")

            if not datos:
                    return render_template('formulario.html', error="El archivo no contiene datos válidos.")

            # Llama a la funcion de calculo
            resultados = calcular_estadisticas(datos)
            
            # Formatea los datos para la visualizacion SIN ORDENAR asi como en el formato que paso en ING.
            datos_formateados_html = formatear_datos_visualizacion(datos, items_por_fila=5)
            
            # Agrega la variable formateada a los resultados
            resultados['datos_formateados_html'] = datos_formateados_html
            
            # Renderiza la plantilla 'resultados.html' pasando todas las variables.
            for fila in resultados['tabla_datos']:
                if 'Intervalo' in fila:
                    del fila['Intervalo']
            session['resultados'] = convertir_a_nativo(resultados)
            return render_template('resultados.html', **resultados)

    #Este return cubre el caso GET (cuando no se sube archivo)
    return render_template('formulario.html')


#nueva ruta para lo de ver pdf

@app.route('/pdf_resultados')
def pdf_resultados():
    resultados = session.get('resultados')
    if not resultados:
        # Si no hay resultados en sesion, redirige al inicio
        return redirect(url_for('index'))
    return render_template('pdf_resultados.html', **resultados)
import os
if __name__ == '__main__':
    port = int(os.environ.get("PORT", 8081))
    app.run(debug=False, port=port, host='0.0.0.0')
