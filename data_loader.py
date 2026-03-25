import snowflake.connector
import pandas as pd
import os
from dotenv import load_dotenv

# 1. Cargar las credenciales seguras
load_dotenv()

def get_football_data_from_snowflake():
    print("Conectando a Snowflake...")
    try:
        # 2. Establecer la conexión
        conn = snowflake.connector.connect(
            user=os.getenv("SNOWFLAKE_USER"),
            password=os.getenv("SNOWFLAKE_PASSWORD"),
            account=os.getenv("SNOWFLAKE_ACCOUNT"),
            warehouse="COMPUTE_WH",
            database="SPORTS_DATA",
            schema="RAW"
        )
        
        # 3. La consulta SQL para extraer tus variables predictoras
        query = """
        SELECT 
            MATCH_DATE, HOME_TEAM, AWAY_TEAM, 
            HOME_GOALS, AWAY_GOALS, TOTAL_GOALS, OVER25 
        FROM MATCHES 
        ORDER BY MATCH_DATE DESC;
        """
        
        print("Extrayendo datos históricos...")
        # NUEVA FORMA (Sin advertencias y más rápida):
        cursor = conn.cursor()
        cursor.execute(query)
        
        # Extraer los nombres de las columnas y los datos
        column_names = [col[0] for col in cursor.description]
        df = pd.DataFrame(cursor.fetchall(), columns=column_names)
        
        cursor.close()
        return df
        
    except Exception as e:
        print(f"Error de conexión: {e}")
    finally:
        # 5. Siempre cerrar la conexión por buenas prácticas
        if 'conn' in locals():
            conn.close()

# Ejecutar la prueba
if __name__ == "__main__":
    df_partidos = get_football_data_from_snowflake()
    
    if df_partidos is not None:
        print(f"\n¡Éxito! Se extrajeron {df_partidos.shape[0]} partidos desde la nube.")
        print("\nPrimeras 5 filas listas para tus agentes:")
        print(df_partidos.head())