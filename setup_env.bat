@echo off
echo =========================================
echo  Creando entorno virtual 
echo =========================================
python -m venv .venv
call .venv\Scripts\activate.bat
pip install --upgrade pip
pip install -r requirements.txt
echo.

if not exist .env (
    echo Creando fichero .env para las claves API...
    echo GEMINI_API_KEY=pega_aqui_tu_clave > .env
)

echo =========================================
echo  Entorno listo. Para activarlo:
echo    .venv\Scripts\activate
echo.
echo  IMPORTANTE: Abre el archivo .env y pega tu clave de Gemini antes de ejecutar.
echo.
echo  Para ejecutar el pipeline:
echo    python biomarker_pipeline.py
echo =========================================
pause
