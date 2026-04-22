@echo off
echo ============================================
echo  FL Defense Framework - One Click Setup
echo  Team: Manoj M, K.P.V. Pinkey Roshan,
echo        Subha Sree V, Vasanth Ram R
echo ============================================
echo.
echo Step 1: Installing required libraries...
pip install torch torchvision numpy matplotlib
echo.
echo Step 2: Running simulation...
python main.py
echo.
echo Done! Check results folder for the graph.
pause
