@echo off
echo ============================================================
echo   Federated Learning via MPI
echo   5 processes: 1 Server + 4 Clients
echo ============================================================
echo.

set PATH=%PATH%;C:\Program Files\Microsoft MPI\Bin

mpiexec -n 5 python federated_learning.py

echo.
echo Done! Check the "results" folder for all graphs.
pause
