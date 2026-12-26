@echo off
set PYTHONUTF8=1
set PATH=%PATH%;C:\Program Files\Microsoft MPI\Bin
echo Starting Federated Learning...
mpiexec -n 5 python federated_learning.py
echo.
echo Done! Check results folder.
pause
